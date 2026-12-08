"""Merge dropped experts into kept ones instead of discarding them (MC-SMoE / HC-SMoE style).

Given a keep-set K_l (|K_l| = M, from easyep.select), every dropped expert d of layer l is folded into one kept
expert k, so the output checkpoint has the same shape as `easyep.prune` (M experts/layer, router rows K_l) and
loads in vLLM / `easyep.quant --model <out>` like any pruned checkpoint. Per MoE layer:

  1. Statistics, from one forward pass of the full model over the domain calibration sequences (patched MoE forward,
     outputs unchanged): usage u_e = sum over tokens of the (renormalised top-k) gate of e, measured under the FULL
     model's routing; and the normed MoE inputs of a fixed random probe set of `--probe` calibration tokens (same
     positions at every layer), on which EVERY expert is then run.
  2. Assignment d -> argmax_{k in K} sim(d, k):
        output  cosine of the experts' flattened outputs on the probe set (permutation invariant)
        router  cosine of router rows
        weight  cosine of flattened [gate, up, down] weights (NOT invariant to neuron permutation; crude baseline)
     Assignment is unbalanced: a kept expert may absorb any number of dropped ones.
  3. Alignment: a permutation P_d of d's intermediate neurons matched to k's (max-sum linear assignment):
        activation  Pearson correlation of act = silu(gate x) * up x over the probe tokens
        weight      cosine of the per-neuron features [gate_row, up_row, down_col]
        none        identity
     Uses scipy.optimize.linear_sum_assignment (Hungarian) when scipy is importable; otherwise a greedy matching
     (repeatedly fix all mutually-best pairs, which equals sorted global greedy). scipy is NOT a dependency of the
     HF env, so by default this is greedy; it is exact for a permuted copy, approximate otherwise.
  4. Merge, for gate/up (rows permuted) and down (columns permuted):
        W_k <- (u_k W_k + sum_{d->k} u_d P_d(W_d)) / (u_k + sum_{d->k} u_d)       (`--weighting uniform`: u = 1)
     computed as W_k + sum_d a_d (P_d W_d - W_k) in fp32, so zero dropped mass reproduces W_k bit-exactly and
     merging then reduces exactly to `prune.prune_checkpoint` (tested).
  5. Router: kept rows unchanged, dropped rows removed (as in pruning). The "pruned == full model with dropped
     logits = -inf" invariant of AGENTS.md therefore no longer holds for the merged experts, by design.
     TODO (not implemented): fold the dropped router rows into the partner's, e.g. a logsumexp-style combination
     so that tokens that used to pick d now score k higher.

    python -m easyep.merge --model Qwen/Qwen3-30B-A3B --keep keep/math_easyep_k48.json \
        --calib calib/math.jsonl --assign output --align activation --weighting usage --out DIR

Writes DIR (safetensors, config with num_experts=M, easyep_keep.json) plus DIR/easyep_merge.json (args, per-layer
assignment {kept: [dropped, ...]}, usage, assignment / alignment similarities).
"""

from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .prune import prune_checkpoint, resolve
from .score import find_moe_layers, load_calibration

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # scipy is not a dependency of the HF env: fall back to greedy matching
    linear_sum_assignment = None

ASSIGN = ["output", "router", "weight"]
ALIGN = ["activation", "weight", "none"]


# ----------------------------------------------------------------------------- statistics pass

class MergeRecorder:
    def __init__(self, layers: list[int], n_experts: int, probe_pos: list[np.ndarray]):
        """probe_pos[n]: positions (within demo n) of the probe tokens."""
        self.layers, self.lpos = layers, {l: j for j, l in enumerate(layers)}
        self.usage = torch.zeros(len(layers), n_experts, dtype=torch.float64)
        self.probe_pos = probe_pos
        self.probe: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
        self.demo = 0


@torch.no_grad()
def _moe_forward(self, hidden_states: torch.Tensor):
    """Records usage + probe inputs, then calls the module's original forward (so outputs are bit-identical)."""
    rec: MergeRecorder = self._merge_rec
    x = hidden_states.view(-1, hidden_states.shape[-1])
    probs = F.softmax(self.gate(x), dim=1, dtype=torch.float)
    w, idx = torch.topk(probs, self.top_k, dim=-1)
    if self.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    acc = torch.zeros(rec.usage.shape[1], dtype=torch.float64, device=x.device)
    acc.index_add_(0, idx.reshape(-1), w.reshape(-1).double())
    rec.usage[rec.lpos[self._merge_layer]] += acc.cpu()
    pos = rec.probe_pos[rec.demo]
    if len(pos):
        rec.probe[self._merge_layer].append(x[torch.as_tensor(pos, device=x.device)].cpu())
    return self._merge_orig(hidden_states)


def attach(model, rec: MergeRecorder):
    for l in rec.layers:
        moe = model.model.layers[l].mlp
        moe._merge_layer, moe._merge_rec, moe._merge_orig = l, rec, moe.forward
        moe.forward = types.MethodType(_moe_forward, moe)


def sample_probe(lengths: list[int], n_probe: int, seed: int = 0) -> list[np.ndarray]:
    """A fixed random subset of n_probe calibration token positions, split per demo."""
    total = sum(lengths)
    flat = np.sort(np.random.default_rng(seed).choice(total, min(n_probe, total), replace=False))
    off = np.cumsum([0] + lengths)
    return [flat[(flat >= off[n]) & (flat < off[n + 1])] - off[n] for n in range(len(lengths))]


@torch.inference_mode()
def collect(model, demos: list[list[int]], n_probe: int = 2048, seed: int = 0) -> MergeRecorder:
    layers = find_moe_layers(model)
    rec = MergeRecorder(layers, model.config.num_experts, sample_probe([len(d) for d in demos], n_probe, seed))
    attach(model, rec)
    dev = model.model.embed_tokens.weight.device
    t0 = time.time()
    for n, ids in enumerate(demos):
        rec.demo = n
        model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
        print(f"[merge] demo {n + 1}/{len(demos)} len={len(ids)} elapsed={time.time() - t0:.0f}s", flush=True)
    for l in layers:
        moe = model.model.layers[l].mlp
        moe.forward = moe._merge_orig
    return rec


# ----------------------------------------------------------------------------- matching / planning

def greedy_match(sim: torch.Tensor) -> torch.Tensor:
    """Max-sum matching approximation: repeatedly fix every mutually-best (row, col) pair among the free ones.
    Each round fixes at least the current global max, so this equals sorted global greedy. Returns perm with
    perm[i] = column matched to row i."""
    n = sim.shape[0]
    s = torch.nan_to_num(sim.float(), nan=-1e9)
    perm = torch.full((n,), -1, dtype=torch.long, device=s.device)
    free_r = torch.ones(n, dtype=torch.bool, device=s.device)
    free_c = free_r.clone()
    ar = torch.arange(n, device=s.device)
    while free_r.any():
        sm = s.masked_fill(~free_r[:, None] | ~free_c[None, :], float("-inf"))
        rb, cb = sm.argmax(1), sm.argmax(0)
        r = ar[free_r]
        mutual = r[cb[rb[r]] == r]
        perm[mutual] = rb[mutual]
        free_r[mutual] = False
        free_c[rb[mutual]] = False
    return perm.cpu()


def match(sim: torch.Tensor) -> torch.Tensor:
    if linear_sum_assignment is None:
        return greedy_match(sim)
    s = np.nan_to_num(sim.double().cpu().numpy(), nan=-1e9)
    _, col = linear_sum_assignment(s, maximize=True)
    return torch.as_tensor(col, dtype=torch.long)


def _cos_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


def neuron_sim(wk, wd, mode: str, act_k=None, act_d=None) -> torch.Tensor:
    """[I, I] similarity between kept neurons (rows) and dropped neurons (cols). wk/wd = (gate, up, down)."""
    if mode == "weight":
        feat = lambda w: torch.cat([w[0], w[1], w[2].T], dim=1)  # noqa: E731  [I, 3D]
        return _cos_rows(feat(wk), feat(wd))
    if mode == "activation":
        z = lambda a: F.normalize(a - a.mean(0, keepdim=True), dim=0)  # noqa: E731  centred, unit columns
        return z(act_k).T @ z(act_d)
    raise ValueError(mode)


def expert_acts(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    return F.silu(x @ wg.T) * (x @ wu.T)


@torch.no_grad()
def plan_layer(wg, wu, wd, router, probe, keep: list[int], usage, assign="output", align="activation",
               weighting="usage") -> dict:
    """wg/wu [N, I, D], wd [N, D, I], router [N, D], probe [P, D] (any float dtype; computed in fp32 on wg's device),
    usage [N]. Returns {"groups": {k: [d...]}, "w": [N], "perm": {d: LongTensor[I]}, "pair_sim", "align_sim"}."""
    dev = wg.device
    wg, wu, wd, router = (t.float() for t in (wg, wu, wd, router))
    n = wg.shape[0]
    keep = sorted(keep)
    dropped = sorted(set(range(n)) - set(keep))
    acts = None
    if assign == "output" or align == "activation":
        x = probe.to(dev).float()
        acts = [expert_acts(x, wg[e], wu[e]) for e in range(n)]
    if assign == "output":
        y = torch.stack([(acts[e] @ wd[e].T).flatten() for e in range(n)])
        sim = _cos_rows(y, y)
    elif assign == "router":
        sim = _cos_rows(router, router)
    elif assign == "weight":
        flat = torch.cat([wg.flatten(1), wu.flatten(1), wd.flatten(1)], dim=1)
        sim = _cos_rows(flat, flat)
    else:
        raise ValueError(assign)
    kt = torch.tensor(keep, device=dev)
    groups = {k: [] for k in keep}
    perm, pair_sim, align_sim = {}, {}, {}
    for d in dropped:
        s = sim[d, kt]
        k = keep[int(s.argmax())]
        groups[k].append(d)
        pair_sim[d] = float(s.max())
        if align == "none":
            perm[d] = torch.arange(wg.shape[1])
            continue
        ns = neuron_sim((wg[k], wu[k], wd[k]), (wg[d], wu[d], wd[d]), align,
                        acts[k] if acts else None, acts[d] if acts else None)
        perm[d] = match(ns)
        align_sim[d] = float(ns[torch.arange(len(perm[d]), device=dev), perm[d].to(dev)].mean())
    w = [1.0] * n if weighting == "uniform" else [float(u) for u in usage]
    return {"groups": groups, "w": w, "perm": perm, "pair_sim": pair_sim, "align_sim": align_sim}


def stacked_experts(moe):
    ex = moe.experts
    return (torch.stack([e.gate_proj.weight for e in ex]), torch.stack([e.up_proj.weight for e in ex]),
            torch.stack([e.down_proj.weight for e in ex]), moe.gate.weight)


# ----------------------------------------------------------------------------- checkpoint writing

class TensorReader:
    """Lazy name -> tensor access to a (sharded) safetensors checkpoint."""

    def __init__(self, src: Path):
        idx = src / "model.safetensors.index.json"
        self.src = src
        self.where = json.load(open(idx))["weight_map"] if idx.exists() else None
        self.handles = {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.where[name] if self.where else "model.safetensors"
        if shard not in self.handles:
            self.handles[shard] = safe_open(self.src / shard, framework="pt")
        return self.handles[shard].get_tensor(name)


def merge_checkpoint(src, keep: dict[int, list[int]], out, plan: dict[int, dict], shard_gb: float = 5.0):
    """Pruned-shape checkpoint whose kept experts absorb their assigned dropped experts per `plan` (plan_layer)."""
    src = resolve(str(src))
    reader = TensorReader(src)

    def fn(l, e, name, t):
        p = plan.get(l)
        ds = p["groups"].get(e, []) if p else []
        w = p["w"] if p else None
        tot = (w[e] + sum(w[d] for d in ds)) if ds else 0.0
        if tot <= 0:
            return t
        wk = t.float()
        acc = wk.clone()
        for d in ds:
            a = w[d] / tot
            if a == 0:
                continue
            wdd = reader.get(f"model.layers.{l}.mlp.experts.{d}{name}").float()
            pd = p["perm"][d]
            wdd = wdd[:, pd] if "down_proj" in name else wdd[pd]
            acc += a * (wdd - wk)
        return acc.to(t.dtype)

    return prune_checkpoint(src, keep, out, shard_gb=shard_gb, expert_fn=fn)


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="full (unpruned) model, HF id or dir")
    ap.add_argument("--keep", required=True, help="json from easyep.select")
    ap.add_argument("--calib", nargs="+", required=True, help="calibration jsonl(s) (prompt/output token ids)")
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=None, help="use the first N demos of each file")
    ap.add_argument("--assign", default="output", choices=ASSIGN)
    ap.add_argument("--align", default="activation", choices=ALIGN)
    ap.add_argument("--weighting", default="usage", choices=["usage", "uniform"])
    ap.add_argument("--probe", type=int, default=2048, help="probe tokens per layer (output sim / activations)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM

    keep = {int(l): v for l, v in json.load(open(args.keep))["keep"].items()}
    demos = []
    for c in args.calib:
        for r in load_calibration(c)[: args.limit]:
            demos.append((r["prompt_token_ids"] + r["output_token_ids"][0])[: args.max_len])
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                 device_map=args.device, attn_implementation="sdpa").eval()
    rec = collect(model, demos, args.probe, args.seed)

    t0 = time.time()
    plan = {}
    for l in rec.layers:
        if l not in keep:
            continue
        probe = torch.cat(rec.probe[l])
        plan[l] = plan_layer(*stacked_experts(model.model.layers[l].mlp), probe, keep[l],
                             rec.usage[rec.lpos[l]].tolist(), args.assign, args.align, args.weighting)
    print(f"[merge] planned {len(plan)} layers in {time.time() - t0:.0f}s", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = merge_checkpoint(args.model, keep, args.out, plan)
    js = lambda d: {str(k): v for k, v in d.items()}  # noqa: E731
    json.dump({"args": vars(args), "moe_layers": rec.layers, "n_demos": len(demos),
               "lengths": [len(d) for d in demos],
               "usage": {str(l): rec.usage[rec.lpos[l]].tolist() for l in rec.layers},
               "assignment": {str(l): js(p["groups"]) for l, p in plan.items()},
               "pair_sim": {str(l): js(p["pair_sim"]) for l, p in plan.items()},
               "align_sim": {str(l): js(p["align_sim"]) for l, p in plan.items()}},
              open(Path(out) / "easyep_merge.json", "w"))
    print(f"[merge] wrote {out}")


if __name__ == "__main__":
    main()
