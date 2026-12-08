"""Per-token divergence between pruned / reduced-top-k configs and the full model (teacher-forced).

Hypotheses (Notion "Phase 2"):
  H1  a domain-pruned expert subset (optionally with fewer active experts per token) is a good *self-speculative
      drafter* for the full model in-domain: speculative-sampling acceptance  alpha = 1 - TV(p_full, q_draft).
  H2  per-token divergence to the full model predicts downstream accuracy, so it can replace 10-18h generation
      evals and serve as a pruning objective.

Every config is simulated inside ONE full model: dropped experts get router logit -inf. For Qwen3
(softmax -> top-k -> renormalise over top-k) this is exactly the pruned checkpoint of easyep.prune; the top-k
override reproduces num_experts_per_tok=k' (also renormalised).

Depth compression (looped / weight-tied layers, `--depth`) is simulated the same way, by swapping modules of the
loaded model (no weight copies), see DepthEditor.

Text = the full model's own sampled generations (eval/full/<bench>.jsonl, sample 0), i.e. exactly the
distribution a drafter has to match during speculative sampling. Metrics are over completion positions only:
  tv_raw, kl_raw    TV and KL(p||q) of the temperature-1 distributions
  tv_samp           TV of the distributions actually sampled from (T=0.6, top-k 20, top-p 0.95, as in eval)
                    -> expected acceptance alpha = 1 - tv_samp
  top1              argmax agreement (greedy-decoding acceptance)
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

from . import data
from .quant import fake_quant, load_alloc
from .score import find_moe_layers

PROJS = ("gate_proj", "up_proj", "down_proj")


class ExpertQuantizer:
    """Applies a per-expert bit allocation to the loaded model in place, from a copy of the bf16 experts. The copy
    lives on the GPU when it fits with `headroom_gb` to spare (B200: 61 GB model + 58 GB copy), else on the CPU,
    where every config switch streams 58 GB over PCIe."""

    def __init__(self, model, layers, headroom_gb: float = 40.0):
        self.model, self.layers, self.orig, self.current = model, layers, None, None
        self.headroom_gb = headroom_gb

    def _copy_device(self):
        w = self.model.model.layers[self.layers[0]].mlp.experts[0].gate_proj.weight
        if w.device.type != "cuda":
            return "cpu"
        need = sum(getattr(self.model.model.layers[l].mlp.experts[e], p).weight.nbytes
                   for l in self.layers for e in range(self.model.config.num_experts) for p in PROJS)
        free, _ = torch.cuda.mem_get_info(w.device)
        dev = w.device if free - need > self.headroom_gb * 1e9 else "cpu"
        print(f"[div] expert originals ({need / 1e9:.0f} GB) kept on {dev}", flush=True)
        return dev

    def apply(self, bits: dict[int, list[int]] | None, group: int = 128):
        key = None if bits is None else (json.dumps(bits, sort_keys=True), group)
        if key == self.current:
            return
        if self.orig is None:
            if bits is None:
                return
            dev = self._copy_device()
            self.orig = {(l, e, p): getattr(self.model.model.layers[l].mlp.experts[e], p).weight.detach()
                         .to(dev, copy=True) for l in self.layers for e in range(self.model.config.num_experts)
                         for p in PROJS}
        for (l, e, p), w0 in self.orig.items():
            b = 16 if bits is None else bits[l][e]
            w = getattr(self.model.model.layers[l].mlp.experts[e], p).weight
            w.data.copy_(fake_quant(w0.to(w.device), b, group))
        self.current = key


class _Skip(torch.nn.Module):
    """A dropped decoder layer: hidden states pass through unchanged (transformers 4.57 layers return a tensor)."""

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


DEPTH_OPS = ("drop", "tiefull", "tiemlp", "tieexp")


def parse_depth(spec: str) -> list[tuple[str, int]]:
    """'tiemlp:40,41+drop:47' / 'tiefull:36-39' -> [(op, layer), ...] sorted by layer (so that chains loop)."""
    ops = []
    for part in spec.split("+"):
        op, ls = part.split(":")
        if op not in DEPTH_OPS:
            raise ValueError(f"unknown depth op {op!r} (one of {DEPTH_OPS})")
        for tok in ls.split(","):
            a, _, b = tok.partition("-")
            ops += [(op, l) for l in range(int(a), int(b or a) + 1)]
    layers = [l for _, l in ops]
    if len(set(layers)) != len(layers):
        raise ValueError(f"layer edited twice in {spec!r}")
    return sorted(ops, key=lambda x: x[1])


class DepthEditor:
    """Depth compression by module swapping, applied to the loaded model in place and undone by restore().
      drop:L     decoder layer L is skipped (identity)
      tiefull:L  layer L is layer L-1 run again: attention, norms and MoE all shared (a looped block)
      tiemlp:L   layer L reuses layer L-1's MoE block (router + experts); keeps its own attention and norms
      tieexp:L   layer L reuses layer L-1's experts under its OWN router (router/expert mismatch: the case that router
                 healing would have to fix)
    Ops are applied in increasing L against the current (already edited) layer L-1, so 'tiemlp:40,41' makes layers
    39-41 share one MoE block (a loop of three). Shared modules keep layer L-1's expert keep-mask, consistent with a
    checkpoint that stores the block once."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.undo: list = []

    def apply(self, ops: list[tuple[str, int]]):
        self.restore()
        for op, l in ops:
            if l < 1 and op != "drop":
                raise ValueError(f"{op}:{l} needs a previous layer")
            prev, cur = self.layers[l - 1], self.layers[l]
            if op == "drop":
                self.undo.append((self.layers, l, cur))
                self.layers[l] = _Skip()
            elif op == "tiefull":
                self.undo.append((self.layers, l, cur))
                self.layers[l] = prev
            elif op == "tiemlp":
                self.undo.append((cur, "mlp", cur.mlp))
                cur.mlp = prev.mlp
            elif op == "tieexp":
                self.undo.append((cur.mlp, "experts", cur.mlp.experts))
                cur.mlp.experts = prev.mlp.experts

    def restore(self):
        for obj, key, mod in reversed(self.undo):
            if isinstance(key, int):
                obj[key] = mod
            else:
                setattr(obj, key, mod)
        self.undo = []


def depth_savings(ops: list[tuple[str, int]]) -> dict[str, int]:
    """Number of decoder layers whose experts / attention no longer need their own weights (every op frees the
    layer's experts; only drop and tiefull also free its attention)."""
    return {"moe_layers_saved": len(ops),
            "attn_layers_saved": sum(op in ("drop", "tiefull") for op, _ in ops)}


def _moe_forward(self, hidden_states: torch.Tensor):
    """Qwen3MoeSparseMoeBlock.forward (transformers 4.x) with an optional expert mask and top-k override."""
    B, S, D = hidden_states.shape
    x = hidden_states.view(-1, D)
    router_logits = self.gate(x)
    mask = getattr(self, "_keep_mask", None)
    if mask is not None:
        router_logits = router_logits.masked_fill(~mask, float("-inf"))
    k = getattr(self, "_top_k", None) or self.top_k
    probs = F.softmax(router_logits, dim=1, dtype=torch.float)
    w, idx = torch.topk(probs, k, dim=-1)
    if self.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    w = w.to(x.dtype)
    out = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        out.index_add_(0, tok, (self.experts[e](x[tok]) * w[tok, slot, None]).to(x.dtype))
    return out.view(B, S, D), router_logits


def patch(model):
    layers = find_moe_layers(model)
    for l in layers:
        moe = model.model.layers[l].mlp
        moe.forward = types.MethodType(_moe_forward, moe)
    return layers


def set_config(model, layers, keep: dict[int, list[int]] | None, top_k: int | None):
    n = model.config.num_experts
    for j, l in enumerate(layers):
        moe = model.model.layers[l].mlp
        if keep is None:
            moe._keep_mask = None
        else:
            m = torch.zeros(n, dtype=torch.bool, device=moe.gate.weight.device)
            m[keep[j]] = True
            moe._keep_mask = m
        moe._top_k = top_k


def sampling_probs(logits: torch.Tensor, temp=0.6, top_k=20, top_p=0.95) -> torch.Tensor:
    """Dense [T, V] probabilities after temperature, top-k, top-p (vLLM order)."""
    v, i = torch.topk(logits.float() / temp, top_k, dim=-1)       # sorted descending
    p = F.softmax(v, dim=-1)
    cum = p.cumsum(-1)
    keep = (cum - p) < top_p                                      # smallest prefix with mass >= top_p
    p = torch.where(keep, p, torch.zeros_like(p))
    p = p / p.sum(-1, keepdim=True)
    return torch.zeros_like(logits, dtype=torch.float).scatter_(-1, i, p)


@torch.inference_mode()
def compare(lm_head, h_ref: torch.Tensor, h: torch.Tensor, chunk: int = 1024) -> dict[str, np.ndarray]:
    out = {k: [] for k in ("tv_raw", "kl_raw", "tv_samp", "top1")}
    for s in range(0, h_ref.shape[0], chunk):
        lp = F.log_softmax(lm_head(h_ref[s:s + chunk]).float(), -1)
        lq_logits = lm_head(h[s:s + chunk]).float()
        lq = F.log_softmax(lq_logits, -1)
        p, q = lp.exp(), lq.exp()
        out["tv_raw"].append(0.5 * (p - q).abs().sum(-1))
        out["kl_raw"].append((p * (lp - lq)).sum(-1))
        ps, qs = sampling_probs(lp), sampling_probs(lq_logits)
        out["tv_samp"].append(0.5 * (ps - qs).abs().sum(-1))
        out["top1"].append((lp.argmax(-1) == lq.argmax(-1)).float())
        del lp, lq, p, q, ps, qs
    return {k: torch.cat(v).cpu().numpy().astype(np.float32) for k, v in out.items()}


def build_sequences(tok, bench: str, full_dir: Path, n_seq: int | None, max_len: int, seed: int = 0):
    items = {it["id"]: it for it in data.load(bench)}
    rows = [json.loads(line) for line in open(full_dir / f"{bench}.jsonl")]
    if n_seq is not None and n_seq < len(rows):
        rows = [rows[i] for i in sorted(np.random.default_rng(seed).choice(len(rows), n_seq, replace=False))]
    seqs = []
    for r in rows:
        text = tok.apply_chat_template([{"role": "user", "content": items[r["id"]]["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        p = tok(text, add_special_tokens=False).input_ids
        o = tok(r["outputs"][0], add_special_tokens=False).input_ids
        ids = (p + o)[:max_len]
        seqs.append({"id": r["id"], "ids": ids, "n_prompt": len(p), "correct": bool(r["correct"][0]),
                     "finish": r["finish_reasons"][0]})
    return seqs


def _load_keep(keep_dir: Path, name: str):
    if name == "full":
        return None
    k = json.load(open(keep_dir / f"{name}.json"))["keep"]
    return [k[str(j)] for j in range(len(k))]


def length_batches(lengths: list[int], tok_budget: int) -> list[list[int]]:
    """Group sequence indices, longest first, so that len(group) * max_len(group) <= tok_budget (padded tokens)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    groups, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[cur[0]] > tok_budget:
            groups.append(cur)
            cur = []
        cur.append(i)
    return groups + ([cur] if cur else [])


def completion_hidden(model, seqs: list[dict], dev) -> list[torch.Tensor]:
    """One right-padded forward over several sequences -> per sequence the hidden states that predict its completion
    tokens. Causal attention + padding at the end means real tokens never see padding, and the MoE routes each token
    independently, so this equals running the sequences one by one (up to bf16 kernel numerics)."""
    T = max(len(s["ids"]) for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long, device=dev)
    att = torch.zeros(len(seqs), T, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, :len(s["ids"])] = torch.tensor(s["ids"], device=dev)
        att[i, :len(s["ids"])] = 1
    h = model.model(input_ids=ids, attention_mask=att if len(seqs) > 1 else None, use_cache=False).last_hidden_state
    return [h[i, s["n_prompt"] - 1:len(s["ids"]) - 1] for i, s in enumerate(seqs)]


def load_configs(keep_dir: Path, names: list[str], top_ks: list[int], keep_topk: list[str],
                 quant: list[str] = (), depth: list[str] = (), n_layers: int = 48, n_experts: int = 128):
    """names: keep-file stems ('full' = no pruning). Every config runs at the model's top-k; configs listed in
    keep_topk additionally run at each reduced top-k in top_ks (drafter candidates).
    quant: '<stem>:q<b>' (uniform b-bit experts) or '<stem>:<alloc.json>' (per-expert bits), named like eval tags
    ('<stem>_q<b>' / '<stem>_<alloc stem>').
    depth: '[<stem>~]<depth spec>' (see parse_depth / DepthEditor), on the full model or on a pruned keep stem.
    Returns (name, keep, top_k, (bits, group) | None, depth ops | None)."""
    cfgs = []
    for name in names:
        keep = _load_keep(keep_dir, name)
        if name != "full":
            cfgs.append((name, keep, None, None, None))
        if name in keep_topk:
            cfgs += [(f"{name}@top{t}", keep, t, None, None) for t in top_ks]
    for spec in quant:
        stem, q = spec.split(":", 1)
        if q.startswith("q") and q[1:].isdigit():
            bits, group, suffix = {l: [int(q[1:])] * n_experts for l in range(n_layers)}, 128, q
        else:
            (bits, group), suffix = load_alloc(q), Path(q).stem.split("__")[-1]  # "<keep stem>__<name>.json"
        cfgs.append((f"{stem}_{suffix}", _load_keep(keep_dir, stem), None, (bits, group), None))
    for spec in depth:
        stem, _, d = spec.rpartition("~")
        cfgs.append((spec, _load_keep(keep_dir, stem or "full"), None, None, parse_depth(d)))
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--full-dir", required=True, help="eval dir of the full model (has <bench>.jsonl)")
    ap.add_argument("--keep-dir", required=True)
    ap.add_argument("--configs", nargs="*", default=None, help="keep-file stems; default: all in --keep-dir")
    ap.add_argument("--top-ks", nargs="*", type=int, default=[2, 4, 6])
    ap.add_argument("--topk-configs", nargs="*", default=None,
                    help="configs to also run with reduced top-k (default: full + every *_easyep_k64/k48)")
    ap.add_argument("--quant", nargs="*", default=[], help="'<stem>:q<b>' or '<stem>:<alloc.json>' configs")
    ap.add_argument("--depth", nargs="*", default=[],
                    help="depth-compression configs '[<stem>~]<op>:<layers>[+...]', op in drop|tiefull|tiemlp|tieexp")
    ap.add_argument("--n-seq", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--tok-budget", type=int, default=65536,
                    help="padded tokens per forward (several sequences per batch keeps the GPU busy)")
    ap.add_argument("--device-map", default="cuda", help="'auto' shards the model over all visible GPUs (Qwen3-235B)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    mcfg = AutoConfig.from_pretrained(args.model)
    keep_dir = Path(args.keep_dir)
    names = args.configs if args.configs is not None else sorted(p.stem for p in keep_dir.glob("*.json"))
    names = [n for n in names if n != "none"]  # '--configs none' = only the --quant configs
    topk_cfgs = args.topk_configs if args.topk_configs is not None else (
        ["full"] + [n for n in names if n.endswith(("_easyep_k64", "_easyep_k48"))])
    cfgs = load_configs(keep_dir, ["full"] + names, args.top_ks, set(topk_cfgs), args.quant, args.depth,
                        n_layers=mcfg.num_hidden_layers, n_experts=mcfg.num_experts)

    tok = AutoTokenizer.from_pretrained(args.model)
    seqs = build_sequences(tok, args.bench, Path(args.full_dir), args.n_seq, args.max_len)
    print(f"[div] {args.bench}: {len(seqs)} seqs, {sum(len(s['ids']) - s['n_prompt'] for s in seqs)} "
          f"completion tokens, {len(cfgs)} configs", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map=args.device_map,
                                                 attn_implementation="sdpa").eval()
    layers = patch(model)
    dev = model.model.embed_tokens.weight.device
    odev = model.lm_head.weight.device

    metrics = ("tv_raw", "kl_raw", "tv_samp", "top1")
    res = {name: [None] * len(seqs) for name, *_ in cfgs}  # per config, per sequence: {metric: array}
    quantizer = ExpertQuantizer(model, layers)
    depth = DepthEditor(model)
    groups = length_batches([len(s["ids"]) for s in seqs], args.tok_budget)
    print(f"[div] {len(groups)} forward batches per config (token budget {args.tok_budget})", flush=True)
    t0 = time.time()
    with torch.inference_mode():
        # reference hidden states once (kept on CPU), then configs in the outer loop so that each quantized config
        # is applied to the weights only once
        set_config(model, layers, None, None)
        h_refs = [None] * len(seqs)
        for g in groups:
            for i, h in zip(g, completion_hidden(model, [seqs[i] for i in g], dev)):
                h_refs[i] = h.cpu()
        print(f"[div] reference pass done elapsed={time.time() - t0:.0f}s", flush=True)
        for ci, (name, keep, k, q, d) in enumerate(cfgs):
            depth.restore()  # the quantizer and set_config address layers[l].mlp, so edits go on last
            quantizer.apply(*(q if q is not None else (None,)))
            set_config(model, layers, keep, k)
            depth.apply(d or [])
            for g in groups:
                for i, h in zip(g, completion_hidden(model, [seqs[i] for i in g], dev)):
                    res[name][i] = compare(model.lm_head, h_refs[i].to(odev), h.to(odev))
            tv = float(np.concatenate([r["tv_samp"] for r in res[name]]).mean())
            print(f"[div] cfg {ci + 1}/{len(cfgs)} {name} tv_samp={tv:.4f} elapsed={time.time() - t0:.0f}s",
                  flush=True)
    res = {name: {m: [r[m] for r in rs] for m in metrics} for name, rs in res.items()}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{name}/{m}": np.concatenate(v) for name, d in res.items() for m, v in d.items()}
    lens = [len(s["ids"]) - s["n_prompt"] for s in seqs]
    arrays["offsets"] = np.cumsum([0] + lens)
    meta = {"bench": args.bench, "model": args.model, "max_len": args.max_len, "configs": [c[0] for c in cfgs],
            "ids": [s["id"] for s in seqs], "correct": [s["correct"] for s in seqs],
            "finish": [s["finish"] for s in seqs],
            "depth": {c[0]: depth_savings(c[4]) for c in cfgs if c[4]}}
    np.savez_compressed(out, **arrays, meta=json.dumps(meta))
    summary = {name: {m: float(np.concatenate(v).mean()) for m, v in d.items()} for name, d in res.items()}
    json.dump({"meta": meta, "summary": summary}, open(out.with_suffix(".summary.json"), "w"), indent=1)
    print(f"[div] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
