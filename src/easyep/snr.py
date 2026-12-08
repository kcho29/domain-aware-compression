"""Per-expert quantization-sensitivity statistics on domain calibration text ("functional SNR").

For every MoE layer l and routed expert e, over the calibration tokens t routed to e (gate g_t, input x_t), with
  W      instruct (post-trained) weights,  W_base  Qwen3-30B-A3B-Base weights,  D = W - W_base
  E_b    = Q_b(W) - W, the RTN quantization error at b bits (easyep.quant.fake_quant)
we accumulate, per projection p in {gate, up, down} (x_t is that projection's own full-precision input):
  sigD[p]     = sum_t ||D_p x_t||^2        = tr(D_p Sigma_p D_p^T)   (Sigma_p = domain input second moment)
  sigE[p, b]  = sum_t ||E_{p,b} x_t||^2    = tr(E Sigma E^T)
and on the whole expert output y = f_W(x):
  outD        = sum_t g_t^2 ||f_W(x_t) - f_{W_base}(x_t)||^2     (what post-training changed, as seen by the MoE sum)
  outE[b]     = sum_t g_t^2 ||f_{Q_b(W)}(x_t) - f_W(x_t)||^2     (what b-bit quantization breaks)
  outY        = sum_t g_t^2 ||f_W(x_t)||^2                       (what dropping the expert breaks)
plus token counts. functional SNR (groupmate's metric) = sum_p sigD[p] / sum_p sigE[p, b]; easyep.alloc turns these
into per-expert bit allocations under a memory budget.

    python -m easyep.snr --model Qwen/Qwen3-30B-A3B --base Qwen/Qwen3-30B-A3B-Base --calib calib.jsonl --out snr.npz
"""

from __future__ import annotations

import argparse
import json
import re
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .prune import EXPERT_RE, resolve
from .quant import fake_quant
from .score import find_moe_layers, load_calibration

PROJS = ("gate_proj", "up_proj", "down_proj")
BITS = (2, 3, 4, 8)


def load_base_experts(base: str, layers: list[int]) -> dict[int, dict[str, torch.Tensor]]:
    """{layer: {proj: [N, out, in] bf16 (CPU, pinned)}} for the base model's routed experts."""
    src = resolve(base)
    idx = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
    tmp: dict[int, dict[str, dict[int, torch.Tensor]]] = {l: {p: {} for p in PROJS} for l in layers}
    for shard in sorted(set(idx.values())):
        with safe_open(src / shard, framework="pt") as f:
            for k in f.keys():
                m = EXPERT_RE.match(k)
                if m and int(m.group(2)) in tmp:
                    p = m.group(4).split(".")[1]
                    tmp[int(m.group(2))][p][int(m.group(3))] = f.get_tensor(k)
    out = {}
    for l, d in tmp.items():
        out[l] = {p: torch.stack([d[p][e] for e in range(len(d[p]))]) for p in PROJS}
        if torch.cuda.is_available():
            out[l] = {p: t.pin_memory() for p, t in out[l].items()}
    return out


class SNRRecorder:
    def __init__(self, layers, n_experts, bits=BITS, device="cpu", group=128):
        self.layers, self.bits, self.group = layers, bits, group
        self.lpos = {l: j for j, l in enumerate(layers)}
        L, N, B = len(layers), n_experts, len(bits)
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
        self.stats = {"n": z(L, N), "g2": z(L, N), "sigD": z(L, N, 3), "sigE": z(L, N, 3, B),
                      "outD": z(L, N), "outE": z(L, N, B), "outY": z(L, N)}
        self.base: dict[int, dict[str, torch.Tensor]] = {}

    def quantized(self, e, b, expert):
        """Fake-quantized (gate, up, down) weights of one expert (recomputed each call: every layer runs once per
        demo, and caching all layers' quantized experts would take ~113 GB)."""
        return tuple(fake_quant(getattr(expert, p).weight, b, self.group) for p in PROJS)


def _sq(v):
    return v.float().pow(2).sum(-1).double()


@torch.no_grad()
def _moe_forward(self, hidden_states: torch.Tensor):
    """Qwen3MoeSparseMoeBlock.forward (transformers 4.x), unchanged output, plus SNR statistics."""
    B, S, Dm = hidden_states.shape
    x = hidden_states.view(-1, Dm)
    router_logits = self.gate(x)
    probs = F.softmax(router_logits, dim=1, dtype=torch.float)
    w, idx = torch.topk(probs, self.top_k, dim=-1)
    if self.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    w_cast = w.to(x.dtype)
    rec: SNRRecorder = self._snr_recorder
    l, j = self._snr_layer, rec.lpos[self._snr_layer]
    st = rec.stats
    base = {p: t.to(x.device, non_blocking=True) for p, t in rec.base[l].items()}  # ~1.2 GB per layer

    out = torch.zeros_like(x)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        ex = self.experts[e]
        xe = x[tok]
        g2 = w[tok, slot].double().pow(2)
        wg, wu, wd = ex.gate_proj.weight, ex.up_proj.weight, ex.down_proj.weight
        y = ex(xe)  # the module's own forward, so the MoE output is bit-identical to the unpatched model
        a = F.silu(ex.gate_proj(xe)) * ex.up_proj(xe)
        out.index_add_(0, tok, (y * w_cast[tok, slot, None]).to(x.dtype))

        bg, bu, bd = base["gate_proj"][e], base["up_proj"][e], base["down_proj"][e]
        inputs = (xe, xe, a)
        for pi, (wp, bp, inp) in enumerate(zip((wg, wu, wd), (bg, bu, bd), inputs)):
            st["sigD"][j, e, pi] += _sq(inp @ (wp - bp).T).sum()
        yb = (F.silu(xe @ bg.T) * (xe @ bu.T)) @ bd.T
        st["outD"][j, e] += (g2 * _sq(y - yb)).sum()
        st["outY"][j, e] += (g2 * _sq(y)).sum()
        st["n"][j, e] += len(tok)
        st["g2"][j, e] += g2.sum()
        for bi, b in enumerate(rec.bits):
            qg, qu, qd = rec.quantized(e, b, ex)
            for pi, (wp, qp, inp) in enumerate(zip((wg, wu, wd), (qg, qu, qd), inputs)):
                st["sigE"][j, e, pi, bi] += _sq(inp @ (qp - wp).T).sum()
            yq = (F.silu(xe @ qg.T) * (xe @ qu.T)) @ qd.T
            st["outE"][j, e, bi] += (g2 * _sq(yq - y)).sum()
    return out.view(B, S, Dm), router_logits


def attach(model, rec: SNRRecorder):
    for l in rec.layers:
        moe = model.model.layers[l].mlp
        moe._snr_layer, moe._snr_recorder = l, rec
        moe.forward = types.MethodType(_moe_forward, moe)


@torch.inference_mode()
def run(model, rec: SNRRecorder, demos: list[list[int]]):
    dev = model.model.embed_tokens.weight.device
    t0 = time.time()
    for n, ids in enumerate(demos):
        model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
        print(f"[snr] demo {n + 1}/{len(demos)} len={len(ids)} elapsed={time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--calib", nargs="+", required=True, help="calibration jsonl(s) (prompt/output token ids)")
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=None, help="use the first N demos of each file")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    demos, ids = [], []
    for c in args.calib:
        rows = load_calibration(c)[: args.limit]
        for r in rows:
            demos.append((r["prompt_token_ids"] + r["output_token_ids"][0])[: args.max_len])
            ids.append(r["id"])
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    layers = find_moe_layers(model)
    rec = SNRRecorder(layers, model.config.num_experts, device="cuda")
    t0 = time.time()
    rec.base = load_base_experts(args.base, layers)
    print(f"[snr] base experts loaded in {time.time() - t0:.0f}s", flush=True)
    attach(model, rec)
    run(model, rec, demos)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: v.cpu().numpy() for k, v in rec.stats.items()}, bits=np.array(rec.bits),
                        moe_layers=np.array(layers),
                        meta=json.dumps({"model": args.model, "base": args.base, "calib": args.calib, "ids": ids,
                                         "lengths": [len(d) for d in demos]}))
    print(f"[snr] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
