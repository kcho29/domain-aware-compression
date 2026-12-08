"""GPTQ for the routed experts, calibrated on domain text (or generic text) -> fake-quant checkpoint.

Same storage format as easyep.quant (asymmetric b-bit codes, fp16 scale and b-bit zero per group of 128 consecutive
input channels, so `quant.model_bytes` is unchanged); only the *values* differ: GPTQ (Frantar et al. 2022) rounds
column by column and compensates each rounding error on the not-yet-quantized columns using the inverse Hessian of the
layer-wise loss  sum_t g_t^2 ||(W_q - W) x_t||^2  over calibration tokens t routed to the expert (g_t = routing
weight: the MoE output weights each expert's output by g_t, so this is the error the layer actually sees; --hweight
none drops it). Dequantized weights are written back as bf16 (vLLM serves them unchanged).

Sequential, as in GPTQ: hidden states of all calibration tokens are carried layer by layer; at layer l the experts'
gate/up projections are quantized from H_x = sum g^2 x x^T, then down from H_a with a = silu(gate_q x) * up_q x, and the
layer output is recomputed with the quantized experts before moving on, so later layers see earlier layers' errors.
With --keep, routing masks dropped experts (pruned == masked invariant) and only kept experts are quantized.

Calibration: --calib <easyep calibration jsonl>... (the model's own domain generations, prompt + completion) or
--calib-text wikitext2 (generic, standard GPTQ practice); --max-tokens caps the total so that domain and generic runs
see the same number of tokens.

    python -m easyep.gptq --model Qwen/Qwen3-30B-A3B --calib calib/math/aime23.jsonl --bits 3 --max-tokens 160000 \\
        [--keep keep.json | --alloc alloc.json] --out /dev/shm/ckpt
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .prune import prune_checkpoint
from .quant import fake_quant, load_alloc, model_bytes, uniform_alloc
from .score import (
    _backbone,
    _is_ds_router,
    _is_fused_experts,
    _load_model,
    _moe_block,
    _num_experts,
    _text_config,
    find_moe_layers,
    load_calibration,
)

EPS = 1e-12
_GROUP_WARNED: set[tuple[int, int, int]] = set()
_MASK_FN_CACHE: dict[str, tuple] = {}
_SIG_CACHE: dict[object, tuple[set[str], bool]] = {}


def _sig_info(fn) -> tuple[set[str], bool]:
    key = getattr(fn, "__func__", fn)
    if key not in _SIG_CACHE:
        sig = inspect.signature(fn)
        params = set(sig.parameters)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        _SIG_CACHE[key] = (params, has_varkw)
    return _SIG_CACHE[key]


def _eff_group(C: int, group: int) -> int:
    """Return `group` if it divides `C`, else the largest power-of-2 divisor <= group dividing `C`."""
    if C % group == 0:
        return group
    g = 1
    while g * 2 <= group:
        g *= 2
    while g > 1 and C % g != 0:
        g //= 2
    key = (C, group, g)
    if key not in _GROUP_WARNED:
        _GROUP_WARNED.add(key)
        print(f"[gptq] C={C} not divisible by group={group}; using group={g}", flush=True)
    return g


def _get_moe_block(layer):
    """Return (attr_name, moe_module), covering mlp / block_sparse_moe / feed_forward and gate / router."""
    attr, moe = _moe_block(layer)
    if moe is not None:
        return attr, moe
    for name in ("mlp", "block_sparse_moe", "feed_forward"):
        m = getattr(layer, name, None)
        if m is not None and hasattr(m, "experts") and (hasattr(m, "gate") or hasattr(m, "router")):
            return name, m
    return None, None


def _in_norm(layer):
    return getattr(layer, "input_layernorm", None) or getattr(layer, "operator_norm", None)


def _ffn_norm(layer):
    return getattr(layer, "post_attention_layernorm", None) or getattr(layer, "ffn_norm", None)


def _dense_ffn(layer):
    return getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)


def _is_gpt_oss_experts(experts, tc=None) -> bool:
    """True for GPT-OSS transposed [E, I, O] biased interleaved clamped-SwiGLU experts."""
    if tc is not None and getattr(tc, "model_type", None) == "gpt_oss":
        return True
    if hasattr(experts, "gate_up_proj_bias"):
        return True
    if _is_fused_experts(experts) and hasattr(experts, "down_proj"):
        gu, dn = experts.gate_up_proj, experts.down_proj
        return gu.ndim == 3 and dn.ndim == 3 and gu.shape[1] == dn.shape[2] and gu.shape[2] == 2 * dn.shape[1]
    return False


def _gpt_oss_act(xe: torch.Tensor, ex_mod, e: int) -> torch.Tensor:
    gu = xe @ ex_mod.gate_up_proj[e] + ex_mod.gate_up_proj_bias[e]
    limit = getattr(ex_mod, "limit", 7.0)
    alpha = getattr(ex_mod, "alpha", 1.702)
    gate = gu[..., ::2].clamp(min=None, max=limit)
    up = gu[..., 1::2].clamp(min=-limit, max=limit)
    return (up + 1.0) * (gate * torch.sigmoid(alpha * gate))


def _get_mask_fn(sliding: bool):
    key = "sliding" if sliding else "causal"
    if key not in _MASK_FN_CACHE:
        from transformers import masking_utils
        fn = (getattr(masking_utils, "create_sliding_window_causal_mask", None)
              if sliding else getattr(masking_utils, "create_causal_mask", None))
        params = set(inspect.signature(fn).parameters) if fn is not None else set()
        _MASK_FN_CACHE[key] = (fn, params)
    return _MASK_FN_CACHE[key]


def _build_causal_mask(config, h: torch.Tensor, cp: torch.Tensor, pos: torch.Tensor, sliding: bool = False):
    fn, params = _get_mask_fn(sliding)
    if fn is not None:
        kw = {"config": config}
        if "inputs_embeds" in params:
            kw["inputs_embeds"] = h
        elif "input_embeds" in params:
            kw["input_embeds"] = h
        if "attention_mask" in params:
            kw["attention_mask"] = None
        if "cache_position" in params:
            kw["cache_position"] = cp
        if "cache" in params:
            kw["cache"] = None
        elif "past_key_values" in params:
            kw["past_key_values"] = None
        if "position_ids" in params:
            kw["position_ids"] = pos
        return fn(**kw)
    T = h.shape[1]
    q_idx = torch.arange(T, device=h.device)[:, None]
    k_idx = torch.arange(T, device=h.device)[None, :]
    allow = k_idx <= q_idx
    if sliding:
        sw = getattr(_text_config(config), "sliding_window", None)
        if sw is not None:
            allow = allow & ((q_idx - k_idx) < sw)
    mask = torch.zeros((1, 1, T, T), device=h.device, dtype=h.dtype)
    return mask.masked_fill_(~allow[None, None], torch.finfo(h.dtype).min)


def _expert_projs(ex) -> tuple[str, str, str]:
    """Return (gate, up, down) attribute names: Qwen3/OLMoE/Qwen2Moe use gate/up/down_proj; Mixtral/PhiMoE use w1/w3/w2."""
    return ("gate_proj", "up_proj", "down_proj") if hasattr(ex, "gate_proj") else ("w1", "w3", "w2")


@torch.no_grad()
def gptq_quantize(W: torch.Tensor, H: torch.Tensor, bits: int, group: int = 128, damp: float = 0.01) -> torch.Tensor:
    """Batched GPTQ. W [E, R, C] (rows are independent outputs), H [E, C, C] = sum x x^T over the experts' inputs.
    Returns dequantized weights on the fake_quant grid (min-max asymmetric groups of `group` columns, scales stored in
    fp16; group parameters are computed from the error-compensated weights when the group is reached)."""
    E, R, C = W.shape
    group = _eff_group(C, group)
    assert C % group == 0, (W.shape, group)
    W0 = W
    W = W.float().clone()
    H = H.float().clone()
    idx = torch.arange(C, device=H.device)
    diag = H[:, idx, idx]
    dead = diag <= 0
    H[:, idx, idx] += dead.float()                                           # unseen input channels: identity
    H[:, idx, idx] += damp * H[:, idx, idx].mean(1, keepdim=True)
    L, info = torch.linalg.cholesky_ex(H)
    for k in range(1, 6):                                                    # raise damping where Cholesky failed
        bad = info > 0
        if not bad.any():
            break
        Hb = H[bad]
        Hb[:, idx, idx] += (10 ** k) * damp * Hb[:, idx, idx].mean(1, keepdim=True)
        H[bad] = Hb
        L, info = torch.linalg.cholesky_ex(H)
    L = torch.where((info > 0)[:, None, None], torch.eye(C, device=H.device), L)  # failed ones: RTN below
    U, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)   # [E, C, C], upper Cholesky of H^-1
    bad_chol = (info > 0) | (info2 > 0) | ~torch.isfinite(U).flatten(1).all(1)
    U = torch.where(bad_chol[:, None, None], torch.eye(C, device=H.device), U)
    qmax = 2 ** bits - 1
    Q = torch.empty_like(W)
    for i1 in range(0, C, group):                                            # block size == group size
        i2 = i1 + group
        W1, U1 = W[:, :, i1:i2].clone(), U[:, i1:i2, i1:i2]
        Err = torch.empty_like(W1)
        mn, mx = W1.amin(-1, keepdim=True), W1.amax(-1, keepdim=True)
        scale = ((mx - mn) / qmax).clamp(min=1e-10).half().float()
        zero = torch.round(-mn / scale).clamp(0, qmax)
        for i in range(group):
            w = W1[:, :, i:i + 1]
            q = (torch.clamp(torch.round(w / scale) + zero, 0, qmax) - zero) * scale
            Q[:, :, i1 + i:i1 + i + 1] = q
            err = (w - q) / U1[:, i, i][:, None, None]
            W1[:, :, i:] -= err * U1[:, i:i + 1, i:]
            Err[:, :, i:i + 1] = err
        if i2 < C:
            W[:, :, i2:] -= torch.bmm(Err, U[:, i1:i2, i2:])
    bad_q = bad_chol | ~torch.isfinite(Q).flatten(1).all(1)
    for e in torch.nonzero(bad_q).flatten().tolist():                        # hopeless/overflowed Hessians: plain RTN
        Q[e] = fake_quant(W0[e].float(), bits, group)
    return Q


def calibration_sequences(args, tokenizer) -> list[list[int]]:
    seqs, total = [], 0
    if args.calib_text:
        assert args.calib_text == "wikitext2", args.calib_text
        from datasets import load_dataset
        text = "\n\n".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
                           if t.strip())
        ids = tokenizer(text)["input_ids"]
        pool = [ids[i:i + args.seq_len] for i in range(0, len(ids) - args.seq_len, args.seq_len)]
    else:
        pool = []
        for c in args.calib:
            for r in load_calibration(c):
                pool.append((r["prompt_token_ids"] + r["output_token_ids"][0])[: args.max_len])
    for s in pool:
        if args.max_tokens and total + len(s) > args.max_tokens:
            s = s[: args.max_tokens - total]
        if len(s) < 16:
            break
        seqs.append(s)
        total += len(s)
    return seqs


class LayerRunner:
    """Runs one decoder layer on cached hidden states: attention part per sequence, MoE part on all tokens at once."""

    def __init__(self, model, mask: torch.Tensor | None, chunk: int = 32768):
        self.model, self.mask, self.chunk = model, mask, chunk
        tc = _text_config(model.config)
        self.tc = tc
        self.top_k = tc.num_experts_per_tok
        self.norm = getattr(tc, "norm_topk_prob", True)

    def attn(self, layer, h: torch.Tensor) -> torch.Tensor:
        in_norm = _in_norm(layer)
        if getattr(layer, "is_attention_layer", True) is False or (hasattr(layer, "conv") and not hasattr(layer, "self_attn")):
            conv_kw = {"hidden_states": in_norm(h)}
            cparams, _ = _sig_info(layer.conv.forward)
            if "cache" in cparams:
                conv_kw["cache"] = None
            elif "past_key_values" in cparams:
                conv_kw["past_key_values"] = None
            if "attention_mask" in cparams:
                conv_kw["attention_mask"] = None
            out = layer.conv(**conv_kw)
            return h + (out[0] if isinstance(out, tuple) else out)
        T = h.shape[1]
        cp = torch.arange(T, device=h.device)
        pos = cp[None]
        bb = _backbone(self.model)
        rotary = getattr(bb, "pos_emb", None) or getattr(bb, "rotary_emb", None)
        pe = rotary(h, pos) if rotary is not None else None
        sliding = getattr(layer, "attention_type", None) == "sliding_attention"
        mask = _build_causal_mask(self.model.config, h, cp, pos, sliding=sliding)
        attn_kw = {
            "hidden_states": in_norm(h),
            "position_embeddings": pe,
            "attention_mask": mask,
        }
        aparams, has_varkw = _sig_info(layer.self_attn.forward)
        if has_varkw or "position_ids" in aparams:
            attn_kw["position_ids"] = pos
        out = layer.self_attn(**attn_kw)
        return h + (out[0] if isinstance(out, tuple) else out)

    def route(self, moe, x: torch.Tensor, l: int):
        if not hasattr(moe, "gate") and hasattr(moe, "router"):  # gpt_oss: router with weight + bias
            router = moe.router
            bias = router.bias.float() if getattr(router, "bias", None) is not None else None
            logits = F.linear(x.float(), router.weight.float(), bias)
            if self.mask is not None:
                logits = logits.masked_fill(~self.mask[l].to(logits.device), float("-inf"))
            topk_vals, idx = torch.topk(logits, self.top_k, dim=-1)
            w = F.softmax(topk_vals, dim=-1)
            return w, idx
        if hasattr(moe, "expert_bias") or getattr(self.tc, "model_type", None) == "lfm2_moe":
            logits = F.linear(x.float(), moe.gate.weight.float())
            scores = logits.sigmoid()
            eb = getattr(moe, "expert_bias", None)
            choice = scores + eb.float() if eb is not None else scores
            if self.mask is not None:
                choice = choice.masked_fill(~self.mask[l].to(choice.device), -1e9)
            idx = torch.topk(choice, self.top_k, dim=-1).indices
            w = scores.gather(1, idx)
            if getattr(moe, "norm_topk_prob", getattr(moe.gate, "norm_topk_prob", self.norm)):
                w = w / (w.sum(-1, keepdim=True) + 1e-6)
            scale = getattr(moe, "routed_scaling_factor",
                            getattr(moe.gate, "routed_scaling_factor",
                                    getattr(self.tc, "routed_scaling_factor", 1.0)))
            w = w * scale
            return w, idx
        if _is_ds_router(moe.gate) or hasattr(moe.gate, "e_score_correction_bias"):
            logits = F.linear(x.float(), moe.gate.weight.float())
            norm_prob = getattr(moe.gate, "norm_topk_prob", getattr(moe, "norm_topk_prob", self.norm))
            scale = getattr(moe.gate, "routed_scaling_factor",
                            getattr(moe, "routed_scaling_factor",
                                    getattr(self.tc, "routed_scaling_factor", 1.0)))
            e_bias = getattr(moe.gate, "e_score_correction_bias", getattr(moe, "e_score_correction_bias", None))
            if e_bias is not None:  # DeepseekV3 / MiniCPM5: sigmoid + bias
                scores = logits.sigmoid()
                choice = scores + e_bias.float().unsqueeze(0)
                if self.mask is not None:
                    choice = choice.masked_fill(~self.mask[l].to(choice.device), -1e9)
                idx = torch.topk(choice, self.top_k, dim=-1).indices
                w = scores.gather(1, idx)
                if norm_prob:
                    w = w / (w.sum(-1, keepdim=True) + 1e-20)
                w = w * scale
                return w, idx
            # DeepseekV2 / Qwen4MoeTextTopKRouter: softmax
            if self.mask is not None:
                logits = logits.masked_fill(~self.mask[l].to(logits.device), float("-inf"))
            probs = F.softmax(logits, dim=-1)
            w, idx = torch.topk(probs, self.top_k, dim=-1)
            if norm_prob:
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
            w = w * scale
            return w, idx
        logits = moe.gate(x).float()
        if self.mask is not None:
            logits = logits.masked_fill(~self.mask[l].to(logits.device), float("-inf"))
        w, idx = torch.topk(F.softmax(logits, dim=-1), self.top_k, dim=-1)
        if self.norm:
            w = w / w.sum(-1, keepdim=True)
        return w, idx

    def chunks(self, x: torch.Tensor):
        for i in range(0, len(x), self.chunk):
            yield x[i:i + self.chunk]

    def moe(self, moe, x: torch.Tensor, l: int) -> torch.Tensor:
        out = torch.empty_like(x)
        gpt_oss = _is_gpt_oss_experts(moe.experts, self.tc)
        fused = _is_fused_experts(moe.experts)
        for i in range(0, len(x), self.chunk):
            xc = x[i:i + self.chunk]
            w, idx = self.route(moe, xc, l)
            oc = torch.zeros_like(xc)
            for e in torch.unique(idx).tolist():
                tok, slot = torch.where(idx == e)
                if gpt_oss:
                    act = _gpt_oss_act(xc[tok], moe.experts, e)
                    y = act @ moe.experts.down_proj[e] + moe.experts.down_proj_bias[e]
                elif fused:
                    gate, up = F.linear(xc[tok], moe.experts.gate_up_proj[e]).chunk(2, dim=-1)
                    y = F.linear(moe.experts.act_fn(gate) * up, moe.experts.down_proj[e])
                else:
                    y = moe.experts[e](xc[tok])
                oc.index_add_(0, tok, (y * w[tok, slot, None].to(xc.dtype)).to(xc.dtype))
            if hasattr(moe, "shared_expert") and moe.shared_expert is not None:
                sh = moe.shared_expert(xc)
                if hasattr(moe, "shared_expert_gate") and moe.shared_expert_gate is not None:
                    sh = F.sigmoid(moe.shared_expert_gate(xc)) * sh
                oc = oc + sh
            elif hasattr(moe, "shared_experts") and moe.shared_experts is not None:
                oc = oc + moe.shared_experts(xc)
            out[i:i + self.chunk] = oc
        return out


def accumulate(runner, moe, x, l, experts, which: str, weighted: bool):
    """H[e] = sum_t g_t^2 z_t z_t^T with z = x (which='x') or the expert's intermediate activation (which='a')."""
    gpt_oss = _is_gpt_oss_experts(moe.experts, runner.tc)
    fused = _is_fused_experts(moe.experts)
    if gpt_oss:
        dim = x.shape[1] if which == "x" else moe.experts.down_proj.shape[1]
    elif fused:
        dim = x.shape[1] if which == "x" else moe.experts.down_proj.shape[2]
    else:
        gp, up, dp = _expert_projs(moe.experts[experts[0]])
        dim = x.shape[1] if which == "x" else getattr(moe.experts[experts[0]], dp).weight.shape[1]
    pos = {e: i for i, e in enumerate(experts)}
    H = torch.zeros(len(experts), dim, dim, device=x.device, dtype=torch.float32)
    n = torch.zeros(len(experts), device=x.device)
    for xc in runner.chunks(x):
        w, idx = runner.route(moe, xc, l)
        for e in torch.unique(idx).tolist():
            if e not in pos:
                continue
            tok, slot = torch.where(idx == e)
            z = xc[tok]
            if which == "a":
                if gpt_oss:
                    z = _gpt_oss_act(z, moe.experts, e)
                elif fused:
                    gate, up_v = F.linear(z, moe.experts.gate_up_proj[e]).chunk(2, dim=-1)
                    z = moe.experts.act_fn(gate) * up_v
                else:
                    ex = moe.experts[e]
                    z = F.silu(getattr(ex, gp)(z)) * getattr(ex, up)(z)
            z = z.float()
            if weighted:
                z = z * w[tok, slot, None]
            H[pos[e]] += z.T @ z
            n[pos[e]] += len(tok)
    return H, n


def _to_dev(obj, device):
    if obj is None:
        return None
    if isinstance(obj, tuple):
        return tuple(_to_dev(t, device) for t in obj)
    if isinstance(obj, dict):
        return {k: _to_dev(v, device) for k, v in obj.items()}
    return obj.to(device)


@torch.no_grad()
def run(model, seqs: list[list[int]], bits: dict[int, list[int]], keep: dict[int, list[int]] | None, group: int,
        damp: float, weighted: bool, log_tokens: int = 16384, expert_chunk: int = 16) -> list[dict]:
    backbone = _backbone(model)
    tc = _text_config(model.config)
    is_qwen4 = hasattr(backbone, "hyper_connection_mixer")
    dev = backbone.embed_tokens.weight.device
    N = _num_experts(tc)
    mask = None
    if keep is not None:
        mask = torch.zeros(len(backbone.layers), N, dtype=torch.bool, device=dev)
        for l, ks in keep.items():
            mask[l, ks] = True
    runner = LayerRunner(model, mask)
    seq_meta = None
    if is_qwen4:
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
        hs, seq_meta = [], []
        for s in seqs:
            ids = torch.tensor([s], device=dev)
            inp_emb = backbone.embed_tokens(ids)
            position_ids = torch.arange(inp_emb.shape[1], device=inp_emb.device).view(1, 1, -1).expand(3, inp_emb.shape[0], -1)
            mask_kwargs = {
                "config": tc,
                "inputs_embeds": inp_emb,
                "attention_mask": None,
                "cache": None,
            }
            attn_mask = create_compression_mask(**mask_kwargs)
            conv_mask = create_recurrent_attention_mask(**mask_kwargs)
            ple_ids = ids if getattr(tc, "ple_layer_ids", None) else None
            if getattr(tc, "ple_layer_ids", None) and conv_mask is not None:
                eos_token_id = tc.eos_token_id
                eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
                ple_ids = torch.where(conv_mask.bool(), ple_ids, eos_token_id)
            pe = backbone.rotary_emb(inp_emb, position_ids)
            hs.append(inp_emb.repeat(1, 1, tc.hc_count))
            seq_meta.append({"pe": pe, "attn_mask": attn_mask, "conv_mask": conv_mask, "ple_ids": ple_ids})
    else:
        hs = [backbone.embed_tokens(torch.tensor([s], device=dev)) for s in seqs]
    log = []
    for l, layer in enumerate(backbone.layers):
        t0 = time.time()
        _, moe = _get_moe_block(layer)
        if is_qwen4:
            ldev = layer.mlp.gate.weight.device if hasattr(layer.mlp, "gate") else layer.attn_hyper_connection.hc_norm.weight.device
            if seq_meta and seq_meta[0]["pe"][0].device != ldev:
                for m in seq_meta:
                    m["pe"] = _to_dev(m["pe"], ldev)
                    m["attn_mask"] = _to_dev(m["attn_mask"], ldev)
                    m["conv_mask"] = _to_dev(m["conv_mask"], ldev)
                    m["ple_ids"] = _to_dev(m["ple_ids"], ldev)
            x_seqs = []
            for i in range(len(hs)):
                h = hs[i]
                if h.device != ldev:
                    h = h.to(ldev)
                hs[i] = None
                m = seq_meta[i]
                if layer.ple is not None:
                    h = h + layer.ple(h, m["ple_ids"], None, conv_mask=m["conv_mask"])
                h_att, h_in, inj = layer.attn_hyper_connection(h)
                if layer.layer_type == "linear_attention":
                    h_att = layer.linear_attn(h_att, cache=None, attention_mask=m["conv_mask"])
                else:
                    h_att, _ = layer.self_attn(h_att, m["pe"], attention_mask=m["attn_mask"], cache=None)
                h = h_in + (h_att.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
                x_seq, mlp_hin, mlp_inj = layer.mlp_hyper_connection(h)
                x_seqs.append((x_seq[0], mlp_hin, mlp_inj))
            if moe is None:
                hs = [mlp_hin + (layer.mlp(x_s[None]).unsqueeze(-2) * mlp_inj.unsqueeze(-1)).flatten(-2)
                      for x_s, mlp_hin, mlp_inj in x_seqs]
                del x_seqs
                continue
            x = torch.cat([xs[0] for xs in x_seqs], dim=0)                         # [T_total, D]
        else:
            in_norm = _in_norm(layer)
            ffn_norm = _ffn_norm(layer)
            ldev = in_norm.weight.device
            if hs[0].device != ldev:
                hs = [h.to(ldev) for h in hs]
            h1 = [runner.attn(layer, h) for h in hs]
            if moe is None:
                ffn = _dense_ffn(layer)
                hs_next = []
                for h in h1:
                    y = ffn(ffn_norm(h))
                    hs_next.append(h + (y[0] if isinstance(y, tuple) else y))
                hs = hs_next
                continue
            x = torch.cat([ffn_norm(h)[0] for h in h1])                            # [T_total, D]
        kept = keep[l] if keep is not None else list(range(N))
        gpt_oss = _is_gpt_oss_experts(moe.experts, tc)
        fused = _is_fused_experts(moe.experts)
        xs = x[:log_tokens]
        ref = runner.moe(moe, xs, l)
        by_bits: dict[int, list[int]] = {}
        for e in kept:
            if bits[l][e] < 16:
                by_bits.setdefault(bits[l][e], []).append(e)
        Hx, n = accumulate(runner, moe, x, l, kept, "x", weighted)
        pos = {e: i for i, e in enumerate(kept)}
        ec_x = 1 if x.shape[1] >= 8192 else (8 if x.shape[1] >= 4096 else expert_chunk)
        if fused:
            orig_gu = moe.experts.gate_up_proj[kept].detach().cpu().clone()
            orig_dn = moe.experts.down_proj[kept].detach().cpu().clone()
            for b, es in by_bits.items():
                for s0 in range(0, len(es), ec_x):
                    sub = es[s0:s0 + ec_x]
                    sel = torch.tensor([pos[e] for e in sub], device=ldev)
                    Wgu = moe.experts.gate_up_proj[sub]
                    if gpt_oss:
                        Wgu = Wgu.transpose(1, 2).contiguous()
                    Q = gptq_quantize(Wgu, Hx[sel], b, group, damp)
                    for i, e in enumerate(sub):
                        moe.experts.gate_up_proj[e].copy_(Q[i].T if gpt_oss else Q[i])
                    del Wgu, Q
            del Hx
            d_inter = moe.experts.down_proj.shape[1] if gpt_oss else moe.experts.down_proj.shape[2]
            ec_a = 1 if d_inter >= 8192 else (8 if d_inter >= 4096 else expert_chunk)
            if d_inter >= 8192:
                for b, es in by_bits.items():
                    for e in es:
                        Ha_e, _ = accumulate(runner, moe, x, l, [e], "a", weighted)
                        Wd = moe.experts.down_proj[e].unsqueeze(0)
                        if gpt_oss:
                            Wd = Wd.transpose(1, 2).contiguous()
                        Q = gptq_quantize(Wd, Ha_e, b, group, damp)
                        moe.experts.down_proj[e].copy_(Q[0].T if gpt_oss else Q[0])
                        del Ha_e, Wd, Q
            else:
                Ha, _ = accumulate(runner, moe, x, l, kept, "a", weighted)
                for b, es in by_bits.items():
                    for s0 in range(0, len(es), ec_a):
                        sub = es[s0:s0 + ec_a]
                        sel = torch.tensor([pos[e] for e in sub], device=ldev)
                        Wd = moe.experts.down_proj[sub]
                        if gpt_oss:
                            Wd = Wd.transpose(1, 2).contiguous()
                        Q = gptq_quantize(Wd, Ha[sel], b, group, damp)
                        for i, e in enumerate(sub):
                            moe.experts.down_proj[e].copy_(Q[i].T if gpt_oss else Q[i])
                        del Wd, Q
                del Ha
            # log: relative MoE-output error of GPTQ vs plain RTN on the first log_tokens calibration tokens
            err_g = (runner.moe(moe, xs, l) - ref).float().pow(2).sum().item()
            new_gu = moe.experts.gate_up_proj[kept].detach().cpu().clone()
            new_dn = moe.experts.down_proj[kept].detach().cpu().clone()
            for i, e in enumerate(kept):
                b = bits[l][e]
                if gpt_oss:
                    gu_t = orig_gu[i].T.to(ldev)
                    dn_t = orig_dn[i].T.to(ldev)
                    moe.experts.gate_up_proj[e].copy_(fake_quant(gu_t, b, _eff_group(gu_t.shape[1], group)).T)
                    moe.experts.down_proj[e].copy_(fake_quant(dn_t, b, _eff_group(dn_t.shape[1], group)).T)
                else:
                    gu_t = orig_gu[i].to(ldev)
                    dn_t = orig_dn[i].to(ldev)
                    moe.experts.gate_up_proj[e].copy_(fake_quant(gu_t, b, _eff_group(gu_t.shape[1], group)))
                    moe.experts.down_proj[e].copy_(fake_quant(dn_t, b, _eff_group(dn_t.shape[1], group)))
            err_r = (runner.moe(moe, xs, l) - ref).float().pow(2).sum().item()
            for i, e in enumerate(kept):
                moe.experts.gate_up_proj[e].copy_(new_gu[i].to(ldev))
                moe.experts.down_proj[e].copy_(new_dn[i].to(ldev))
            del orig_gu, orig_dn, new_gu, new_dn
        else:
            gp, up, dp = _expert_projs(moe.experts[kept[0]])
            orig = {e: {p: getattr(moe.experts[e], p).weight.clone() for p in (gp, up, dp)}
                    for e in kept}
            R = getattr(moe.experts[kept[0]], gp).weight.shape[0]
            for b, es in by_bits.items():                                           # gate + up share H_x (chunked to avoid OOM)
                for s0 in range(0, len(es), ec_x):
                    sub = es[s0:s0 + ec_x]
                    sel = torch.tensor([pos[e] for e in sub], device=ldev)
                    Wgu = torch.stack([torch.cat([getattr(moe.experts[e], gp).weight, getattr(moe.experts[e], up).weight]) for e in sub])
                    Q = gptq_quantize(Wgu, Hx[sel], b, group, damp)
                    for i, e in enumerate(sub):
                        getattr(moe.experts[e], gp).weight.copy_(Q[i, :R])
                        getattr(moe.experts[e], up).weight.copy_(Q[i, R:])
                    del Wgu, Q
            del Hx
            d_inter = getattr(moe.experts[kept[0]], dp).weight.shape[1]
            ec_a = 1 if d_inter >= 8192 else (8 if d_inter >= 4096 else expert_chunk)
            if d_inter >= 8192:                                                     # coarse experts (e.g. Mixtral 14336): 1 expert at a time
                for b, es in by_bits.items():
                    for e in es:
                        Ha_e, _ = accumulate(runner, moe, x, l, [e], "a", weighted)
                        Wd = getattr(moe.experts[e], dp).weight.unsqueeze(0)
                        Q = gptq_quantize(Wd, Ha_e, b, group, damp)
                        getattr(moe.experts[e], dp).weight.copy_(Q[0])
                        del Ha_e, Wd, Q
            else:
                Ha, _ = accumulate(runner, moe, x, l, kept, "a", weighted)         # inputs of the quantized gate/up
                for b, es in by_bits.items():
                    for s0 in range(0, len(es), ec_a):
                        sub = es[s0:s0 + ec_a]
                        sel = torch.tensor([pos[e] for e in sub], device=ldev)
                        Wd = torch.stack([getattr(moe.experts[e], dp).weight for e in sub])
                        Q = gptq_quantize(Wd, Ha[sel], b, group, damp)
                        for i, e in enumerate(sub):
                            getattr(moe.experts[e], dp).weight.copy_(Q[i])
                        del Wd, Q
                del Ha
            # log: relative MoE-output error of GPTQ vs plain RTN on the first log_tokens calibration tokens
            err_g = (runner.moe(moe, xs, l) - ref).float().pow(2).sum().item()
            new = {e: {p: getattr(moe.experts[e], p).weight.clone() for p in orig[e]} for e in kept}
            for e in kept:
                for p, t in orig[e].items():
                    getattr(moe.experts[e], p).weight.copy_(fake_quant(t, bits[l][e], _eff_group(t.shape[1], group)))
            err_r = (runner.moe(moe, xs, l) - ref).float().pow(2).sum().item()
            for e in kept:
                for p, t in new[e].items():
                    getattr(moe.experts[e], p).weight.copy_(t)
            del orig, new
        y2 = ref.float().pow(2).sum().item() + EPS
        if is_qwen4:
            hs = [mlp_hin + (runner.moe(moe, x_s, l)[None].unsqueeze(-2) * mlp_inj.unsqueeze(-1)).flatten(-2)
                  for x_s, mlp_hin, mlp_inj in x_seqs]
            del x_seqs
        else:
            hs = [h + runner.moe(moe, ffn_norm(h)[0], l)[None] for h in h1]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rec = {"layer": l, "rel_err_gptq": err_g / y2, "rel_err_rtn": err_r / y2,
               "tokens_per_expert_min": int(n.min().item()), "tokens_per_expert_median": int(n.median().item()),
               "seconds": round(time.time() - t0, 1)}
        log.append(rec)
        print(f"[gptq] layer {l:2d}: rel err gptq {rec['rel_err_gptq']:.4f} vs rtn {rec['rel_err_rtn']:.4f}, "
              f"tokens/expert min {rec['tokens_per_expert_min']} median {rec['tokens_per_expert_median']}, "
              f"{rec['seconds']}s", flush=True)
    return log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--calib", nargs="+", help="easyep calibration jsonl(s)")
    src.add_argument("--calib-text", choices=["wikitext2"], help="generic calibration text")
    ap.add_argument("--max-tokens", type=int, default=160000, help="total calibration tokens (0 = all)")
    ap.add_argument("--max-len", type=int, default=32768, help="truncate each calibration sequence")
    ap.add_argument("--seq-len", type=int, default=4096, help="sequence length for --calib-text")
    ap.add_argument("--keep", default=None, help="json from easyep.select (prune as well)")
    q = ap.add_mutually_exclusive_group(required=True)
    q.add_argument("--bits", type=int)
    q.add_argument("--alloc", help="per-expert bit allocation json")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--hweight", choices=["gate2", "none"], default="gate2")
    ap.add_argument("--expert-chunk", type=int, default=16, help="experts per batched GPTQ call (increase on large GPUs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    keep = {int(l): v for l, v in json.load(open(args.keep))["keep"].items()} if args.keep else None
    if args.calib_text:
        trc = (os.environ.get("EASYEP_TRUST_REMOTE_CODE") == "1"
               or "qwen4" in args.model.lower()
               or "minicpm" in args.model.lower()
               or (Path(args.model) / "encoding_qwen4.py").exists())
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trc)
    else:
        tok = None
    seqs = calibration_sequences(args, tok)
    print(f"[gptq] {len(seqs)} calibration sequences, {sum(map(len, seqs))} tokens", flush=True)
    dtype = torch.bfloat16 if args.device != "cpu" else torch.float32
    model = _load_model(args.model, torch_dtype=dtype, device_map=args.device,
                        attn_implementation="sdpa").eval()
    backbone = _backbone(model)
    tc = _text_config(model.config)
    n_layers, n_exp = len(backbone.layers), _num_experts(tc)
    moe_layers = [l for l, layer in enumerate(backbone.layers) if _get_moe_block(layer)[1] is not None]
    bits, group = (load_alloc(args.alloc) if args.alloc else (uniform_alloc(args.bits, n_layers, n_exp), args.group))
    bits = {l: bits[l][:n_exp] for l in moe_layers}
    t0 = time.time()
    log = run(model, seqs, bits, keep, group, args.damp, args.hweight == "gate2", expert_chunk=args.expert_chunk)
    print(f"[gptq] quantized in {time.time() - t0:.0f}s", flush=True)

    experts = {l: _get_moe_block(layer)[1].experts for l, layer in enumerate(backbone.layers) if _get_moe_block(layer)[1] is not None}

    def fn(l, e, name, t):  # name like ".gate_proj.weight", ".w1.weight", or 3D ".gate_up_proj" / ".down_proj" / "_blocks"
        ex_mod = experts[l]
        proj = name.lstrip(".").split(".")[0]
        if _is_fused_experts(ex_mod):
            if proj.endswith("_bias") or proj.endswith("_scales"):
                return t.detach().cpu()
            attr = proj[:-len("_blocks")] if proj.endswith("_blocks") else proj
            if attr in ("gate_up_proj", "down_proj") and not name.endswith(".weight"):
                param = getattr(ex_mod, attr)
                src_t = param if e is None else param[e]
                out_dtype = param.dtype if not t.is_floating_point() else t.dtype
                return src_t.detach().to("cpu", out_dtype).contiguous()
            # Separate 2D on-disk keys unpacked from fused 3D in-memory experts (e.g. MiniCPM5, LFM2.5 in transformers 5.x)
            mid = ex_mod.gate_up_proj.shape[1] // 2
            if proj in ("gate_proj", "w1"):
                src_t = ex_mod.gate_up_proj[e, :mid]
            elif proj in ("up_proj", "w3"):
                src_t = ex_mod.gate_up_proj[e, mid:]
            elif proj in ("down_proj", "w2"):
                src_t = ex_mod.down_proj[e]
            else:
                param = getattr(ex_mod, attr)
                src_t = param if e is None else param[e]
            out_dtype = src_t.dtype if not t.is_floating_point() else t.dtype
            return src_t.detach().to("cpu", out_dtype).contiguous()
        return getattr(ex_mod[e], proj).weight.detach().to("cpu", t.dtype)

    out = prune_checkpoint(args.model, keep, args.out, expert_fn=fn)
    ex0 = experts[moe_layers[0]]
    if _is_gpt_oss_experts(ex0, tc):
        d_in, d_inter = ex0.gate_up_proj.shape[1], ex0.down_proj.shape[1]
    elif _is_fused_experts(ex0):
        d_in, d_inter = ex0.gate_up_proj.shape[2], ex0.down_proj.shape[2]
    else:
        gp, _, dp = _expert_projs(ex0[0])
        d_in, d_inter = getattr(ex0[0], gp).weight.shape[1], getattr(ex0[0], dp).weight.shape[1]
    eff_group = min(_eff_group(d_in, group), _eff_group(d_inter, group))
    gb = model_bytes(bits, keep, eff_group, cfg=model.config) / 1e9
    meta = {"method": "gptq", "group": eff_group, "bits": {str(l): v for l, v in bits.items()}, "model_gb": gb,
            "calib": args.calib or args.calib_text, "tokens": sum(map(len, seqs)), "damp": args.damp,
            "hweight": args.hweight, "keep": args.keep, "layers": log}
    json.dump(meta, open(Path(out) / "easyep_quant.json", "w"))
    print(f"[gptq] wrote {out}: {gb:.2f} GB (analytic)", flush=True)


if __name__ == "__main__":
    main()
