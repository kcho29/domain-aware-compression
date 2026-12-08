"""Expert weight quantization (fake-quant) + memory accounting for the accuracy-vs-memory frontier.

Each routed-expert weight matrix W [out, in] is round-to-nearest (RTN) quantized with asymmetric min-max scaling in
groups of `group` consecutive input channels (the GPTQ/AWQ "g128" layout), then dequantized back to bf16 and written
into an ordinary checkpoint. vLLM serves it unchanged, so accuracy is exactly that of the quantized model; memory is
reported analytically (`model_bytes`) because mixed per-expert bit-widths have no off-the-shelf kernel.

Only routed experts are quantized: they are ~95% of Qwen3-30B-A3B's parameters. Attention, embeddings, lm_head, norms
and the router stay bf16 (~3.1 GB) in every config, so all frontier curves share that floor.

A bit allocation is a JSON file  {"group": 128, "bits": {"<layer>": [b_0, ..., b_127]}}  indexed by ORIGINAL expert id
(b = 16 means untouched; pruned experts' entries are ignored). `--bits B` is the uniform special case.

    python -m easyep.quant --model Qwen/Qwen3-30B-A3B [--keep keep.json] (--bits 4 | --alloc alloc.json) --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .prune import prune_checkpoint, resolve

# Qwen3-30B-A3B defaults (config.json); tie_word_embeddings = false
D, LAYERS, N_EXPERTS, Q_DIM, KV_DIM, MOE_I, VOCAB = 2048, 48, 128, 32 * 128, 4 * 128, 768, 151936
EXPERT_PARAMS = 3 * D * MOE_I
NON_EXPERT_PARAMS = (LAYERS * (2 * D * Q_DIM + 2 * D * KV_DIM)  # attention q,o + k,v
                     + 2 * VOCAB * D                              # embed_tokens + lm_head
                     + LAYERS * N_EXPERTS * D                     # routers
                     + LAYERS * 2 * D + D)                        # RMSNorms (q/k norms are negligible)


def model_spec(cfg: dict | object | None = None) -> tuple[int, int, int, int]:
    """(n_layers, n_experts, expert_params, non_expert_params) from a HF config or config.json dict (default: 30B)."""
    if cfg is None:
        return LAYERS, N_EXPERTS, EXPERT_PARAMS, NON_EXPERT_PARAMS
    tc = (cfg.get("text_config") or cfg) if isinstance(cfg, dict) else (getattr(cfg, "text_config", None) or cfg)
    g = tc.get if isinstance(tc, dict) else lambda k, d=None: getattr(tc, k, d)
    d = int(g("hidden_size"))
    layers = int(g("num_hidden_layers"))
    dense_k = int(g("first_k_dense_replace") or g("num_dense_layers") or 0)
    moe_layers = layers - dense_k
    n_exp = int(g("num_experts") or g("num_local_experts") or g("n_routed_experts"))
    head_dim = int(g("head_dim") or (d // int(g("num_attention_heads"))))
    q_dim = int(g("num_attention_heads")) * head_dim
    kv_dim = int(g("num_key_value_heads")) * head_dim
    moe_i = int(g("moe_intermediate_size") or g("intermediate_size"))
    shared_i = int(g("shared_expert_intermediate_size") or 0)
    n_shared = int(g("n_shared_experts") or 0)
    dense_i = int(g("intermediate_size") or moe_i)
    vocab = int(g("vocab_size"))
    tied_val = g("tie_word_embeddings")
    if tied_val is None:
        tied_val = cfg.get("tie_word_embeddings", False) if isinstance(cfg, dict) else getattr(cfg, "tie_word_embeddings", False)
    tied = bool(tied_val)
    exp_p = 3 * d * moe_i
    shared_p = moe_layers * (3 * d * shared_i + d) if shared_i > 0 else (moe_layers * 3 * d * moe_i * n_shared if n_shared > 0 else 0)
    if g("model_type") == "qwen4_moe_text" or g("hc_count") is not None:
        # GPU-resident text-only non-expert parameters (excl. CPU-offloaded ngram_embedding, optional mtp, and visual)
        layer_types = g("layer_types")
        if layer_types:
            n_lin = sum(1 for t in layer_types if t == "linear_attention")
            n_full = len(layer_types) - n_lin
        else:
            interval = int(g("full_attention_interval") or 4)
            n_full = layers // interval
            n_lin = layers - n_full
        hc = int(g("hc_count") or 1)
        hc_d = hc * d
        hc_r = int(g("hc_lowrank") or 256)
        k_dim = int(g("linear_num_key_heads") or 0) * int(g("linear_key_head_dim") or 0)
        v_head_dim = int(g("linear_value_head_dim") or 0)
        nv = int(g("linear_num_value_heads") or 0)
        v_dim = nv * v_head_dim
        conv_dim = 2 * k_dim + v_dim
        conv_k = int(g("linear_conv_kernel_dim") or 4)
        lin_p = d * (conv_dim + 2 * v_dim + 2 * nv) + conv_dim * conv_k + 2 * nv + v_head_dim
        idx_nh = int(g("indexer_n_heads") or 0)
        idx_kvh = int(g("indexer_kv_heads") or 0)
        idx_hd = int(g("indexer_head_dim") or 0)
        idx_p = d * (idx_nh + idx_kvh) * idx_hd + 2 * idx_hd
        attn_bias_p = (2 * q_dim + 2 * kv_dim + d) if g("attention_bias", False) else 0
        full_p = d * (3 * q_dim + 2 * kv_dim) + 2 * head_dim + attn_bias_p + idx_p
        hc_layer_p = 2 * (2 * hc_d * hc_r + hc * hc_d + hc_d)
        hc_mixer_p = 2 * hc_d * hc_r + hc_d
        ple_ids = g("ple_layer_ids") or []
        ple_dim = int(g("ple_embed_dim") or d)
        ple_conv_k = int(g("ple_conv_kernel_size") or 4)
        ple_p = len(ple_ids) * ((hc_d + d) * ple_dim + (3 + ple_conv_k) * hc_d)
        non_exp_p = (n_lin * lin_p + n_full * full_p
                     + layers * hc_layer_p + hc_mixer_p + ple_p
                     + (1 if tied else 2) * vocab * d
                     + moe_layers * n_exp * d + shared_p)
        return moe_layers, n_exp, exp_p, non_exp_p
    if g("model_type") == "lfm2_moe":
        layer_types = g("layer_types") or []
        n_conv = sum(1 for t in layer_types if t == "conv")
        n_attn = len(layer_types) - n_conv if layer_types else layers
        l_cache = int(g("conv_L_cache") or 3)
        conv_bias_p = 5 * d if g("conv_bias", False) else 0
        conv_p = 3 * d * d + d * d + d * l_cache + conv_bias_p
        attn_p = 2 * d * q_dim + 2 * d * kv_dim + 2 * head_dim
        dense_p = dense_k * 3 * d * dense_i
        exp_bias_p = moe_layers * n_exp if g("use_expert_bias", False) else 0
        non_exp_p = (n_conv * conv_p + n_attn * attn_p
                     + (1 if tied else 2) * vocab * d
                     + moe_layers * n_exp * d + exp_bias_p
                     + dense_p
                     + layers * 2 * d + d)
        return moe_layers, n_exp, exp_p, non_exp_p
    if g("model_type") == "gpt_oss":
        nh = int(g("num_attention_heads"))
        attn_bias_p = (q_dim + 2 * kv_dim + d) if g("attention_bias", True) else 0
        sinks_p = nh
        router_p = n_exp * d + n_exp
        exp_bias_p = 2 * moe_i + d
        non_exp_p = (layers * (2 * d * q_dim + 2 * d * kv_dim + attn_bias_p + sinks_p + router_p + 2 * d)
                     + (1 if tied else 2) * vocab * d + d)
        return moe_layers, n_exp, exp_p + exp_bias_p, non_exp_p
    q_mult = 3 if g("use_gated_attention", False) else 2
    dense_p = dense_k * 3 * d * dense_i
    non_exp_p = (layers * (q_mult * d * q_dim + 2 * d * kv_dim)
                 + (1 if tied else 2) * vocab * d
                 + moe_layers * n_exp * d
                 + shared_p + dense_p
                 + layers * 2 * d + d)
    return moe_layers, n_exp, exp_p, non_exp_p


def bits_per_weight(bits: int, group: int = 128) -> float:
    """Storage cost incl. per-group fp16 scale and b-bit packed zero point (GPTQ layout). 16 = bf16, 0 = absent."""
    if bits <= 0:
        return 0.0
    return 16.0 if bits >= 16 else bits + (16 + bits) / group


def model_bytes(bits: dict[int, list[int]] | None = None, keep: dict[int, list[int]] | None = None,
                group: int = 128, uniform: int = 16, non_expert_bits: int = 16,
                cfg: dict | object | None = None) -> float:
    """Bytes of a compressed Qwen3-MoE model (default: 30B-A3B). bits[l][e] per original expert (default `uniform`);
    experts not in keep[l] cost nothing."""
    n_layers, n_exp, exp_params, non_exp_params = model_spec(cfg)
    total = non_exp_params * bits_per_weight(non_expert_bits, group) / 8
    tc = ((cfg.get("text_config") or cfg) if isinstance(cfg, dict) else (getattr(cfg, "text_config", None) or cfg)) if cfg is not None else None
    if tc is not None:
        _g = tc.get if isinstance(tc, dict) else lambda k, d=None: getattr(tc, k, d)
        dense_k = int(_g("first_k_dense_replace") or _g("num_dense_layers") or 0)
    else:
        dense_k = 0
    if keep is not None:
        layers = sorted(keep)
    elif bits is not None:
        if dense_k > 0 and len(bits) == dense_k + n_layers and all(l in bits for l in range(dense_k, dense_k + n_layers)):
            layers = list(range(dense_k, dense_k + n_layers))
        else:
            layers = sorted(bits)
    else:
        layers = list(range(dense_k, dense_k + n_layers))
    for l in layers:
        kept = keep[l] if keep is not None else range(len(bits[l]) if bits is not None else n_exp)
        for e in kept:
            b = bits[l][e] if (bits is not None and l in bits) else uniform
            total += exp_params * bits_per_weight(b, group) / 8
    return total


def _effective_group(in_features: int, group: int) -> int:
    """Return `group` if it divides `in_features`, else the largest power-of-2 divisor <= group."""
    if in_features % group == 0:
        return group
    g = 1 << (group.bit_length() - 1)
    while g > 1 and in_features % g != 0:
        g >>= 1
    return g


@torch.no_grad()
def fake_quant(w: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    """RTN asymmetric per-group quantize -> dequantize. Returns a tensor of w's dtype/device."""
    if bits >= 16:
        return w
    o, i = w.shape
    g = _effective_group(i, group)
    wf = w.float().reshape(o, i // g, g)
    mn, mx = wf.amin(-1, keepdim=True), wf.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).clamp(min=1e-10).half().float()  # scales are stored in fp16
    zero = torch.round(-mn / scale).clamp(0, qmax)
    q = (torch.round(wf / scale) + zero).clamp(0, qmax)
    return ((q - zero) * scale).reshape(o, i).to(w.dtype)


def load_alloc(path: str | Path) -> tuple[dict[int, list[int]], int]:
    a = json.load(open(path))
    return {int(l): v for l, v in a["bits"].items()}, int(a.get("group", 128))


def uniform_alloc(bits: int, n_layers: int = LAYERS, n_experts: int = N_EXPERTS) -> dict[int, list[int]]:
    return {l: [bits] * n_experts for l in range(n_layers)}


def quantize_checkpoint(src, out, bits: dict[int, list[int]], keep: dict[int, list[int]] | None = None,
                        group: int = 128, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(resolve(str(src)) / "config.json"))
    tc = cfg.get("text_config") or cfg
    is_gpt_oss = tc.get("model_type") == "gpt_oss"
    in_dim = int(tc.get("hidden_size") or 0)
    moe_i = int(tc.get("moe_intermediate_size") or tc.get("intermediate_size") or 0)
    eff_group = min(_effective_group(in_dim, group), _effective_group(moe_i, group)) if (in_dim and moe_i) else group

    def fn(layer, expert, name, t):
        if name.endswith("_bias") or name.endswith(".bias") or t.ndim < 2:
            return t
        b = bits[layer][expert]
        if b >= 16:
            return t
        w = t.to(device)
        if is_gpt_oss:
            return fake_quant(w.transpose(-1, -2).contiguous(), b, eff_group).transpose(-1, -2).contiguous().cpu()
        return fake_quant(w, b, eff_group).cpu()

    out = prune_checkpoint(src, keep, out, expert_fn=fn)
    gb = model_bytes(bits, keep, eff_group, cfg=cfg) / 1e9
    json.dump({"group": eff_group, "bits": {str(l): v for l, v in bits.items()}, "model_gb": gb},
              open(Path(out) / "easyep_quant.json", "w"))
    print(f"[quant] wrote {out}: {gb:.2f} GB (analytic)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep", default=None, help="json from easyep.select (optional: prune as well)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bits", type=int, help="uniform bit-width for every expert")
    g.add_argument("--alloc", help="per-expert bit allocation json")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    keep = {int(l): v for l, v in json.load(open(args.keep))["keep"].items()} if args.keep else None
    if args.alloc:
        bits, group = load_alloc(args.alloc)
    else:
        cfg = json.load(open(resolve(args.model) / "config.json"))
        tc = cfg.get("text_config") or cfg
        n_exp = int(tc.get("num_experts") or tc.get("num_local_experts") or tc["n_routed_experts"])
        dense_k = int(tc.get("first_k_dense_replace") or tc.get("num_dense_layers") or 0)
        bits = {l: [args.bits] * n_exp for l in range(dense_k, int(tc["num_hidden_layers"]))}
        group = args.group
    quantize_checkpoint(args.model, args.out, bits, keep, group)


if __name__ == "__main__":
    main()
