"""Expert-importance scoring (EASY-EP Sec. 4, Eqs. 2-8) via a patched MoE forward.

For every MoE layer l, routed expert i and calibration demo n we accumulate, over the demo's tokens t
with g_{i,t} > 0 (i.e. expert i in the token's top-k):

    freq    = sum 1                      (Eq. 2, "Frequency" baseline)
    gate    = sum g                      (Eq. 2, "Gating score" baseline / ablation "w/o both")
    gnorm   = sum g * ||e||              (ablation "w/o token")
    gs      = sum g * s                  (ablation "w/o norm")
    easyep  = sum g * ||e|| * s          (Eq. 3, full EASY-EP)

with e = E_i(h) the un-weighted expert output (Eq. 7) and s = 1 - cos(h, h + h_bar) (Eq. 8).

The paper leaves ambiguous whether h in Eq. 8 is the residual stream entering the MoE sub-block or the
RMS-normed MoE input. We record both: `s` uses the residual stream (default), `s_in` the normed input,
giving the extra stats `gs_in` / `easyep_in`.

g is the gate value actually used in the forward pass, i.e. for Qwen3 the top-k softmax probabilities
renormalised over the top-k (norm_topk_prob=True).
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

STATS = ["freq", "gate", "gnorm", "gs", "easyep", "gs_in", "easyep_in"]


class Recorder:
    def __init__(self, moe_layers: list[int], n_experts: int, n_demos: int, keep_token_sims: bool = True):
        self.moe_layers = moe_layers
        self.lpos = {l: j for j, l in enumerate(moe_layers)}
        L = len(moe_layers)
        self.stats = {k: torch.zeros(n_demos, L, n_experts, dtype=torch.float64) for k in STATS}
        self.demo = 0
        self.keep_token_sims = keep_token_sims
        self.token_sims: list[np.ndarray] = []  # per demo: [T, L] float16 (residual-stream s)
        self._cur_sims: list[torch.Tensor | None] = [None] * L
        self._resid: dict[int, torch.Tensor] = {}
        self._hc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def start_demo(self, n: int):
        self.demo = n
        self._cur_sims = [None] * len(self.moe_layers)

    def end_demo(self):
        if self.keep_token_sims:
            self.token_sims.append(torch.stack(self._cur_sims, dim=1).half().numpy())

    @torch.no_grad()
    def record(self, layer: int, x, resid, out, idx, w, enorm, hc=None):
        """x: normed MoE input [T,D]; resid: residual stream [T,D] (or None if hc is given); out: MoE output [T,D];
        idx/w/enorm: [T,k] expert ids, gate values, expert-output L2 norms;
        hc: optional (hyper_input, injection_weights) for Qwen4 4-stream hyper-connection layers."""
        j = self.lpos[layer]
        xf, of = x.float(), out.float()
        if hc is not None:
            hc_in, inj = hc
            hc_in = hc_in.reshape(-1, hc_in.shape[-1]).to(of.device)
            inj = inj.reshape(-1, inj.shape[-1]).to(of.device)
            inj_out = (of.unsqueeze(-2) * inj.float().unsqueeze(-1)).flatten(-2)
            s = 1.0 - F.cosine_similarity(hc_in.float(), hc_in.float() + inj_out, dim=-1)  # [T]
        else:
            rf = resid.float().to(of.device)
            s = 1.0 - F.cosine_similarity(rf, rf + of, dim=-1)                             # [T]
        s_in = 1.0 - F.cosine_similarity(xf, xf + of, dim=-1)                              # [T]
        wf = w.float()
        flat = idx.reshape(-1)
        contrib = {
            "freq": torch.ones_like(wf),
            "gate": wf,
            "gnorm": wf * enorm,
            "gs": wf * s[:, None],
            "easyep": wf * enorm * s[:, None],
            "gs_in": wf * s_in[:, None],
            "easyep_in": wf * enorm * s_in[:, None],
        }
        n_exp = self.stats["freq"].shape[-1]
        for k, v in contrib.items():
            acc = torch.zeros(n_exp, dtype=torch.float64, device=v.device)
            acc.index_add_(0, flat, v.reshape(-1).double())
            self.stats[k][self.demo, j] += acc.cpu()
        if self.keep_token_sims:
            self._cur_sims[j] = s.cpu()


def _text_config(cfg):
    """Unwrap multimodal configs (e.g. Qwen4MoeConfig) to their text_config; pass flat configs through."""
    if isinstance(cfg, dict):
        return cfg.get("text_config") or cfg
    return getattr(cfg, "text_config", None) or cfg


def _backbone(model):
    """Return the decoder trunk: model.model.language_model (multimodal) or model.model (text-only)."""
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def _ckpt_prefix(model) -> str:
    """Return the safetensors key prefix for decoder layers ('model.language_model' or 'model')."""
    return "model.language_model" if hasattr(model.model, "language_model") else "model"


def _is_fused_experts(experts) -> bool:
    """True for 3D fused expert containers (e.g. Qwen4MoeTextExperts, MiniCPM5MoeExperts, GptOssExperts)."""
    return hasattr(experts, "gate_up_proj")


def _is_gpt_oss_experts(experts) -> bool:
    """True for GptOssExperts (transposed 3D weights [E, I, O] with bias + interleaved clamped SwiGLU)."""
    return hasattr(experts, "gate_up_proj_bias")


def _load_model(model_id_or_path: str | Path, **kwargs):
    """Load Qwen4MoeForConditionalGeneration when model_type=='qwen4_moe', else AutoModelForCausalLM.
    Handles gpt_oss attention backend (no SDPA) and MXFP4 dequantization to BF16."""
    import transformers

    p = Path(model_id_or_path)
    if (p / "config.json").is_file():
        with open(p / "config.json") as f:
            cfg = json.load(f)
        model_type = cfg.get("model_type")
        tcfg = _text_config(cfg)
        tmodel_type = tcfg.get("model_type") if isinstance(tcfg, dict) else None
        qcfg = cfg.get("quantization_config")
    else:
        cfg_kw = {k: kwargs[k] for k in ("trust_remote_code",) if k in kwargs}
        cfg = transformers.AutoConfig.from_pretrained(str(model_id_or_path), **cfg_kw)
        model_type = getattr(cfg, "model_type", None)
        tcfg = _text_config(cfg)
        tmodel_type = getattr(tcfg, "model_type", None)
        qcfg = getattr(cfg, "quantization_config", None)

    if model_type == "gpt_oss" or tmodel_type == "gpt_oss":
        # GptOssForCausalLM sets _supports_sdpa = False (attention sinks + sliding window).
        if kwargs.get("attn_implementation") in (None, "sdpa"):
            use_cuda = torch.cuda.is_available() and kwargs.get("device_map") != "cpu"
            kwargs["attn_implementation"] = "flex_attention" if use_cuda else "eager"
        qmethod = qcfg.get("quant_method") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", None)
        if qmethod == "mxfp4" and "quantization_config" not in kwargs:
            mxfp4_cls = getattr(transformers, "Mxfp4Config", None)
            if mxfp4_cls is not None:
                kwargs["quantization_config"] = mxfp4_cls(dequantize=True)

    if model_type == "qwen4_moe":
        return transformers.Qwen4MoeForConditionalGeneration.from_pretrained(str(model_id_or_path), **kwargs)
    return transformers.AutoModelForCausalLM.from_pretrained(str(model_id_or_path), **kwargs)


def _moe_router(moe):
    """Return the router module of an MoE block (`gate` for most models, `router` for gpt_oss)."""
    return getattr(moe, "gate", None) or getattr(moe, "router", None)


def _moe_block(layer):
    """Return (attr_name, moe_module) for MoE layers (`mlp`, `block_sparse_moe`, `block_sparse_mlp`, `feed_forward`)."""
    for name in ("mlp", "block_sparse_moe", "block_sparse_mlp", "feed_forward"):
        m = getattr(layer, name, None)
        if m is not None and hasattr(m, "experts") and _moe_router(m) is not None:
            return name, m
    return None, None


def _num_experts(cfg) -> int:
    cfg = _text_config(cfg)
    if isinstance(cfg, dict):
        return int(cfg.get("num_experts") or cfg.get("num_local_experts") or cfg["n_routed_experts"])
    return int(getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None) or cfg.n_routed_experts)


def _is_ds_router(gate) -> bool:
    """True for custom non-plain-Linear routers (DeepseekV2/V3, Qwen4, MiniCPM5, Lfm2Moe, GptOss)."""
    return type(gate) is not torch.nn.Linear or hasattr(gate, "e_score_correction_bias")


def _moe_forward(self, hidden_states: torch.Tensor):
    """Drop-in replacement for Qwen3Moe / Qwen4Moe / OLMoE / Qwen2Moe / Mixtral / DeepseekV2 / DeepseekV3 /
    MiniCPM5Moe / Lfm2Moe / GptOss MoE forward that also records EASY-EP stats."""
    B, S, D = hidden_states.shape
    x = hidden_states.view(-1, D)
    router = _moe_router(self)
    is_gpt_oss = getattr(self, "gate", None) is None and getattr(self, "router", None) is not None
    ds_router = _is_ds_router(router)
    is_qwen4_router = False
    if is_gpt_oss:
        router_out = router(x)
        if len(router_out) == 3:
            _, router_scores, idx = router_out
        else:
            router_scores, idx = router_out
        rs_2d = router_scores.reshape(-1, router_scores.shape[-1])
        idx = idx.reshape(-1, idx.shape[-1])
        w = rs_2d if rs_2d.shape == idx.shape else rs_2d.gather(1, idx)
        w_cast = w.to(x.dtype)
        router_logits = router_scores
    elif ds_router:
        gate_out = router(x, self.expert_bias) if hasattr(self, "expert_bias") else router(hidden_states)
        if len(gate_out) == 3:
            router_logits, w, idx = gate_out
            is_qwen4_router = True
        else:
            idx, w = gate_out
            router_logits = None
        w_cast = w.to(x.dtype)
    else:
        router_logits = router(x)
        probs = F.softmax(router_logits, dim=1, dtype=torch.float)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if getattr(self, "norm_topk_prob", True):
            w = w / w.sum(dim=-1, keepdim=True)
        w_cast = w.to(x.dtype)

    out = torch.zeros_like(x)
    enorm = torch.zeros(idx.shape, dtype=torch.float32, device=x.device)
    fused = _is_fused_experts(self.experts)
    gpt_oss_exp = _is_gpt_oss_experts(self.experts)
    # Trigger accelerate AlignDevicesHook when fused experts are CPU-offloaded under device_map="auto",
    # since we index gate_up_proj/down_proj directly instead of calling self.experts(...).
    ehook = getattr(self.experts, "_hf_hook", None) if fused else None
    if ehook is not None:
        ehook.pre_forward(self.experts)
    try:
        if fused and (self.experts.gate_up_proj.device.type == "meta" or self.experts.down_proj.device.type == "meta"):
            raise RuntimeError(
                f"[score] layer {getattr(self, '_easyep_layer', '?')} fused experts are on meta device"
            )
        act_fn = getattr(self.experts, "act_fn", F.silu) if (fused and not gpt_oss_exp) else None
        limit = getattr(self.experts, "limit", 7.0) if gpt_oss_exp else 7.0
        alpha = getattr(self.experts, "alpha", 1.702) if gpt_oss_exp else 1.702
        for e in torch.unique(idx).tolist():
            tok, slot = torch.where(idx == e)
            if gpt_oss_exp:
                gu = x[tok] @ self.experts.gate_up_proj[e] + self.experts.gate_up_proj_bias[e]
                gate = gu[..., ::2].clamp(max=limit)
                up = gu[..., 1::2].clamp(-limit, limit)
                glu = gate * torch.sigmoid(gate * alpha)
                y = ((up + 1.0) * glu) @ self.experts.down_proj[e] + self.experts.down_proj_bias[e]
            elif fused:
                gate, up = F.linear(x[tok], self.experts.gate_up_proj[e]).chunk(2, dim=-1)
                y = F.linear(act_fn(gate) * up, self.experts.down_proj[e])
            else:
                y = self.experts[e](x[tok])
            enorm[tok, slot] = y.float().norm(dim=-1)
            out.index_add_(0, tok, (y * w_cast[tok, slot, None]).to(x.dtype))
    finally:
        if ehook is not None:
            ehook.post_forward(self.experts, None)

    if hasattr(self, "shared_expert") and self.shared_expert is not None:
        shared_out = self.shared_expert(x)
        if hasattr(self, "shared_expert_gate") and self.shared_expert_gate is not None:
            shared_out = F.sigmoid(self.shared_expert_gate(x)) * shared_out
        out = out + shared_out
    elif hasattr(self, "shared_experts") and self.shared_experts is not None:
        out = out + self.shared_experts(x)

    rec: Recorder | None = getattr(self, "_easyep_recorder", None)
    if rec is not None:
        if self._easyep_layer in rec._hc:
            hc = rec._hc.pop(self._easyep_layer)
            rec.record(self._easyep_layer, x, None, out, idx, w, enorm, hc=hc)
        else:
            resid = rec._resid.pop(self._easyep_layer).view(-1, D)
            rec.record(self._easyep_layer, x, resid, out, idx, w, enorm)
    if is_gpt_oss:
        return out.view(B, S, D), router_logits
    if is_qwen4_router or ds_router:
        return out.view(B, S, D)
    return out.view(B, S, D), router_logits


def find_moe_layers(model) -> list[int]:
    layers = _backbone(model).layers
    return [i for i, layer in enumerate(layers) if _moe_block(layer)[1] is not None]


def attach(model, rec: Recorder):
    layers = _backbone(model).layers
    for l in rec.moe_layers:
        layer = layers[l]
        _, moe = _moe_block(layer)
        moe._easyep_layer = l
        moe._easyep_recorder = rec
        # Preserve accelerate's AlignDevicesHook wrapper when layers are CPU-offloaded under device_map="auto".
        if hasattr(moe, "_old_forward"):
            moe._old_forward = types.MethodType(_moe_forward, moe)
        else:
            moe.forward = types.MethodType(_moe_forward, moe)

        if hasattr(layer, "mlp_hyper_connection"):
            def hc_hook(mod, args, output, l=l):
                _, hyper_input, injection_weights = output
                rec._hc[l] = (hyper_input.detach(), injection_weights.detach())

            layer.mlp_hyper_connection.register_forward_hook(hc_hook)
        else:
            def pre_hook(mod, args, l=l):
                rec._resid[l] = args[0].detach()

            norm = getattr(layer, "post_attention_layernorm", None) or getattr(layer, "ffn_norm", None)
            if norm is None:
                raise AttributeError(
                    f"layer {l} ({type(layer).__name__}) has neither post_attention_layernorm nor ffn_norm"
                )
            norm.register_forward_pre_hook(pre_hook)


def load_calibration(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


@torch.inference_mode()
def score(model, demos: list[list[int]], keep_token_sims=True, log_every=1) -> Recorder:
    n_experts = _num_experts(model.config)
    rec = Recorder(find_moe_layers(model), n_experts, len(demos), keep_token_sims)
    attach(model, rec)
    bb = _backbone(model)
    dev = bb.embed_tokens.weight.device
    t0 = time.time()
    for n, ids in enumerate(demos):
        rec.start_demo(n)
        # run the decoder trunk only: skipping lm_head avoids a [T, vocab] logits tensor
        bb(input_ids=torch.tensor([ids], device=dev), use_cache=False)
        rec.end_demo()
        if (n + 1) % log_every == 0:
            print(f"[score] demo {n + 1}/{len(demos)} len={len(ids)} elapsed={time.time() - t0:.0f}s", flush=True)
    return rec


def save(rec: Recorder, out: str | Path, meta: dict):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v.numpy() for k, v in rec.stats.items()}
    for k, v in arrays.items():
        if not np.isfinite(v).all():
            bad_l = np.where(~np.isfinite(v).all(axis=(0, 2)))[0].tolist()
            raise RuntimeError(f"[score] non-finite values in '{k}' at layers {bad_l}")
    arrays["moe_layers"] = np.array(rec.moe_layers)
    if rec.token_sims:
        arrays["token_sims"] = np.concatenate(rec.token_sims, 0)
        arrays["token_offsets"] = np.cumsum([0] + [t.shape[0] for t in rec.token_sims])
    np.savez_compressed(out, **arrays, meta=json.dumps(meta))
    print(f"[score] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="jsonl from easyep.generate (has prompt_token_ids/output_token_ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="inp+out", choices=["inp+out", "inp", "out"],
                    help="which tokens to feed (paper Table 5); default = input concatenated with model output")
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    rows = load_calibration(args.calib)
    demos = []
    for r in rows:
        p, o = r["prompt_token_ids"], r["output_token_ids"][0]
        ids = {"inp+out": p + o, "inp": p, "out": o}[args.mode]
        demos.append(ids[: args.max_len])

    model = _load_model(args.model, torch_dtype=getattr(torch, args.dtype),
                        device_map="auto", attn_implementation="sdpa")
    model.eval()
    rec = score(model, demos)
    save(rec, args.out, {"model": args.model, "calib": str(args.calib), "mode": args.mode,
                         "ids": [r["id"] for r in rows], "lengths": [len(d) for d in demos]})


if __name__ == "__main__":
    main()
