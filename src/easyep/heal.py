"""Heal a compressed (pruned and/or fake-quantized) checkpoint by distilling the full model into it on domain text.

Pruning hurts more than the dropped experts' output energy predicts, plausibly because routing shifts once experts
are gone. Healing trains a small parameter set of the student to match the full (teacher) model's next-token
distribution on calibration text (the model's own responses, as for scoring):

    loss = KL(p_teacher || p_student) at T=1, averaged over the completion tokens (positions predicting
           output_token_ids[0]; prompt positions are context only), one sequence per step.

Trainable groups (`--train`, comma list):
  router   every MoE layer's router `mlp.gate.weight` [M, D], full fine-tune. Routing is softmax -> top-k ->
           renormalise (stock HF forward, `norm_topk_prob` from the config), so gradients reach a router row only
           when that expert is selected and, with renormalisation, only via the selected experts' relative logits.
  attn     LoRA (rank r, alpha = r, B = 0 at init) on q/k/v/o_proj of every layer.
  experts  LoRA on every kept expert's gate/up/down_proj.
LoRA deltas are merged into the base weights on save (W + B @ A * alpha/r, rounded to the checkpoint dtype). Trained
tensors are fp32 master copies; the forward casts them to the activation dtype, so the trained router is used
exactly as it will be saved (bf16), while LoRA is evaluated unmerged (merging adds one bf16 rounding).

WARNING (quantized students + `experts`): merging LoRA into fake-quantized expert weights moves them OFF the RTN
grid, so the saved checkpoint is no longer a b-bit model and `easyep_quant.json`'s memory figure no longer describes
it. Re-quantize the merged experts afterwards (TODO: not implemented; e.g. re-run quant.fake_quant per expert with
the same allocation). `router` and `attn` are bf16 in every config and stay exact.

Memory: the KL is computed in chunks of `--chunk` completion positions (lm_head on the final hidden state, fp32
log-softmax, backward per chunk into a detached hidden-state leaf), so full-sequence [T, 151936] logits never exist.
The student uses gradient checkpointing. The teacher never coexists with the student: its final hidden states on the
completion positions (bf16, [n, D] per sequence, ~1.7 GB for 25 x 8k tokens at D=4096) and its lm_head weight are
computed once up front, then the teacher is freed. The KL is therefore identical to a live teacher, but peak memory is
max(teacher, student), not their sum, and the teacher is run once per sequence instead of once per step.
`--teacher-cache FILE` saves/reuses them across runs (e.g. 4 heal jobs on one 235B teacher).
`--device auto` / `--teacher-device auto` shard a model over all visible GPUs (accelerate device_map).

Output `--out`: a complete HF checkpoint (same shard layout as the student; shards without changed tensors are
copied byte-for-byte), the student's config/tokenizer/easyep_*.json, and `easyep_heal.json` (args, KL, timing).
The best-validation state is saved (`--val-frac` > 0), else the final one.

    python -m easyep.heal --student DIR --teacher Qwen/Qwen3-30B-A3B --calib calib/math.jsonl \
        --train router,attn --steps 200 --lr 1e-4 --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .gptq import _eff_group, _expert_projs, _get_moe_block, _is_gpt_oss_experts
from .prune import resolve
from .score import (
    _backbone,
    _ckpt_prefix,
    _is_ds_router,
    _is_fused_experts,
    _load_model,
    _moe_block,
    _num_experts,
    _text_config,
    find_moe_layers,
    load_calibration,
)

GROUPS = ("router", "attn", "experts", "scales", "norms")
ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_ATTN_PROJS = ATTN_PROJS + ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "out_proj", "q_gate_proj")
EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")


def _router_attr(moe) -> str:
    return "gate" if hasattr(moe, "gate") else "router"


def _find_moe_layers(model) -> list[int]:
    return [i for i, layer in enumerate(_backbone(model).layers) if _get_moe_block(layer)[1] is not None]


# ----------------------------------------------------------------------------- trainable modules

class MasterLinear(nn.Module):
    """Bias-free linear whose weight is an fp32 master copy, cast to the input dtype in the forward (so a bf16 model
    computes exactly as with the rounded weight). Parameter name `weight` keeps the checkpoint key unchanged."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        assert base.bias is None
        self.weight = nn.Parameter(base.weight.detach().float().clone())
        self.out_dtype = base.weight.dtype

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))

    def merged(self) -> torch.Tensor:
        return self.weight.detach().to(self.out_dtype)


class MasterParamRouter(nn.Module):
    """Wrap DeepseekV2MoEGate / DeepseekV3TopkRouter / Qwen4MoeTextTopKRouter / Lfm2MoeTopKRouter / GptOssTopKRouter
    (or custom RMSNorm) so its `weight` (and optional `bias`) trains as an fp32 master copy."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.out_dtype = base.weight.dtype
        self.weight = nn.Parameter(base.weight.detach().float().clone())
        has_bias = getattr(base, "bias", None) is not None
        self.bias_dtype = base.bias.dtype if has_bias else None
        self.bias = nn.Parameter(base.bias.detach().float().clone()) if has_bias else None

    def forward(self, *args, **kwargs):
        old_w = self.base._parameters["weight"]
        self.base._parameters["weight"] = self.weight.to(self.out_dtype)
        has_bias = self.bias is not None and "bias" in self.base._parameters
        old_b = self.base._parameters["bias"] if has_bias else None
        if has_bias:
            self.base._parameters["bias"] = self.bias.to(self.bias_dtype)
        try:
            return self.base(*args, **kwargs)
        finally:
            self.base._parameters["weight"] = old_w
            if has_bias:
                self.base._parameters["bias"] = old_b

    def merged(self) -> torch.Tensor:
        return self.weight.detach().to(self.out_dtype)

    def merged_bias(self) -> torch.Tensor:
        return self.bias.detach().to(self.bias_dtype)


class LoRALinear(nn.Module):
    """y = base(x) + (x A^T) B^T * alpha/r, base frozen; A, B fp32 masters (A kaiming-uniform, B = 0)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        self.scale = (alpha if alpha is not None else rank) / rank
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale

    def merged(self) -> torch.Tensor:
        w = self.base.weight
        return (w.float() + (self.lora_B @ self.lora_A).detach() * self.scale).to(w.dtype)


class QuantScaleLinear(nn.Module):
    """Exact bit-budget-preserving Scale-QAT wrapper for a fake-quantized expert Linear.

    Factors W [O, I] onto its b-bit g128 grid: W ~= (q_int - zero) * scale_fp16. Freezes the b-bit integer codes
    `q_minus_zero = q_int - zero` (stored as int8) and trains ONLY the fp16 per-group scales (via fp32 master + fp16
    STE). Zero extra storage bytes: every saved tensor remains strictly on an exact b-bit g128 GPTQ grid.
    """

    def __init__(self, base: nn.Linear, bits: int, group: int = 128):
        super().__init__()
        assert base.bias is None
        w = base.weight.detach()
        o, i = w.shape
        group = _eff_group(i, group)
        assert i % group == 0, (w.shape, group)
        self.out_features, self.in_features = o, i
        self.bits, self.group = bits, group
        self.out_dtype = w.dtype
        wf = w.float().reshape(o, i // group, group)
        mn, mx = wf.amin(-1, keepdim=True), wf.amax(-1, keepdim=True)
        qmax = (1 << bits) - 1
        scale0 = ((mx - mn) / qmax).clamp(min=1e-7).half().float()
        zero0 = torch.round(-mn / scale0).clamp(0, qmax)
        q_int = torch.round(wf / scale0 + zero0).clamp(0, qmax)
        self.register_buffer("q_minus_zero", (q_int - zero0).to(torch.int8))
        self.register_buffer("scale0", scale0)
        self.log_mult = nn.Parameter(torch.zeros_like(scale0))

    def _eff_scale(self) -> torch.Tensor:
        s = self.scale0 * torch.exp(self.log_mult.clamp(-2.0, 2.0))
        return s + (s.half().float() - s).detach()

    def forward(self, x):
        w = (self.q_minus_zero.float() * self._eff_scale()).reshape(self.out_features, self.in_features).to(x.dtype)
        return F.linear(x, w)

    def merged(self) -> torch.Tensor:
        s_fp16 = (self.scale0 * torch.exp(self.log_mult.detach().clamp(-2.0, 2.0))).half().float()
        return (self.q_minus_zero.float() * s_fp16).reshape(self.out_features, self.in_features).to(self.out_dtype)


class _QuantScale3DParam(nn.Module):
    """Per-group Scale-QAT factor for one 3D fused expert weight [M, O, I] (or transposed [M, I, O] for gpt_oss)."""

    def __init__(self, w: torch.Tensor, expert_bits: list[int], group: int = 128, transposed: bool = False):
        super().__init__()
        w = w.detach()
        self.transposed = transposed
        if transposed:
            w = w.transpose(1, 2).contiguous()
        m, o, i = w.shape
        group = _eff_group(i, group)
        assert i % group == 0, (w.shape, group)
        self.shape3 = (m, o, i)
        self.out_dtype = w.dtype
        q_mz = torch.zeros(m, o, i // group, group, dtype=torch.int8, device=w.device)
        scale0 = torch.zeros(m, o, i // group, 1, dtype=torch.float32, device=w.device)
        quant_mask = torch.zeros(m, dtype=torch.bool, device=w.device)
        for j, b in enumerate(expert_bits):
            if b >= 16:
                continue
            quant_mask[j] = True
            wf = w[j].float().reshape(o, i // group, group)
            mn, mx = wf.amin(-1, keepdim=True), wf.amax(-1, keepdim=True)
            qmax = (1 << b) - 1
            s0 = ((mx - mn) / qmax).clamp(min=1e-7).half().float()
            z0 = torch.round(-mn / s0).clamp(0, qmax)
            q_int = torch.round(wf / s0 + z0).clamp(0, qmax)
            q_mz[j] = (q_int - z0).to(torch.int8)
            scale0[j] = s0
        self.register_buffer("q_minus_zero", q_mz)
        self.register_buffer("scale0", scale0)
        self.register_buffer("quant_mask", quant_mask)
        if not quant_mask.all():
            self.register_buffer("fp_weight", w.clone())
        else:
            self.fp_weight = None
        self.log_mult = nn.Parameter(torch.zeros_like(scale0))

    def weight_for(self, e: int, dtype: torch.dtype) -> torch.Tensor:
        if not self.quant_mask[e]:
            w_e = self.fp_weight[e].to(dtype)
        else:
            s = self.scale0[e] * torch.exp(self.log_mult[e].clamp(-2.0, 2.0))
            s = s + (s.half().float() - s).detach()
            w_e = (self.q_minus_zero[e].float() * s).reshape(self.shape3[1], self.shape3[2]).to(dtype)
        return w_e.T if self.transposed else w_e

    def merged(self) -> torch.Tensor:
        m, o, i = self.shape3
        s_fp16 = (self.scale0 * torch.exp(self.log_mult.detach().clamp(-2.0, 2.0))).half().float()
        out = (self.q_minus_zero.float() * s_fp16).reshape(m, o, i).to(self.out_dtype)
        if self.fp_weight is not None:
            out = torch.where(self.quant_mask[:, None, None], out, self.fp_weight)
        return out.transpose(1, 2).contiguous() if self.transposed else out


class QuantScaleExperts3D(nn.Module):
    """Exact bit-budget-preserving Scale-QAT wrapper for 3D fused experts (Qwen4 / MiniCPM5 / LFM2.5 / GPT-OSS)."""

    def __init__(self, base: nn.Module, expert_bits: list[int], group: int = 128):
        super().__init__()
        self.num_experts = base.num_experts
        self.is_gpt_oss = _is_gpt_oss_experts(base)
        if self.is_gpt_oss:
            self.alpha = getattr(base, "alpha", 1.702)
            self.limit = getattr(base, "limit", 7.0)
            self.register_buffer("gate_up_proj_bias", base.gate_up_proj_bias.detach().clone())
            self.register_buffer("down_proj_bias", base.down_proj_bias.detach().clone())
            self.gate_up_proj = _QuantScale3DParam(base.gate_up_proj, expert_bits, group, transposed=True)
            self.down_proj = _QuantScale3DParam(base.down_proj, expert_bits, group, transposed=True)
        else:
            self.act_fn = base.act_fn
            self.gate_up_proj = _QuantScale3DParam(base.gate_up_proj, expert_bits, group)
            self.down_proj = _QuantScale3DParam(base.down_proj, expert_bits, group)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if self.is_gpt_oss:
            router_indices = kwargs.get("router_indices", args[0] if len(args) > 0 else None)
            routing_weights = kwargs.get("routing_weights", args[1] if len(args) > 1 else None)
            orig_shape = hidden_states.shape
            hs = hidden_states.reshape(-1, orig_shape[-1])
            final_hidden_states = torch.zeros_like(hs)
            with torch.no_grad():
                expert_mask = F.one_hot(router_indices, num_classes=self.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit:
                e = int(expert_idx[0].item())
                if e == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur = hs[token_idx]
                gu_w = self.gate_up_proj.weight_for(e, cur.dtype)
                dn_w = self.down_proj.weight_for(e, cur.dtype)
                gu = cur @ gu_w + self.gate_up_proj_bias[e].to(cur.dtype)
                gate = gu[..., ::2].clamp(min=None, max=self.limit)
                up = gu[..., 1::2].clamp(min=-self.limit, max=self.limit)
                act = (up + 1.0) * (gate * torch.sigmoid(gate * self.alpha))
                out = act @ dn_w + self.down_proj_bias[e].to(cur.dtype)
                w_e = (routing_weights[token_idx, e, None] if routing_weights.shape[-1] == self.num_experts
                       else routing_weights[token_idx, top_k_pos, None])
                final_hidden_states.index_add_(0, token_idx, (out * w_e).to(final_hidden_states.dtype))
            return final_hidden_states.view(orig_shape)

        top_k_index = kwargs.get("top_k_index", args[0])
        top_k_weights = kwargs.get("top_k_weights", args[1])
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            gu = self.gate_up_proj.weight_for(e, cur.dtype)
            dn = self.down_proj.weight_for(e, cur.dtype)
            gate, up = F.linear(cur, gu).chunk(2, dim=-1)
            cur = F.linear(self.act_fn(gate) * up, dn) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states


class MasterNorm(nn.Module):
    """Wrap an RMSNorm module so its weight is trained as an fp32 master copy (zero extra storage bytes)."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.eps = getattr(base, "variance_epsilon", getattr(base, "eps", 1e-6))
        self.out_dtype = base.weight.dtype
        self.weight = nn.Parameter(base.weight.detach().float().clone())

    def forward(self, hidden_states: torch.Tensor):
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(input_dtype)

    def merged(self) -> torch.Tensor:
        return self.weight.detach().to(self.out_dtype)


def _transfer_hf_hook(old: nn.Module, new: nn.Module) -> nn.Module:
    """If accelerate attached an AlignDevicesHook (`device_map='auto'`), move it onto the replacement module."""
    hook = getattr(old, "_hf_hook", None)
    if hook is not None:
        from accelerate.hooks import add_hook_to_module, remove_hook_from_module
        remove_hook_from_module(old)
        add_hook_to_module(new, hook)
    return new


def add_trainable(model, groups, rank: int, qmeta: dict | None = None, keep_map: dict | None = None) -> dict[str, nn.Module]:
    """Freeze `model` and swap in trainable modules. Returns {checkpoint key of the weight: module}."""
    model.requires_grad_(False)
    mods: dict[str, nn.Module] = {}
    bb = _backbone(model)
    prefix = _ckpt_prefix(model)
    layers = bb.layers
    for l in _find_moe_layers(model):
        attr, moe = _get_moe_block(layers[l])
        if "router" in groups:
            r_attr = _router_attr(moe)
            r_mod = getattr(moe, r_attr)
            use_param_router = _is_ds_router(r_mod) or getattr(r_mod, "bias", None) is not None
            wrapped = MasterParamRouter(r_mod) if use_param_router else MasterLinear(r_mod)
            setattr(moe, r_attr, _transfer_hf_hook(r_mod, wrapped))
            mods[f"{prefix}.layers.{l}.{attr}.{r_attr}.weight"] = getattr(moe, r_attr)
        if "experts" in groups:
            assert not _is_fused_experts(moe.experts), "--train experts (LoRA) is not supported for 3D fused experts"
            for j, ex in enumerate(moe.experts):
                for p in _expert_projs(ex):
                    old = getattr(ex, p)
                    setattr(ex, p, _transfer_hf_hook(old, LoRALinear(old, rank)))
                    mods[f"{prefix}.layers.{l}.{attr}.experts.{j}.{p}.weight"] = getattr(ex, p)
        if "scales" in groups:
            assert qmeta is not None, "--train scales requires a quantized student with easyep_quant.json"
            grp = int(qmeta.get("group", 128))
            l_bits = qmeta["bits"][str(l)]
            if _is_fused_experts(moe.experts):
                n_e = moe.experts.num_experts
                orig_ids = (keep_map[str(l)] if (keep_map and str(l) in keep_map and len(l_bits) > n_e)
                            else list(range(n_e)))
                e_bits = [int(l_bits[orig_ids[j]]) for j in range(n_e)]
                if any(b < 16 for b in e_bits):
                    wrapped = _transfer_hf_hook(moe.experts, QuantScaleExperts3D(moe.experts, e_bits, group=grp))
                    moe.experts = wrapped
                    mods[f"{prefix}.layers.{l}.{attr}.experts.gate_up_proj"] = wrapped.gate_up_proj
                    mods[f"{prefix}.layers.{l}.{attr}.experts.down_proj"] = wrapped.down_proj
            else:
                orig_ids = (keep_map[str(l)] if (keep_map and str(l) in keep_map and len(l_bits) > len(moe.experts))
                            else list(range(len(moe.experts))))
                for j, ex in enumerate(moe.experts):
                    b = int(l_bits[orig_ids[j]])
                    if b >= 16:
                        continue
                    for p in _expert_projs(ex):
                        old = getattr(ex, p)
                        setattr(ex, p, _transfer_hf_hook(old, QuantScaleLinear(old, bits=b, group=grp)))
                        mods[f"{prefix}.layers.{l}.{attr}.experts.{j}.{p}.weight"] = getattr(ex, p)
    if "attn" in groups:
        for l, layer in enumerate(layers):
            attn_mod = getattr(layer, "self_attn", None)
            if attn_mod is not None:
                for p in ALL_ATTN_PROJS:
                    if not hasattr(attn_mod, p):
                        continue
                    old = getattr(attn_mod, p)
                    if not isinstance(old, nn.Linear):
                        continue
                    setattr(attn_mod, p, _transfer_hf_hook(old, LoRALinear(old, rank)))
                    mods[f"{prefix}.layers.{l}.self_attn.{p}.weight"] = getattr(attn_mod, p)
            conv_mod = getattr(layer, "conv", None)
            if conv_mod is not None:
                for p in ("in_proj", "out_proj"):
                    if not hasattr(conv_mod, p):
                        continue
                    old = getattr(conv_mod, p)
                    if not isinstance(old, nn.Linear):
                        continue
                    setattr(conv_mod, p, _transfer_hf_hook(old, LoRALinear(old, rank)))
                    mods[f"{prefix}.layers.{l}.conv.{p}.weight"] = getattr(conv_mod, p)
    if "norms" in groups:
        for l, layer in enumerate(layers):
            for nname in ("input_layernorm", "post_attention_layernorm", "operator_norm", "ffn_norm"):
                old = getattr(layer, nname, None)
                if old is None:
                    continue
                setattr(layer, nname, _transfer_hf_hook(old, MasterNorm(old)))
                mods[f"{prefix}.layers.{l}.{nname}.weight"] = getattr(layer, nname)
            for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
                hc = getattr(layer, hc_name, None)
                if hc is not None and hasattr(hc, "hc_norm"):
                    old = hc.hc_norm
                    hc.hc_norm = _transfer_hf_hook(old, MasterParamRouter(old))
                    mods[f"{prefix}.layers.{l}.{hc_name}.hc_norm.weight"] = hc.hc_norm
        for bn_name in ("norm", "embedding_norm"):
            old_n = getattr(bb, bn_name, None)
            if old_n is not None:
                setattr(bb, bn_name, _transfer_hf_hook(old_n, MasterNorm(old_n)))
                mods[f"{prefix}.{bn_name}.weight"] = getattr(bb, bn_name)
        hc_mix = getattr(bb, "hyper_connection_mixer", None)
        if hc_mix is not None and hasattr(hc_mix, "hc_norm"):
            old = hc_mix.hc_norm
            hc_mix.hc_norm = _transfer_hf_hook(old, MasterParamRouter(old))
            mods[f"{prefix}.hyper_connection_mixer.hc_norm.weight"] = hc_mix.hc_norm
    return mods


def trainable_params(mods):
    return [p for m in mods.values() for p in m.parameters() if p.requires_grad]


def snapshot(mods) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in trainable_params(mods)]


def restore(mods, state):
    with torch.no_grad():
        for p, s in zip(trainable_params(mods), state):
            p.copy_(s)


# ----------------------------------------------------------------------------- data + loss

def load_sequences(paths, max_len: int, limit: int | None = None) -> list[dict]:
    """[{id, ids, n_prompt}] from calibration jsonl(s): prompt + sample-0 output, truncated to max_len. Rows with no
    completion token left after truncation are dropped."""
    seqs = []
    for path in paths:
        for r in load_calibration(path)[:limit]:
            p, o = r["prompt_token_ids"], r["output_token_ids"][0]
            ids = (p + o)[:max_len]
            if len(ids) > len(p):
                seqs.append({"id": r.get("id"), "ids": ids, "n_prompt": len(p)})
    return seqs


def completion_span(seq) -> tuple[int, int]:
    return seq["n_prompt"] - 1, len(seq["ids"]) - 1    # position t predicts token t+1


def _real_weight(mod: nn.Module) -> torch.Tensor:
    """Return a module's weight on CPU even if accelerate offloaded it to CPU (leaving mod.weight on meta)."""
    w = mod.weight
    if w.device.type == "meta":
        hook = getattr(mod, "_hf_hook", None)
        if hook is not None and getattr(hook, "weights_map", None) is not None:
            return hook.weights_map["weight"].detach().cpu()
    return w.detach().cpu()


@torch.no_grad()
def teacher_targets(teacher, seqs) -> dict:
    """The teacher's final hidden states (final norm applied) on each sequence's completion positions, on CPU, plus
    its lm_head weight: everything seq_kl needs from the teacher."""
    bb = _backbone(teacher)
    dev = bb.embed_tokens.weight.device
    hidden = []
    for i, s in enumerate(seqs):
        lo, hi = completion_span(s)
        h = bb(input_ids=torch.tensor([s["ids"]], device=dev), use_cache=False).last_hidden_state
        hidden.append(h[0, lo:hi].cpu())
        if (i + 1) % 5 == 0:
            print(f"[heal] teacher pass {i + 1}/{len(seqs)}", flush=True)
    return {"ids": [s["ids"] for s in seqs], "hidden": hidden, "lm_head": _real_weight(teacher.lm_head)}


def seq_kl(student, target, seq, chunk: int = 1024, backward: bool = False) -> tuple[float, int]:
    """Sum over completion positions of KL(p_teacher || p_student) (T=1) and the number of positions.
    `target` = (teacher hidden [n, D], teacher lm_head weight), on the student's lm_head device.
    With backward=True, also accumulates grads of (sum KL / n) into the student's trainable params."""
    th, t_head = target
    bb = _backbone(student)
    ids = torch.tensor([seq["ids"]], device=bb.embed_tokens.weight.device)
    lo, hi = completion_span(seq)
    n = hi - lo
    assert th.shape[0] == n, (th.shape, n)
    with torch.set_grad_enabled(backward):
        sh = bb(input_ids=ids, use_cache=False).last_hidden_state[0, lo:hi]
    leaf = sh.detach().to(th.device).requires_grad_(backward)
    total = 0.0
    for a in range(0, n, chunk):
        with torch.no_grad():
            t_lp = F.log_softmax(F.linear(th[a:a + chunk], t_head).float(), -1)
        with torch.set_grad_enabled(backward):
            s_lp = F.log_softmax(student.lm_head(leaf[a:a + chunk]).float(), -1)
            kl = (t_lp.exp() * (t_lp - s_lp)).sum()
            if backward:
                (kl / n).backward()
        total += kl.item()
        del t_lp, s_lp, kl
    if backward:
        sh.backward(leaf.grad.to(sh.device))
    return total, n


def seq_ce(student, seq, chunk: int = 1024, backward: bool = False) -> tuple[float, int]:
    """Next-token cross-entropy on the completion positions (SFT baseline: needs no teacher model)."""
    bb = _backbone(student)
    ids = torch.tensor([seq["ids"]], device=bb.embed_tokens.weight.device)
    lo, hi = completion_span(seq)
    n = hi - lo
    odev = student.lm_head.weight.device
    tgt_ids = torch.tensor(seq["ids"][lo + 1:hi + 1], dtype=torch.long, device=odev)
    with torch.set_grad_enabled(backward):
        sh = bb(input_ids=ids, use_cache=False).last_hidden_state[0, lo:hi]
    leaf = sh.detach().to(odev).requires_grad_(backward)
    total = 0.0
    for a in range(0, n, chunk):
        with torch.set_grad_enabled(backward):
            logits = student.lm_head(leaf[a:a + chunk]).float()
            ce = F.cross_entropy(logits, tgt_ids[a:a + chunk], reduction="sum")
            if backward:
                (ce / n).backward()
        total += ce.item()
        del logits, ce
    if backward:
        sh.backward(leaf.grad.to(sh.device))
    return total, n


def evaluate(student, targets, seqs, chunk, loss_mode: str = "kl") -> float:
    """Token-weighted mean KL (or CE) over `seqs` (nan if empty)."""
    if not seqs:
        return float("nan")
    was = student.training
    student.eval()
    tot = cnt = 0
    for s in seqs:
        k, n = seq_ce(student, s, chunk) if loss_mode == "ce" else seq_kl(student, targets(s), s, chunk)
        tot, cnt = tot + k, cnt + n
    student.train(was)
    return tot / cnt


@torch.no_grad()
def router_stats(student, seqs, prev_topk: dict[int, list[torch.Tensor]] | None = None) -> tuple[dict, dict]:
    """Measure routing entropy, expert load balance, dead experts, and (if prev_topk given) top-k agreement on `seqs`."""
    was = student.training
    student.eval()
    bb = _backbone(student)
    tc = _text_config(student.config)
    layers = _find_moe_layers(student)
    m = _num_experts(tc)
    top_k = tc.num_experts_per_tok
    dev = bb.embed_tokens.weight.device
    ent_sum = {l: 0.0 for l in layers}
    tok_cnt = {l: 0 for l in layers}
    counts = {l: torch.zeros(m, dtype=torch.long) for l in layers}
    topks: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    cur_span = [0, 0]

    def _flat2d(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(-1, t.shape[-1])

    def hook(l):
        def _fn(mod, inp, out):
            lo, hi = cur_span
            if isinstance(out, tuple):
                if len(out) == 3:
                    # Qwen4MoeTextTopKRouter / tf5 TopKRouter: (router_logits, routing_weights, selected_experts)
                    idx = _flat2d(out[2])[lo:hi].detach().cpu()
                    w = _flat2d(out[1])[lo:hi].detach().float()
                elif not out[0].is_floating_point():
                    # DeepseekV2/V3: (topk_indices, topk_weights)
                    idx = _flat2d(out[0])[lo:hi].detach().cpu()
                    w = _flat2d(out[1])[lo:hi].detach().float()
                else:
                    # GptOss: (router_scores [T, E], router_indices [T, k]) or Lfm2Moe: (routing_weights, selected_experts)
                    idx = _flat2d(out[1])[lo:hi].detach().cpu()
                    w0 = _flat2d(out[0])[lo:hi].detach().float()
                    w = w0.gather(-1, idx.to(w0.device)) if w0.shape[-1] != idx.shape[-1] else w0
                probs = w / (w.sum(-1, keepdim=True) + 1e-12)
                ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(-1)
                ent_sum[l] += float(ent.sum().item())
                tok_cnt[l] += int(idx.shape[0])
                counts[l].index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), dtype=torch.long))
                topks[l].append(idx)
                return
            logits = _flat2d(out)[lo:hi].float()
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(-1)
            ent_sum[l] += float(ent.sum().item())
            tok_cnt[l] += int(logits.shape[0])
            idx = torch.topk(probs, top_k, dim=-1).indices.cpu()
            counts[l].index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), dtype=torch.long))
            topks[l].append(idx)
        return _fn

    handles = []
    for l in layers:
        _, moe = _get_moe_block(bb.layers[l])
        handles.append(getattr(moe, _router_attr(moe)).register_forward_hook(hook(l)))
    try:
        for s in seqs:
            cur_span[0], cur_span[1] = completion_span(s)
            bb(input_ids=torch.tensor([s["ids"]], device=dev), use_cache=False)
    finally:
        for h in handles:
            h.remove()
        student.train(was)

    max_ent = math.log(max(m, 2))
    ents = [ent_sum[l] / max(tok_cnt[l], 1) / max_ent for l in layers]
    max_ratios = [float(counts[l].max().item()) / max(tok_cnt[l] * top_k / m, 1e-9) for l in layers]
    dead_fracs = [float((counts[l] == 0).float().mean().item()) for l in layers]
    out = {
        "mean_norm_entropy": float(sum(ents) / len(ents)),
        "mean_max_load_ratio": float(sum(max_ratios) / len(max_ratios)),
        "dead_expert_frac": float(sum(dead_fracs) / len(dead_fracs)),
    }
    if prev_topk is not None:
        agrees = []
        for l in layers:
            a = torch.cat(prev_topk[l], dim=0)
            b = torch.cat(topks[l], dim=0)
            # fraction of top-k expert sets shared per token
            match = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean().item()
            agrees.append(float(match))
        out["topk_overlap_before_after"] = float(sum(agrees) / len(agrees))
    return out, topks


# ----------------------------------------------------------------------------- saving

def save_checkpoint(student_dir, out, changed: dict[str, torch.Tensor]) -> list[str]:
    """Copy `student_dir` to `out`, replacing the tensors in `changed` ({key: tensor}, cast to the stored dtype).
    Shards in which nothing differs are copied byte-for-byte. Returns the keys that actually changed."""
    src, out = resolve(str(student_dir)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    idx = src / "model.safetensors.index.json"
    if idx.exists():
        wmap = json.load(open(idx))["weight_map"]
        shards = sorted(set(wmap.values()))
        disk_keys = set(wmap.keys())
    else:
        shards = ["model.safetensors"]
        with safe_open(src / shards[0], framework="pt") as f:
            disk_keys = set(f.keys())

    # Remap in-memory keys to on-disk checkpoint keys when transformers 5.x fuses 2D experts into 3D
    # (MiniCPM5, LFM2.5) or renames MiniCPM5 q_proj -> q_gate_proj.
    resolved: dict[str, torch.Tensor] = {}
    for k, t in changed.items():
        if k in disk_keys:
            resolved[k] = t
            continue
        if k.endswith(".self_attn.q_gate_proj.weight"):
            alt = k[:-len(".self_attn.q_gate_proj.weight")] + ".self_attn.q_proj.weight"
            if alt in disk_keys:
                resolved[alt] = t
                continue
        if k.endswith(".experts.gate_up_proj"):
            base = k[:-len(".gate_up_proj")]
            if f"{base}.0.gate_proj.weight" in disk_keys:
                gp, up = "gate_proj", "up_proj"
            elif f"{base}.0.w1.weight" in disk_keys:
                gp, up = "w1", "w3"
            else:
                gp = up = None
            if gp is not None:
                mid = t.shape[1] // 2
                for j in range(t.shape[0]):
                    resolved[f"{base}.{j}.{gp}.weight"] = t[j, :mid].contiguous()
                    resolved[f"{base}.{j}.{up}.weight"] = t[j, mid:].contiguous()
                continue
        if k.endswith(".experts.down_proj"):
            base = k[:-len(".down_proj")]
            if f"{base}.0.down_proj.weight" in disk_keys:
                dp = "down_proj"
            elif f"{base}.0.w2.weight" in disk_keys:
                dp = "w2"
            else:
                dp = None
            if dp is not None:
                for j in range(t.shape[0]):
                    resolved[f"{base}.{j}.{dp}.weight"] = t[j].contiguous()
                continue
        resolved[k] = t
    changed = resolved

    diff, seen = [], set()
    for shard in shards:
        with safe_open(src / shard, framework="pt") as f:
            keys = [k for k in f.keys() if k in changed]
            new = {}
            for k in keys:
                old = f.get_tensor(k)
                t = changed[k].detach().to(device="cpu", dtype=old.dtype)
                assert t.shape == old.shape, (k, t.shape, old.shape)
                seen.add(k)
                if not torch.equal(t, old):
                    new[k] = t.contiguous()
            if new:
                tensors = {k: new.get(k, f.get_tensor(k)) for k in f.keys()}
                meta = f.metadata() or {"format": "pt"}
        if new:
            save_file(tensors, out / shard, metadata=meta)
            diff += list(new)
            del tensors
        else:
            try:    # same filesystem (e.g. both in /dev/shm): no second copy of a 100+ GB checkpoint
                os.link(src / shard, out / shard)
            except OSError:
                shutil.copy(src / shard, out / shard)
    missing = set(changed) - seen
    assert not missing, f"trained tensors not in student checkpoint: {sorted(missing)[:5]}"
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy(f, out / f.name)
        elif f.is_dir() and f.name == "tokenizer-compat":
            shutil.copytree(f, out / f.name, dirs_exist_ok=True)
    return diff


def merged_tensors(mods) -> dict[str, torch.Tensor]:
    out = {}
    for k, m in mods.items():
        out[k] = m.merged()
        if isinstance(m, MasterParamRouter) and m.bias is not None and k.endswith(".weight"):
            out[k[:-len(".weight")] + ".bias"] = m.merged_bias()
    return out


# ----------------------------------------------------------------------------- main

def heal(args) -> dict:
    groups = [g.strip() for g in args.train.split(",") if g.strip()]
    assert groups and set(groups) <= set(GROUPS), f"--train must be a comma list of {GROUPS}"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    student_dir = resolve(args.student)
    qmeta = json.load(open(student_dir / "easyep_quant.json")) if (student_dir / "easyep_quant.json").exists() else None
    keep_map = json.load(open(student_dir / "easyep_keep.json")) if (student_dir / "easyep_keep.json").exists() else None
    quantized = qmeta is not None
    if quantized and "experts" in groups:
        print("[heal] WARNING: merging expert LoRA into a fake-quantized student moves its experts off the "
              "quantization grid; the saved experts are bf16, not b-bit (re-quantize afterwards; not implemented)",
              flush=True)

    seqs = load_sequences(args.calib, args.max_len, args.limit)
    order = list(range(len(seqs)))
    random.Random(args.seed).shuffle(order)
    n_val = min(len(seqs) - 1, max(1, round(args.val_frac * len(seqs)))) if args.val_frac > 0 else 0
    val = [seqs[i] for i in order[:n_val]]
    train = [seqs[i] for i in order[n_val:]]
    train_eval = train[: args.train_eval_n]
    assert train, "no training sequences"
    print(f"[heal] {len(train)} train / {len(val)} val sequences, "
          f"{sum(len(s['ids']) - s['n_prompt'] for s in train)} train completion tokens", flush=True)

    load = dict(torch_dtype=dtype, attn_implementation=args.attn, device_map=device)
    loss_mode = args.loss
    tgt = None
    if loss_mode == "kl":
        cache = Path(args.teacher_cache) if args.teacher_cache else None
        if cache and cache.exists():
            tgt = torch.load(cache, map_location="cpu")
            print(f"[heal] teacher targets from {cache}", flush=True)
        else:
            assert args.teacher, "--teacher is required for --loss kl (unless --teacher-cache exists)"
            teacher = _load_model(args.teacher, **{**load, "device_map": args.teacher_device or device})
            teacher.eval().requires_grad_(False)
            tgt = teacher_targets(teacher, seqs)
            del teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[heal] teacher pass done in {time.time() - t0:.0f}s (teacher freed)", flush=True)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(f"{cache.name}.tmp{os.getpid()}")
                torch.save(tgt, tmp)
                os.replace(tmp, cache)    # atomic: a concurrent heal job never reads a half-written cache
        assert tgt["ids"] == [s["ids"] for s in seqs], "teacher cache was built from different sequences / --max-len"

    student = _load_model(str(student_dir), **load)
    student.config.use_cache = False
    tc = _text_config(student.config)
    tc.use_cache = False
    targets = None
    if loss_mode == "kl":
        assert tgt["lm_head"].shape == student.lm_head.weight.shape
        odev = student.lm_head.weight.device
        t_head = tgt["lm_head"].to(odev, student.lm_head.weight.dtype)
        t_hidden = {id(s): h for s, h in zip(seqs, tgt["hidden"])}
        targets = lambda s: (t_hidden[id(s)].to(odev, non_blocking=True), t_head)  # noqa: E731
    _, layer0 = _get_moe_block(_backbone(student).layers[_find_moe_layers(student)[0]])
    # accelerate's device_map="auto" wraps .forward via _hf_hook (saving stock method in _old_forward);
    # only reject easyep.score's non-differentiable MoE forward patch.
    raw_fwd = getattr(layer0, "_old_forward", layer0.forward)
    assert getattr(raw_fwd, "__func__", raw_fwd) is type(layer0).forward, \
        "MoE forward is patched; healing needs the stock (differentiable) one"
    r0 = getattr(layer0, _router_attr(layer0))
    print(f"[heal] student: {_num_experts(tc)} experts/layer, top-{tc.num_experts_per_tok}, "
          f"norm_topk_prob={getattr(layer0, 'norm_topk_prob', getattr(r0, 'norm_topk_prob', True))} "
          f"(config: {getattr(tc, 'norm_topk_prob', True)}); "
          f"loss={loss_mode}; loaded in {time.time() - t0:.0f}s", flush=True)

    mods = add_trainable(student, groups, args.lora_rank, qmeta=qmeta, keep_map=keep_map)
    params = trainable_params(mods)
    n_params = sum(p.numel() for p in params)
    print(f"[heal] training {groups}: {len(mods)} tensors, {n_params / 1e6:.2f}M params", flush=True)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()

    diag_seqs = val or train_eval[:4]
    router_before = router_w0 = topk0 = None
    if "router" in groups and diag_seqs:
        router_w0 = {k: m.weight.detach().cpu().clone() for k, m in mods.items()
                     if k.endswith(".gate.weight") or k.endswith(".router.weight")}
        router_before, topk0 = router_stats(student, diag_seqs)

    t1 = time.time()
    hist = []
    metric = "KL" if loss_mode == "kl" else "CE"
    eval_loss = lambda s: evaluate(student, targets, s, args.chunk, loss_mode)  # noqa: E731
    train0, val0 = eval_loss(train_eval), eval_loss(val)
    print(f"[heal] before: train {metric} {train0:.4f}  val {metric} {val0:.4f}", flush=True)
    best_val, best_step, best_state = val0, 0, snapshot(mods) if val else None
    hist.append({"step": 0, "val_kl": val0})

    if args.steps > 0:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
        warm = min(args.warmup, args.steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
        run, run_n = 0.0, 0
        for step in range(1, args.steps + 1):
            if (step - 1) % len(train) == 0:
                random.shuffle(train)
            s = train[(step - 1) % len(train)]
            opt.zero_grad(set_to_none=True)
            k, n = (seq_ce(student, s, args.chunk, backward=True) if loss_mode == "ce"
                    else seq_kl(student, targets(s), s, args.chunk, backward=True))
            gn = torch.nn.utils.clip_grad_norm_(params, args.clip).item()
            opt.step()
            sched.step()
            run, run_n = run + k, run_n + n
            if step % args.log_every == 0:
                print(f"[heal] step {step}/{args.steps} train {metric} {run / run_n:.4f} grad_norm {gn:.3g} "
                      f"lr {sched.get_last_lr()[0]:.2e} elapsed {time.time() - t1:.0f}s", flush=True)
                hist.append({"step": step, "train_kl_running": run / run_n})
                run, run_n = 0.0, 0
            if val and (step % args.eval_every == 0 or step == args.steps):
                v = eval_loss(val)
                hist.append({"step": step, "val_kl": v})
                print(f"[heal] step {step} val {metric} {v:.4f} (best {min(v, best_val):.4f})", flush=True)
                if v < best_val:
                    best_val, best_step, best_state = v, step, snapshot(mods)
        if val:
            restore(mods, best_state)
        else:
            best_step = args.steps
    t_train = time.time() - t1
    train1 = eval_loss(train_eval) if args.steps > 0 else train0
    val1 = best_val if val else val0
    print(f"[heal] after (step {best_step}): train {metric} {train1:.4f}  val {metric} {val1:.4f}", flush=True)

    router_diag = None
    if router_before is not None:
        router_after, _ = router_stats(student, diag_seqs, prev_topk=topk0)
        rel_deltas = [float((mods[k].weight.detach().cpu() - w0).norm().item() / max(w0.norm().item(), 1e-12))
                      for k, w0 in router_w0.items()]
        router_diag = {
            "before": router_before,
            "after": router_after,
            "mean_weight_rel_delta": float(sum(rel_deltas) / len(rel_deltas)),
            "max_weight_rel_delta": float(max(rel_deltas)),
        }
        print(f"[heal] router diag: ent {router_before['mean_norm_entropy']:.3f}->{router_after['mean_norm_entropy']:.3f} "
              f"max_load {router_before['mean_max_load_ratio']:.2f}->{router_after['mean_max_load_ratio']:.2f} "
              f"topk_overlap {router_after['topk_overlap_before_after']:.3f} "
              f"dW/W {router_diag['mean_weight_rel_delta']:.4f}", flush=True)

    t2 = time.time()
    changed = save_checkpoint(student_dir, args.out, merged_tensors(mods))
    summary = {"args": vars(args), "loss": loss_mode, "groups": groups, "n_params": n_params, "n_train": len(train),
               "n_val": len(val), "n_train_eval": len(train_eval),
               "train_kl_before": train0, "train_kl_after": train1, "val_kl_before": val0, "val_kl_after": val1,
               "train_loss_before": train0, "train_loss_after": train1, "val_loss_before": val0, "val_loss_after": val1,
               "best_step": best_step, "steps": args.steps, "n_changed_tensors": len(changed),
               "quantized_student": quantized, "experts_off_quant_grid": quantized and "experts" in groups,
               "router_diag": router_diag, "history": hist,
               "time_s": {"load": t1 - t0, "train": t_train, "save": time.time() - t2, "total": time.time() - t0}}
    clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v  # noqa: E731
    summary = {k: clean(v) for k, v in summary.items()}
    json.dump(summary, open(Path(args.out) / "easyep_heal.json", "w"), indent=1)
    print(f"[heal] wrote {args.out} ({len(changed)} tensors changed)", flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="compressed checkpoint dir (easyep.prune / easyep.quant)")
    ap.add_argument("--teacher", default=None, help="full model (HF id or dir; not needed for --loss ce)")
    ap.add_argument("--calib", nargs="+", required=True, help="calibration jsonl(s) with prompt/output token ids")
    ap.add_argument("--loss", default="kl", choices=["kl", "ce"],
                    help="kl = KL(teacher||student) distillation; ce = next-token cross-entropy SFT (no teacher)")
    ap.add_argument("--train", default="router", help="comma list of: router, attn, experts, scales, norms")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--weight-decay", type=float, default=0.0, help="keep 0: decay would shrink router logits")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None, help="use the first N rows of each calibration file")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--train-eval-n", type=int, default=32, help="train sequences for the before/after train KL")
    ap.add_argument("--chunk", type=int, default=1024, help="positions per lm_head/KL chunk")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="student device; 'auto' shards over all visible GPUs")
    ap.add_argument("--teacher-device", default=None,
                    help="teacher device for the up-front teacher pass (default: --device; 'auto' shards it)")
    ap.add_argument("--teacher-cache", default=None,
                    help="file with the teacher's hidden states + lm_head; built if missing, reused if present")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default="sdpa", help="attn_implementation")
    ap.add_argument("--out", required=True)
    return heal(ap.parse_args(argv))


if __name__ == "__main__":
    main()
