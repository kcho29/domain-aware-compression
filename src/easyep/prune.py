"""Write a physically pruned checkpoint by safetensors surgery (no model load, low memory).

For each MoE layer l with keep-set K_l (|K_l| = M for all l):
  * router:  model.layers.l.mlp.gate.weight  [N, D]  ->  rows K_l  [M, D]
  * experts: model.layers.l.mlp.experts.{K_l[j]}.*   ->  model.layers.l.mlp.experts.{j}.*
  * config.num_experts = M; top-k unchanged.

For Qwen3 (softmax over all experts -> top-k -> renormalise over top-k) this is exactly equivalent to
masking the dropped experts' router logits with -inf, so the pruned model routes each token to the k
best *surviving* experts. Because it is a real checkpoint, vLLM serves it natively and throughput gains
are real (paper Sec. 5.3.5).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT_RE = re.compile(
    r"^(model\.(?:language_model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\.experts\.)(\d+)(\..+)$"
)
EXPERT_3D_RE = re.compile(
    r"^(model\.(?:language_model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\.experts\.)"
    r"((?:gate_up_proj|down_proj)(?:_bias|_blocks|_scales)?)$"
)
GATE_RE = re.compile(
    r"^model\.(?:language_model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\."
    r"(?:(?:gate|router)\.(weight|bias|e_score_correction_bias)|expert_bias)$"
)
MTP_RE = re.compile(r"^mtp\.")

_MXFP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant_mxfp4(blocks: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize MXFP4 packed MoE weights (blocks [..., O, G, 16] uint8, scales [..., O, G] uint8 E8M0)
    to [..., I, O] in `dtype` (bit-exact match to transformers.integrations.mxfp4.convert_moe_packed_tensors)."""
    exp = scales.to(torch.int32) - 127
    assert blocks.shape[:-1] == scales.shape, (blocks.shape, scales.shape)
    lut = torch.tensor(_MXFP4_LUT, dtype=dtype, device=blocks.device)
    *prefix, g, b = blocks.shape
    rows = g
    for s in prefix:
        rows *= s
    blk = blocks.reshape(rows, b)
    out = torch.empty(rows, b * 2, dtype=dtype, device=blocks.device)
    out[:, 0::2] = lut[(blk & 0x0F).to(torch.long)]
    out[:, 1::2] = lut[(blk >> 4).to(torch.long)]
    torch.ldexp(out, exp.reshape(rows, 1), out=out)
    out = out.reshape(*prefix, g * b * 2)
    return out.transpose(-2, -1).contiguous()


def resolve(model: str) -> Path:
    p = Path(model)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        model,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.jinja", "tokenizer-compat/*"],
    ))


def prune_checkpoint(src: str | Path, keep: dict[int, list[int]] | None, out: str | Path, shard_gb: float = 5.0,
                     expert_fn=None):
    """keep=None keeps every expert. expert_fn(layer, orig_expert, name, tensor) -> tensor, if given, transforms each
    kept expert tensor before it is written (used by easyep.quant for fake quantization)."""
    src, out = resolve(str(src)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep = keep or {}
    sizes = {len(v) for v in keep.values()}
    assert len(sizes) <= 1, "fixed per-layer ratio required (same M in every layer)"
    cfg_src = json.load(open(src / "config.json"))
    tc = cfg_src.get("text_config") or cfg_src
    m = sizes.pop() if sizes else int(tc.get("num_experts") or tc.get("num_local_experts") or tc["n_routed_experts"])
    remap = {l: {old: new for new, old in enumerate(sorted(ks))} for l, ks in keep.items()}
    rows = {l: sorted(ks) for l, ks in keep.items()}

    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        src_weight_map = json.load(open(idx_path))["weight_map"]
        shards = sorted(set(src_weight_map.values()))
    else:
        src_weight_map = None
        shards = (
            ["model.safetensors"]
            if (src / "model.safetensors").exists()
            else sorted(p.name for p in src.glob("*.safetensors"))
        )

    # Router weights go to their own (last, tiny) shard, so easyep.heal rewrites only that shard and hard-links the rest.
    weight_map, buf, buf_bytes, n_out, gates = {}, {}, 0, 0, {}
    saw_mxfp4 = False

    def flush():
        nonlocal buf, buf_bytes, n_out
        if not buf:
            return
        n_out += 1
        name = f"model-{n_out:05d}.safetensors"
        save_file(buf, out / name, metadata={"format": "pt"})
        weight_map.update({k: name for k in buf})
        buf, buf_bytes = {}, 0

    for shard in shards:
        with safe_open(src / shard, framework="pt") as f:
            shard_keys = set(f.keys())
            for k in f.keys():
                if rows and MTP_RE.match(k):
                    continue
                me, m3, mg = EXPERT_RE.match(k), EXPERT_3D_RE.match(k), GATE_RE.match(k)
                if me:
                    l, e = int(me.group(2)), int(me.group(3))
                    if l in remap:
                        if e not in remap[l]:
                            continue
                        k_new = f"{me.group(1)}{remap[l][e]}{me.group(4)}"
                    else:
                        k_new = k
                    t = f.get_tensor(k)
                    if expert_fn is not None:
                        t = expert_fn(l, e, me.group(4), t)
                elif m3:
                    l, proj = int(m3.group(2)), m3.group(3)
                    if proj.endswith("_scales") and expert_fn is not None:
                        saw_mxfp4 = True
                        continue
                    t = f.get_tensor(k)
                    kept_ids = rows[l] if l in rows else list(range(t.shape[0]))
                    if proj.endswith("_bias"):
                        if l in rows:
                            t = t[kept_ids].contiguous()
                        k_new = k
                    elif proj.endswith("_blocks"):
                        if expert_fn is not None:
                            saw_mxfp4 = True
                            base_proj = proj[:-len("_blocks")]
                            scales_k = f"{m3.group(1)}{base_proj}_scales"
                            if scales_k in shard_keys:
                                scales_t = f.get_tensor(scales_k)
                            elif src_weight_map is not None and scales_k in src_weight_map:
                                with safe_open(src / src_weight_map[scales_k], framework="pt") as sf:
                                    scales_t = sf.get_tensor(scales_k)
                            else:
                                raise KeyError(f"Missing MXFP4 scales tensor {scales_k} for {k}")
                            if l in rows:
                                t = t[kept_ids]
                                scales_t = scales_t[kept_ids]
                            t_bf16 = _dequant_mxfp4(t, scales_t, dtype=torch.bfloat16)
                            t = torch.stack(
                                [expert_fn(l, orig_e, f".{base_proj}", t_bf16[j]) for j, orig_e in enumerate(kept_ids)],
                                dim=0,
                            ).contiguous()
                            k_new = f"{m3.group(1)}{base_proj}"
                        else:
                            if l in rows:
                                t = t[kept_ids].contiguous()
                            k_new = k
                    elif proj.endswith("_scales"):
                        if l in rows:
                            t = t[kept_ids].contiguous()
                        k_new = k
                    else:
                        if expert_fn is not None:
                            t = torch.stack([expert_fn(l, e, f".{proj}", t[e]) for e in kept_ids], dim=0).contiguous()
                        elif l in rows:
                            t = t[kept_ids].contiguous()
                        k_new = k
                elif mg:
                    t = f.get_tensor(k)
                    gates[k] = t[rows[int(mg.group(1))]].contiguous() if int(mg.group(1)) in rows else t
                    continue
                else:
                    k_new, t = k, f.get_tensor(k)
                buf[k_new] = t
                buf_bytes += t.numel() * t.element_size()
                if buf_bytes > shard_gb * 1e9:
                    flush()
    flush()
    buf = gates
    flush()
    # rename to the standard -of-N scheme
    total = n_out
    final_map = {}
    for i in range(1, total + 1):
        old, new = f"model-{i:05d}.safetensors", f"model-{i:05d}-of-{total:05d}.safetensors"
        (out / old).rename(out / new)
    for k, v in weight_map.items():
        i = int(v.split("-")[1].split(".")[0])
        final_map[k] = f"model-{i:05d}-of-{total:05d}.safetensors"
    json.dump({"metadata": {}, "weight_map": final_map}, open(out / "model.safetensors.index.json", "w"), indent=1)

    cfg = json.load(open(src / "config.json"))
    target_cfg = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg
    if target_cfg.get("num_experts") is not None:
        target_cfg["num_experts"] = m
    elif target_cfg.get("num_local_experts") is not None:
        target_cfg["num_local_experts"] = m
    elif target_cfg.get("n_routed_experts") is not None:
        target_cfg["n_routed_experts"] = m
    else:
        target_cfg["num_experts"] = m
    if expert_fn is not None and (
        saw_mxfp4
        or (isinstance(cfg.get("quantization_config"), dict) and cfg["quantization_config"].get("quant_method") == "mxfp4")
    ):
        cfg.pop("quantization_config", None)
        target_cfg.pop("quantization_config", None)
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    for f in src.iterdir():
        if (f.is_file() and f.suffix in {".json", ".txt", ".model", ".jinja", ".py"}
                and f.name not in {"config.json", "model.safetensors.index.json"}):
            shutil.copy(f, out / f.name)
        elif f.is_dir() and f.name == "tokenizer-compat":
            shutil.copytree(f, out / f.name, dirs_exist_ok=True)
    if rows:
        json.dump({str(l): rows[l] for l in rows}, open(out / "easyep_keep.json", "w"))
    print(f"[prune] wrote {out} with {m} experts/layer")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep", required=True, help="json from easyep.select")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sel = json.load(open(args.keep))
    prune_checkpoint(args.model, {int(l): v for l, v in sel["keep"].items()}, args.out)


if __name__ == "__main__":
    main()
