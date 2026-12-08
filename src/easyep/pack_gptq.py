"""Pack a pruned (and optionally GPTQ + router-healed) MoE checkpoint into real
4-bit asymmetric group-128 packed safetensors compatible with vLLM's MoeWNA16
kernels (quant_method="awq", zero_point=True, bits=4, group_size=128).

All non-expert weights (embeddings, attention, norms, routers, lm_head) stay
verbatim in bf16; only routed expert linear weights (gate_proj, up_proj,
down_proj / w1, w3, w2) are packed into int32 qweight + int32 qzeros + fp16 scales.

Usage:
    python -m easyep.pack_gptq --in /dev/shm/ckpt_fake4 --out /dev/shm/ckpt_packed4
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Exact inverse of vLLM MoeWNA16Method's reverse_awq_pack_order = [0, 4, 1, 5, 2, 6, 3, 7]
AWQ_PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]

_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.\d+\.(?:mlp|block_sparse_moe)\.experts\.\d+\.(?:gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"
)


def quantize_asym_int4(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight to asymmetric 4-bit group-128: W_hat = (q - zp) * scale.

    Returns:
        q:     uint8 [N, K] in 0..15
        zp:    uint8 [N, K // group_size] in 0..15
        scale: float16 [N, K // group_size]
    """
    assert w.ndim == 2, f"expected 2D weight, got {w.shape}"
    n, k = w.shape
    assert k % group_size == 0, f"in_features {k} not divisible by group_size {group_size}"
    wf = w.float().view(n, k // group_size, group_size)
    lo = wf.amin(dim=-1).clamp(max=0.0)
    hi = wf.amax(dim=-1).clamp(min=0.0)
    scale_f = ((hi - lo) / 15.0).clamp(min=1e-8)
    scale = scale_f.to(torch.float16)
    scale_eff = scale.float().clamp(min=1e-8)
    zp = torch.round(-lo / scale_eff).clamp(0, 15).to(torch.uint8)
    q = torch.round(wf / scale_eff.unsqueeze(-1) + zp.float().unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    return q.view(n, k), zp, scale


def pack_awq_int32(u: torch.Tensor) -> torch.Tensor:
    """Pack uint4 values [A, B] (B % 8 == 0) into AWQ int32 [A, B // 8]."""
    assert u.ndim == 2 and u.shape[1] % 8 == 0
    a, b = u.shape
    u_ord = u.view(a, b // 8, 8)[..., AWQ_PACK_ORDER].to(torch.int32)
    packed = torch.zeros((a, b // 8), dtype=torch.int32, device=u.device)
    for i in range(8):
        packed |= (u_ord[..., i] & 0xF) << (4 * i)
    return packed


def pack_expert_linear_awq4(
    w: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [out_features, in_features] weight into AWQ-format (qweight, qzeros, scales).

    Shapes match vLLM MoeWNA16Method:
        qweight: int32 [K, N // 8]
        qzeros:  int32 [K // group_size, N // 8]
        scales:  fp16  [K // group_size, N]
    """
    q, zp, scale = quantize_asym_int4(w, group_size=group_size)
    qweight = pack_awq_int32(q.T.contiguous())
    qzeros = pack_awq_int32(zp.T.contiguous())
    scales = scale.T.contiguous().to(torch.float16)
    return qweight, qzeros, scales


def pack_checkpoint(in_dir: Path, out_dir: Path, group_size: int = 128) -> dict:
    """Convert an HF MoE checkpoint into a real 4-bit AWQ/MoeWNA16 packed checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy config/tokenizer/non-safetensors files
    for p in in_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, out_dir / p.name)

    idx_path = in_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        shards = sorted(set(idx["weight_map"].values()))
    else:
        shards = [p.name for p in sorted(in_dir.glob("*.safetensors"))]

    weight_map: dict[str, str] = {}
    total_bytes = 0
    n_packed = 0
    n_skipped = 0
    max_recon_err = 0.0

    for shard_name in shards:
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(in_dir / shard_name), framework="pt", device="cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if _EXPERT_WEIGHT_RE.match(name):
                    qw, qz, sc = pack_expert_linear_awq4(t, group_size=group_size)
                    base = name[: -len(".weight")]
                    out_tensors[f"{base}.qweight"] = qw
                    out_tensors[f"{base}.qzeros"] = qz
                    out_tensors[f"{base}.scales"] = sc
                    n_packed += 1
                    # Track reconstruction diff vs input (should be ~0 if input is already 4-bit fake-quant)
                    if n_packed <= 12:
                        q, zp, scale = quantize_asym_int4(t, group_size=group_size)
                        recon = (q.view(t.shape[0], -1, group_size).float() - zp.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)
                        err = float((recon.view_as(t) - t.float()).abs().max())
                        max_recon_err = max(max_recon_err, err)
                else:
                    out_tensors[name] = t
                    n_skipped += 1

        save_file(out_tensors, str(out_dir / shard_name))
        for k, v in out_tensors.items():
            weight_map[k] = shard_name
            total_bytes += v.numel() * v.element_size()

    if idx_path.exists() or len(shards) > 1:
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2)
        )

    # Update config.json with MoeWNA16-compatible quantization_config
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["quantization_config"] = {
        "quant_method": "awq",
        "bits": 4,
        "group_size": group_size,
        "zero_point": True,
        "version": "gemm",
        "modules_to_not_convert": [
            "self_attn",
            "mlp.gate",
            "block_sparse_moe.gate",
            "shared_expert",
            "lm_head",
        ],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2))

    disk_bytes = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
    meta = {
        "format": "awq_moe_wna16_int4",
        "bits": 4,
        "group_size": group_size,
        "packed_expert_tensors": n_packed,
        "unquantized_tensors": n_skipped,
        "tensor_gb": round(total_bytes / 1e9, 4),
        "safetensors_disk_gb": round(disk_bytes / 1e9, 4),
        "max_recon_err_sample": round(max_recon_err, 6),
    }
    (out_dir / "easyep_pack.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--group-size", type=int, default=128)
    args = ap.parse_args()
    meta = pack_checkpoint(Path(args.in_dir), Path(args.out_dir), group_size=args.group_size)
    print(f"[pack_gptq] packed {meta['packed_expert_tensors']} expert tensors -> "
          f"{meta['safetensors_disk_gb']:.2f} GB on disk (max_recon_err={meta['max_recon_err_sample']})")


if __name__ == "__main__":
    main()
