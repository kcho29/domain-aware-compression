"""Tests for Qwen4-35B-A3B (`qwen4_moe`) support.

Analytic memory tests run in every environment (transformers 4.x and 5.x).
Full end-to-end model tests run automatically when `transformers>=5.26` with
`Qwen4MoeForConditionalGeneration` is installed (e.g. Oscar's `venv-hf`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from easyep import prune, quant, score, select

try:
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    HAS_QWEN4 = True
except ImportError:
    HAS_QWEN4 = False


QWEN4_REAL_CFG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "hc_count": 4,
        "hc_lowrank": 256,
        "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4,
        "ple_layer_ids": [2],
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "vocab_size": 248320,
        "tie_word_embeddings": False,
        "output_gate_type": "sigmoid",
    },
}


def test_qwen4_model_bytes():
    full_gb = quant.model_bytes(cfg=QWEN4_REAL_CFG) / 1e9
    assert abs(full_gb - 70.075) < 0.05, full_gb

    k128 = {l: list(range(128)) for l in range(40)}
    k96 = {l: list(range(96)) for l in range(40)}
    k128_bf16 = quant.model_bytes(keep=k128, cfg=QWEN4_REAL_CFG) / 1e9
    k128_q3 = quant.model_bytes(quant.uniform_alloc(3, 40, 256), k128, cfg=QWEN4_REAL_CFG) / 1e9
    k96_q3 = quant.model_bytes(quant.uniform_alloc(3, 40, 256), k96, cfg=QWEN4_REAL_CFG) / 1e9

    assert abs(k128_bf16 - 37.863) < 0.05, k128_bf16
    assert abs(k128_q3 - 11.989) < 0.05, k128_q3
    assert abs(k96_q3 - 10.405) < 0.05, k96_q3


def _tiny_qwen4(tmp_path: Path):
    torch.manual_seed(0)
    cfg = Qwen4MoeConfig(
        text_config={
            "vocab_size": 97,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5, "rope_type": "default"},
            "hc_count": 4,
            "hc_lowrank": 16,
            "ple_layer_ids": [1],
            "ple_embed_dim": 32,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 64,
            "make_ngram_vocab_size_divisible_by": 16,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "norm_topk_prob": True,
            "output_gate_type": "sigmoid",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": False,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
        tie_word_embeddings=False,
    )
    m = Qwen4MoeForConditionalGeneration(cfg).eval()
    # Sharpen routing and outputs so pruning & healing produce a measurable KL signal.
    with torch.no_grad():
        m.lm_head.weight.mul_(20.0)
        for layer in m.model.language_model.layers:
            layer.mlp.gate.weight.mul_(20.0)
            layer.mlp.experts.down_proj.mul_(10.0)
    src = tmp_path / "q4_src"
    src.mkdir(parents=True, exist_ok=True)
    # Save directly in Qwen/Qwen4-35B-A3B's real 3D fused safetensors format (transformers 5.x save_pretrained
    # splits fused experts back into per-expert 2D keys, whereas the real HF checkpoint stores 3D gate_up_proj/down_proj).
    cfg.save_pretrained(src)
    sd = {k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}
    sd["mtp.layers.0.mlp.experts.down_proj"] = torch.zeros(8, 32, 32)
    keys = list(sd.keys())
    mid = len(keys) // 2
    s1, s2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({k: sd[k] for k in keys[:mid]}, src / s1, metadata={"format": "pt"})
    save_file({k: sd[k] for k in keys[mid:]}, src / s2, metadata={"format": "pt"})
    wmap = {k: (s1 if i < mid else s2) for i, k in enumerate(keys)}
    json.dump({"metadata": {}, "weight_map": wmap}, open(src / "model.safetensors.index.json", "w"), indent=1)
    # Add tokenizer assets to verify prune/heal file handling.
    (src / "encoding_qwen4.py").write_text("# dummy encoder\n")
    (src / "tokenizer-compat").mkdir(exist_ok=True)
    (src / "tokenizer-compat" / "chat_template.jinja").write_text("{{ messages }}")
    return m, src


def _all_tensors(d: Path) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        out.update(load_file(f))
    return out


@pytest.mark.skipif(not HAS_QWEN4, reason="requires transformers>=5.26 with Qwen4MoeForConditionalGeneration")
def test_qwen4_full_pipeline_end_to_end(tmp_path):
    from easyep import gptq, heal

    model, src = _tiny_qwen4(tmp_path)
    ids = torch.randint(3, 97, (1, 16))

    # 1. Score: patched MoE forward is bit-exact with stock Qwen4MoeForConditionalGeneration
    with torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits
    m_score = score._load_model(str(src), torch_dtype=torch.float32).eval()
    rec = score.Recorder(score.find_moe_layers(m_score), 8, 1)
    score.attach(m_score, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got_logits = m_score(input_ids=ids, use_cache=False).logits
    rec.end_demo()
    torch.testing.assert_close(got_logits, ref_logits, rtol=1e-4, atol=1e-4)
    assert np.allclose(rec.stats["freq"].sum(-1).numpy(), 16 * 2)
    assert np.allclose(rec.stats["gate"].sum(-1).numpy(), 16.0, atol=1e-4)
    assert rec.token_sims[0].shape == (16, 2)
    assert (rec.stats["easyep"] >= 0).all()

    # 2. Select + Prune: 3D fused slicing, MTP dropped, tokenizer assets copied, bit-exact vs masked full
    ms = select.method_scores({k: v.sum(0).numpy() for k, v in rec.stats.items()}, "easyep")
    keep = {l: ks for l, ks in enumerate(select.topm(ms, 4))}
    keep_path = tmp_path / "keep.json"
    json.dump({"keep": {str(l): v for l, v in keep.items()}}, open(keep_path, "w"))
    pruned_dir = prune.prune_checkpoint(src, keep, tmp_path / "q4_pruned", shard_gb=1e-4)

    assert (pruned_dir / "encoding_qwen4.py").exists()
    assert (pruned_dir / "tokenizer-compat" / "chat_template.jinja").exists()
    p_tensors = _all_tensors(pruned_dir)
    assert not any(k.startswith("mtp.") for k in p_tensors)
    assert p_tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape == (4, 64, 32)
    assert p_tensors["model.language_model.layers.0.mlp.experts.down_proj"].shape == (4, 32, 32)

    pm = score._load_model(str(pruned_dir), torch_dtype=torch.float32).eval()
    assert score._num_experts(pm.config) == 4
    # Compare against original model with dropped router logits masked to -inf
    ref_masked = score._load_model(str(src), torch_dtype=torch.float32).eval()
    for l, ks in keep.items():
        gate = ref_masked.model.language_model.layers[l].mlp.gate
        mask = torch.full((8,), float("-inf"))
        mask[ks] = 0.0
        with torch.no_grad():
            orig_fwd = gate.forward

            def _masked_fwd(h, _gate=gate, _mask=mask):
                h2 = h.reshape(-1, _gate.hidden_dim)
                logits = torch.nn.functional.linear(h2, _gate.weight) + _mask
                probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
                val, idx = torch.topk(probs, _gate.top_k, dim=-1)
                if _gate.norm_topk_prob:
                    val = val / val.sum(dim=-1, keepdim=True)
                return logits, val.to(logits.dtype), idx

            gate.forward = _masked_fwd
    with torch.no_grad():
        torch.testing.assert_close(
            pm(input_ids=ids, use_cache=False).logits,
            ref_masked(input_ids=ids, use_cache=False).logits,
            rtol=1e-4, atol=1e-4,
        )

    # 3. Quantize (RTN fake-quant on 3D fused experts)
    q_dir = tmp_path / "q4_rtn3"
    bits = quant.uniform_alloc(3, 2, 8)
    quant.quantize_checkpoint(src, q_dir, bits, keep, group=16, device="cpu")
    q_tensors = _all_tensors(q_dir)
    for l, ks in keep.items():
        orig_gu = model.model.language_model.layers[l].mlp.experts.gate_up_proj
        got_gu = q_tensors[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
        for j, orig_e in enumerate(ks):
            torch.testing.assert_close(got_gu[j], quant.fake_quant(orig_gu[orig_e], 3, 16))

    # 4. Domain GPTQ (hybrid GDN + QSA + PLE + 4-stream HC + 3D fused experts)
    rng = np.random.default_rng(0)
    cal = tmp_path / "calib.jsonl"
    with open(cal, "w") as f:
        for i in range(6):
            f.write(json.dumps({
                "id": f"q{i}",
                "prompt_token_ids": rng.integers(3, 97, 5).tolist(),
                "output_token_ids": [rng.integers(3, 97, 16).tolist()],
            }) + "\n")
    g_dir = tmp_path / "q4_gptq3"
    gptq.main([
        "--model", str(src), "--calib", str(cal), "--keep", str(keep_path),
        "--bits", "3", "--group", "16", "--device", "cpu", "--out", str(g_dir),
    ])
    gmeta = json.load(open(g_dir / "easyep_quant.json"))
    assert len(gmeta["layers"]) == 2
    assert all(r["rel_err_gptq"] <= r["rel_err_rtn"] + 1e-4 for r in gmeta["layers"])
    gm = score._load_model(str(g_dir), torch_dtype=torch.float32).eval()
    with torch.no_grad():
        assert torch.isfinite(gm(input_ids=ids, use_cache=False).logits).all()

    # 5. Router Healing (KL distillation + teacher cache reuse + router-only shard rewrite)
    h_dir = tmp_path / "q4_healed"
    tcache = tmp_path / "teacher.pt"
    s = heal.main([
        "--student", str(g_dir), "--teacher", str(src), "--calib", str(cal),
        "--teacher-cache", str(tcache), "--loss", "kl", "--train", "router",
        "--steps", "20", "--lr", "5e-2", "--warmup", "0", "--val-frac", "0",
        "--device", "cpu", "--dtype", "float32", "--log-every", "10", "--out", str(h_dir),
    ])
    assert s["train_kl_after"] < s["train_kl_before"]
    assert s["router_diag"] is not None
    assert s["router_diag"]["mean_weight_rel_delta"] > 0
    assert (h_dir / "encoding_qwen4.py").exists()
    assert (h_dir / "tokenizer-compat" / "chat_template.jinja").exists()
    ga, hb = _all_tensors(g_dir), _all_tensors(h_dir)
    diff = {k for k in ga if not torch.equal(ga[k], hb[k])}
    assert diff and all(prune.GATE_RE.match(k) for k in diff)
    # Verify teacher cache reuse gives identical results without loading teacher
    h_dir2 = tmp_path / "q4_healed2"
    s2 = heal.main([
        "--student", str(g_dir), "--teacher", "/nonexistent", "--calib", str(cal),
        "--teacher-cache", str(tcache), "--loss", "kl", "--train", "router",
        "--steps", "20", "--lr", "5e-2", "--warmup", "0", "--val-frac", "0",
        "--device", "cpu", "--dtype", "float32", "--log-every", "10", "--out", str(h_dir2),
    ])
    assert s2["train_kl_after"] == s["train_kl_after"]

    # 6. Scale-QAT on 3D fused experts stays strictly on the 3-bit grid (<= 8 unique values/group)
    hs_dir = tmp_path / "q4_scaleqat"
    ss = heal.main([
        "--student", str(g_dir), "--teacher", "/nonexistent", "--calib", str(cal),
        "--teacher-cache", str(tcache), "--loss", "kl", "--train", "router,scales",
        "--steps", "10", "--lr", "5e-3", "--warmup", "0", "--val-frac", "0",
        "--device", "cpu", "--dtype", "float32", "--log-every", "5", "--out", str(hs_dir),
    ])
    assert ss["train_kl_after"] < ss["train_kl_before"]
    assert ss["experts_off_quant_grid"] is False
    ht = _all_tensors(hs_dir)
    for l in range(2):
        for proj in ("gate_up_proj", "down_proj"):
            w = ht[f"model.language_model.layers.{l}.mlp.experts.{proj}"].reshape(-1, 16)
            for row in w:
                assert len(torch.unique(row)) <= 8


@pytest.mark.skipif(not HAS_QWEN4, reason="requires transformers>=5.26 with Qwen4MoeForConditionalGeneration")
def test_qwen4_score_with_accelerate_cpu_offload(tmp_path):
    """Verify score.attach + _moe_forward work bit-exactly when accelerate offloads fused experts to CPU (meta)."""
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    model, src = _tiny_qwen4(tmp_path)
    ids = torch.randint(3, 97, (1, 16))
    with torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits

    m_off = score._load_model(str(src), torch_dtype=torch.float32).eval()
    # Offload layer 1's fused experts via AlignDevicesHook (mirrors device_map="auto" on 96 GB GPUs for L27-39).
    layer1 = m_off.model.language_model.layers[1]
    exp1 = layer1.mlp.experts
    wmap = {k: v.detach().cpu().clone() for k, v in exp1.named_parameters()}
    add_hook_to_module(layer1.mlp, AlignDevicesHook(execution_device="cpu", offload=False, place_submodules=False))
    add_hook_to_module(
        exp1,
        AlignDevicesHook(execution_device="cpu", offload=True, weights_map=wmap, place_submodules=False),
    )
    assert exp1.gate_up_proj.device.type == "meta"
    assert exp1.down_proj.device.type == "meta"

    rec = score.Recorder(score.find_moe_layers(m_off), 8, 1)
    score.attach(m_off, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got_logits = m_off(input_ids=ids, use_cache=False).logits
    rec.end_demo()

    torch.testing.assert_close(got_logits, ref_logits, rtol=1e-4, atol=1e-4)
    assert exp1.gate_up_proj.device.type == "meta"  # re-offloaded after forward
    assert exp1.down_proj.device.type == "meta"
    for k, v in rec.stats.items():
        assert torch.isfinite(v).all(), f"non-finite in {k}"
    assert np.allclose(rec.stats["freq"].sum(-1).numpy(), 16 * 2)
    assert np.allclose(rec.stats["gate"].sum(-1).numpy(), 16.0, atol=1e-4)
    # Also verify select.topm rejects NaN scores explicitly.
    bad = np.array([[1.0, float("nan"), 2.0]])
    with pytest.raises(ValueError, match="non-finite"):
        select.topm(bad, 2)
