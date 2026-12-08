"""GPTQ (easyep.gptq) checks on a tiny random Qwen3-MoE (CPU, float32)."""

import json

import numpy as np
import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from easyep import gptq
from easyep.quant import fake_quant

N_EXP, TOPK, LAYERS = 16, 4, 3


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=N_EXP, num_experts_per_tok=TOPK, norm_topk_prob=True,
                         max_position_embeddings=256, decoder_sparse_step=1, mlp_only_layers=[])
    model = Qwen3MoeForCausalLM(cfg).eval()
    path = tmp_path_factory.mktemp("tiny")
    model.save_pretrained(path, max_shard_size="50KB")
    return model, path


def test_gptq_identity_hessian_is_rtn():
    torch.manual_seed(0)
    W = torch.randn(3, 6, 32)
    H = torch.eye(32).repeat(3, 1, 1)
    for b in (2, 3, 4):
        Q = gptq.gptq_quantize(W, H, b, group=8)
        torch.testing.assert_close(Q, torch.stack([fake_quant(w, b, 8) for w in W]))


def test_gptq_beats_rtn_on_correlated_inputs():
    torch.manual_seed(0)
    E, R, C, T = 2, 8, 32, 400
    X = torch.randn(E, T, C) @ (torch.randn(C, C) * 0.3 + torch.eye(C))   # correlated input channels
    W = torch.randn(E, R, C)
    H = X.transpose(1, 2) @ X
    for b in (2, 3):
        Q = gptq.gptq_quantize(W, H, b, group=8)
        for e in range(E):
            assert all(len(torch.unique(g)) <= 2 ** b for g in Q[e].reshape(R, -1, 8).reshape(-1, 8))
            err_g = ((Q[e] - W[e]) @ X[e].T).pow(2).sum()
            err_r = ((fake_quant(W[e], b, 8) - W[e]) @ X[e].T).pow(2).sum()
            assert err_g < 0.8 * err_r


def test_layer_runner_reproduces_forward(tiny):
    model, _ = tiny
    ids = torch.randint(0, 97, (1, 24))
    with torch.no_grad():
        ref = model.model(input_ids=ids, output_hidden_states=True).hidden_states
        runner = gptq.LayerRunner(model, None, chunk=7)
        h = model.model.embed_tokens(ids)
        for l, layer in enumerate(model.model.layers[:-1]):
            h1 = runner.attn(layer, h)
            h = h1 + runner.moe(layer.mlp, layer.post_attention_layernorm(h1)[0], l)[None]
            torch.testing.assert_close(h, ref[l + 1], rtol=1e-4, atol=1e-5)


def test_gptq_cli_end_to_end(tiny, tmp_path):
    model, path = tiny
    rng = np.random.default_rng(0)
    calib = tmp_path / "calib.jsonl"
    with open(calib, "w") as f:
        for i in range(6):
            f.write(json.dumps({"id": i, "prompt_token_ids": rng.integers(0, 97, 20).tolist(),
                                "output_token_ids": [rng.integers(0, 97, 60).tolist()]}) + "\n")
    keep = {str(l): sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    kf = tmp_path / "keep.json"
    json.dump({"keep": keep}, open(kf, "w"))
    out = tmp_path / "q"
    gptq.main(["--model", str(path), "--calib", str(calib), "--bits", "3", "--group", "8", "--max-tokens", "300",
               "--keep", str(kf), "--device", "cpu", "--out", str(out)])
    qm = Qwen3MoeForCausalLM.from_pretrained(out, torch_dtype=torch.float32).eval()
    meta = json.load(open(out / "easyep_quant.json"))
    assert qm.config.num_experts == 8 and meta["tokens"] == 300 and len(meta["layers"]) == LAYERS
    assert all(r["rel_err_gptq"] <= r["rel_err_rtn"] * 1.05 for r in meta["layers"])
    differs = 0
    for l in range(LAYERS):
        for new, old in enumerate(keep[str(l)]):
            for p in ("gate_proj", "up_proj", "down_proj"):
                w = getattr(qm.model.layers[l].mlp.experts[new], p).weight
                assert all(len(torch.unique(g)) <= 8 for g in w.reshape(-1, 8))       # 3-bit grid per group
                differs += not torch.equal(w, fake_quant(getattr(model.model.layers[l].mlp.experts[old], p).weight, 3, 8))
        torch.testing.assert_close(qm.model.layers[l].mlp.gate.weight, model.model.layers[l].mlp.gate.weight[keep[str(l)]])
    assert differs > 0
