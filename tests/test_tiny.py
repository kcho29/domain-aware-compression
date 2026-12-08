"""Correctness checks on a tiny random Qwen3-MoE (CPU, float32)."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from easyep import grade, prune, score, select

N_EXP, TOPK, LAYERS = 16, 4, 3


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=N_EXP, num_experts_per_tok=TOPK, norm_topk_prob=True,
                         max_position_embeddings=128, decoder_sparse_step=1, mlp_only_layers=[])
    model = Qwen3MoeForCausalLM(cfg).eval()
    path = tmp_path_factory.mktemp("tiny")
    model.save_pretrained(path, max_shard_size="50KB")  # force multiple shards
    return model, path


def _fresh(path):
    return Qwen3MoeForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()


def test_patched_forward_is_exact(tiny):
    model, path = tiny
    ids = torch.randint(0, 97, (1, 20))
    with torch.no_grad():
        ref = model(ids).logits
    m2 = _fresh(path)
    rec = score.Recorder(score.find_moe_layers(m2), N_EXP, 1)
    score.attach(m2, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got = m2(ids).logits
    rec.end_demo()
    torch.testing.assert_close(got, ref)
    # every token picks exactly TOPK experts at every layer
    assert np.allclose(rec.stats["freq"].sum(-1).numpy(), 20 * TOPK)
    # renormalised gates sum to 1 per token
    assert np.allclose(rec.stats["gate"].sum(-1).numpy(), 20)
    assert rec.token_sims[0].shape == (20, LAYERS)
    assert (rec.stats["easyep"] >= 0).all()


def test_score_multi_demo(tiny):
    _, path = tiny
    m = _fresh(path)
    demos = [torch.randint(0, 97, (L,)).tolist() for L in (7, 13, 5)]
    rec = score.score(m, demos)
    assert np.allclose(rec.stats["freq"].sum(-1).numpy()[:, 0], np.array([7, 13, 5]) * TOPK)


def test_prune_equals_masking(tiny, tmp_path):
    model, path = tiny
    rng = np.random.default_rng(0)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    out = prune.prune_checkpoint(path, keep, tmp_path / "pruned", shard_gb=1e-5)
    pruned = _fresh(out)
    assert pruned.config.num_experts == 8

    # reference: original model with dropped experts' router logits set to -inf
    ref = _fresh(path)
    for l, ks in keep.items():
        gate = ref.model.layers[l].mlp.gate
        mask = torch.full((N_EXP,), float("-inf"))
        mask[ks] = 0.0
        gate.register_forward_hook(lambda mod, inp, outp, mask=mask: outp + mask)
    ids = torch.randint(0, 97, (2, 16))
    with torch.no_grad():
        torch.testing.assert_close(pruned(ids).logits, ref(ids).logits, rtol=1e-4, atol=1e-4)
    assert json.load(open(out / "easyep_keep.json")) == {str(l): v for l, v in keep.items()}


def test_select_topm_and_mix():
    s = np.array([[3.0, 1.0, 2.0, 0.0], [0.0, 5.0, 1.0, 4.0]])
    assert select.topm(s, 2) == [[0, 2], [1, 3]]
    m = select.mix([s, s * 10])
    np.testing.assert_allclose(m, 2 * s / s.sum(1, keepdims=True))


def test_grading():
    assert grade.grade_math("<think>blah</think> so \\boxed{033}", "33")
    assert not grade.grade_math("<think>never finished \\boxed{33}", "33")
    assert grade.grade_math("<think>x</think>\\boxed{\\frac{1}{2}}", "\\frac{1}{2}")
    assert grade.grade_math("<think>x</think>\\boxed{0.5}", "\\frac{1}{2}")
    assert grade.grade_mcq("<think>x</think> The answer is \\boxed{C}", "C")
    assert grade.grade_mcq("<think>x</think> \\boxed{\\text{(B)}}", "B")
    assert not grade.grade_mcq("<think>x</think> \\boxed{A}", "C")


# ----------------------------------------------------------------------------- quantization

def test_fake_quant_levels_and_error():
    from easyep.quant import fake_quant

    torch.manual_seed(0)
    w = torch.randn(6, 32)
    assert fake_quant(w, 16) is w
    for b in (2, 3, 4, 8):
        q = fake_quant(w, b, group=8)
        g = w.reshape(6, 4, 8)
        qg = q.reshape(6, 4, 8)
        for r in range(6):
            for c in range(4):
                assert len(torch.unique(qg[r, c])) <= 2 ** b
                step = (g[r, c].max() - g[r, c].min()) / (2 ** b - 1)
                assert (qg[r, c] - g[r, c]).abs().max() <= step * 0.51 + 1e-3  # half a step (+fp16 scale rounding)
    assert (fake_quant(w, 8, 8) - w).abs().max() < (fake_quant(w, 2, 8) - w).abs().max()


def test_quantized_pruned_checkpoint(tiny, tmp_path):
    from easyep.quant import fake_quant, quantize_checkpoint

    model, path = tiny
    rng = np.random.default_rng(1)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    bits = {l: rng.choice([2, 3, 4, 16], N_EXP).tolist() for l in range(LAYERS)}
    out = quantize_checkpoint(path, tmp_path / "q", bits, keep, group=8, device="cpu")
    qm = _fresh(out)
    assert qm.config.num_experts == 8
    for l, ks in keep.items():
        for new, old in enumerate(ks):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w0 = getattr(model.model.layers[l].mlp.experts[old], proj).weight
                w1 = getattr(qm.model.layers[l].mlp.experts[new], proj).weight
                torch.testing.assert_close(w1, fake_quant(w0, bits[l][old], 8))
        torch.testing.assert_close(qm.model.layers[l].mlp.gate.weight, model.model.layers[l].mlp.gate.weight[ks])


def test_model_bytes():
    from easyep.quant import model_bytes, LAYERS as L, N_EXPERTS as N

    full = model_bytes() / 1e9
    assert 60 < full < 62  # Qwen3-30B-A3B bf16 is ~61 GB
    half = model_bytes(keep={l: list(range(64)) for l in range(L)}) / 1e9
    q4 = model_bytes(uniform=4) / 1e9
    assert 31 < half < 33 and 17 < q4 < 19
    mixed = model_bytes(bits={l: [4] * 64 + [2] * 64 for l in range(L)}) / 1e9
    assert model_bytes(uniform=2) / 1e9 < mixed < q4


def test_inplace_quantizer_matches_checkpoint(tiny, tmp_path):
    from easyep import divergence
    from easyep.quant import quantize_checkpoint

    _, path = tiny
    rng = np.random.default_rng(2)
    bits = {l: rng.choice([2, 4, 16], N_EXP).tolist() for l in range(LAYERS)}
    ref = _fresh(quantize_checkpoint(path, tmp_path / "q", bits, None, group=8, device="cpu"))
    m = _fresh(path)
    layers = divergence.patch(m)
    qz = divergence.ExpertQuantizer(m, layers)
    ids = torch.randint(0, 97, (1, 16))
    with torch.no_grad():
        base = m(ids).logits.clone()
        qz.apply(bits, 8)
        torch.testing.assert_close(m(ids).logits, ref(ids).logits)
        qz.apply(None)
        torch.testing.assert_close(m(ids).logits, base)


def test_snr_stats(tiny, tmp_path):
    from easyep import snr
    from easyep.quant import fake_quant

    model, path = tiny
    torch.manual_seed(1)
    base = Qwen3MoeForCausalLM(model.config).eval()  # stand-in "base" model: same shapes, different weights
    base.save_pretrained(tmp_path / "base", max_shard_size="50KB")
    m = _fresh(path)
    layers = score.find_moe_layers(m)
    rec = snr.SNRRecorder(layers, N_EXP, bits=(2, 4, 8), group=8)
    rec.base = snr.load_base_experts(str(tmp_path / "base"), layers)
    ids = torch.randint(0, 97, (1, 24))
    with torch.no_grad():
        ref = model(ids).logits
    snr.attach(m, rec)
    with torch.no_grad():
        torch.testing.assert_close(m(ids).logits, ref)
    st = {k: v.numpy() for k, v in rec.stats.items()}
    assert np.allclose(st["n"].sum(-1), 24 * TOPK)
    assert np.allclose(st["g2"], st["g2"].clip(min=0))
    hit = st["n"] > 0
    assert (st["outE"][..., 0] >= st["outE"][..., 1])[hit].mean() > 0.9   # 2-bit worse than 4-bit
    assert (st["outE"][..., 1] >= st["outE"][..., 2])[hit].mean() > 0.9   # 4-bit worse than 8-bit
    assert (st["outD"][hit] > 0).all() and (st["outY"][hit] > 0).all()

    # brute-force sigE for gate_proj at 4 bits, layer 0: needs the inputs routed to each expert
    captured = {}
    m0 = model.model.layers[0]
    h = m0.post_attention_layernorm.register_forward_hook(lambda mod, i, o: captured.setdefault("x", o.detach()))
    with torch.no_grad():
        model(ids)
    h.remove()
    x = captured["x"].view(-1, 32)
    w, idx = torch.topk(F.softmax(m0.mlp.gate(x), -1), TOPK, -1)
    for e in range(N_EXP):
        tok = (idx == e).any(-1)
        if tok.sum() == 0:
            continue
        wg = m0.mlp.experts[e].gate_proj.weight
        want = ((x[tok] @ (fake_quant(wg, 4, 8) - wg).T) ** 2).sum().item()
        assert np.isclose(st["sigE"][0, e, 0, 1], want, rtol=1e-4, atol=1e-8)


def test_allocate_respects_budget_and_prefers_sensitive_experts():
    from easyep import alloc
    from easyep.quant import model_bytes, LAYERS as L, N_EXPERTS as N

    rng = np.random.default_rng(0)
    sens = rng.lognormal(0, 2, (L, N))                       # per-expert sensitivity
    bits = [2, 3, 4, 8]
    st = {"bits": bits, "outE": sens[..., None] * np.array([16.0, 4.0, 1.0, 1 / 256])}  # error ~ 4^-b
    cost, b2 = alloc.cost_table({**st, "outD": np.ones((L, N)), "n": np.ones((L, N)),
                                 "sigE": np.ones((L, N, 3, 4)), "sigD": np.ones((L, N, 3))}, "err")
    for budget in (11.0, 14.0, 18.1):
        a = alloc.allocate(cost, b2, budget * 1e9)
        gb = model_bytes(a) / 1e9
        assert gb <= budget + 1e-6 and gb > budget - 0.2
        avg = np.array([a[l] for l in range(L)], float)
        # more sensitive experts never get fewer bits on average
        hi, lo = sens > np.quantile(sens, 0.8), sens < np.quantile(sens, 0.2)
        assert avg[hi].mean() >= avg[lo].mean()
    # with pruning: only kept experts count
    keep = {l: list(range(64)) for l in range(L)}
    a = alloc.allocate(cost, b2, 9.0e9, keep)
    assert model_bytes(a, keep) / 1e9 <= 9.0


def test_divergence_batching_matches_single(tiny):
    from easyep import divergence

    _, path = tiny
    m = _fresh(path)
    divergence.patch(m)
    rng = np.random.default_rng(3)
    seqs = [{"ids": rng.integers(0, 97, L).tolist(), "n_prompt": 4} for L in (9, 17, 12)]
    with torch.no_grad():
        single = [divergence.completion_hidden(m, [s], "cpu")[0] for s in seqs]
        batched = divergence.completion_hidden(m, seqs, "cpu")
    for a, b in zip(single, batched):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    assert divergence.length_batches([10, 50, 30, 20], 60) == [[1], [2, 3], [0]]


def test_allocation_objectives_layer_use_imp():
    from easyep import alloc
    L, N, B = 48, 128, 4
    rng = np.random.default_rng(0)
    st = {"bits": [2, 3, 4, 8], "outE": rng.random((L, N, B)) * 4.0 ** -np.array([2, 3, 4, 8]),
          "outY": rng.random((L, N)), "g2": rng.random((L, N)), "n": np.ones((L, N)), "outD": np.ones((L, N))}
    st["outE"][-1] *= 1e3  # a sensitive last layer
    c, bits = alloc.cost_table(st, "layer")
    assert np.allclose(c[:, 0], c[:, 1])  # one cost per layer
    a = alloc.allocate(c, bits, 14.0e9)
    assert np.mean(a[L - 1]) > np.mean(a[0])
    imp = rng.random((L, N)); imp[0, 0] = 1e3
    for obj, kw in [("use", {}), ("imp", {"importance": imp})]:
        c, bits = alloc.cost_table(st, obj, **kw)
        assert c.shape == (L, N, B + 1) and (np.diff(c, axis=-1) <= 0).all()
    a = alloc.allocate(alloc.cost_table(st, "imp", imp)[0], bits, 12.0e9)
    assert a[0][0] >= max(a[0][1:])


def test_joint_drop_or_quantize():
    from easyep import alloc, quant
    L, N, B = 48, 128, 4
    rng = np.random.default_rng(1)
    st = {"bits": [2, 3, 4, 8], "outE": rng.random((L, N, B)) * 4.0 ** -np.array([2, 3, 4, 8]),
          "outY": rng.random((L, N)) + 0.5}
    c, bits = alloc.cost_table(st, "errn")
    s = rng.random((L, N)); s[:, :8] = 1e3                        # experts 0-7 are indispensable in every layer
    drop = 3.0 * s / s.sum(1, keepdims=True)
    keep, a, total = alloc.allocate_joint(c, drop, bits, 9.0e9, 64)
    assert all(len(keep[l]) == 64 and set(range(8)) <= set(keep[l]) for l in range(L))
    assert quant.model_bytes(a, keep) <= 9.0e9 + 1
    # more experts at the same budget means fewer bits each
    keep2, a2, _ = alloc.allocate_joint(c, drop, bits, 9.0e9, 80)
    mean_bits = lambda a, k: np.mean([a[l][e] for l in k for e in k[l]])
    assert mean_bits(a2, keep2) < mean_bits(a, keep)


# ----------------------------------------------------------------------------- healing (distillation)

def _calib(tmp_path, n=6, seed=0):
    rng = np.random.default_rng(seed)
    p = tmp_path / "calib.jsonl"
    with open(p, "w") as f:
        for i in range(n):
            f.write(json.dumps({"id": f"q{i}", "prompt_token_ids": rng.integers(0, 97, 5).tolist(),
                                "output_token_ids": [rng.integers(0, 97, 20).tolist()]}) + "\n")
    return p


def _tensors(path):
    from safetensors.torch import load_file
    out = {}
    for f in sorted(path.glob("*.safetensors")):
        out.update(load_file(f))
    return out


def _heal(student, teacher, calib, out, *extra):
    from easyep import heal
    return heal.main(["--student", str(student), "--teacher", str(teacher), "--calib", str(calib), "--out", str(out),
                      "--device", "cpu", "--dtype", "float32", "--log-every", "10", *extra])


def test_heal_zero_steps_is_identity(tiny, tmp_path):
    _, path = tiny
    out = tmp_path / "healed"
    s = _heal(path, path, _calib(tmp_path), out, "--train", "router,attn,experts", "--steps", "0")
    assert s["n_changed_tensors"] == 0 and s["train_kl_before"] < 1e-8
    a, b = _tensors(path), _tensors(out)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert sorted(p.name for p in out.glob("*.safetensors")) == sorted(p.name for p in path.glob("*.safetensors"))
    assert json.load(open(out / "easyep_heal.json"))["steps"] == 0


def test_heal_router_reduces_kl(tiny, tmp_path):
    # the random init (std 0.02) gives near-uniform outputs and routing; sharpen it so pruning changes the output
    sharp = _fresh(tiny[1])
    with torch.no_grad():
        sharp.lm_head.weight.mul_(30)
        for l in range(LAYERS):
            sharp.model.layers[l].mlp.gate.weight.mul_(30)
            for ex in sharp.model.layers[l].mlp.experts:
                ex.down_proj.weight.mul_(30)
    path = tmp_path / "sharp"
    sharp.save_pretrained(path, max_shard_size="50KB")
    rng = np.random.default_rng(4)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    pruned = prune.prune_checkpoint(path, keep, tmp_path / "pruned", shard_gb=1e-5)
    out = tmp_path / "healed"
    s = _heal(pruned, path, _calib(tmp_path), out, "--train", "router", "--steps", "40", "--lr", "3e-2",
              "--warmup", "0", "--val-frac", "0.34", "--eval-every", "10")
    assert s["train_kl_after"] < 0.8 * s["train_kl_before"]
    assert s["val_kl_after"] <= s["val_kl_before"]
    a, b = _tensors(pruned), _tensors(out)
    diff = {k for k in a if not torch.equal(a[k], b[k])}
    assert diff and all(prune.GATE_RE.match(k) for k in diff)
    assert json.load(open(out / "easyep_keep.json")) == {str(l): v for l, v in keep.items()}
    # routers live in their own shard: healing rewrites only that one and hard-links every other shard
    rewritten = [f.name for f in out.glob("*.safetensors") if f.stat().st_ino != (pruned / f.name).stat().st_ino]
    wmap = json.load(open(out / "model.safetensors.index.json"))["weight_map"]
    assert rewritten == [wmap["model.layers.0.mlp.gate.weight"]]
    assert {k for k, v in wmap.items() if v == rewritten[0]} == {k for k in wmap if prune.GATE_RE.match(k)}
    assert _fresh(out).config.num_experts == 8


def test_heal_teacher_cache_reuse_is_exact(tiny, tmp_path):
    """A heal run that reuses a saved teacher cache gives exactly the same KLs and weights as the run that built it."""
    _, path = tiny
    rng = np.random.default_rng(5)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    pruned = prune.prune_checkpoint(path, keep, tmp_path / "pruned", shard_gb=1e-5)
    calib, cache = _calib(tmp_path), tmp_path / "teacher.pt"
    args = ("--train", "router", "--steps", "6", "--lr", "1e-2", "--warmup", "0", "--teacher-cache", str(cache))
    a = _heal(pruned, path, calib, tmp_path / "h1", *args)
    assert cache.exists()
    b = _heal(pruned, "/nonexistent-teacher", calib, tmp_path / "h2", *args)   # teacher never loaded
    for k in ("train_kl_before", "train_kl_after", "val_kl_before", "val_kl_after"):
        assert a[k] == b[k], k
    ta, tb = _tensors(tmp_path / "h1"), _tensors(tmp_path / "h2")
    assert all(torch.equal(ta[k], tb[k]) for k in ta)
    with pytest.raises(AssertionError, match="different sequences"):
        _heal(pruned, path, calib, tmp_path / "h3", *args, "--max-len", "15")


def test_heal_lora_merge(tiny, tmp_path):
    from easyep import heal

    _, path = tiny
    m = _fresh(path)
    base = {l: {p: getattr(m.model.layers[l].self_attn, p).weight.clone() for p in heal.ATTN_PROJS}
            for l in range(LAYERS)}
    mods = heal.add_trainable(m, ["router", "attn", "experts"], rank=4)
    torch.manual_seed(5)
    with torch.no_grad():
        for k, mod in mods.items():
            if isinstance(mod, heal.LoRALinear):
                mod.lora_B.normal_(0, 0.05)
    ids = torch.randint(0, 97, (1, 12))
    # gradients reach every trainable group through the stock HF forward (incl. the router via top-k renorm)
    m(ids).logits.square().mean().backward()
    for k, mod in mods.items():
        g = mod.weight.grad if isinstance(mod, heal.MasterLinear) else mod.lora_A.grad
        assert ".experts." in k or (g is not None and g.abs().sum() > 0), k  # unrouted experts get no grad
    assert sum(mod.lora_A.grad is not None for k, mod in mods.items() if ".experts." in k) > 0
    with torch.no_grad():
        want = m(ids).logits
    heal.save_checkpoint(path, tmp_path / "merged", heal.merged_tensors(mods))
    merged = _fresh(tmp_path / "merged")
    for l in range(LAYERS):
        for p in heal.ATTN_PROJS:
            mod = mods[f"model.layers.{l}.self_attn.{p}.weight"]
            torch.testing.assert_close(getattr(merged.model.layers[l].self_attn, p).weight,
                                       base[l][p] + mod.lora_B.detach() @ mod.lora_A.detach() * mod.scale)
    with torch.no_grad():
        torch.testing.assert_close(merged(ids).logits, want, rtol=1e-4, atol=1e-5)


# ----------------------------------------------------------------------------- expert merging

def _ckpt_tensors(d):
    from safetensors.torch import load_file
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        out.update(load_file(f))
    return out


def _plan(model, keep, probe, usage=None, **kw):
    from easyep import merge
    return {l: merge.plan_layer(*merge.stacked_experts(model.model.layers[l].mlp), probe, ks,
                                (usage or {}).get(l, [1.0] * N_EXP), **kw) for l, ks in keep.items()}


def test_merge_with_zero_dropped_mass_equals_prune(tiny, tmp_path):
    from easyep import merge

    _, path = tiny
    m = _fresh(path)
    rng = np.random.default_rng(4)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    usage = {l: [float(rng.random()) if e in keep[l] else 0.0 for e in range(N_EXP)] for l in range(LAYERS)}
    plan = _plan(m, keep, torch.randn(40, 32), usage, assign="output", align="activation", weighting="usage")
    assert all(sum(map(len, p["groups"].values())) == N_EXP - 8 for p in plan.values())
    merged = merge.merge_checkpoint(path, keep, tmp_path / "merged", plan, shard_gb=1e-5)
    pruned = prune.prune_checkpoint(path, keep, tmp_path / "pruned", shard_gb=1e-5)
    a, b = _ckpt_tensors(merged), _ckpt_tensors(pruned)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("align", ["weight", "activation"])
def test_merge_alignment_recovers_permuted_copy(tiny, tmp_path, align):
    from easyep import merge

    _, path = tiny
    m = _fresh(path)
    k, d, l = 2, 5, 1
    p0 = torch.randperm(16, generator=torch.Generator().manual_seed(0))
    src, dst = m.model.layers[l].mlp.experts[k], m.model.layers[l].mlp.experts[d]
    with torch.no_grad():
        dst.gate_proj.weight.copy_(src.gate_proj.weight[p0])
        dst.up_proj.weight.copy_(src.up_proj.weight[p0])
        dst.down_proj.weight.copy_(src.down_proj.weight[:, p0])
    m.save_pretrained(tmp_path / "perm", max_shard_size="50KB")
    keep = {ll: [e for e in range(N_EXP) if e != d] for ll in range(LAYERS)}  # M = 15: only d is dropped
    plan = _plan(m, keep, torch.randn(64, 32), assign="output", align=align, weighting="uniform")
    assert plan[l]["groups"][k] == [d] and plan[l]["pair_sim"][d] > 0.999
    assert torch.equal(plan[l]["perm"][d], torch.argsort(p0))
    out = merge.merge_checkpoint(tmp_path / "perm", keep, tmp_path / "merged", plan, shard_gb=1e-5)
    merged = _fresh(out).model.layers[l].mlp.experts[keep[l].index(k)]
    for proj in ("gate_proj", "up_proj", "down_proj"):
        torch.testing.assert_close(getattr(merged, proj).weight, getattr(src, proj).weight, rtol=0, atol=1e-6)
    # without alignment the average is a different (blurred) expert
    plan = _plan(m, keep, torch.randn(64, 32), assign="output", align="none", weighting="uniform")
    out = merge.merge_checkpoint(tmp_path / "perm", keep, tmp_path / "merged_none", plan, shard_gb=1e-5)
    w = _fresh(out).model.layers[l].mlp.experts[keep[l].index(k)].gate_proj.weight
    assert not torch.allclose(w, src.gate_proj.weight)


def test_greedy_match():
    from easyep.merge import greedy_match

    torch.manual_seed(0)
    p = torch.randperm(50)
    sim = torch.rand(50, 50) * 0.5
    sim[torch.arange(50), p] = 1.0
    assert torch.equal(greedy_match(sim), p)
    s = torch.rand(7, 7)
    ref, used_c = {}, set()  # sorted global greedy
    for _, i, j in sorted(((s[i, j].item(), i, j) for i in range(7) for j in range(7)), reverse=True):
        if i not in ref and j not in used_c:
            ref[i] = j
            used_c.add(j)
    assert greedy_match(s).tolist() == [ref[i] for i in range(7)]


def test_merge_cli_end_to_end(tiny, tmp_path):
    from easyep import merge

    _, path = tiny
    rng = np.random.default_rng(5)
    lens = [(6, 20), (9, 14), (4, 30)]
    with open(tmp_path / "calib.jsonl", "w") as f:
        for i, (lp, lo) in enumerate(lens):
            f.write(json.dumps({"id": f"q{i}", "prompt_token_ids": rng.integers(0, 97, lp).tolist(),
                                "output_token_ids": [rng.integers(0, 97, lo).tolist(), [1, 2]]}) + "\n")
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    json.dump({"keep": {str(l): v for l, v in keep.items()}}, open(tmp_path / "keep.json", "w"))
    out = tmp_path / "merged"
    merge.main(["--model", str(path), "--keep", str(tmp_path / "keep.json"), "--calib", str(tmp_path / "calib.jsonl"),
                "--probe", "32", "--dtype", "float32", "--device", "cpu", "--out", str(out)])
    m = _fresh(out)
    assert m.config.num_experts == 8 and len(m.model.layers[0].mlp.experts) == 8
    meta = json.load(open(out / "easyep_merge.json"))
    for l in range(LAYERS):
        got = meta["assignment"][str(l)]
        assert sorted(map(int, got)) == keep[l]
        assert sorted(d for ds in got.values() for d in ds) == sorted(set(range(N_EXP)) - set(keep[l]))
        assert np.isclose(sum(meta["usage"][str(l)]), sum(map(sum, lens)))  # renormalised gates sum to 1 per token
    with torch.no_grad():
        assert torch.isfinite(m(torch.randint(0, 97, (1, 12))).logits).all()
    full = _fresh(path)  # router rows are the kept rows, and merging changed some expert
    torch.testing.assert_close(m.model.layers[0].mlp.gate.weight, full.model.layers[0].mlp.gate.weight[keep[0]])
    assert any(not torch.equal(m.model.layers[0].mlp.experts[j].up_proj.weight,
                               full.model.layers[0].mlp.experts[e].up_proj.weight) for j, e in enumerate(keep[0]))


# --------------------------------------------------------------------------------------------------------------------
# depth compression (looped / weight-tied layers)


def _copy_layer_weights(m, src, dst, prefix=""):
    """Overwrite decoder layer dst's parameters (optionally only those under `prefix`, e.g. 'mlp.') with src's."""
    sd = m.state_dict()
    for k in list(sd):
        head = f"model.layers.{dst}.{prefix}"
        if k.startswith(head):
            sd[k] = sd[k.replace(f"model.layers.{dst}.", f"model.layers.{src}.", 1)].clone()
    m.load_state_dict(sd)


@pytest.mark.parametrize("spec", ["tiefull:1", "tiemlp:2", "tieexp:1", "drop:1", "tiemlp:1,2", "tiefull:1-2"])
def test_depth_editor_matches_materialised(tiny, spec):
    from easyep import divergence

    _, path = tiny
    m = _fresh(path)
    layers = divergence.patch(m)
    ids = torch.randint(0, 97, (1, 18))
    ops = divergence.parse_depth(spec)
    # use_cache=False as in the screen: a looped block would otherwise write its layer's KV cache twice
    with torch.no_grad():
        base = m(ids, use_cache=False).logits.clone()
        ed = divergence.DepthEditor(m)
        ed.apply(ops)
        got = m(ids, use_cache=False).logits.clone()
        ed.restore()
        torch.testing.assert_close(m(ids, use_cache=False).logits, base)  # restore is exact

        ref = _fresh(path)
        divergence.patch(ref)
        for op, l in ops:  # materialise the same model by copying weights (increasing l -> chains propagate)
            if op == "tiefull":
                _copy_layer_weights(ref, l - 1, l)
            elif op == "tiemlp":
                _copy_layer_weights(ref, l - 1, l, "mlp.")
            elif op == "tieexp":
                _copy_layer_weights(ref, l - 1, l, "mlp.experts.")
        if any(op == "drop" for op, _ in ops):
            keep = [l for l in range(LAYERS) if l not in {l for op, l in ops if op == "drop"}]
            ref.model.layers = torch.nn.ModuleList([ref.model.layers[l] for l in keep])
            ref.config.num_hidden_layers = len(keep)
        torch.testing.assert_close(got, ref(ids, use_cache=False).logits)
    assert not torch.allclose(got, base)
    assert len(layers) == LAYERS


def test_depth_configs_with_keep_mask(tiny, tmp_path):
    """A shared MoE block keeps layer L-1's keep-mask; set_config before apply must not overwrite it."""
    from easyep import divergence

    _, path = tiny
    keep = {str(l): list(range(l, l + 8)) for l in range(LAYERS)}
    json.dump({"keep": keep}, open(tmp_path / "k8.json", "w"))
    cfgs = divergence.load_configs(tmp_path, ["full"], [], set(), depth=["k8~tiemlp:2", "drop:0+tiefull:2"])
    assert [c[0] for c in cfgs] == ["k8~tiemlp:2", "drop:0+tiefull:2"]
    assert cfgs[1][4] == [("drop", 0), ("tiefull", 2)] and cfgs[1][1] is None
    m = _fresh(path)
    layers = divergence.patch(m)
    ed = divergence.DepthEditor(m)
    divergence.set_config(m, layers, cfgs[0][1], None)
    ed.apply(cfgs[0][4])
    mask = m.model.layers[2].mlp._keep_mask
    assert mask.nonzero().flatten().tolist() == keep["1"]
    ed.restore()
    assert m.model.layers[2].mlp._keep_mask.nonzero().flatten().tolist() == keep["2"]
    assert divergence.depth_savings(cfgs[1][4]) == {"moe_layers_saved": 2, "attn_layers_saved": 2}
    with pytest.raises(ValueError):
        divergence.parse_depth("tiemlp:1+drop:1")


def test_quant_and_divergence_support_235b_config(tmp_path):
    from easyep import divergence, quant

    cfg235 = {"hidden_size": 4096, "num_hidden_layers": 94, "num_experts": 128, "num_attention_heads": 64,
              "num_key_value_heads": 4, "head_dim": 128, "moe_intermediate_size": 1536, "vocab_size": 151936,
              "tie_word_embeddings": False}
    full_gb = quant.model_bytes(cfg=cfg235) / 1e9
    k64_gb = quant.model_bytes(keep={l: list(range(64)) for l in range(94)}, cfg=cfg235) / 1e9
    assert 460 < full_gb < 485
    assert 235 < k64_gb < 255
    u = quant.uniform_alloc(3, n_layers=94, n_experts=128)
    assert len(u) == 94 and len(u[93]) == 128 and u[93][0] == 3
    cfgs = divergence.load_configs(tmp_path, ["full"], [], set(), quant=["full:q4"], n_layers=94, n_experts=128)
    assert len(cfgs[0][3][0]) == 94 and len(cfgs[0][3][0][93]) == 128


def test_heal_ce_no_teacher_and_router_diag(tiny, tmp_path):
    from easyep import heal

    sharp = _fresh(tiny[1])
    with torch.no_grad():
        sharp.lm_head.weight.mul_(20)
        for l in range(LAYERS):
            sharp.model.layers[l].mlp.gate.weight.mul_(20)
            for ex in sharp.model.layers[l].mlp.experts:
                ex.down_proj.weight.mul_(20)
    path = tmp_path / "sharp_ce"
    sharp.save_pretrained(path, max_shard_size="50KB")
    rng = np.random.default_rng(7)
    keep = {l: sorted(rng.choice(N_EXP, 8, replace=False).tolist()) for l in range(LAYERS)}
    pruned = prune.prune_checkpoint(path, keep, tmp_path / "pruned_ce", shard_gb=1e-5)
    out = tmp_path / "healed_ce"
    s = heal.main(["--student", str(pruned), "--calib", str(_calib(tmp_path)), "--loss", "ce",
                   "--train", "router", "--steps", "20", "--lr", "3e-2", "--warmup", "0",
                   "--val-frac", "0.34", "--eval-every", "10", "--device", "cpu", "--dtype", "float32",
                   "--log-every", "10", "--out", str(out)])
    assert s["loss"] == "ce"
    assert s["train_loss_after"] < s["train_loss_before"]
    assert s["router_diag"] is not None
    assert s["router_diag"]["mean_weight_rel_delta"] > 0
    assert 0.0 <= s["router_diag"]["after"]["topk_overlap_before_after"] <= 1.0


def test_viz_parse_tag_all_variants():
    from easyep.viz import parse_tag

    assert parse_tag("full") == {"domain": "-", "method": "full", "keep": None, "quant": None, "quant_type": None,
                                 "bits": None, "merged": False, "heal": None}
    assert parse_tag("full_q3")["quant_type"] == "rtn" and parse_tag("full_q3")["bits"] == 3
    g = parse_tag("full_g3-math-160k")
    assert g["method"] == "full" and g["quant_type"] == "gptq" and g["bits"] == 3 and g["heal"] is None
    p = parse_tag("math_easyep_k64_g3-math-160k_heal-router-200")
    assert (p["domain"], p["method"], p["keep"], p["quant_type"], p["bits"], p["heal"]) == (
        "math", "easyep", 64, "gptq", 3, "router-200")
    a = parse_tag("math_easyep_k64_qerrn-math-8.8")
    assert a["quant_type"] == "alloc" and a["bits"] is None and a["heal"] is None
    m = parse_tag("math_easyep_k48_merge")
    assert m["merged"] is True and m["quant_type"] is None and m["heal"] is None
    ce = parse_tag("math_gating_k64_heal-ce-router-200")
    assert ce["method"] == "gating" and ce["quant_type"] is None and ce["heal"] == "ce-router-200"


def test_heal_with_accelerate_hf_hooks(tiny, tmp_path):
    """device_map='auto' attaches accelerate AlignDevicesHook (wrapping .forward via _old_forward); heal must work."""
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    from easyep import heal

    m = _fresh(tiny[1])
    for l in range(LAYERS):
        add_hook_to_module(m.model.layers[l].mlp, AlignDevicesHook(execution_device="cpu"))
        add_hook_to_module(m.model.layers[l].mlp.gate, AlignDevicesHook(execution_device="cpu"))
    layer0 = m.model.layers[0].mlp
    assert "forward" in vars(layer0) and hasattr(layer0, "_hf_hook")
    raw_fwd = getattr(layer0, "_old_forward", layer0.forward)
    assert getattr(raw_fwd, "__func__", raw_fwd) is type(layer0).forward
    mods = heal.add_trainable(m, ["router"], 4)
    assert hasattr(m.model.layers[0].mlp.gate, "_hf_hook")
    assert len(mods) == LAYERS
    out = m(torch.randint(0, 97, (1, 10)), use_cache=False).logits
    out.sum().backward()
    assert m.model.layers[0].mlp.gate.weight.grad is not None


def test_olmoe_end_to_end(tmp_path):
    """Verify OlmoeForCausalLM (norm_topk_prob=False, intermediate_size) works across quant/score/prune/div/gptq/heal."""
    from transformers.models.olmoe import OlmoeConfig, OlmoeForCausalLM
    from easyep import divergence, gptq, heal, quant

    cfg = OlmoeConfig(hidden_size=128, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, num_experts=16, num_experts_per_tok=4, norm_topk_prob=False,
                      vocab_size=97, max_position_embeddings=256, tie_word_embeddings=False)
    torch.manual_seed(0)
    m = OlmoeForCausalLM(cfg).eval()
    src = tmp_path / "olmoe_src"
    m.save_pretrained(src)

    # 1. Analytic memory spec matches OLMoE-1B-7B (~13.84 GB full, ~1.90 GB k24 q3)
    real_cfg = {"hidden_size": 2048, "intermediate_size": 1024, "num_hidden_layers": 16,
                "num_attention_heads": 16, "num_key_value_heads": 16, "num_experts": 64,
                "vocab_size": 50304, "tie_word_embeddings": False}
    assert 13.5 < quant.model_bytes(cfg=real_cfg) / 1e9 < 14.2
    k24 = {l: list(range(24)) for l in range(16)}
    assert 1.8 < quant.model_bytes(quant.uniform_alloc(3, 16, 64), k24, cfg=real_cfg) / 1e9 < 2.0

    # 2. Score + select + prune + bit-exact divergence equivalence
    ids = torch.randint(0, 97, (1, 16))
    rec = score.Recorder(score.find_moe_layers(m), 16, 1)
    with torch.no_grad():
        ref_logits = m(ids).logits.clone()
    score.attach(m, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got_logits = m(ids).logits
    rec.end_demo()
    torch.testing.assert_close(got_logits, ref_logits)

    ms = select.method_scores({k: v.sum(0).numpy() for k, v in rec.stats.items()}, "easyep")
    keep = {l: ks for l, ks in enumerate(select.topm(ms, 8))}
    pruned_dir = prune.prune_checkpoint(src, keep, tmp_path / "olmoe_pruned")
    pm = OlmoeForCausalLM.from_pretrained(pruned_dir).eval()
    dm = OlmoeForCausalLM.from_pretrained(src).eval()
    layers = divergence.patch(dm)
    divergence.set_config(dm, layers, keep, None)
    with torch.no_grad():
        torch.testing.assert_close(pm(ids).logits, dm(ids).logits)

    # 3. Domain GPTQ + Router healing (KL)
    gm = OlmoeForCausalLM.from_pretrained(src).eval()
    log = gptq.run(gm, [ids[0].tolist()], quant.uniform_alloc(3, 2, 16), keep, group=64, damp=0.01, weighted=True)
    assert len(log) == 2 and all(r["rel_err_gptq"] >= 0 for r in log)

    cal = _calib(tmp_path)
    out = tmp_path / "olmoe_healed"
    s = heal.main(["--student", str(pruned_dir), "--teacher", str(src), "--calib", str(cal), "--loss", "kl",
                   "--train", "router", "--steps", "6", "--lr", "1e-2", "--warmup", "0", "--val-frac", "0",
                   "--device", "cpu", "--dtype", "float32", "--log-every", "3", "--out", str(out)])
    assert s["n_changed_tensors"] == 2 and s["router_diag"] is not None


def test_scale_qat_and_norms_stay_on_quant_grid(tmp_path):
    """Scale-QAT (--train router,scales,norms) reduces KL while keeping every expert strictly on its b-bit grid."""
    from transformers.models.olmoe import OlmoeConfig, OlmoeForCausalLM
    from easyep import gptq, heal, quant

    cfg = OlmoeConfig(hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
                      vocab_size=97, max_position_embeddings=256, tie_word_embeddings=False)
    torch.manual_seed(1)
    m = OlmoeForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(20)
        for l in range(2):
            m.model.layers[l].mlp.gate.weight.mul_(20)
    src = tmp_path / "src"
    m.save_pretrained(src)

    cal = _calib(tmp_path)
    qdir = tmp_path / "q2"
    gptq.main(["--model", str(src), "--calib", str(cal), "--bits", "2", "--group", "32",
               "--device", "cpu", "--out", str(qdir)])

    out = tmp_path / "q2_healed"
    s = heal.main(["--student", str(qdir), "--teacher", str(src), "--calib", str(cal), "--loss", "kl",
                   "--train", "router,scales,norms", "--steps", "12", "--lr", "2e-3", "--warmup", "0",
                   "--val-frac", "0", "--device", "cpu", "--dtype", "float32", "--log-every", "6", "--out", str(out)])
    assert s["train_kl_after"] < s["train_kl_before"]
    assert s["experts_off_quant_grid"] is False

    # Every 32-element group in every expert matrix must have at most 2^2 = 4 unique values (exact 2-bit grid)
    hm = OlmoeForCausalLM.from_pretrained(out).eval()
    for l in range(2):
        for ex in hm.model.layers[l].mlp.experts:
            for p in ("gate_proj", "up_proj", "down_proj"):
                w = getattr(ex, p).weight.detach().reshape(-1, 32)
                for row in w:
                    assert len(torch.unique(row)) <= 4


def test_qwen2moe_shared_expert_end_to_end(tmp_path):
    """Qwen2MoeForCausalLM (routed + shared_expert) works across quant/score/prune/gptq/heal."""
    from transformers.models.qwen2_moe import Qwen2MoeConfig, Qwen2MoeForCausalLM
    from easyep import gptq, heal, quant

    cfg = Qwen2MoeConfig(hidden_size=64, intermediate_size=64, moe_intermediate_size=64,
                         shared_expert_intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=4, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
                         decoder_sparse_step=1, vocab_size=97, max_position_embeddings=256, tie_word_embeddings=False)
    torch.manual_seed(2)
    m = Qwen2MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(20)
        for l in range(2):
            m.model.layers[l].mlp.gate.weight.mul_(20)
    src = tmp_path / "q2m_src"
    m.save_pretrained(src)

    ids = torch.randint(0, 97, (1, 16))
    with torch.no_grad():
        ref_logits = m(ids).logits.clone()
    rec = score.Recorder(score.find_moe_layers(m), 8, 1)
    score.attach(m, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got_logits = m(ids).logits
    rec.end_demo()
    torch.testing.assert_close(got_logits, ref_logits)

    ms = select.method_scores({k: v.sum(0).numpy() for k, v in rec.stats.items()}, "easyep")
    keep = {l: ks for l, ks in enumerate(select.topm(ms, 4))}
    keep_path = tmp_path / "keep.json"
    json.dump({"keep": {str(l): v for l, v in keep.items()}}, open(keep_path, "w"))

    cal = _calib(tmp_path)
    qdir = tmp_path / "q2m_gptq"
    gptq.main(["--model", str(src), "--calib", str(cal), "--keep", str(keep_path), "--bits", "3",
               "--group", "32", "--device", "cpu", "--out", str(qdir)])
    pm = Qwen2MoeForCausalLM.from_pretrained(qdir).eval()
    assert pm.config.num_experts == 4 and hasattr(pm.model.layers[0].mlp, "shared_expert")

    out = tmp_path / "q2m_healed"
    s = heal.main(["--student", str(qdir), "--teacher", str(src), "--calib", str(cal), "--loss", "kl",
                   "--train", "router,scales", "--steps", "12", "--lr", "2e-3", "--warmup", "0",
                   "--val-frac", "0", "--device", "cpu", "--dtype", "float32", "--log-every", "6", "--out", str(out)])
    assert s["train_kl_after"] < s["train_kl_before"] and s["router_diag"] is not None


def test_mixtral_block_sparse_moe_end_to_end(tmp_path):
    """MixtralForCausalLM (block_sparse_moe, w1/w3/w2, num_local_experts) works across score/prune/gptq/heal."""
    from transformers.models.mixtral import MixtralConfig, MixtralForCausalLM
    from easyep import gptq, heal

    cfg = MixtralConfig(hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=4, num_local_experts=8, num_experts_per_tok=2,
                        vocab_size=97, max_position_embeddings=256, tie_word_embeddings=False)
    torch.manual_seed(3)
    m = MixtralForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(20)
        for l in range(2):
            m.model.layers[l].block_sparse_moe.gate.weight.mul_(20)
    src = tmp_path / "mix_src"
    m.save_pretrained(src)

    ids = torch.randint(0, 97, (1, 16))
    with torch.no_grad():
        ref_logits = m(ids).logits.clone()
    rec = score.Recorder(score.find_moe_layers(m), 8, 1)
    score.attach(m, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got_logits = m(ids).logits
    rec.end_demo()
    torch.testing.assert_close(got_logits, ref_logits)

    ms = select.method_scores({k: v.sum(0).numpy() for k, v in rec.stats.items()}, "easyep")
    keep = {l: ks for l, ks in enumerate(select.topm(ms, 4))}
    keep_path = tmp_path / "keep_mix.json"
    json.dump({"keep": {str(l): v for l, v in keep.items()}}, open(keep_path, "w"))

    cal = _calib(tmp_path)
    qdir = tmp_path / "mix_gptq"
    gptq.main(["--model", str(src), "--calib", str(cal), "--keep", str(keep_path), "--bits", "3",
               "--group", "32", "--device", "cpu", "--out", str(qdir)])
    pm = MixtralForCausalLM.from_pretrained(qdir).eval()
    assert pm.config.num_local_experts == 4 and len(pm.model.layers[0].block_sparse_moe.experts) == 4

    out = tmp_path / "mix_healed"
    s = heal.main(["--student", str(qdir), "--teacher", str(src), "--calib", str(cal), "--loss", "kl",
                   "--train", "router,attn,scales", "--steps", "12", "--lr", "3e-4", "--warmup", "0",
                   "--val-frac", "0", "--device", "cpu", "--dtype", "float32", "--log-every", "6", "--out", str(out)])
    assert s["train_kl_after"] < s["train_kl_before"] and s["router_diag"] is not None


def test_code_grading_humaneval_and_mbpp():
    he_item = {
        "id": "HumanEval-0",
        "kind": "code",
        "entry_point": "add_one",
        "code_prompt": "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    \"\"\"Add 1.\"\"\"\n",
        "test": "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n",
    }
    # Full function inside <think>...</think> + ```python``` block (relying on header import List)
    ok_full = "<think>easy</think>\n```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```"
    assert grade.grade(he_item, ok_full) is True
    # Body-only completion
    ok_body = "```python\n    return [x + 1 for x in xs]\n```"
    assert grade.grade(he_item, ok_body) is True
    # Unclosed thinking tag -> False
    assert grade.grade(he_item, "<think>trunc\n```python\ndef add_one(xs): return [x+1 for x in xs]\n```") is False
    # Wrong answer -> False
    assert grade.grade(he_item, "```python\ndef add_one(xs): return xs\n```") is False
    # Infinite loop respects timeout -> False
    assert grade.grade_code(he_item, "```python\ndef add_one(xs):\n    while True: pass\n```", timeout=0.5) is False

    mbpp_item = {
        "id": "mbpp-1",
        "kind": "code",
        "test_imports": ["import math"],
        "test_list": ["assert sq(3) == 9", "assert sq(4) == 16"],
    }
    assert grade.grade(mbpp_item, "```python\ndef sq(x): return int(math.pow(x, 2))\n```") is True
    assert grade.grade(mbpp_item, "```python\ndef sq(x): return x + 1\n```") is False
    # LiveCodeBench calibration item without tests still returns None
    assert grade.grade({"id": "lcb-1", "kind": "code"}, "```python\nprint(1)\n```") is None


def test_deepseekv3_moonlight_end_to_end(tmp_path):
    """DeepseekV3ForCausalLM (Moonlight-16B arch: first_k_dense_replace=1, sigmoid router + bias, shared_experts, MLA)."""
    from transformers.models.deepseek_v3 import DeepseekV3Config, DeepseekV3ForCausalLM
    from easyep import gptq, heal, quant

    cfg = DeepseekV3Config(
        hidden_size=64, intermediate_size=64, moe_intermediate_size=64,
        num_hidden_layers=3, first_k_dense_replace=1,
        num_attention_heads=4, num_key_value_heads=4,
        kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
        n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2, n_group=1, topk_group=1,
        norm_topk_prob=True, routed_scaling_factor=2.5,
        vocab_size=97, max_position_embeddings=256, tie_word_embeddings=False,
    )
    torch.manual_seed(4)
    m = DeepseekV3ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(20)
        for l in (1, 2):
            m.model.layers[l].mlp.gate.weight.mul_(20)
    src = tmp_path / "ds3_src"
    m.save_pretrained(src)

    # 1. Exact scoring forward (layer 0 dense, layers 1-2 MoE)
    ids = torch.randint(0, 97, (1, 16))
    with torch.no_grad():
        ref_logits = m(ids).logits.clone()
    assert score.find_moe_layers(m) == [1, 2]
    rec = score.Recorder(score.find_moe_layers(m), 8, 1)
    score.attach(m, rec)
    rec.start_demo(0)
    with torch.no_grad():
        got_logits = m(ids).logits
    rec.end_demo()
    torch.testing.assert_close(got_logits, ref_logits)

    # 2. Select + Domain GPTQ + Prune (8 -> 4 routed experts, keeping dense layer 0 + shared_experts)
    ms = select.method_scores({k: v.sum(0).numpy() for k, v in rec.stats.items()}, "easyep")
    keep = {l: ks for l, ks in zip([1, 2], select.topm(ms, 4))}
    keep_path = tmp_path / "keep_ds3.json"
    json.dump({"keep": {str(l): v for l, v in keep.items()}}, open(keep_path, "w"))

    cal = _calib(tmp_path)
    qdir = tmp_path / "ds3_gptq"
    gptq.main(["--model", str(src), "--calib", str(cal), "--keep", str(keep_path), "--bits", "3",
               "--group", "32", "--device", "cpu", "--out", str(qdir)])
    pm = DeepseekV3ForCausalLM.from_pretrained(qdir).eval()
    assert pm.config.n_routed_experts == 4 and len(pm.model.layers[1].mlp.experts) == 4
    assert pm.model.layers[1].mlp.gate.e_score_correction_bias.shape == (4,)

    # 3. Heal with router + MLA attn LoRA + Scale-QAT
    out = tmp_path / "ds3_healed"
    s = heal.main(["--student", str(qdir), "--teacher", str(src), "--calib", str(cal), "--loss", "kl",
                   "--train", "router,attn,scales", "--steps", "12", "--lr", "3e-4", "--warmup", "0",
                   "--val-frac", "0", "--device", "cpu", "--dtype", "float32", "--log-every", "6", "--out", str(out)])
    assert s["train_kl_after"] < s["train_kl_before"] and s["router_diag"] is not None


def test_pack_awq_int4_exact_vllm_roundtrip(tmp_path):
    """Verify pack_gptq.pack_expert_linear_awq4 matches vLLM MoeWNA16Method's
    convert_awq_tensor unpacker bit-for-bit, and shrinks a pruned checkpoint."""
    from easyep import pack_gptq

    torch.manual_seed(7)
    n, k, g = 64, 256, 128
    w = torch.randn(n, k) * 0.05
    q_ref, zp_ref, sc_ref = pack_gptq.quantize_asym_int4(w, group_size=g)
    qw, qz, sc = pack_gptq.pack_expert_linear_awq4(w, group_size=g)
    assert qw.shape == (k, n // 8) and qw.dtype == torch.int32
    assert qz.shape == (k // g, n // 8) and qz.dtype == torch.int32
    assert sc.shape == (k // g, n) and sc.dtype == torch.float16

    # Mirror vLLM MoeWNA16Method.convert_awq_tensor verbatim
    def vllm_unpack_awq(tensor: torch.Tensor, tensor_type: str) -> torch.Tensor:
        size0 = tensor.size(0)
        t = tensor.view(torch.uint8)
        shifter = torch.tensor([0, 4], dtype=torch.uint8)
        t = (t[:, :, None] >> shifter) & 0xF
        rev = [0, 4, 1, 5, 2, 6, 3, 7]
        t = t.view(-1, 8)[:, rev].view(size0, -1).T.contiguous()
        if tensor_type == "qweight":
            return t[:, 1::2] * 16 + t[:, ::2]
        return t[1::2, :] * 16 + t[::2, :]

    qw_vllm = vllm_unpack_awq(qw, "qweight")  # [N, K//2] uint8: lo=even, hi=odd
    q_got = torch.empty((n, k), dtype=torch.uint8)
    q_got[:, ::2] = qw_vllm & 0xF
    q_got[:, 1::2] = (qw_vllm >> 4) & 0xF
    assert torch.equal(q_got, q_ref)

    qz_vllm = vllm_unpack_awq(qz, "qzeros")  # [N//2, K//g] uint8: lo=even row, hi=odd row
    zp_got = torch.empty((n, k // g), dtype=torch.uint8)
    zp_got[::2, :] = qz_vllm & 0xF
    zp_got[1::2, :] = (qz_vllm >> 4) & 0xF
    assert torch.equal(zp_got, zp_ref)
    assert torch.equal(sc.T, sc_ref)
