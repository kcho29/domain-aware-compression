# Codebase Architecture & Technical Reference

This document explains how the `easyep` Python package (`src/easyep/`) works end-to-end: the mathematical formulation of each stage, how the package handles separate and fused expert layouts, the runtime environments on Oscar, and the invariants enforced by `tests/`.

---

## 1. End-to-End Pipeline & Data Flow

Every stage in `src/easyep/` is exposed as a standalone CLI (`python -m easyep.<module> --help`). Heavy artifacts (`*.npz`, `*.jsonl`, pruned/quantized checkpoints) live in scratch (`$WORK=/oscar/scratch/$USER/easyep*`), while compact evaluation summaries (`*.summary.json`, `easyep_quant.json`, `easyep_heal.json`) are committed under `runs/`.

```mermaid
flowchart TB
    subgraph S0["0. Calibration Generation (.venv-vllm)"]
        G1["generate.py --save-tokens<br/>Domain prompts -> token IDs"]
    end
    subgraph S1["1. Scoring & Selection (.venv HF)"]
        SC["score.py<br/>Patched MoE forward -> scores/<domain>.npz"]
        SL["select.py<br/>EASY-EP / Gating / Freq / Random -> keep/<tag>.json"]
    end
    subgraph S2["2. Checkpoint Surgery & Quantization (.venv HF)"]
        PR["prune.py<br/>Safetensors surgery -> /dev/shm/<tag>/"]
        QN["quant.py (RTN) or gptq.py (Domain GPTQ)<br/>Fake-quant bf16 weights + easyep_quant.json"]
    end
    subgraph S3["3. Healing & Scale-QAT (.venv HF)"]
        HL["heal.py<br/>Router / LoRA / QuantScaleLinear / MasterNorm<br/>KL or teacher-free CE -> easyep_heal.json"]
    end
    subgraph S4["4. Evaluation & Analysis (.venv-vllm & .venv HF)"]
        EV["generate.py + grade.py<br/>Math / MCQ / Isolated Python Code -> *.summary.json"]
        VZ["viz.py / viz_cross.py / viz_slides.py / paired.py"]
    end

    G1 --> SC --> SL --> PR --> QN --> HL --> EV --> VZ
```

---

## 2. Multi-Architecture MoE Support

Sparse MoE implementations in Hugging Face `transformers` differ in module naming, routing nonlinearity, shared experts, dense warm-up layers, and attention projection layouts. All core modules (`score.py`, `prune.py`, `quant.py`, `gptq.py`, `heal.py`) abstract over these differences using a shared inspection pattern:

| Model Family | HF Config Key(s) | MoE Block Path | Expert Weights | Router Type | Shared Experts | Dense Prefix | Attention Type |
|---|---|---|---|---|---|---|---|
| **Qwen3-30B-A3B** / **Qwen3-235B-A22B** | `num_experts` (128), `num_experts_per_tok` (8) | `layer.mlp` (`gate`, `experts`) | `gate_proj`, `up_proj`, `down_proj` | Renormalized Softmax | None | 0 | GQA (`q/k/v/o_proj`) |
| **OLMoE-1B-7B** | `num_experts` (64), `num_experts_per_tok` (8) | `layer.mlp` (`gate`, `experts`) | `gate_proj`, `up_proj`, `down_proj` | Softmax (unnorm / configurable) | None | 0 | GQA (`q/k/v/o_proj`) |
| **Mixtral-8x7B** | `num_local_experts` (8), `num_experts_per_tok` (2) | `layer.block_sparse_moe` (`gate`, `experts`) | `w1`, `w3`, `w2` | Renormalized Softmax | None | 0 | GQA (`q/k/v/o_proj`) |
| **DeepSeek-V2-Lite** | `n_routed_experts` (64), `num_experts_per_tok` (6) | `layer.mlp` (`gate`, `experts`, `shared_experts`) | `gate_proj`, `up_proj`, `down_proj` | Unnormalized Softmax (`DeepseekV2MoEGate`) | 2 (`shared_experts`) | 1 (`first_k_dense_replace=1`) | MLA (`q_proj`, `kv_a/b_proj`, `o_proj`) |
| **Moonlight-16B** (`DeepSeek-V3` arch) | `n_routed_experts` (64), `num_experts_per_tok` (6) | `layer.mlp` (`gate`, `experts`, `shared_experts`) | `gate_proj`, `up_proj`, `down_proj` | Sigmoid + `e_score_correction_bias` (`DeepseekV3TopkRouter`) | 2 (`shared_experts`) | 1 (`first_k_dense_replace=1`) | MLA (`q_proj`, `kv_a/b_proj`, `o_proj`) |
| **Qwen2-MoE** (supported & unit-tested) | `num_experts`, `num_experts_per_tok` | `layer.mlp` (`gate`, `experts`, `shared_expert`, `shared_expert_gate`) | `gate_proj`, `up_proj`, `down_proj` | Softmax | 1 gated (`shared_expert`) | 0 | GQA |

The table covers the separate-expert layouts. The newer evaluation scripts also handle fused expert tensors:

| Family | Checkpoint handling |
|---|---|
| **Qwen4-35B-A3B** | Text-MoE experts are stored in fused tensors. The loader selects the conditional-generation class, and pruning handles the text model's configuration and router tensors. |
| **MiniCPM5-15B-A2.5B** | Fused expert weights and custom routing. The model-specific job provides newer Transformers and a vLLM image. |
| **LFM2.5-8B-A1B** | Fused expert weights and custom routing. Scoring and healing use the model's supported Transformers release. |
| **GPT-OSS-20B** | Fused expert weights use a transposed layout. The HF path dequantizes MXFP4 for scoring and compression. Full-model evaluation uses the official MXFP4 baseline. |

Check [scoring and model loading](../src/easyep/score.py), [checkpoint pruning](../src/easyep/prune.py), and [fused-expert quantization and healing](../src/easyep/heal.py).

### Key Architectural Details Handled Automatically
- **Router bias slicing (`prune.py`):** For DeepSeek-V3 / Moonlight, `prune.py` slices both the router weight (`gate.weight`) and `gate.e_score_correction_bias` alongside the kept expert indices so top-k routing after pruning is bit-exact with masking dropped logits to $-\infty$.
- **Dense warm-up layers:** Models with `first_k_dense_replace > 0` (DeepSeek-V2-Lite, Moonlight) skip layer 0 during expert scoring, pruning, GPTQ, and router healing while preserving the dense MLP intact.
- **vLLM MLA backend (`generate.py`):** Controlled via `EASYEP_ATTN` env var (defaults to `TRITON_ATTN`; set `EASYEP_ATTN=TRITON_MLA` for DeepSeek-V2 / Moonlight MLA models).

---

## 3. Mathematical Formulation of Each Stage

### Stage 1: EASY-EP Expert Scoring & Selection (`score.py`, `select.py`)
For each calibration sequence $d \in \{1, \dots, D\}$, token $t$, MoE layer $\ell$, and routed expert $j$, the patched MoE forward pass records five statistics per demo (`scores/<domain>.npz`, shape `[D, L, N]`):
- `freq`: routing selection count $\sum_t \mathbb{1}[j \in \text{TopK}(h_t)]$
- `gating`: $\sum_t g_{t,j}$
- `gnorm`: $\sum_t g_{t,j} \|e_{t,j}\|_2$
- `gs`: $\sum_t g_{t,j} s_t$
- `easyep`: $\sum_t g_{t,j} \|e_{t,j}\|_2 \, s_t$, where $s_t = 1 - \cos(h_t,\, h_t + \text{MoE}_\ell(h_t))$ is the residual directional shift.

`select.py` ranks experts per layer using the chosen method (`easyep`, `gating`, `frequency`, `gnorm`, `gs`, `random`, or mixed-domain Eq. 4 normalization across domains) and writes the top-$K$ kept indices per layer to `keep/<tag>.json`.

### Stage 2: Safetensors Surgery (`prune.py`) & Quantization (`quant.py`, `gptq.py`)
- **Pruning (`prune.py`):** Copies non-expert tensors verbatim, reindexes kept experts `0..K-1`, slices router weights/biases, updates `config.json` (`num_experts` / `num_local_experts` / `n_routed_experts`), and isolates router weights into a dedicated shard so healing can overwrite them quickly.
- **Analytic Memory Accounting (`quant.py`):** Expert linear layers are **fake-quantized** (asymmetric group-128 RTN or GPTQ, dequantized back to `bf16` for exact vLLM kernel compatibility). `quant.model_bytes` computes exact GPTQ group-128 storage: $b$-bit packed weights + 16-bit scale + $b$-bit zero-point per 128 elements, with all non-expert tensors (embeddings, attention, norms, routers, shared experts) stored in `bf16`.
- **Domain-Calibrated Routed GPTQ (`gptq.py`):** Streams 160k domain calibration tokens layer by layer through the pruned model, accumulating **gate-squared weighted Hessians** per surviving expert:
  $$H_{\ell, j} = \sum_{t:\, j \in \text{TopK}(t)} g_{t,j}^2 \, x_t x_t^\top + \lambda I$$
  and applies Cholesky-based block-128 GPTQ updates sequentially across layers (feeding quantized layer $\ell$'s outputs into layer $\ell+1$).
  - **OOM & NaN Hardening:** Automatically chunks experts by matrix width (`d >= 8192` → 1 expert at a time for Mixtral's $14336 \times 14336$ `down_proj`; `d >= 4096` → 8; else 16), empties CUDA cache between layers, and uses `torch.linalg.cholesky_ex` + `torch.isfinite(Q)` per-expert RTN fallback so an ill-conditioned Hessian never poisons downstream layers with NaNs.

### Stage 3: Router Healing (`heal.py`)
Freezes expert weights and optimizes a small parameter subset (`--train router`, or combinations of `router,attn,scales,norms`) on the same 25 calibration demos (20 train / 5 val, zero eval leakage):
- **Distillation objective (`--loss kl`):** Pre-caches the top-64 teacher log-probabilities per token from the full model on CPU/disk, then minimizes forward KL divergence $D_{\text{KL}}(p_{\text{full}}(\cdot \mid x_{<t}) \,\|\, p_{\text{comp}}(\cdot \mid x_{<t}))$ with cosine LR decay and best-val-KL checkpointing.
- **Teacher-free objective (`--loss ce`):** Standard next-token cross-entropy on the calibration sequences (zero teacher memory overhead; retains 92–97% of KL healing gains).
- **Diagnostics (`easyep_heal.json`):** Logs `val_kl_before`, `val_kl_after`, wall-clock time, and per-layer `router_diag` (relative weight norm change $\|\Delta W\|/\|W\|$, top-k flip fraction, routing entropy, dead-expert counts).

### Stage 4: Exact Bit-Budget-Preserving Scale-QAT (`heal.py --train scales`)
When pruning + 3-bit/2-bit quantization pushes `val_kl_after` into the Edge zone ($0.07\text{–}0.25$), `QuantScaleLinear` unlocks extra accuracy at **literally zero extra storage bytes**:
1. Decomposes every quantized expert weight matrix on the exact $b$-bit grid:
   $$W = s_0 \odot (Q - z), \qquad Q - z \in \mathbb{Z} \text{ stored frozen as } \texttt{int8}$$
2. Parameterizes each per-group `fp16` scale in **log-multiplier space** starting at identity ($\delta = 0$):
   $$s = \text{STE}_{\text{fp16}}\!\left(s_0 \cdot \exp(\text{clamp}(\delta, -2, 2))\right)$$
3. Optimizes $\delta$ (alongside `router`, merged attention LoRA `attn`, and `MasterNorm` RMSNorm gains) under the same KL objective, then writes back $W' = \text{fp16}(s) \odot (Q - z)$ in `bf16`. Because $(Q - z)$ never changes and $s$ stays `fp16`, the model remains **bit-exact on the $b$-bit GPTQ grid** (`tests/test_tiny.py::test_scale_qat_and_norms_stay_on_quant_grid`).

---

## 4. Benchmarks, Zero-Leakage Splits & Code Grading (`data.py`, `grade.py`)

| Domain | Calibration Split (`score` / `gptq` / `heal`) | Evaluation Benchmark(s) | Grader (`grade.py`) |
|---|---|---|---|
| **Math (Competition)** | `aime23` (25–30 demos) | `aime24`, `aime25`, `hmmt25` | Symbolic/numeric `\boxed{}` extraction + SymPy equivalence |
| **Math (Broad / Small MoE)** | `gsm8k_train` (count varies by run) | `gsm8k` (1,319), `math500` (500) | `\boxed{}` / final numeric & SymPy grading |
| **Science** | `gpqa_main_nodiamond` (GPQA-Main minus Diamond) | `gpqa_diamond` (198) | Strict MCQ letter extraction |
| **Medical** | `medqa_train` | `medqa_test` (1,273) | Strict MCQ letter extraction |
| **Code (Python)** | `lcb_v3` (release-v3 additions) or `mbpp_train` (Moonlight/DeepSeek-V2-Lite, 120) | `humaneval` (164), `mbpp` (257 sanitized) | Isolated `python -I` subprocess execution (`grade_code`, 5s timeout, `<think>` stripping, full + body-only HumanEval handling) |

---

## 5. Module Index (`src/easyep/`)

| Module | Responsibility |
|---|---|
| `data.py` | Dataset loaders & leakage-free calibration/eval splits (`aime23`..`mbpp`) |
| `generate.py` | vLLM inference and live grading. See job scripts for decoding and context settings. |
| `grade.py` | Math symbolic/numeric, MCQ, and subprocess-based Python execution graders |
| `regrade.py` | Re-grade existing `.jsonl` generations positionally without re-running vLLM |
| `score.py` | Patched MoE forward recording per-demo expert-importance statistics |
| `select.py` | Expert selection algorithms (`easyep`, `gating`, `frequency`, `random`, ablations, mixed Eq. 4) |
| `prune.py` | Safetensors checkpoint surgery producing physically smaller MoE checkpoints |
| `quant.py` | Group-128 asymmetric RTN fake-quantization + exact analytic `model_bytes` |
| `gptq.py` | Domain-calibrated sequential routed-Hessian GPTQ with chunking + Cholesky NaN fallback |
| `pack_gptq.py` | Export packed asymmetric INT4 expert weights in the AWQ layout used by vLLM MoE WNA16 |
| `heal.py` | Router, LoRA, `QuantScaleLinear` Scale-QAT, and `MasterNorm` healing (KL + teacher-free CE) |
| `merge.py` | Expert permutation alignment & usage-weighted merging (negative result ablation) |
| `snr.py` / `alloc.py` | Per-expert quantization functional SNR + Lagrangian mixed-precision bit allocation |
| `divergence.py` / `div_analysis.py` | Phase 2 teacher-forced token TV/KL divergence & self-speculative drafting analysis |
| `paired.py` / `predict.py` | Problem-level paired bootstrap significance tests & damage prediction |
| `bench_speed.py` | Controlled same-GPU vLLM throughput benchmark (`runs/speed/`) |
| `viz.py` / `viz_cross.py` / `viz_slides.py` | Rebuild all paper figures, cross-model figures, CSVs, and slide deck assets |

---

## 6. Environments and testing invariants

| Environment | Python | Packages | Modules |
|---|---|---|---|
| `.venv` (`uv sync`) | 3.11 | `transformers<5`, PyTorch, matplotlib, pytest | `score`, `select`, `prune`, `quant`, `gptq`, `heal`, `divergence`, `viz*`, `tests/` |
| `.venv-vllm` (`slurm/setup_env.sh`) | 3.12 | vLLM 0.32.0 + CUDA 12.9 `ptxas` | `generate` (calibration & eval), `bench_speed` |

The table describes the default setup. Qwen4 and MiniCPM5 use model-specific Apptainer images and a newer
Transformers environment. LFM2.5 and GPT-OSS also override the HF Python interpreter. Provision the required
runtime before submitting these jobs. See [Qwen4](../slurm/qwen4_multidomain.sbatch),
[MiniCPM5](../slurm/minicpm5_all.sbatch), [LFM2.5](../slurm/lfm25_all.sbatch), and
[GPT-OSS](../slurm/gptoss20b_all.sbatch).

**CPU checks (`uv run pytest tests/`):**

1. **Bit-exact pruning equivalence:** Running the physically pruned checkpoint equals masking dropped experts' router logits to $-\infty$ in the full model (`test_tiny.py`).
2. **Bit-exact scoring forward:** Patched MoE scoring hooks produce outputs identical to unpatched `transformers` forward passes.
3. **Fake-quant parity:** `quant.py` checkpoint fake-quantization agrees exactly with `divergence.ExpertQuantizer` in-place quantization.
4. **Scale-QAT grid fidelity:** `QuantScaleLinear` keeps every weight strictly on the $b$-bit integer grid with `fp16` scales (`test_scale_qat_and_norms_stay_on_quant_grid`).
5. **Multi-architecture end-to-end tests:** Synthetic tiny models verify `Qwen3Moe`, `Olmoe`, `Qwen2Moe`, `Mixtral`, and `DeepseekV3` (Moonlight) through `score → select → prune → quant → gptq → heal`.
6. **Code grading:** Verified for HumanEval (full definition, function body, and `<think>` tags) and MBPP (imports, assertions, and timeout handling). `python -I` isolates Python startup and import settings. Use an execution environment with OS-level isolation when running untrusted generated programs.
7. **Fused MoE paths:** Synthetic fixtures exercise newer router and fused-weight handling in [test_qwen4.py](../tests/test_qwen4.py).
