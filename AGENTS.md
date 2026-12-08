# Guide for AI coding agents (and humans)

Read `README.md` first for the research question, pipeline, splits and headline results, [`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md) for the full visual walkthrough, and [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md) for tag decoding, JSON units, and copy-paste workflows. This file covers what you need to change code and run Oscar jobs safely.

## What this repo is

A from-scratch reproduction of EASY-EP (domain-specific MoE expert pruning, arXiv 2504.06792) on
**Qwen3-30B-A3B** (48 MoE layers × 128 routed experts, top-8, no shared experts), plus a phase-2 study of pruned
experts as self-speculative drafters. The compression study now spans ten MoE checkpoints, with all four domains
evaluated on six. The Python package is `src/easyep/` and GPU jobs use Slurm on Brown's Oscar cluster.

## Two Python environments (important)

| env | python | used for | why separate |
|---|---|---|---|
| `.venv` (`uv sync`) | 3.11 | `score`, `select`, `prune`, `divergence`, `viz`, tests | scoring hooks patch the transformers **4.x** `Qwen3MoeSparseMoeBlock` (ModuleList experts); `transformers<5` is pinned |
| `.venv-vllm` (`slurm/setup_env.sh`) | 3.12 | `generate` (calibration + eval) | vLLM 0.32.0+cu129 pins its own torch/transformers; Oscar's driver is CUDA ≤ 12.9 |

`slurm/common.sh` exposes them as `$HF_PY` and `$VLLM_PY`. Keep their imports separate. Qwen4, MiniCPM5,
LFM2.5 and GPT-OSS use a newer HF environment, and some use per-model vLLM Apptainer images. Refer to the
[architecture guide](docs/ARCHITECTURE_GUIDE.md#6-environments-and-testing-invariants) and each job script.

## Commands

```bash
uv sync && uv run pytest tests/                 # CPU-only
uv run python -m easyep.viz results --runs runs/eval --out figs/     # rebuild result figures + figs/results.csv
uv run python -m easyep.div_analysis --div runs/div --runs runs/eval --out figs/   # needs runs/div/*.npz (not in git)
```

Pipeline modules expose CLI help: `python -m easyep.<module> --help`.

## Data flow and file conventions (on Oscar, `$WORK=/oscar/scratch/$USER/easyep`)

```
$WORK/calib/<domain>/...           calibration generations with token ids    (generate --save-tokens)
$WORK/scores/<domain>.npz          importance stats [n_demo, L=48, N=128]     (score)
$WORK/keep/<tag>.json              per-layer kept expert indices              (select)
/dev/shm/easyep-<jobid>/<tag>/     pruned checkpoint, deleted at job end     (prune)
$WORK/eval/<tag>/<bench>.jsonl     generations + per-sample correctness       (generate)
$WORK/eval/<tag>/<bench>.summary.json   pass@1, mean_tokens, truncated_frac   ← copies committed under runs/eval/
$WORK/div/<bench>.npz              per-token divergence (phase 2)            (divergence)
$WORK/snr/<domain>.npz             per-expert quant sensitivity / functional SNR [L, N(, 3, bits)]   (snr)
$WORK/alloc/<name>.json            per-expert bit allocation                 (alloc)
$WORK/divq/<name>_<bench>.npz      divergence screen of quantized configs    (divergence --quant)
```

Tag format: `<domain>_<method>_k<M>` (e.g. `math_easyep_k64`), `mix_<method>_k64` for mixed-domain, `full` for the
unpruned model. Quantized configs append `_q<b>` (uniform RTN, e.g. `full_q4`, `math_easyep_k64_q3`) or
`_<alloc name>` (per-expert bits from `$WORK/alloc/<alloc name>.json`). Divergence configs add `@top<k>` for reduced active experts (e.g. `math_easyep_k64@top4`).

Benchmark names (`easyep/data.py`): calibration `aime23`, `gpqa_main_nodiamond`, `medqa_train`, `lcb_v3`;
eval `aime24`, `aime25`, `hmmt25`, `gpqa_diamond`, `medqa_test`, `humaneval`, `mbpp`; broader math `math500`, `gsm8k` (domain key `math_broad`). The domain→bench maps in `slurm/common.sh`
(`calib_bench`, `eval_benches`) must stay in sync with `data.py`.

Methods (`easyep/select.py: METHODS`): `random`, `frequency`, `gating`, `easyep`, `gnorm`, `gs`, `easyep_in`, `gs_in`.

## Invariants — don't break these

* **Simulated quantization.** Most RTN and GPTQ runs preserve quantized values in BF16 tensors and use analytic
  weight sizes. `pack_gptq.py` is the separate packed INT4 path. `tests/test_tiny.py` checks agreement between
  checkpoint quantization and the in-place divergence implementation.
* **Pruning equivalence.** Preserve each architecture's active top-k and routing rules when experts are deleted.
  Tests verify that the physically pruned Qwen3 checkpoint matches masking dropped router logits.
* **Disjoint calibration and evaluation.** Preserve the benchmark splits, including the GPQA Main minus Diamond
  filter. Use the same decoding settings and generation counts across runs being compared. Check the original
  benchmark job script for the settings used by each model.
* `regrade.py` must be called with the same `--benches` order / `--n` / `--limit` / `--seed` as the original
  generate run, since it walks the raw file positionally.

## Oscar / Slurm gotchas (already handled — keep the fixes)

* Submit through `slurm/submit.sh`. Configure `CONDO_ACCOUNT` and `CONDO_QOS` for your lab allocation.
  Without those settings the wrapper defaults to scavenger, where jobs are preemptible and requeued. Keep jobs
  idempotent. Use `FORCE=condo|scavenger|gpu|both` to select a mode.
* `VLLM_WORKER_MULTIPROC_METHOD=spawn`: forked vLLM EngineCore intermittently fails CUDA init.
* B200 + Triton: `TRITON_PTXAS_PATH` points at the CUDA-12.9 ptxas in the venv (bundled CUDA-13 ptxas segfaults).
* `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer would JIT-compile; no nvcc on nodes).
* Pruned checkpoints go to `/dev/shm` (scratch quota is 512 GB); `--mem=160G` accounts for tmpfs pages.
* Set `EXCLUDE` to the local list of nodes with cuInit failures.
* Eval jobs for collapsed configs take ~10–18 h because every sample runs to 32K tokens.

## What's in git vs not

Committed: code, Slurm scripts, `figs/` (PNG+PDF+CSVs), `runs/**/*.summary.json`, `runs/div/analysis/*.csv`.
Not committed (gitignored, live on Oscar): `*.npz`, `*.jsonl`, checkpoints, venvs. If you need them, ask a
teammate with Oscar access to rsync them from their `/oscar/scratch/$USER/easyep`.

`slurm/resubmit_*.sh` are dated one-off scripts kept for the record; don't treat them as the canonical workflow
(`slurm/run_all.sh` is).

## Results and live status

The [README](README.md#results) and [visual guide](docs/VISUAL_GUIDE.md) describe the checked-in results.
The [playbook](docs/AGENT_PLAYBOOK.md#2-how-to-decode-experiment-tags--result-files) maps each model to its
result directory. Use `squeue -u "$USER"` and `sacct` on Oscar for the current queue. The
[findings log](runs/FINDINGS.md) preserves historical run status and analysis.

Keep raw benchmark generations, credentials, local agent state, and cluster account details out of public
exports. Paths recorded in the saved run metadata use `$USER` as a placeholder.
