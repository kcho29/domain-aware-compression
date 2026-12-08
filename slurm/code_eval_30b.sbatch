#!/bin/bash
# Coding Evaluation Suite on Qwen3-30B-A3B (HumanEval 164 + MBPP sanitized 257 = 421 problems, T=0.2):
#   1) Baseline: full (61.1 GB)
#   2) OOD coding transfer of our Math & Mixed models (32.1 GB & 8.8 GB!)
#   3) In-domain Code compression (calibrated on existing disjoint lcb_v3 demos & scores/code.npz!):
#      - H-sel on Code: easyep vs gating (± router heal)
#      - 7x compression: RTN q3 vs Domain GPTQ 3-bit + Router Heal vs Scale-QAT (8.8 GB & 7.4 GB!)
# All steps are idempotent (skip existing summaries).
#SBATCH -J q30b-code
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 10:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"

CKPT_ROOT="/dev/shm/easyep-code-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

BENCHES=(humaneval mbpp)
MAXLEN=16384

# Ensure code keep files exist (from existing $WORK/scores/code.npz!)
for M in easyep gating frequency; do
  for K in 64 48; do
    [ -f "$WORK/keep/code_${M}_k${K}.json" ] || \
      "$HF_PY" -m easyep.select --scores "$WORK/scores/code.npz" --method "$M" --keep "$K" \
        --out "$WORK/keep/code_${M}_k${K}.json"
  done
done

# 1. Full unpruned baseline (only shard 0 / unsharded runs full)
if [ "${SHARD_I:-0}" = "0" ] && { [ ! -f "$WORK/eval/full/humaneval.summary.json" ] || [ ! -f "$WORK/eval/full/mbpp.summary.json" ]; }; then
  echo "==== [code] Full model baseline ($(date)) ===="
  "$VLLM_PY" -m easyep.generate --model "$MODEL" --benches "${BENCHES[@]}" --tp "$NGPU" \
    --max-model-len "$MAXLEN" --tag full --out-dir "$WORK/eval/full"
fi

_IDX=0
run_code_cfg() {
  # run_code_cfg <tag> <keep_json> <quant:none|q3|g3> <qdom> <heal_dom|none> <train_groups|none> <steps> <lr>
  _IDX=$((_IDX + 1))
  [ -n "${SHARD_N:-}" ] && [ $(( (_IDX - 1) % SHARD_N )) -ne "${SHARD_I:-0}" ] && return 0
  local TAG=$1 KEEP=$2 QUANT=$3 QDOM=$4 HDOM=$5 TGROUPS=$6 STEPS=$7 LR=$8
  if [ -f "$WORK/eval/$TAG/humaneval.summary.json" ] && [ -f "$WORK/eval/$TAG/mbpp.summary.json" ]; then
    echo "[code] $TAG done, skipping"; return 0
  fi
  echo "==== [code] Building & evaluating $TAG ($(date)) ===="
  local CKPT="$CKPT_ROOT/$TAG"
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ]; then
    local QCAL="$WORK/calib/$QDOM/$(calib_bench "$QDOM").jsonl"
    "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$KEEP" --calib "$QCAL" \
      --bits 3 --max-tokens 160000 --out "$CKPT"
    [ -f "$WORK/eval/$TAG/easyep_quant.json" ] || cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [ "$QUANT" = q3 ]; then
    "$HF_PY" -m easyep.quant --model "$MODEL" --keep "$KEEP" --bits 3 --out "$CKPT"
    [ -f "$WORK/eval/$TAG/easyep_quant.json" ] || cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$KEEP" --out "$CKPT"
  fi

  if [ "$HDOM" != "none" ]; then
    local HCAL="$WORK/calib/$HDOM/$(calib_bench "$HDOM").jsonl"
    local TCACHE="$WORK/teacher/${HDOM}__Qwen3-30B-A3B.pt"
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$HCAL" --loss kl \
      --train "$TGROUPS" --steps "$STEPS" --lr "$LR" --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    [ -f "$WORK/eval/$TAG/easyep_heal.json" ] || cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "${BENCHES[@]}" --tp "$NGPU" \
    --max-model-len "$MAXLEN" --tag "$TAG" --out-dir "$WORK/eval/$TAG"
  rm -rf "$CKPT"
  echo "==== [code] Finished $TAG ($(date)) ===="
}

# --- PART A: OOD Coding Transfer of Math & Mixed models ---
run_code_cfg "math_easyep_k64"                                    "$WORK/keep/math_easyep_k64.json" none none none   none 0   0
run_code_cfg "math_easyep_k64_g3-math-160k_heal-router-200"       "$WORK/keep/math_easyep_k64.json" g3   math math   router 200 1e-4
run_code_cfg "mix_easyep_k64"                                     "$WORK/keep/mix_easyep_k64.json"  none none none   none 0   0

# --- PART B: In-Domain Code Compression (calibrated on lcb_v3, evaluated on HumanEval + MBPP) ---
run_code_cfg "code_easyep_k64"                                    "$WORK/keep/code_easyep_k64.json" none none none   none 0   0
run_code_cfg "code_easyep_k64_q3"                                 "$WORK/keep/code_easyep_k64.json" q3   none none   none 0   0
run_code_cfg "code_easyep_k64_g3-code-160k_heal-router-200"       "$WORK/keep/code_easyep_k64.json" g3   code code   router 200 1e-4
run_code_cfg "code_easyep_k64_g3-code-160k_heal-router+attn+scales+norms-250" \
                                                                  "$WORK/keep/code_easyep_k64.json" g3   code code   "router,attn,scales,norms" 250 1e-4
run_code_cfg "code_easyep_k48_g3-code-160k_heal-router+attn+scales+norms-250" \
                                                                  "$WORK/keep/code_easyep_k48.json" g3   code code   "router,attn,scales,norms" 250 1e-4
run_code_cfg "code_gating_k64"                                    "$WORK/keep/code_gating_k64.json" none none none   none 0   0
run_code_cfg "code_gating_k64_heal-router-200"                    "$WORK/keep/code_gating_k64.json" none none code   router 200 1e-4

echo "================ Qwen3-30B CODING SUITE COMPLETE ($(date)) ================"
