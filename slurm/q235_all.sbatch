#!/bin/bash
# Qwen3-235B-A22B all-in-one 8-GPU study: Stage 1 (calib + full baselines) -> Stage 2 (score + select + divergence
# screen to locate collapse budget M*) -> Stage 3 (H-sel + teacher-free CE + medical + 3-bit Domain GPTQ + heal).
# Every step is idempotent (skips any finished summary/file), so restarts or a Stage-1 head start on scavenger never
# duplicate work. Uses $TMPDIR (jobtmp, 1 TB) when /dev/shm lacks space for a ~244 GB pruned checkpoint.
#
# usage:
#   source slurm/q235.env && mkdir -p "$WORK/logs"
#   FAST=0 FORCE=condo slurm/submit.sh -J q235-all --gres=gpu:8 --mem=400G -t 36:00:00 -o "$WORK/logs/%x-%j.out" slurm/q235_all.sbatch
#SBATCH -J q235-all
#SBATCH -c 16
#SBATCH --mem=400G
#SBATCH -t 36:00:00
#SBATCH -o /oscar/scratch/%u/easyep235/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/q235.env"
source "$HOME/easyep/slurm/common.sh"
[ "$MODEL" = Qwen/Qwen3-235B-A22B ] || { echo "MODEL mismatch: $MODEL"; exit 1; }

mkdir -p "$WORK"/{calib,scores,keep,div,eval,teacher,logs}

# Pick checkpoint scratch dir with >= 320 GB free (prefer /dev/shm if huge, else $TMPDIR jobtmp)
CKPT_ROOT=""
_SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
if [ "${_SHM_GB:-0}" -ge 350 ]; then
  CKPT_ROOT="/dev/shm/easyep235-${SLURM_JOB_ID:-$$}"
elif [ -n "${TMPDIR:-}" ]; then
  CKPT_ROOT="$TMPDIR/easyep235-${SLURM_JOB_ID:-$$}"
else
  CKPT_ROOT="/dev/shm/easyep235-${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$CKPT_ROOT"
echo "[q235] CKPT_ROOT=$CKPT_ROOT (shm_free=${_SHM_GB}G, TMPDIR=${TMPDIR:-unset})"
df -h /dev/shm ${TMPDIR:+"$TMPDIR"} 2>/dev/null || true
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

gen() { "$VLLM_PY" -m easyep.generate --model "$MODEL" --tp "$NGPU" "$@"; }

# =============================================================================
# STAGE 1: Calibration (25 demos/domain) + Full-model baselines
# =============================================================================
echo "================ STAGE 1: CALIB + FULL BASELINES ($(date)) ================"
for DOM in math medical; do
  B=$(calib_bench "$DOM")
  [ -f "$WORK/calib/$DOM/$B.summary.json" ] || \
    gen --benches "$B" --limit 25 --n 1 --save-tokens --tag "calib_$DOM" --out-dir "$WORK/calib/$DOM"
done
[ -f "$WORK/eval/full/hmmt25.summary.json" ] || \
  gen --benches aime24 aime25 hmmt25 --n 4 --tag full --out-dir "$WORK/eval/full"
[ -f "$WORK/eval/full/medqa_test.summary.json" ] || \
  gen --benches medqa_test --tag full --out-dir "$WORK/eval/full"

# =============================================================================
# STAGE 2: Score + Select + Divergence screen to pick collapse budget M*
# =============================================================================
echo "================ STAGE 2: SCORE + SELECT + DIVERGENCE ($(date)) ================"
for DOM in math medical; do
  [ -f "$WORK/scores/$DOM.npz" ] || \
    "$HF_PY" -m easyep.score --model "$MODEL" --calib "$WORK/calib/$DOM/$(calib_bench "$DOM").jsonl" \
      --out "$WORK/scores/$DOM.npz"
  for M in easyep gating frequency; do
    for K in 96 80 64 48 32; do
      [ -f "$WORK/keep/${DOM}_${M}_k${K}.json" ] || \
        "$HF_PY" -m easyep.select --scores "$WORK/scores/$DOM.npz" --method "$M" --keep "$K" \
          --out "$WORK/keep/${DOM}_${M}_k${K}.json"
    done
  done
done

if [ ! -f "$WORK/div/aime24.summary.json" ]; then
  "$HF_PY" -m easyep.divergence --model "$MODEL" --bench aime24 --full-dir "$WORK/eval/full" \
    --keep-dir "$WORK/keep" --device-map auto --n-seq 20 --topk-configs \
    --configs math_easyep_k96 math_easyep_k80 math_easyep_k64 math_easyep_k48 math_easyep_k32 \
              math_gating_k96 math_gating_k80 math_gating_k64 math_gating_k48 math_gating_k32 \
              math_frequency_k64 math_frequency_k48 \
    --out "$WORK/div/aime24.npz"
fi

if [ ! -f "$WORK/chosen_k.txt" ]; then
  "$HF_PY" - "$WORK/div/aime24.summary.json" "$WORK/chosen_k.txt" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["summary"]
print("[q235] AIME24 divergence screen (tv_samp):")
for k in (96, 80, 64, 48, 32):
    e = s.get(f"math_easyep_k{k}", {}).get("tv_samp")
    g = s.get(f"math_gating_k{k}", {}).get("tv_samp")
    f = s.get(f"math_frequency_k{k}", {}).get("tv_samp")
    print(f"  k={k:2d}: easyep={e}  gating={g}  freq={f}")

chosen = None
# Prefer the first budget where gating collapses (>=0.10) while EASY-EP stays healthy (<=0.08)
for k in (64, 48, 32, 80):
    e = s.get(f"math_easyep_k{k}", {}).get("tv_samp", 1.0)
    g = s.get(f"math_gating_k{k}", {}).get("tv_samp", 0.0)
    if g >= 0.10 and e <= 0.08:
        chosen = k
        break
if chosen is None:
    # Fallback: budget in (64, 48, 32) maximizing gating-easyep separation while easyep < 0.12
    cands = []
    for k in (64, 48, 32):
        e = s.get(f"math_easyep_k{k}", {}).get("tv_samp", 1.0)
        g = s.get(f"math_gating_k{k}", {}).get("tv_samp", 0.0)
        if e < 0.12:
            cands.append((g - e, k))
    chosen = max(cands)[1] if cands else 64
print(f"[q235] Chosen collapse budget M* = {chosen}")
open(sys.argv[2], "w").write(str(chosen) + "\n")
PY
fi
KSTAR=$(cat "$WORK/chosen_k.txt")
echo "[q235] Proceeding to Stage 3 at KSTAR=$KSTAR ($(date))"

# =============================================================================
# STAGE 3: Core H-sel + CE + Medical + Bonus 3-bit Domain GPTQ + Heal
# =============================================================================
run_cfg() {
  # run_cfg <dom> <method> <keep> <quant: none|g3> <heal: none|kl|ce> <n_override|-> <benches...>
  local DOM=$1 METHOD=$2 KEEP=$3 QUANT=$4 HEAL=$5 NARG=$6; shift 6
  local TAG="${DOM}_${METHOD}_k${KEEP}"
  [ "$QUANT" = g3 ] && TAG="${TAG}_g3-${DOM}-160k"
  [ "$HEAL" = kl ] && TAG="${TAG}_heal-router-200"
  [ "$HEAL" = ce ] && TAG="${TAG}_heal-ce-router-200"

  # Skip if every requested benchmark summary already exists
  local MISSING=0
  for b in "$@"; do
    [ -f "$WORK/eval/$TAG/$b.summary.json" ] || MISSING=1
  done
  if [ "$MISSING" = 0 ]; then
    echo "[q235] $TAG: all summaries exist, skipping"
    return 0
  fi

  echo "---- [q235] Building & evaluating $TAG on ($*) ($(date)) ----"
  local CKPT="$CKPT_ROOT/$TAG"
  local CALIB="$WORK/calib/$DOM/$(calib_bench "$DOM").jsonl"
  rm -rf "$CKPT" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  if [ "$QUANT" = g3 ]; then
    "$HF_PY" -m easyep.gptq --model "$MODEL" --keep "$WORK/keep/${DOM}_${METHOD}_k${KEEP}.json" \
      --calib "$CALIB" --bits 3 --max-tokens 160000 --device auto --out "$CKPT"
    cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" --keep "$WORK/keep/${DOM}_${METHOD}_k${KEEP}.json" --out "$CKPT"
  fi

  if [ "$HEAL" = kl ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 200 --device auto --teacher-device auto \
      --teacher-cache "$WORK/teacher/${DOM}__$(basename "$MODEL").pt" --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  elif [ "$HEAL" = ce ]; then
    "$HF_PY" -m easyep.heal --student "$CKPT" --calib "$CALIB" --loss ce \
      --train router --steps 200 --device auto --out "$CKPT.healed"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi

  local NFLAG=()
  [ "$NARG" != "-" ] && NFLAG=(--n "$NARG")
  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "$@" --tp "$NGPU" --tag "$TAG" \
    --out-dir "$WORK/eval/$TAG" "${NFLAG[@]}"
  rm -rf "$CKPT"
  echo "---- [q235] Finished $TAG ($(date)) ----"
}

echo "================ STAGE 3A: MATH H-SEL + CE (K=$KSTAR) ($(date)) ================"
M3=(aime24 aime25 hmmt25)
run_cfg math easyep    "$KSTAR" none none 4 "${M3[@]}"
run_cfg math gating    "$KSTAR" none kl   4 "${M3[@]}"
run_cfg math easyep    "$KSTAR" none kl   4 "${M3[@]}"
run_cfg math gating    "$KSTAR" none none 4 "${M3[@]}"
run_cfg math frequency "$KSTAR" none kl   4 "${M3[@]}"
run_cfg math gating    "$KSTAR" none ce   4 "${M3[@]}"

echo "================ STAGE 3B: MEDICAL HEALTHY + HEALED (K=$KSTAR) ($(date)) ================"
run_cfg medical easyep "$KSTAR" none none - medqa_test
run_cfg medical easyep "$KSTAR" none kl   - medqa_test

echo "================ STAGE 3C: BONUS 3-BIT DOMAIN GPTQ + HEAL (K=$KSTAR) ($(date)) ================"
run_cfg math easyep "$KSTAR" g3 kl 4 "${M3[@]}"

echo "================ STAGE 3D: MEDICAL COLLAPSED CONTROLS (K=$KSTAR) ($(date)) ================"
# Run collapsed gating controls last so 32K-token generations cannot block healthy/GPTQ stages.
run_cfg medical gating "$KSTAR" none kl   - medqa_test
run_cfg medical gating "$KSTAR" none none - medqa_test

echo "================ ALL 235B STAGES COMPLETE ($(date)) ================"
