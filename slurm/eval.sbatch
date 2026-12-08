#!/bin/bash
# Evaluate one model configuration.
# usage: sbatch [partition flags] slurm/eval.sbatch full <benches...>
#        sbatch [partition flags] slurm/eval.sbatch <score-domain(s), comma-sep> <method> <keep> <benches...>
#   e.g. slurm/eval.sbatch math easyep 64 aime24 aime25 hmmt25
#        slurm/eval.sbatch math,science,medical easyep 64 aime24 gpqa_diamond medqa_test   (mixed-domain)
# Expert quantization (easyep.quant, RTN fake-quant), on top of either form:
#   BITS=4 slurm/eval.sbatch ...                     uniform bits         -> tag suffix _q4
#   ALLOC=$WORK/alloc/<name>.json slurm/eval.sbatch  per-expert bit map   -> tag suffix _<name>
# GPTQ instead of RTN (easyep.gptq): GPTQ=<domain>|wikitext2 [GPTQ_TOKENS=160000] BITS=b slurm/eval.sbatch ...
#   -> tag suffix _g<b>-<calib>-<tokens/1000>k  (domain calib = $WORK/calib/<domain>/<calib bench>.jsonl)
# MERGE=1 (pruned forms only): fold dropped experts into kept ones (easyep.merge) instead of dropping -> tag + _merge;
#   composes with BITS (RTN on the merged experts).
# HEAL=router|router,attn|router,attn,experts [HEAL_STEPS=200]: distil the full model into the compressed one on the
#   domain's calibration text (easyep.heal)
#   -> tag + _heal-<groups>-<steps>.  Uses $WORK/calib/<domain>/<calib bench>.jsonl.  The teacher runs once up front
#   (cached in $WORK/teacher/, reused by later heal jobs) and is freed before the student loads, so one GPU that fits
#   the full model is enough. Models larger than one GPU (Qwen3-235B): HEAL_DEV=auto HEAL_TDEV=auto (shard over GPUs).
# N=<samples per problem> overrides the per-benchmark default (cheap baselines for collapsed configs; easyep.paired
#   compares per-problem means, so different n on the two sides is fine, just noisier).
# Method "joint" (easyep.alloc --drop-weight) uses the prebuilt $WORK/keep/<dom>_joint_k<M>.json instead of select.
#SBATCH -J easyep-eval
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 23:59:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
# --mem: ~96G for vLLM + up to ~30G pruned checkpoint held in /dev/shm (tmpfs pages are charged to the job).
# Quantized *unpruned* checkpoints are 61 GB in /dev/shm: submit those with --mem=220G.
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"

KEEPARG=()
if [ "$1" = "full" ]; then
  TAG=full; shift
else
  DOMS=$1 METHOD=$2 KEEP=$3; shift 3
  NAME=$([ "${DOMS//,/}" = "$DOMS" ] && echo "$DOMS" || echo mix)
  TAG="${NAME}_${METHOD}_k${KEEP}"
  SCORES=$(for d in ${DOMS//,/ }; do printf "%s " "$WORK/scores/$d.npz"; done)
  if [ "$METHOD" = joint ]; then
    [ -f "$WORK/keep/$TAG.json" ] || { echo "missing $WORK/keep/$TAG.json (run easyep.alloc --drop-weight)"; exit 1; }
  else
    "$HF_PY" -m easyep.select --scores $SCORES --method "$METHOD" --keep "$KEEP" --out "$WORK/keep/$TAG.json"
  fi
  KEEPARG=(--keep "$WORK/keep/$TAG.json")
fi

QARG=()
if [ -n "${GPTQ:-}" ]; then
  [ -n "${BITS:-}" ] || { echo "GPTQ needs BITS"; exit 1; }
  NTOK=${GPTQ_TOKENS:-160000}
  TAG="${TAG}_g${BITS}-${GPTQ}-$((NTOK / 1000))k"
  if [ "$GPTQ" = wikitext2 ]; then
    CAL=(--calib-text wikitext2)
  else
    CAL=(--calib "${CALIB_FILE:-$WORK/calib/$GPTQ/$(calib_bench "$GPTQ").jsonl}")
  fi
  QARG=(--bits "$BITS" --max-tokens "$NTOK" "${CAL[@]}" ${GPTQ_DEV:+--device "$GPTQ_DEV"})
elif [ -n "${BITS:-}" ]; then TAG="${TAG}_q${BITS}"; QARG=(--bits "$BITS")
elif [ -n "${ALLOC:-}" ]; then A=$(basename "$ALLOC" .json); TAG="${TAG}_${A##*__}"; QARG=(--alloc "$ALLOC"); fi

CALDOM=${NAME:-}
if [ -n "${MERGE:-}" ]; then
  [ "${TAG#full}" != "$TAG" ] && { echo "MERGE needs a pruned config"; exit 1; }
  [ -n "${GPTQ:-}" ] && { echo "MERGE + GPTQ not supported"; exit 1; }
  TAG="${TAG/_k${KEEP}/_k${KEEP}_merge}"
fi
if [ -n "${HEAL:-}" ]; then
  [ -n "$CALDOM" ] || { echo "HEAL needs a domain (pruned form)"; exit 1; }
  _HLOSS=${HEAL_LOSS:-kl}
  _HPRE=$([ "$_HLOSS" = kl ] && echo "heal" || echo "heal-${_HLOSS}")
  TAG="${TAG}_${_HPRE}-${HEAL//,/+}-${HEAL_STEPS:-200}"
fi
CALIB="${CALIB_FILE:-$WORK/calib/$CALDOM/$(calib_bench "$CALDOM" 2>/dev/null || true).jsonl}"

if [ "$TAG" = full ]; then
  CKPT=$MODEL
else
  # Checkpoints (9-61 GB for 30B; ~244 GB for 235B k64) go to node-local RAM by default.
  # Override with CKPT_ROOT=$TMPDIR/... if /dev/shm lacks space (e.g. Qwen3-235B).
  if [ -z "${CKPT_ROOT:-}" ]; then
    CKPT_ROOT="/dev/shm/easyep-${SLURM_JOB_ID:-$$}"
    _SHM_GB=$(df -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)
    _NEED_GB=$([[ "$MODEL" == *235B* ]] && echo 280 || echo 70)
    if [ "${_SHM_GB:-0}" -lt "$_NEED_GB" ] && [ -n "${TMPDIR:-}" ]; then
      echo "[eval] /dev/shm has only ${_SHM_GB}G free (need ~${_NEED_GB}G); falling back to TMPDIR=$TMPDIR"
      CKPT_ROOT="$TMPDIR/easyep-${SLURM_JOB_ID:-$$}"
    fi
  fi
  CKPT="$CKPT_ROOT/$TAG"
  trap 'rm -rf "$CKPT_ROOT"' EXIT
  trap 'exit 143' TERM INT   # make preemption/scancel run the EXIT cleanup
  if [ -n "${MERGE:-}" ]; then
    "$HF_PY" -m easyep.merge --model "$MODEL" "${KEEPARG[@]}" --calib "$CALIB" --out "$CKPT_ROOT/merged"
    mkdir -p "$WORK/eval/$TAG" && cp "$CKPT_ROOT/merged/easyep_merge.json" "$WORK/eval/$TAG/"
    if [ ${#QARG[@]} -gt 0 ]; then
      "$HF_PY" -m easyep.quant --model "$CKPT_ROOT/merged" "${QARG[@]}" --out "$CKPT" && rm -rf "$CKPT_ROOT/merged"
      cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
    else
      mv "$CKPT_ROOT/merged" "$CKPT"
    fi
  elif [ -n "${GPTQ:-}" ]; then
    "$HF_PY" -m easyep.gptq --model "$MODEL" "${KEEPARG[@]}" "${QARG[@]}" --out "$CKPT"
    mkdir -p "$WORK/eval/$TAG" && cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  elif [ ${#QARG[@]} -gt 0 ]; then
    "$HF_PY" -m easyep.quant --model "$MODEL" "${KEEPARG[@]}" "${QARG[@]}" --out "$CKPT"
    mkdir -p "$WORK/eval/$TAG" && cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"
  else
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KEEPARG[@]}" --out "$CKPT"
  fi
  if [ -n "${HEAL:-}" ]; then
    _TCACHE=()
    [ "${HEAL_LOSS:-kl}" = kl ] && _TCACHE=(--teacher-cache "$WORK/teacher/${CALDOM}__$(basename "$MODEL")${CALIB_FILE:+__$(basename "$(dirname "$CALIB_FILE")")}.pt")
    "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss "${HEAL_LOSS:-kl}" \
      --train "$HEAL" --steps "${HEAL_STEPS:-200}" --out "$CKPT.healed" \
      ${HEAL_TDEV:+--teacher-device "$HEAL_TDEV"} ${HEAL_DEV:+--device "$HEAL_DEV"} "${_TCACHE[@]}"
    rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
    mkdir -p "$WORK/eval/$TAG" && cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"
  fi
fi

"$VLLM_PY" -m easyep.generate --model "$CKPT" --benches "$@" --tp "$NGPU" --tag "$TAG" \
  --out-dir "$WORK/eval/$TAG" ${N:+--n "$N"}
