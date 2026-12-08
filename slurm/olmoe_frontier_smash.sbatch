#!/bin/bash
# OLMoE-1B-7B Frontier Smasher: test whether Scale-QAT (0 extra bytes), mixed-precision Domain GPTQ (2/3/4b),
# two-stage Heal->GPTQ->Heal, or 100-demo calibration can beat our current frontier (k48_g3+heal: 2.85 GB / 61.4%).
# All steps are idempotent (skip existing summaries).
#SBATCH -J olmoe-smash
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o /oscar/scratch/%u/easyep_olmoe/logs/%x-%j.out
set -euo pipefail
export MODEL="allenai/OLMoE-1B-7B-0125-Instruct"
export WORK="/oscar/scratch/${USER}/easyep_olmoe"
source "$HOME/easyep/slurm/common.sh"

mkdir -p "$WORK"/{calib,scores,keep,alloc,eval,teacher,logs}
CKPT_ROOT="/dev/shm/easyep-olmoe-smash-${SLURM_JOB_ID:-$$}"
mkdir -p "$CKPT_ROOT"
trap 'rm -rf "$CKPT_ROOT"' EXIT
trap 'exit 143' TERM INT

CALIB="$WORK/calib/math/gsm8k_train.jsonl"
TCACHE="$WORK/teacher/math__OLMoE-1B-7B-0125-Instruct.pt"

eval_ckpt() {
  local CKPT=$1 TAG=$2
  "$VLLM_PY" -m easyep.generate --model "$CKPT" --benches gsm8k math500 --tp "$NGPU" --tag "$TAG" \
    --out-dir "$WORK/eval/$TAG" --max-model-len 4096
}

# 1. Build importance-guided mixed-precision 2/3/4-bit allocations for OLMoE (16 layers x 64 experts)
"$HF_PY" - "$WORK/scores/math.npz" "$WORK/keep/math_easyep_k48.json" "$WORK/alloc" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from easyep import quant, select

sc = np.load(sys.argv[1])
imp = select.method_scores({k: sc[k].sum(0) for k in ("freq", "gate", "gnorm", "gs", "easyep")}, "easyep")  # [16, 64]
k48 = {int(l): v for l, v in json.load(open(sys.argv[2]))["keep"].items()}
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
cfg = {"hidden_size": 2048, "intermediate_size": 1024, "num_hidden_layers": 16,
       "num_attention_heads": 16, "num_key_value_heads": 16, "num_experts": 64,
       "vocab_size": 50304, "tie_word_embeddings": False}

def save_alloc(name, bits_map, keep=None):
    gb = quant.model_bytes(bits_map, keep, group=128, cfg=cfg) / 1e9
    json.dump({"group": 128, "bits": {str(l): bits_map[l] for l in range(16)}, "model_gb": gb}, open(out / f"{name}.json", "w"))
    print(f"[alloc] {name}: {gb:.2f} GB")

# A) k48_gmix30 (~2.85 GB): top 12 kept -> 4b, mid 24 -> 3b, bottom 12 -> 2b (exact GB match to uniform k48_g3!)
b = {}
for l in range(16):
    row = [16] * 64
    order = sorted(k48[l], key=lambda e: imp[l, e], reverse=True)
    for r, e in enumerate(order):
        row[e] = 4 if r < 12 else (3 if r < 36 else 2)
    b[l] = row
save_alloc("olmoe_k48_gmix30", b, k48)

# B) k48_gmix25 (~2.55 GB): top 12 -> 3b (layers 0,1,15 top 24 -> 3b), rest -> 2b; actually mix 4/3/2:
#    layers 0,1,15: 24@3b + 24@2b; middle: 12@4b + 12@3b + 24@2b? Let's target ~2.55 GB cleanly:
#    top 24 -> 3b, bottom 24 -> 2b across all layers -> avg 2.50 bits = 2.55 GB!
b = {}
for l in range(16):
    row = [16] * 64
    order = sorted(k48[l], key=lambda e: imp[l, e], reverse=True)
    for r, e in enumerate(order):
        row[e] = 4 if (l in (0, 1, 14, 15) and r < 8) else (3 if r < 24 else 2)
    b[l] = row
save_alloc("olmoe_k48_gmix25", b, k48)

# C) full_gmix22 (~2.85 GB, ALL 64 experts kept!): top 16 -> 3b (first/last layers top 24 -> 3b), rest -> 2b
b = {}
for l in range(16):
    row = [2] * 64
    order = sorted(range(64), key=lambda e: imp[l, e], reverse=True)
    n3 = 20 if l in (0, 1, 14, 15) else 12
    for r, e in enumerate(order[:n3]):
        row[e] = 3
    b[l] = row
save_alloc("olmoe_full_gmix22", b, None)
PY

_IDX=0
run_exp() {
  # run_exp <tag> <keep_json|none> <bits_or_alloc> <train_groups> <steps> <lr> <twostage:0|1>
  _IDX=$((_IDX + 1))
  [ -n "${SHARD_N:-}" ] && [ $(( (_IDX - 1) % SHARD_N )) -ne "${SHARD_I:-0}" ] && return 0
  local TAG=$1 KEEP=$2 QSPEC=$3 TGROUPS=$4 STEPS=$5 LR=$6 TWOSTAGE=$7
  if [ -f "$WORK/eval/$TAG/gsm8k.summary.json" ] && [ -f "$WORK/eval/$TAG/math500.summary.json" ]; then
    echo "[smash] $TAG exists, skipping"; return 0
  fi
  echo "==== [smash] Building $TAG (keep=$KEEP q=$QSPEC train=$TGROUPS steps=$STEPS 2stage=$TWOSTAGE) ($(date)) ===="
  local CKPT="$CKPT_ROOT/$TAG"
  rm -rf "$CKPT" "$CKPT.pre" "$CKPT.healed"
  mkdir -p "$WORK/eval/$TAG"

  local SRC_MODEL="$MODEL"
  local KFLAG=()
  [ "$KEEP" != "none" ] && KFLAG=(--keep "$KEEP")

  if [ "$TWOSTAGE" = "1" ]; then
    # Stage A: Prune -> Router heal on bf16 so GPTQ Hessians use the healed router!
    "$HF_PY" -m easyep.prune --model "$MODEL" "${KFLAG[@]}" --out "$CKPT.pre"
    "$HF_PY" -m easyep.heal --student "$CKPT.pre" --teacher "$MODEL" --calib "$CALIB" --loss kl \
      --train router --steps 150 --lr 1e-4 --max-len 4096 --teacher-cache "$TCACHE" --out "$CKPT.healed"
    rm -rf "$CKPT.pre" && mv "$CKPT.healed" "$CKPT.pre"
    rm -f "$CKPT.pre/easyep_keep.json"
    SRC_MODEL="$CKPT.pre"
    KFLAG=()  # already pruned
  fi

  if [[ "$QSPEC" == *.json ]]; then
    "$HF_PY" -m easyep.gptq --model "$SRC_MODEL" "${KFLAG[@]}" --calib "$CALIB" --alloc "$QSPEC" --max-tokens 160000 --out "$CKPT"
  else
    "$HF_PY" -m easyep.gptq --model "$SRC_MODEL" "${KFLAG[@]}" --calib "$CALIB" --bits "$QSPEC" --max-tokens 160000 --out "$CKPT"
  fi
  rm -rf "$CKPT.pre"
  cp "$CKPT/easyep_quant.json" "$WORK/eval/$TAG/"

  "$HF_PY" -m easyep.heal --student "$CKPT" --teacher "$MODEL" --calib "$CALIB" --loss kl \
    --train "$TGROUPS" --steps "$STEPS" --lr "$LR" --max-len 4096 --teacher-cache "$TCACHE" --out "$CKPT.healed"
  rm -rf "$CKPT" && mv "$CKPT.healed" "$CKPT"
  cp "$CKPT/easyep_heal.json" "$WORK/eval/$TAG/"

  eval_ckpt "$CKPT" "$TAG"
  rm -rf "$CKPT"
  echo "==== [smash] Finished $TAG ($(date)) ===="
}

K48="$WORK/keep/math_easyep_k48.json"
K40="$WORK/keep/math_easyep_k40.json"
K32="$WORK/keep/math_easyep_k32.json"

# --- WAVE A: Scale-QAT + Norms + Attn LoRA (0 extra bytes!) on 2-bit and 3-bit ---
run_exp "full_g2-math-160k_heal-router+scales+norms-300"         none 2 "router,scales,norms"      300 3e-4 0
run_exp "full_g2-math-160k_heal-router+attn+scales+norms-300"    none 2 "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k48_g2-math-160k_heal-router+scales+norms-300"      "$K48" 2 "router,scales,norms"      300 3e-4 0
run_exp "math_easyep_k48_g2-math-160k_heal-router+attn+scales+norms-300" "$K48" 2 "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k48_g3-math-160k_heal-router+scales+norms-300"      "$K48" 3 "router,scales,norms"      300 2e-4 0
run_exp "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-300" "$K48" 3 "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k40_g3-math-160k_heal-router+attn+scales+norms-300" "$K40" 3 "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k40_g2-math-160k_heal-router+attn+scales+norms-300" "$K40" 2 "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300" "$K32" 3 "router,attn,scales,norms" 300 2e-4 0

# --- WAVE B: Mixed-Precision Domain GPTQ (2/3/4-bit) + Scale-QAT ---
run_exp "full_gmix22-math-160k_heal-router+attn+scales+norms-300"        none   "$WORK/alloc/olmoe_full_gmix22.json" "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k48_gmix30-math-160k_heal-router+attn+scales+norms-300" "$K48" "$WORK/alloc/olmoe_k48_gmix30.json"  "router,attn,scales,norms" 300 2e-4 0
run_exp "math_easyep_k48_gmix25-math-160k_heal-router+attn+scales+norms-300" "$K48" "$WORK/alloc/olmoe_k48_gmix25.json"  "router,attn,scales,norms" 300 2e-4 0

# --- WAVE C: Two-Stage Iterative (Heal Router -> GPTQ -> Scale-QAT) ---
run_exp "math_easyep_k48_2stage-g3_heal-router+attn+scales+norms-300"    "$K48" 3 "router,attn,scales,norms" 300 2e-4 1
run_exp "math_easyep_k48_2stage-g2_heal-router+attn+scales+norms-300"    "$K48" 2 "router,attn,scales,norms" 300 2e-4 1
run_exp "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300"    "$K40" 3 "router,attn,scales,norms" 300 2e-4 1

echo "================ OLMoE FRONTIER SMASH COMPLETE ($(date)) ================"
