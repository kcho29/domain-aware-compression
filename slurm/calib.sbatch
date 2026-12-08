#!/bin/bash
# Generate the model's own responses to 25 calibration problems of one domain ("Inp+Out" demos).
# usage: sbatch [partition flags] slurm/calib.sbatch <domain>
#SBATCH -J easyep-calib
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
DOM=$1
LIM=${LIMIT:-25}
OUT=${OUT_SUB:-$DOM}
"$VLLM_PY" -m easyep.generate --model "$MODEL" --benches "$(calib_bench "$DOM")" --limit "$LIM" --n 1 \
  --save-tokens --tp "$NGPU" --tag "calib_$OUT" --out-dir "$WORK/calib/$OUT"
