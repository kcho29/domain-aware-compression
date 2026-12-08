#!/bin/bash
# Per-expert quantization sensitivity / functional SNR on a domain's calibration demos (easyep.snr).
# Needs the instruct model on GPU (61 GB) + base experts in pinned host RAM (58 GB).
# usage: [LIMIT=n] sbatch [partition flags] slurm/snr.sbatch <domain>   (LIMIT: first n demos -> <domain>_n<n>.npz)
#SBATCH -J easyep-snr
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -t 6:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
DOM=$1
mkdir -p "$WORK/snr"
"$HF_PY" -m easyep.snr --model "$MODEL" --base "${BASE_MODEL:-Qwen/Qwen3-30B-A3B-Base}" \
  --calib "$WORK/calib/$DOM/$(calib_bench "$DOM").jsonl" ${LIMIT:+--limit $LIMIT} \
  --out "$WORK/snr/$DOM${LIMIT:+_n$LIMIT}.npz"
