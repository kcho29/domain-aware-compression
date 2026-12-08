#!/bin/bash
# Teacher-forced divergence screen of quantized (optionally pruned) configs vs the full model on one benchmark.
# usage: sbatch [partition flags] slurm/divquant.sbatch <bench> <out-name> <stem:q<b> | stem:alloc.json>...
#SBATCH -J easyep-divq
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
# --mem: the in-place quantizer keeps a bf16 CPU copy of all experts (58 GB).
set -euo pipefail
source "$HOME/easyep/slurm/common.sh"
BENCH=$1 NAME=$2; shift 2
mkdir -p "$WORK/divq"
"$HF_PY" -m easyep.divergence --model "$MODEL" --bench "$BENCH" --full-dir "$WORK/eval/full" \
  --keep-dir "$WORK/keep" --configs none --topk-configs --quant "$@" --n-seq ${NSEQ:-20} \
  --out "$WORK/divq/${NAME}_$BENCH.npz"
