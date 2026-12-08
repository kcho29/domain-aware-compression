#!/bin/bash
# One-off (2026-11-08): resubmit eval configs that failed (CUDA-init fork bug, grading IndexError) or hit 12h.
cd "$HOME/easyep"; source slurm/common.sh >/dev/null 2>&1
for j in 8426380 8426373 8426383 8426384 8426378; do scontrol update jobid=$j TimeLimit=23:59:00; done
sub() { echo "$* -> $(bash slurm/submit.sh slurm/eval.sbatch "$@" 2>/dev/null)"; }
sub full $(eval_benches all)
sub math random 64 $(eval_benches math); sub math easyep 32 $(eval_benches math)
sub math gating 64 $(eval_benches math); sub math gs 32 $(eval_benches math)
sub science easyep 32 gpqa_diamond; sub science frequency 32 gpqa_diamond; sub science random 64 gpqa_diamond
sub medical easyep 64 medqa_test; sub medical gating 32 medqa_test
sub medical random 64 medqa_test; sub medical random 32 medqa_test
squeue -u "$USER" -h -o "%j %T %l" | grep easyep | sort | uniq -c
