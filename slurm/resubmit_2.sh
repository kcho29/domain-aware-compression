#!/bin/bash
# One-off (2026-11-10): reruns + mixed-domain split per domain + k64 ablations + expert-count curve.
cd "$HOME/easyep"; source slurm/common.sh >/dev/null 2>&1
scancel 8426384   # mix frequency over all 5 benches can't finish in 24h if collapsed; resubmitted split below
sub() { local j; j=$(bash slurm/submit.sh slurm/eval.sbatch "$@" 2>/dev/null); echo "$* -> $j"; IDS+=("$j"); }
IDS=()
sub science gating 64 gpqa_diamond
sub science random 64 gpqa_diamond
for m in easyep gating frequency; do
  sub math,science,medical $m 64 aime24 aime25 hmmt25
  sub math,science,medical $m 64 gpqa_diamond
  sub math,science,medical $m 64 medqa_test
done
for m in gnorm gs easyep_in; do sub math $m 64 aime24 aime25 hmmt25; done
for k in 96 80 48; do for m in easyep gating; do sub math $m $k aime24 aime25 hmmt25; done; done
scontrol top "$(IFS=,; echo "${IDS[*]}")" 2>/dev/null || true
squeue -u "$USER" -h -o "%j %T" | grep easyep | sort | uniq -c
