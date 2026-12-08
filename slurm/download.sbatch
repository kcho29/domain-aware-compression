#!/bin/bash
#SBATCH -J easyep-dl
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH -o /oscar/scratch/%u/easyep/logs/%x-%j.out
source "$HOME/easyep/slurm/common.sh"
"$HF_PY" - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("$MODEL", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
print(p)
from easyep import data
for b in ["aime23", "aime24", "aime25", "hmmt25", "medqa_train", "medqa_test", "lcb_v3"]:
    print(b, len(data.load(b)))
for b in ["gpqa_main_nodiamond", "gpqa_diamond"]:
    try: print(b, len(data.load(b)))
    except Exception as e: print(b, "FAILED (gated: accept terms on HF + hf auth login)", str(e)[:120])
EOF
