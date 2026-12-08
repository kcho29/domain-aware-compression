"""Controlled vLLM throughput & memory benchmark on fixed-length prompts/generations.

Runs inside `.venv-vllm` (uses vLLM). Uses `ignore_eos=True` so every model generates the exact same number of tokens,
giving an apples-to-apples speed comparison between the full model and physically pruned checkpoints on the same GPU.

    python -m easyep.bench_speed --model DIR --tag math_easyep_k64 --tp 1 --out speed.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    tag = args.tag or Path(args.model).name
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=False,
        trust_remote_code=False,
        attention_config={"backend": os.environ.get("EASYEP_ATTN", "TRITON_ATTN")},
    )
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.gen_len,
                        min_tokens=args.gen_len, ignore_eos=True, seed=0)

    # warmup
    warm = [{"prompt_token_ids": [100 + (i % 1000) for i in range(args.prompt_len)]}]
    llm.generate(warm, SamplingParams(max_tokens=16, ignore_eos=True))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    rows = []
    for bs in args.batch_sizes:
        prompts = [{"prompt_token_ids": [100 + ((b * 31 + i) % 10000) for i in range(args.prompt_len)]}
                   for b in range(bs)]
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        rec = {"batch_size": bs, "prompt_len": args.prompt_len, "gen_len": args.gen_len,
               "output_tokens": n_tok, "seconds": round(dt, 3), "tok_per_s": round(n_tok / dt, 1)}
        rows.append(rec)
        print(f"[speed] {tag} bs={bs:3d}: {rec['tok_per_s']:7.1f} tok/s ({rec['seconds']:.2f}s)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"tag": tag, "model": args.model, "gpu": gpu_name, "tp": args.tp, "results": rows}
    json.dump(result, open(out, "w"), indent=2)
    print(f"[speed] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
