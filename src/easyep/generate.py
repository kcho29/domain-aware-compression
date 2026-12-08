"""vLLM generation for (a) calibration responses ("Inp+Out" demos) and (b) benchmark evaluation.

Paper settings (Sec. 5.1): 32K context, temperature 0.6, top-p 0.95 (0.2 temperature for LiveCodeBench),
math averaged over 32 runs, other benchmarks 5 runs. We default to fewer runs for budget; override with --n.
top-k 20 follows Qwen3's recommended thinking-mode sampling.
"""

from __future__ import annotations

import argparse
import inspect
import os
import json
import time
from pathlib import Path

import numpy as np

from . import data
from .grade import grade

DEFAULT_N = {
    "aime24": 8, "aime25": 8, "hmmt25": 8,
    "gpqa_diamond": 4, "medqa_test": 1,
    "math500": 1, "gsm8k": 1,
    "humaneval": 1, "mbpp": 1,
}


def _safe_grade(item, text):
    """A grader bug must never discard hours of generation: log it and count the sample wrong."""
    try:
        return grade(item, text)
    except Exception as e:  # noqa: BLE001
        print(f"[generate] grading error on {item['id']}: {type(e).__name__}: {e}", flush=True)
        return False


def _chat_template_str(tok) -> str:
    for obj in (tok, getattr(tok, "tokenizer", None)):
        if obj is None:
            continue
        tpl = getattr(obj, "chat_template", None)
        if isinstance(tpl, str) and tpl:
            return tpl
        if isinstance(tpl, dict):
            return "\n".join(v for v in tpl.values() if isinstance(v, str))
    return ""


def _is_harmony_model(tok, model: str, llm=None) -> bool:
    """Detect OpenAI Harmony / gpt-oss models that emit <|channel|>...<|message|>...<|return|>."""
    for obj in (
        getattr(getattr(getattr(llm, "llm_engine", None), "model_config", None), "hf_config", None),
        getattr(getattr(getattr(getattr(llm, "llm_engine", None), "vllm_config", None), "model_config", None), "hf_config", None),
    ):
        if getattr(obj, "model_type", None) == "gpt_oss":
            return True
    cfg_path = Path(model) / "config.json"
    if cfg_path.is_file():
        try:
            if json.loads(cfg_path.read_text()).get("model_type") == "gpt_oss":
                return True
        except Exception:  # noqa: BLE001
            pass
    if "<|channel|>" in _chat_template_str(tok):
        return True
    for obj in (tok, getattr(tok, "tokenizer", None)):
        if obj is None:
            continue
        if "<|channel|>" in (getattr(obj, "all_special_tokens", None) or ()):
            return True
        added = getattr(obj, "added_tokens_encoder", None)
        if isinstance(added, dict) and "<|channel|>" in added:
            return True
    return False


def _think_is_special(tok) -> bool:
    for obj in (tok, getattr(tok, "tokenizer", None)):
        if obj is None:
            continue
        if "</think>" in (getattr(obj, "all_special_tokens", None) or ()):
            return True
    return False


def _uses_qwen4_template(tok, trust_remote_code: bool) -> bool:
    if not trust_remote_code:
        return False
    for obj in (tok, getattr(tok, "tokenizer", None)):
        if obj is None:
            continue
        if "qwen4" in type(obj).__name__.lower():
            return True
        fn = getattr(obj, "apply_chat_template", None)
        if fn is not None:
            try:
                if "reasoning_effort" in inspect.signature(fn).parameters:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def _extract_token_ids(res) -> list[int]:
    if isinstance(res, dict) or (hasattr(res, "get") and "input_ids" in res):
        ids = res["input_ids"]
    elif hasattr(res, "input_ids"):
        ids = res.input_ids
    else:
        ids = res
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def _render_prompt(
    tok,
    user_content: str,
    *,
    qwen4_tpl: bool,
    harmony_tpl: bool,
    no_think: bool,
    reasoning_effort: str | None,
) -> tuple[list[int], bool]:
    """Render a user prompt to token ids and flag if the prompt already ends with `<think>`."""
    msgs = [{"role": "user", "content": user_content}]
    if qwen4_tpl:
        effort = reasoning_effort if reasoning_effort is not None else ("off" if no_think else "high")
        res = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, reasoning_effort=effort)
        return _extract_token_ids(res), False

    tpl_str = _chat_template_str(tok)
    tpl_kw: dict = dict(tokenize=False, add_generation_prompt=True)
    if "enable_thinking" in tpl_str:
        tpl_kw["enable_thinking"] = not no_think
    if reasoning_effort is not None and (harmony_tpl or "reasoning_effort" in tpl_str):
        tpl_kw["reasoning_effort"] = reasoning_effort
    while True:
        try:
            text = tok.apply_chat_template(msgs, **tpl_kw)
            break
        except TypeError:
            if "reasoning_effort" in tpl_kw:
                tpl_kw.pop("reasoning_effort")
            elif "enable_thinking" in tpl_kw:
                tpl_kw.pop("enable_thinking")
            else:
                raise
    ids = tok(text, add_special_tokens=False).input_ids
    return ids, text.rstrip().endswith("<think>")


def _clean_output_text(
    t: str,
    *,
    qwen4_tpl: bool,
    no_think: bool,
    reasoning_effort: str | None,
    prepend_think: bool = False,
    strip_eos_tokens: tuple[str, ...] = (),
) -> str:
    if qwen4_tpl:
        for stop_tok in ("<|im_end|>", "<|endoftext|>"):
            t = t.replace(stop_tok, "")
        effort = reasoning_effort if reasoning_effort is not None else ("off" if no_think else "high")
        if effort != "off" and not t.startswith("<think>"):
            t = "<think>" + t
        return t
    for stop_tok in strip_eos_tokens:
        t = t.replace(stop_tok, "")
    if prepend_think and not t.lstrip().startswith("<think>"):
        t = "<think>\n" + t
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--benches", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default=None, help="name for this model config in result files")
    ap.add_argument("--n", type=int, default=None, help="samples per problem (default: per-benchmark table)")
    ap.add_argument("--limit", type=int, default=None, help="random subset of problems (calibration: 25)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-tokens", action="store_true", help="store token ids (needed for calibration)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--reasoning-effort", default=None,
                    help="reasoning effort for tokenizers supporting it (e.g. low, medium, high, xhigh, off)")
    ap.add_argument("--overwrite", action="store_true", help="regenerate benches that already have a summary")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="vLLM concurrency cap (default: vLLM's, 1024 on B200/H100)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    trust_remote_code = (
        args.trust_remote_code
        or os.environ.get("EASYEP_TRUST_REMOTE_CODE") == "1"
        or "qwen4" in args.model.lower()
        or (Path(args.model) / "encoding_qwen4.py").exists()
    )
    attn_backend = os.environ.get("EASYEP_ATTN", "TRITON_ATTN")
    quant_method = os.environ.get("EASYEP_QUANT", "")
    llm_kwargs = dict(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=args.seed,
                      trust_remote_code=trust_remote_code,
                      **({"quantization": quant_method} if quant_method else {}),
                      **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}),
                      # FlashInfer needs nvcc+ninja to JIT on Blackwell (absent on Oscar); Triton works everywhere
                      # except MLA models (DeepSeek-V2/V3, Moonlight), which use EASYEP_ATTN=auto.
                      **({"attention_config": {"backend": attn_backend}} if attn_backend and attn_backend != "auto" else {}))
    vllm_extra = os.environ.get("EASYEP_VLLM_EXTRA", "").strip()
    if vllm_extra:
        extra = json.loads(vllm_extra)
        assert isinstance(extra, dict), f"EASYEP_VLLM_EXTRA must be a JSON object, got {type(extra).__name__}"
        if (isinstance(extra.get("attention_config"), dict)
                and isinstance(llm_kwargs.get("attention_config"), dict)):
            llm_kwargs["attention_config"] = {**llm_kwargs["attention_config"], **extra.pop("attention_config")}
        llm_kwargs.update(extra)
    # Scavenger GPUs intermittently fail cuInit inside vLLM's (spawned) EngineCore even after a clean
    # pre-check; the failure is transient, so retry engine construction a few times.
    for attempt in range(1, 4):
        try:
            llm = LLM(**llm_kwargs)
            break
        except RuntimeError as e:
            if attempt == 3:
                raise
            print(f"[generate] engine init failed (attempt {attempt}): {e}; retrying in 60s", flush=True)
            time.sleep(int(os.environ.get("EASYEP_RETRY_SLEEP", 60)))
    tok = llm.get_tokenizer()
    harmony_tpl = _is_harmony_model(tok, args.model, llm)
    qwen4_tpl = (not harmony_tpl) and _uses_qwen4_template(tok, trust_remote_code)
    think_special = (not harmony_tpl) and (not qwen4_tpl) and _think_is_special(tok)
    strip_eos_tokens: tuple[str, ...] = ()
    if think_special:
        eos = []
        for obj in (tok, getattr(tok, "tokenizer", None)):
            if obj is None:
                continue
            et = getattr(obj, "eos_token", None)
            if isinstance(et, str) and et and et not in eos:
                eos.append(et)
        for t_eos in ("<|im_end|>", "<|endoftext|>", "</s>"):
            if t_eos not in eos:
                eos.append(t_eos)
        strip_eos_tokens = tuple(eos)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.model).name

    # Build every benchmark's requests up front and submit them in ONE generate call: a single
    # benchmark (e.g. 30 AIME problems x 8) can't fill a B200, and per-bench calls drain the batch
    # at each benchmark's long-tail. Benchmarks with an existing summary are skipped (requeue-safe).
    jobs = []  # (bench, items, n, start, end) slices into the flat request list
    prompts, prompt_ends_think, sps = [], [], []
    for bench in args.benches:
        if (out_dir / f"{bench}.summary.json").exists() and not args.overwrite:
            print(f"[generate] {tag} {bench}: summary exists, skipping", flush=True)
            continue
        items = data.load(bench, n=args.limit, seed=args.seed)
        n = args.n or DEFAULT_N.get(bench, 1)
        temp = 0.2 if items[0]["kind"] == "code" and args.temperature == 0.6 else args.temperature
        s0 = len(prompts)
        for it in items:
            ids, ends_think = _render_prompt(
                tok,
                it["prompt"],
                qwen4_tpl=qwen4_tpl,
                harmony_tpl=harmony_tpl,
                no_think=args.no_think,
                reasoning_effort=args.reasoning_effort,
            )
            prompts.append({"prompt_token_ids": ids})
            prompt_ends_think.append(ends_think)
            sp_kw = {}
            if qwen4_tpl or harmony_tpl or think_special:
                # Preserve special reasoning delimiters (Qwen4 </think>, Harmony <|channel|>final<|message|>)
                # so grade.strip_thinking() cleanly separates reasoning from the final answer.
                sp_kw["skip_special_tokens"] = False
            sps.append(SamplingParams(n=n, temperature=temp, top_p=args.top_p, top_k=args.top_k,
                                      repetition_penalty=args.repetition_penalty,
                                      max_tokens=max(1, args.max_model_len - len(ids)), seed=args.seed, **sp_kw))
        jobs.append((bench, items, n, s0, len(prompts)))
    if not jobs:
        return
    n_seqs = sum(sp.n for sp in sps)
    print(f"[generate] {tag}: {len(prompts)} prompts / {n_seqs} sequences across "
          f"{[j[0] for j in jobs]}", flush=True)
    t0 = time.time()
    all_outs = llm.generate(prompts, sps)
    dt = time.time() - t0
    total_tokens = sum(len(c.token_ids) for o in all_outs for c in o.outputs)
    print(f"[generate] {tag}: {total_tokens} tokens in {dt:.0f}s = {total_tokens / dt:.0f} tok/s", flush=True)

    def _clean_text(t: str, prepend_think: bool = False) -> str:
        return _clean_output_text(
            t,
            qwen4_tpl=qwen4_tpl,
            no_think=args.no_think,
            reasoning_effort=args.reasoning_effort,
            prepend_think=prepend_think,
            strip_eos_tokens=strip_eos_tokens,
        )

    # Save raw generations first so a crash during grading/writing can't lose them.
    raw_fn = out_dir / f"_raw_{'+'.join(j[0] for j in jobs)}.jsonl"  # per-job: split evals share out_dir
    with open(raw_fn, "w") as f:
        for pt, o in zip(prompt_ends_think, all_outs):
            f.write(json.dumps({"outputs": [_clean_text(c.text, pt) for c in o.outputs],
                                "finish_reasons": [c.finish_reason for c in o.outputs]}) + "\n")

    for bench, items, n, s0, s1 in jobs:
        rows, accs, lens, trunc = [], [], [], []
        for it, p, pt, o in zip(items, prompts[s0:s1], prompt_ends_think[s0:s1], all_outs[s0:s1]):
            texts = [_clean_text(c.text, pt) for c in o.outputs]
            correct = [_safe_grade(it, t) for t in texts]
            row = {**{k: it[k] for k in ("id", "domain", "kind", "answer")},
                   "outputs": texts, "finish_reasons": [c.finish_reason for c in o.outputs],
                   "num_tokens": [len(c.token_ids) for c in o.outputs], "correct": correct}
            if args.save_tokens:
                row["prompt_token_ids"] = p["prompt_token_ids"]
                row["output_token_ids"] = [list(c.token_ids) for c in o.outputs]
            rows.append(row)
            if correct[0] is not None:
                accs.append(np.mean(correct))
            lens += row["num_tokens"]
            trunc += [fr == "length" for fr in row["finish_reasons"]]

        fn = out_dir / f"{bench}.jsonl"
        with open(fn, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        # gen_seconds / tok/s are for the whole merged batch (benchmarks share the GPU concurrently).
        summary = {"tag": tag, "model": args.model, "bench": bench, "n": n, "num_problems": len(items),
                   "pass@1": float(np.mean(accs)) * 100 if accs else None,
                   "mean_tokens": float(np.mean(lens)), "truncated_frac": float(np.mean(trunc)),
                   "batch_gen_seconds": dt, "batch_output_tok_per_s": total_tokens / dt,
                   "batch_benches": [j[0] for j in jobs]}
        json.dump(summary, open(out_dir / f"{bench}.summary.json", "w"), indent=2)
        print(f"[generate] {tag} {bench}: {summary}", flush=True)

if __name__ == "__main__":
    main()
