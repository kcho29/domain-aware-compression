"""Benchmark loaders. Every loader returns a list of dicts with a uniform schema:

    {"id": str, "domain": str, "kind": "math" | "mcq" | "code", "prompt": str, "answer": str, ...}

Calibration / evaluation splits follow EASY-EP Table 8 where possible:

    domain   calibration (25 sampled)          evaluation
    math     AIME 2023                         AIME 2024, AIME 2025, HMMT Feb 2025
    science  GPQA-Main minus GPQA-Diamond      GPQA-Diamond
    medical  MedQA-USMLE train                 MedQA-USMLE test
    code     LiveCodeBench release_v3          LiveCodeBench (later releases)  [eval: phase 2]

The paper calibrates on all of GPQA-Main, which contains Diamond; we drop the overlap so that
calibration and evaluation are disjoint.
"""

from __future__ import annotations

import json
import random
import string

MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MCQ_SUFFIX = (
    "\nPlease reason step by step, and put only the letter of your final answer "
    "(e.g. \\boxed{A}) within \\boxed{}."
)

LCB_SYSTEMLESS_HEADER = (
    "You will be given a question (problem specification) and will generate a correct Python "
    "program that matches the specification and passes all tests.\n\n"
)
LCB_STARTER = (
    "You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters.\n```python\n{starter}\n```\n\n"
)
LCB_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
    "the python program runs, it reads the inputs, solves the problem and writes the answer to "
    "STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
)


def _math(id_, domain, problem, answer):
    return {"id": id_, "domain": domain, "kind": "math", "prompt": problem.strip() + MATH_SUFFIX,
            "answer": str(answer).strip()}


def _mcq(id_, domain, question, choices: list[str], correct_idx: int):
    letters = string.ascii_uppercase[: len(choices)]
    body = question.strip() + "\n\n" + "\n".join(f"{l}) {c.strip()}" for l, c in zip(letters, choices))
    return {"id": id_, "domain": domain, "kind": "mcq", "prompt": body + MCQ_SUFFIX,
            "answer": letters[correct_idx], "choices": list(letters)}


# ----------------------------------------------------------------------------- math

def aime(year: int):
    from datasets import load_dataset

    if year in (2022, 2023):
        ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
        rows = [r for r in ds if f"/{year}_AIME" in r["url"]]
        return [_math(f"aime{year}-{i}", "math", r["problem"], r["answer"]) for i, r in enumerate(rows)]
    if year == 2024:
        ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        return [_math(f"aime2024-{r['id']}", "math", r["problem"], r["answer"]) for r in ds]
    if year == 2025:
        ds = load_dataset("MathArena/aime_2025", split="train")
        return [_math(f"aime2025-{r['problem_idx']}", "math", r["problem"], r["answer"]) for r in ds]
    raise ValueError(year)


def hmmt_feb_2025():
    from datasets import load_dataset

    ds = load_dataset("MathArena/hmmt_feb_2025", split="train")
    return [_math(f"hmmt25-{r['problem_idx']}", "math", r["problem"], r["answer"]) for r in ds]


def math500():
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [_math(f"math500-{r['unique_id']}", "math", r["problem"], r["answer"]) for r in ds]


def gsm8k(split: str = "test"):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    prefix = "gsm8k" if split == "test" else f"gsm8k-{split}"
    return [_math(f"{prefix}-{i}", "math", r["question"], r["answer"].split("####")[-1].strip().replace(",", ""))
            for i, r in enumerate(ds)]


# ----------------------------------------------------------------------------- science

def _gpqa_rows(config: str):
    from datasets import load_dataset

    return load_dataset("Idavidrein/gpqa", config, split="train")


def _gpqa_item(r, domain="science"):
    # deterministic per-question shuffle of the 4 options
    opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
    order = list(range(4))
    random.Random(r["Record ID"]).shuffle(order)
    choices = [opts[i] for i in order]
    return _mcq(f"gpqa-{r['Record ID']}", domain, r["Question"], choices, order.index(0))


def gpqa_diamond():
    return [_gpqa_item(r) for r in _gpqa_rows("gpqa_diamond")]


def gpqa_main_minus_diamond():
    diamond = {r["Record ID"] for r in _gpqa_rows("gpqa_diamond")}
    return [_gpqa_item(r) for r in _gpqa_rows("gpqa_main") if r["Record ID"] not in diamond]


# ----------------------------------------------------------------------------- medical

def medqa(split: str):
    from datasets import load_dataset

    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split=split)
    out = []
    for i, r in enumerate(ds):
        letters = sorted(r["options"])
        out.append(_mcq(f"medqa-{split}-{i}", "medical", r["question"], [r["options"][l] for l in letters],
                        letters.index(r["answer_idx"])))
    return out


# ----------------------------------------------------------------------------- code

def livecodebench(files: list[str]):
    """Loads raw LCB jsonl shards (test.jsonl = release_v1, test2..testN = later additions)."""
    from huggingface_hub import hf_hub_download

    out = []
    for f in files:
        path = hf_hub_download("livecodebench/code_generation_lite", f, repo_type="dataset")
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                starter = r.get("starter_code") or ""
                prompt = LCB_SYSTEMLESS_HEADER + f"Question: {r['question_content']}\n\n"
                prompt += LCB_STARTER.format(starter=starter) if starter.strip() else LCB_STDIN
                out.append({"id": f"lcb-{r['question_id']}", "domain": "code", "kind": "code",
                            "prompt": prompt, "answer": "", "contest_date": r.get("contest_date"),
                            "difficulty": r.get("difficulty"), "platform": r.get("platform")})
    return out


def humaneval():
    """OpenAI HumanEval (164 Python function synthesis problems, test split)."""
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    out = []
    for r in ds:
        prompt = (
            "Complete the following Python function so that it passes all tests. "
            "Put your complete Python solution (including the function signature and any needed imports) "
            "inside a single ```python ... ``` code block.\n\n"
            f"```python\n{r['prompt'].rstrip()}\n```"
        )
        out.append({
            "id": r["task_id"].replace("/", "-"),
            "domain": "code",
            "kind": "code",
            "prompt": prompt,
            "answer": "",
            "entry_point": r["entry_point"],
            "code_prompt": r["prompt"],
            "test": r["test"],
        })
    return out


def mbpp(split: str = "test"):
    """MBPP sanitized (257 test / 120 train Python tasks with unit assertions)."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=split)
    prefix = "mbpp" if split == "test" else f"mbpp-{split}"
    out = []
    for r in ds:
        ex_test = r["test_list"][0] if r["test_list"] else ""
        prompt = (
            "Write a Python function to solve the following task. "
            "Put your complete Python solution (including any needed imports) "
            "inside a single ```python ... ``` code block.\n\n"
            f"Task: {r['prompt'].strip()}\n\n"
            f"Your code must pass tests such as:\n```python\n{ex_test}\n```"
        )
        out.append({
            "id": f"{prefix}-{r['task_id']}",
            "domain": "code",
            "kind": "code",
            "prompt": prompt,
            "answer": "",
            "test_imports": list(r.get("test_imports") or []),
            "test_list": list(r["test_list"]),
        })
    return out


# ----------------------------------------------------------------------------- registry

BENCHMARKS = {
    # calibration sources
    "aime23": lambda: aime(2023),
    "gsm8k_train": lambda: gsm8k("train"),
    "gpqa_main_nodiamond": gpqa_main_minus_diamond,
    "medqa_train": lambda: medqa("train"),
    "lcb_v3": lambda: livecodebench(["test3.jsonl"]),  # problems added in release_v3
    "mbpp_train": lambda: mbpp("train"),
    # evaluation
    "aime24": lambda: aime(2024),
    "aime25": lambda: aime(2025),
    "hmmt25": hmmt_feb_2025,
    "gpqa_diamond": gpqa_diamond,
    "medqa_test": lambda: medqa("test"),
    "humaneval": humaneval,
    "mbpp": lambda: mbpp("test"),
    # broader math suite (phase 3): larger distribution shift from AIME-2023 calibration
    "math500": math500,
    "gsm8k": gsm8k,
}

CALIBRATION = {"math": "aime23", "science": "gpqa_main_nodiamond", "medical": "medqa_train", "code": "lcb_v3"}
EVALUATION = {
    "math": ["aime24", "aime25", "hmmt25"],
    "math_broad": ["math500", "gsm8k"],
    "science": ["gpqa_diamond"],
    "medical": ["medqa_test"],
    "code": ["humaneval", "mbpp"],
}


def load(name: str, n: int | None = None, seed: int = 0):
    items = BENCHMARKS[name]()
    if n is not None and n < len(items):
        items = random.Random(seed).sample(items, n)
    return items
