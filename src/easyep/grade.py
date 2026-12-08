"""Answer extraction and grading."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile


_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final(?:<\|constrain\|>[^<]*)?<\|message\|>")
_HARMONY_SPECIAL_RE = re.compile(
    r"<\|(?:return|end|start|call|message|channel|constrain|endoftext)\|>"
)


def strip_thinking(text: str) -> tuple[str, bool]:
    """Returns (final answer section, finished_thinking).

    Supports:
    - `<think> ... </think> answer` (Qwen3, Qwen4, MiniCPM5, LFM2.5)
    - OpenAI Harmony format (`gpt-oss`):
      `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`
    """
    if "<|channel|>" in text:
        matches = list(_HARMONY_FINAL_RE.finditer(text))
        if matches:
            tail = text[matches[-1].end():]
            return _HARMONY_SPECIAL_RE.sub("", tail).strip(), True
        if "<|channel|>analysis<|message|>" in text:
            tail = text.split("<|channel|>analysis<|message|>", 1)[1]
        else:
            tail = re.sub(r"^.*?<\|channel\|>[^<]*<\|message\|>", "", text, count=1, flags=re.S)
        return _HARMONY_SPECIAL_RE.sub("", tail).strip(), False
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1], True
    return text, "<think>" not in text


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k].strip()
    return None


def _norm_int(s: str):
    s = s.replace(",", "").replace("$", "").replace("\\!", "").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip()
    try:
        return int(s)
    except ValueError:
        return None


def grade_math(text: str, gold: str) -> bool:
    ans, done = strip_thinking(text)
    if not done:
        return False
    pred = last_boxed(ans)
    if pred is None:
        return False
    gi, pi = _norm_int(gold), _norm_int(pred)
    if gi is not None and pi is not None:
        return gi == pi
    try:
        from math_verify import parse, verify

        return bool(verify(parse(f"${gold}$"), parse(f"\\boxed{{{pred}}}")))
    except Exception:
        return pred.replace(" ", "") == gold.replace(" ", "")


_LETTER_PATTERNS = [
    r"[Aa]nswer\s*(?:is|:)?\s*\(?\**([A-J])\b",
    # [ \t]* not \s*: with re.M, \s* spans newlines and backtracks cubically on degenerate outputs
    # that are tens of thousands of blank lines (hung grading for 9h+ on random-pruned models).
    r"^[ \t]*\(?([A-J])\)?[ \t]*$",
]


def extract_letter(text: str, letters: str = "ABCDEFGHIJ") -> str | None:
    b = last_boxed(text)
    if b is not None:
        b = re.sub(r"\\text\{(.*?)\}", r"\1", b).strip().strip("()").strip()
        if b and b[0] in letters and (len(b) == 1 or not b[1].isalpha()):
            return b[0]
    for pat in _LETTER_PATTERNS:
        m = re.findall(pat, text, flags=re.M)
        if m:
            return m[-1]
    return None


def grade_mcq(text: str, gold: str) -> bool:
    ans, done = strip_thinking(text)
    if not done:
        return False
    return extract_letter(ans) == gold


def extract_code(text: str) -> str | None:
    """Extract the final Python code block from a model response (after stripping <think>...</think>)."""
    ans, done = strip_thinking(text)
    if not done:
        return None
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", ans, flags=re.S | re.I)
    if py_blocks:
        return py_blocks[-1].strip("\n")
    any_blocks = re.findall(r"```\s*\n(.*?)```", ans, flags=re.S)
    if any_blocks:
        return any_blocks[-1].strip("\n")
    m = re.search(r"^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+\s*\()", ans, flags=re.M)
    if m:
        return ans[m.start():].strip()
    return None


def _prompt_header(code_prompt: str) -> str:
    """Return lines before the first `def ` in a HumanEval prompt (imports/typing helpers)."""
    lines = []
    for line in code_prompt.splitlines():
        if line.startswith("def "):
            break
        lines.append(line)
    return "\n".join(lines)


def grade_code(item: dict, text: str, timeout: float = 5.0) -> bool | None:
    """Execute extracted Python code against HumanEval or MBPP tests in an isolated subprocess."""
    if "test" not in item and "test_list" not in item:
        return None  # e.g. LiveCodeBench calibration items (no local unit tests)
    code = extract_code(text)
    if not code or not code.strip():
        return False

    if "test" in item:  # HumanEval
        ep = item["entry_point"]
        if re.search(rf"^\s*def\s+{re.escape(ep)}\s*\(", code, flags=re.M):
            hdr = _prompt_header(item.get("code_prompt", ""))
            program = f"{hdr}\n{code}\n\n{item['test']}\ncheck({ep})\n"
        else:
            # Model emitted only the function body: ensure 4-space indentation under the signature
            body = code if code.startswith((" ", "\t")) else "\n".join(f"    {ln}" for ln in code.splitlines())
            program = f"{item['code_prompt'].rstrip()}\n{body}\n\n{item['test']}\ncheck({ep})\n"
    else:  # MBPP
        imports = "\n".join(item.get("test_imports") or [])
        tests = "\n".join(item["test_list"])
        program = f"{imports}\n{code}\n\n{tests}\n"

    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
    try:
        with tempfile.TemporaryDirectory(prefix="easyep_code_") as td:
            res = subprocess.run(
                [sys.executable, "-I", "-c", program],
                cwd=td,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def grade(item: dict, text: str) -> bool | None:
    if item["kind"] == "math":
        return grade_math(text, item["answer"])
    if item["kind"] == "mcq":
        return grade_mcq(text, item["answer"])
    if item["kind"] == "code":
        return grade_code(item, text)
    return None
