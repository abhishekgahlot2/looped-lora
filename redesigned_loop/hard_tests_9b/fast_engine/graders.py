"""Benchmark prompt builders and answer checks for the 9B and 27B hard tests."""
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path

try:
    import sympy as sp
except Exception:
    sp = None

try:
    from .ifeval_grader import grade_ifeval_prompt
except ImportError:
    from ifeval_grader import grade_ifeval_prompt


def split_think_final(text: str) -> tuple[str, str]:
    """Extract (thinking, final_response) from Qwen3.5 / Qwen3.8 thinking generation."""
    if "</think>" in text:
        th, ans = text.split("</think>", 1)
        if th.lstrip().startswith("<think>"):
            th = th.lstrip()[len("<think>"):]
        return th.strip(), ans.strip()
    return text.strip(), ""


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth, i = 0, idx + 7
        start = i
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
            i += 1
    m = re.findall(r"(?:final answer is|answer:|therefore,?)\s*\$?([^\n$.]+)", text, re.I)
    if m:
        return m[-1].strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.rstrip(".")


def grade_math(pred_text: str, gold: str) -> int:
    pred = extract_boxed(pred_text)
    if not pred:
        return 0
    np_, ng_ = norm_math(pred), norm_math(str(gold))
    if np_ == ng_:
        return 1
    if sp is not None:
        try:
            def to_expr(x: str):
                x = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", x)
                x = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", x)
                x = x.replace("^", "**").replace("\\pi", "pi").replace("\\cdot", "*")
                return sp.sympify(x)

            ep, eg = to_expr(np_), to_expr(ng_)
            if sp.simplify(ep - eg) == 0:
                return 1
        except Exception:
            pass
    return 0


def parse_rational_scalar(text: str) -> Fraction | None:
    cand = extract_boxed(text) or text.strip()
    cand = cand.replace(",", "").strip().strip("$").strip().rstrip(".")
    m = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", cand)
    if not m:
        return None
    try:
        return Fraction(m[-1])
    except Exception:
        return None


def grade_numeric(pred_text: str, gold: str) -> int:
    p = parse_rational_scalar(pred_text)
    g = parse_rational_scalar(str(gold))
    return int(p is not None and g is not None and p == g)


def grade_mcq(pred_text: str, gold_letter: str) -> int:
    gold = gold_letter.strip().upper()
    b = extract_boxed(pred_text).strip().upper()
    m = re.search(r"\b([A-J])\b", b)
    if m:
        return int(m.group(1) == gold)
    m2 = re.findall(r"(?:answer|option|choice)\s*(?:is|:)\s*\(?([A-J])\)?", pred_text, re.I)
    if m2:
        return int(m2[-1].upper() == gold)
    m3 = re.findall(r"\b([A-J])\b", pred_text[-120:])
    return int(bool(m3) and m3[-1].upper() == gold)


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _decode_lcb_tests(raw) -> list[dict]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        for fn in (
            lambda s: json.loads(s),
            lambda s: json.loads(zlib.decompress(base64.b64decode(s.encode())).decode()),
            lambda s: pickle.loads(zlib.decompress(base64.b64decode(s.encode()))),
        ):
            try:
                obj = fn(raw)
                if isinstance(obj, str):
                    obj = json.loads(obj)
                if isinstance(obj, list):
                    return obj
            except Exception:
                pass
    return []


def grade_lcb_item(pred_text: str, item: dict, timeout_s: float = 6.0) -> int:
    """Grade against all public and all private test cases (zero test-count slice/cap)."""
    code = extract_python_code(pred_text)
    if not code:
        return 0
    raw_tests = _decode_lcb_tests(item.get("public_test_cases")) + _decode_lcb_tests(item.get("private_test_cases"))
    tests, seen = [], set()
    for tc in raw_tests:
        if not isinstance(tc, dict):
            continue
        sig = (str(tc.get("input", "")), str(tc.get("output", "")), str(tc.get("testtype", "stdin")))
        if sig not in seen:
            seen.add(sig)
            tests.append(tc)
    if not tests:
        return 0
    meta = item.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    func_name = (meta or {}).get("func_name")

    lcb_prelude = (
        "from typing import *\nfrom collections import *\nfrom itertools import *\n"
        "from functools import *\nfrom bisect import *\nfrom heapq import *\n"
        "from math import *\nimport math, bisect, heapq, itertools, functools, collections, operator, re, string, sys\n"
        "sys.setrecursionlimit(200000)\n"
        "if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sol_p = td_p / "sol.py"
        sol_p.write_text((lcb_prelude + code) if func_name else code)
        run_p = td_p / "run_fn.py"
        if func_name:
            run_p.write_text(
                f"import json, sys\nfrom pathlib import Path\nfrom sol import *\n"
                f"sys.setrecursionlimit(200000)\n"
                f"if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
                f"raw = Path('inp.txt').read_text()\n"
                f"args = [json.loads(l) for l in raw.splitlines() if l.strip()]\n"
                f"fn = globals().get({func_name!r})\n"
                f"if fn is None and 'Solution' in globals(): fn = getattr(Solution(), {func_name!r})\n"
                f"res = fn(*args)\nprint(json.dumps(res))\n"
            )
        for tc in tests:
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            t_type = tc.get("testtype", "stdin")
            try:
                if t_type == "functional" and func_name:
                    (td_p / "inp.txt").write_text(inp)
                    r = subprocess.run([sys.executable, str(run_p)], cwd=td, capture_output=True, text=True, timeout=timeout_s)
                    if r.returncode != 0:
                        return 0
                    try:
                        if json.loads(r.stdout.strip()) != json.loads(exp):
                            return 0
                    except Exception:
                        if r.stdout.strip() != exp:
                            return 0
                else:
                    r = subprocess.run([sys.executable, str(sol_p)], input=inp, cwd=td, capture_output=True, text=True, timeout=timeout_s)
                    if r.returncode != 0:
                        return 0
                    got_lines = [l.strip() for l in r.stdout.strip().splitlines() if l.strip()]
                    exp_lines = [l.strip() for l in exp.splitlines() if l.strip()]
                    if got_lines != exp_lines:
                        return 0
            except Exception:
                return 0
    return 1


def build_prompt_for_task(task: str, item: dict) -> str:
    if task in ("math2025", "math", "numeric"):
        q = item.get("question") or item.get("problem") or item.get("prompt")
        return f"{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if task in ("supergpqa", "mcq"):
        opts = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(item["options"]))
        return (
            f"{item['question']}\n\nOptions:\n{opts}\n\n"
            "Reason step by step and put only the final option letter inside \\boxed{}."
        )
    if task in ("lcb_prev6", "lcb"):
        starter = item.get("starter_code") or ""
        extra = (
            f"\nStarter code:\n```python\n{starter}\n```\n"
            if starter.strip()
            else "\nRead from standard input and write to standard output.\n"
        )
        return (
            f"Solve the following competitive programming problem in Python 3.\n\n"
            f"{item['question_content']}\n{extra}"
            "Provide your final complete Python 3 solution inside a ```python ... ``` code block."
        )
    if task in ("ifeval", "ifbench"):
        return str(item["prompt"])
    raise ValueError(f"Unknown task: {task}")


def grade_record(task: str, ans: str, truncated: int, item: dict) -> int:
    if truncated or not ans:
        return 0
    if task in ("math2025", "math"):
        return grade_math(ans, item.get("gold", item.get("answer", "")))
    if task in ("supergpqa", "mcq"):
        return grade_mcq(ans, item.get("answer_letter", item.get("gold", "")))
    if task in ("lcb_prev6", "lcb"):
        return grade_lcb_item(ans, item)
    if task in ("ifeval", "ifbench"):
        _, c = grade_ifeval_prompt(ans, item.get("instruction_id_list", []), item.get("kwargs", []))
        return int(c)
    if task == "numeric":
        return grade_numeric(ans, item.get("gold", item.get("answer", "")))
    return 0
