#!/usr/bin/env python3
"""Blind programmatic grader for Frozen Round-3 Qwen3.8-27B (and 9B-hard) held-out benchmarks.

Runs in a no-network container on hidden predictions + hidden test JSONL and emits ONLY blind
per-item / per-record correctness bits, truncation counts, parse diagnostics, and summary
accuracies (ZERO prompt text, ZERO reply text, ZERO gold answers in output).

Inputs:
  --task        : math | mcq | lcb | ifbench | ifeval | numeric
                  (aliases: aime, hmmt, math2025 -> math; gpqa, supergpqa -> mcq; lcb_prev6, lcb_v6 -> lcb)
  --records     : JSON {"records": [{"id", "text", "truncated", "sample_k"}, ...]}
                  (also accepts "ans" for "text" and "item_id" for "id")
  --test-jsonl  : JSONL in dev-compatible format:
                    math   : id, question, gold (or answer)
                    mcq    : id, question, options, answer_letter (or gold/answer)
                    ifbench: id, prompt, instruction_id_list, kwargs
                    lcb    : LiveCodeBench native fields incl. public_test_cases, private_test_cases, metadata
  --out         : output JSON path (ids, bits, accuracies, truncation, diagnostics ONLY)

Policies:
  - Truncated records (truncated != 0) and empty replies are ALWAYS scored 0.
  - LiveCodeBench runs ALL public AND ALL private test cases (zero test cap) in isolated subprocesses.
  - IFBench auto-discovers the official allenai/IFBench checker (`--ifbench-dir`, PYTHONPATH, or common
    container paths) for exact strict & loose scoring; falls back to an expanded zero-dependency verifier
    while explicitly logging `ifbench_engine` and any `unknown_instruction_ids`.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import importlib
import inspect
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from fractions import Fraction
from pathlib import Path

sys.set_int_max_str_digits(0)

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
    _SYMPY_TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)
except Exception:
    sp = None
    _SYMPY_TRANS = None

GRADER_VERSION = "grade_frozen_27b_v3"

TASK_ALIASES = {
    "math": "math",
    "aime": "math",
    "aime2026": "math",
    "hmmt": "math",
    "hmmt2026": "math",
    "math2025": "math",
    "mcq": "mcq",
    "gpqa": "mcq",
    "gpqa_diamond": "mcq",
    "supergpqa": "mcq",
    "lcb": "lcb",
    "lcb_v6": "lcb",
    "lcb_prev6": "lcb",
    "livecodebench": "lcb",
    "ifbench": "ifbench",
    "ifeval": "ifeval",
    "numeric": "numeric",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item_id_of(row: dict, idx: int) -> str:
    for k in ("id", "uuid", "question_id", "key", "problem_id"):
        v = row.get(k)
        if v is not None and str(v) != "":
            return str(v)
    return str(idx)


# =============================================================================
# 1. MATH GRADER (AIME 2026, HMMT Feb 2026, Olympiad symbolic/tuple/rational)
# =============================================================================

def _extract_all_boxed(text: str) -> list[str]:
    out = []
    i = 0
    n = len(text)
    while i < n:
        j = -1
        for cmd in ("\\boxed{", "\\fbox{"):
            k = text.find(cmd, i)
            if k != -1 and (j == -1 or k < j):
                j = k
                cmd_len = len(cmd)
        if j == -1:
            break
        start = j + cmd_len
        depth = 0
        p = start
        while p < n:
            ch = text[p]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    out.append(text[start:p].strip())
                    i = p + 1
                    break
                depth -= 1
            p += 1
        else:
            break
    return [x for x in out if x]


def extract_math_answer(text: str) -> tuple[str, bool]:
    """Return (extracted_answer, used_fallback_only)."""
    boxed = _extract_all_boxed(text)
    if boxed:
        return boxed[-1], False
    for pat in (
        r"(?:final answer is|the final answer is|the answer is|answer is|answer:)\s*\$?([^\n$]+)",
        r"(?:therefore,?)\s*\$?([^\n$]+)",
    ):
        m = re.findall(pat, text, re.I)
        if m:
            return m[-1].strip().rstrip("."), True
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return (lines[-1], True) if lines else ("", True)


def _strip_latex_command_arg(s: str, cmd: str) -> str:
    """Replace \\cmd{content} with content (handles nested braces)."""
    pat = "\\" + cmd + "{"
    while True:
        idx = s.find(pat)
        if idx == -1:
            break
        start = idx + len(pat)
        depth, i = 0, start
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                if depth == 0:
                    s = s[:idx] + s[start:i] + s[i + 1:]
                    break
                depth -= 1
            i += 1
        else:
            break
    return s


def _parse_balanced_group(s: str, pos: int) -> tuple[str, int] | None:
    while pos < len(s) and s[pos].isspace():
        pos += 1
    if pos >= len(s):
        return None
    if s[pos] == "{":
        depth, i = 0, pos + 1
        start = i
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                if depth == 0:
                    return s[start:i], i + 1
                depth -= 1
            i += 1
        return None
    # Single-token argument (e.g. \frac12 or \sqrt2)
    return s[pos], pos + 1


def _latex_to_sympy_str(s: str) -> str:
    """Recursively translate common Olympiad LaTeX constructs into sympy-parseable syntax."""
    s = s.strip()
    for wrapper in (("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if s.startswith(wrapper[0]) and s.endswith(wrapper[1]) and len(s) >= len(wrapper[0]) + len(wrapper[1]):
            s = s[len(wrapper[0]):len(s) - len(wrapper[1])].strip()
    s = s.strip("$").strip()
    for tok in ("\\displaystyle", "\\textstyle", "\\left", "\\right", "\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "\\ "):
        s = s.replace(tok, "")
    for cmd in ("text", "textrm", "textbf", "mathbf", "mathrm", "operatorname", "mbox"):
        s = _strip_latex_command_arg(s, cmd)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", " pi ").replace("\\infty", " oo ").replace("\\degree", "").replace("^\\circ", "")
    s = s.replace("\\%", "/100").replace("%", "/100")

    # Convert \frac{A}{B} recursively
    for _ in range(32):
        idx = s.find("\\frac")
        if idx == -1:
            break
        g1 = _parse_balanced_group(s, idx + 5)
        if not g1:
            break
        a, p1 = g1
        g2 = _parse_balanced_group(s, p1)
        if not g2:
            break
        b, p2 = g2
        s = s[:idx] + f"(({a})/({b}))" + s[p2:]

    # Convert \binom{n}{k} recursively
    for _ in range(16):
        idx = s.find("\\binom")
        if idx == -1:
            break
        g1 = _parse_balanced_group(s, idx + 6)
        if not g1:
            break
        a, p1 = g1
        g2 = _parse_balanced_group(s, p1)
        if not g2:
            break
        b, p2 = g2
        s = s[:idx] + f"binomial(({a}),({b}))" + s[p2:]

    # Convert \sqrt[n]{A} and \sqrt{A} recursively
    for _ in range(32):
        idx = s.find("\\sqrt")
        if idx == -1:
            break
        p = idx + 5
        root_n = None
        if p < len(s) and s[p] == "[":
            end_b = s.find("]", p + 1)
            if end_b != -1:
                root_n = s[p + 1:end_b]
                p = end_b + 1
        g = _parse_balanced_group(s, p)
        if not g:
            break
        a, p2 = g
        if root_n is not None:
            s = s[:idx] + f"(({a})**(1/({root_n})))" + s[p2:]
        else:
            s = s[:idx] + f"sqrt({a})" + s[p2:]

    # Convert remaining ^{...} to **(...)
    for _ in range(32):
        idx = s.find("^{")
        if idx == -1:
            break
        g = _parse_balanced_group(s, idx + 1)
        if not g:
            break
        a, p2 = g
        s = s[:idx] + f"**({a})" + s[p2:]

    s = s.replace("{", "(").replace("}", ")")
    # Remove thousands commas inside pure numbers (e.g. 1,024 -> 1024), preserving tuple commas
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return s.strip().rstrip(".")


def _norm_math_str(s: str) -> str:
    t = _latex_to_sympy_str(s)
    return re.sub(r"\s+", "", t)


def _try_fraction(s: str) -> Fraction | None:
    t = re.sub(r"\s+", "", s).strip("()")
    if not t or len(t) > 64:
        return None
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:/[-+]?\d+)?", t):
        try:
            return Fraction(t)
        except Exception:
            return None
    return None


def _safe_py_eval(s: str) -> float | None:
    """Zero-dependency safe numeric evaluator fallback when sympy is unavailable."""
    if not s or len(s) > 256:
        return None
    expr = s.replace("^", "**")
    # Insert implicit multiplication between digit/) and (/identifier
    expr = re.sub(r"(\d|\))\s*(?=\(|[A-Za-z])", r"\1*", expr)
    if not re.fullmatch(r"[0-9A-Za-z_+\-*/().,\s]+", expr):
        return None
    env = {
        "__builtins__": {},
        "pi": math.pi, "e": math.e, "sqrt": math.sqrt,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "ln": math.log, "exp": math.exp,
        "abs": abs, "binomial": math.comb, "factorial": math.factorial,
    }
    try:
        val = eval(expr, env, {})
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    except Exception:
        pass
    return None


def _try_sympy(s: str):
    if sp is None or not s or len(s) > 400:
        return None
    try:
        local = {
            "pi": sp.pi, "e": sp.E, "i": sp.I, "oo": sp.oo,
            "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
            "log": sp.log, "ln": sp.log, "exp": sp.exp, "abs": sp.Abs,
            "binomial": sp.binomial, "factorial": sp.factorial,
        }
        return parse_expr(s, local_dict=local, transformations=_SYMPY_TRANS, evaluate=True)
    except Exception:
        return None


def _split_top_level_commas(s: str) -> list[str]:
    parts, cur, depth = [], [], 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def _math_equiv(pred_raw: str, gold_raw: str) -> bool:
    p = pred_raw.strip()
    g = gold_raw.strip()
    if not p or not g:
        return False
    # If prediction is "x = 42" and gold has no "=", strip LHS
    if "=" in p and "=" not in g:
        p = p.split("=")[-1].strip()

    ps = _latex_to_sympy_str(p)
    gs = _latex_to_sympy_str(g)
    if re.sub(r"\s+", "", ps) == re.sub(r"\s+", "", gs):
        return True

    # Ordered tuple / comma-separated list comparison (e.g. HMMT tuples "(1, 2)" or "1/2, 3/2")
    for op, cl in (("(", ")"), ("[", "]")):
        if ps.startswith(op) and ps.endswith(cl) and gs.startswith(op) and gs.endswith(cl):
            pi = _split_top_level_commas(ps[1:-1])
            gi = _split_top_level_commas(gs[1:-1])
            if len(pi) > 1 and len(pi) == len(gi):
                return all(_math_equiv(a, b) for a, b in zip(pi, gi))
    if "," in ps and "," in gs:
        pi = _split_top_level_commas(ps)
        gi = _split_top_level_commas(gs)
        if len(pi) > 1 and len(pi) == len(gi):
            return all(_math_equiv(a, b) for a, b in zip(pi, gi))

    # Exact rational match (handles 042 == 42, 0.5 == 1/2, -0 == 0)
    fp, fg = _try_fraction(ps), _try_fraction(gs)
    if fp is not None and fg is not None:
        return fp == fg

    # Exact symbolic match via sympy
    ep, eg = _try_sympy(ps), _try_sympy(gs)
    if ep is not None and eg is not None:
        try:
            diff = sp.simplify(ep - eg)
            if diff == 0:
                return True
        except Exception:
            pass
        try:
            if not ep.free_symbols and not eg.free_symbols:
                vp = complex(ep.evalf(30))
                vg = complex(eg.evalf(30))
                if math.isfinite(vp.real) and math.isfinite(vp.imag) and math.isfinite(vg.real) and math.isfinite(vg.imag):
                    if abs(vp - vg) <= 1e-9 * max(1.0, abs(vg)):
                        return True
        except Exception:
            pass
    # Pure-Python safe numeric fallback (handles radicals/binomials even if sympy is absent)
    vp_py, vg_py = _safe_py_eval(ps), _safe_py_eval(gs)
    if vp_py is not None and vg_py is not None:
        if abs(vp_py - vg_py) <= 1e-9 * max(1.0, abs(vg_py)):
            return True
    return False


def grade_math_record(text: str, gold: str) -> tuple[int, bool]:
    ans, used_fb = extract_math_answer(text)
    if not ans:
        return 0, used_fb
    return int(_math_equiv(ans, str(gold))), used_fb


def grade_numeric_record(text: str, gold: str) -> tuple[int, bool]:
    ans, used_fb = extract_math_answer(text)
    fp = _try_fraction(_latex_to_sympy_str(ans))
    fg = _try_fraction(_latex_to_sympy_str(str(gold)))
    if fp is not None and fg is not None:
        return int(fp == fg), used_fb
    # Extract last numeric token fallback
    mp = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", ans.replace(",", ""))
    mg = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", str(gold).replace(",", ""))
    if mp and mg:
        try:
            return int(Fraction(mp[-1]) == Fraction(mg[-1])), True
        except Exception:
            pass
    return 0, True


# =============================================================================
# 2. MCQ GRADER (GPQA Diamond, SuperGPQA)
# =============================================================================

def _norm_gold_letter(item: dict) -> str:
    raw = item.get("answer_letter")
    if raw is None:
        raw = item.get("gold", item.get("answer", ""))
    s = str(raw).strip()
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < 26:
            return chr(65 + idx)
    m = re.search(r"([A-Za-z])", s)
    return m.group(1).upper() if m else s.upper()


def grade_mcq_record(text: str, item: dict) -> tuple[int, bool]:
    gold = _norm_gold_letter(item)
    if not gold:
        return 0, False
    # Priority 1: inside last \boxed{...}
    boxed = _extract_all_boxed(text)
    if boxed:
        b = _strip_latex_command_arg(boxed[-1], "text")
        b = _strip_latex_command_arg(b, "mathbf").strip()
        m = re.search(r"(?:^|[^A-Za-z])([A-Ja-j])(?:[^A-Za-z]|$)", b)
        if m:
            return int(m.group(1).upper() == gold), False
    # Priority 2: explicit final answer phrasing
    m2 = re.findall(
        r"(?:final answer|correct answer|correct option|answer|option|choice)\s*(?:is|:)?\s*[\*\(\[\$]*([A-Ja-j])[\*\)\]\$\.]*(?:\b|$)",
        text,
        re.I,
    )
    if m2:
        return int(m2[-1].upper() == gold), False
    # Priority 3: last standalone option letter near the end (tracked as fallback_only)
    m3 = re.findall(r"\b([A-J])\b", text[-160:])
    if m3:
        return int(m3[-1].upper() == gold), True
    return 0, True


# =============================================================================
# 3. LIVECODEBENCH GRADER (ALL public + ALL private test cases, parallel)
# =============================================================================

LCB_PRELUDE = (
    "from typing import *\n"
    "from collections import *\n"
    "from itertools import *\n"
    "from functools import *\n"
    "from bisect import *\n"
    "from heapq import *\n"
    "from math import *\n"
    "import math, bisect, heapq, itertools, functools, collections, operator, re, string, sys, copy, random, decimal, fractions\n"
    "sys.setrecursionlimit(200000)\n"
    "if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
    "class ListNode:\n"
    "    def __init__(self, val=0, next=None):\n"
    "        self.val = val\n"
    "        self.next = next\n"
    "class TreeNode:\n"
    "    def __init__(self, val=0, left=None, right=None):\n"
    "        self.val = val\n"
    "        self.left = left\n"
    "        self.right = right\n"
)


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python3|python|py)?\s*\n(.*?)```", text, re.S | re.I)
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


def _values_equal(got, exp, tol: float = 1e-5) -> bool:
    if got == exp:
        return True
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)) and not isinstance(got, bool) and not isinstance(exp, bool):
        return abs(float(got) - float(exp)) <= tol * max(1.0, abs(float(exp)))
    if isinstance(got, list) and isinstance(exp, list) and len(got) == len(exp):
        return all(_values_equal(a, b, tol) for a, b in zip(got, exp))
    return False


def _stdin_equal(got_s: str, exp_s: str, tol: float = 1e-5) -> bool:
    got_lines = [l.strip() for l in got_s.strip().splitlines() if l.strip()]
    exp_lines = [l.strip() for l in exp_s.strip().splitlines() if l.strip()]
    if got_lines == exp_lines:
        return True
    got_toks = got_s.strip().split()
    exp_toks = exp_s.strip().split()
    if got_toks == exp_toks:
        return True
    if len(got_toks) == len(exp_toks) and got_toks:
        try:
            for a, b in zip(got_toks, exp_toks):
                if a == b:
                    continue
                fa, fb = float(a), float(b)
                if abs(fa - fb) > tol * max(1.0, abs(fb)):
                    return False
            return True
        except Exception:
            return False
    return False


def _grade_lcb_one(args_tuple: tuple[int, str, dict, float, float]) -> tuple[int, int, int]:
    """Grade one LCB record against ALL public + ALL private test cases. Returns (idx, ok, n_tests)."""
    idx, text, item, per_test_timeout, item_timeout = args_tuple
    code = extract_python_code(text)
    if not code:
        return idx, 0, 0

    raw_tests = _decode_lcb_tests(item.get("public_test_cases")) + _decode_lcb_tests(item.get("private_test_cases"))
    # Deduplicate exact identical test cases while preserving EVERY distinct public & private test
    tests, seen = [], set()
    for tc in raw_tests:
        if not isinstance(tc, dict):
            continue
        sig = (str(tc.get("input", "")), str(tc.get("output", "")), str(tc.get("testtype", "stdin")))
        if sig not in seen:
            seen.add(sig)
            tests.append(tc)
    if not tests:
        return idx, 0, 0

    meta = item.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    func_name = (meta or {}).get("func_name")

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sol_p = td_p / "sol.py"
        sol_p.write_text((LCB_PRELUDE + "\n" + code) if func_name else code)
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
                f"res = fn(*args)\n"
                f"print(json.dumps(res))\n"
            )
        for tc in tests:
            if time.monotonic() - t0 > item_timeout:
                return idx, 0, len(tests)
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            t_type = str(tc.get("testtype", "stdin")).lower()
            try:
                if t_type == "functional" and func_name:
                    (td_p / "inp.txt").write_text(inp)
                    r = subprocess.run(
                        [sys.executable, str(run_p)],
                        cwd=td, capture_output=True, text=True, timeout=per_test_timeout,
                    )
                    if r.returncode != 0:
                        return idx, 0, len(tests)
                    got_out = r.stdout.strip()
                    try:
                        if not _values_equal(json.loads(got_out), json.loads(exp)):
                            return idx, 0, len(tests)
                    except Exception:
                        if got_out != exp:
                            return idx, 0, len(tests)
                else:
                    r = subprocess.run(
                        [sys.executable, str(sol_p)],
                        input=inp, cwd=td, capture_output=True, text=True, timeout=per_test_timeout,
                    )
                    if r.returncode != 0:
                        return idx, 0, len(tests)
                    if not _stdin_equal(r.stdout, exp):
                        return idx, 0, len(tests)
            except Exception:
                return idx, 0, len(tests)
    return idx, 1, len(tests)


# =============================================================================
# 4. IFBENCH / IFEVAL GRADER (Official allenai/IFBench auto-discovery + fallback)
# =============================================================================

def _try_load_official_ifbench(ifbench_dir: str | None = None):
    """Auto-discover official allenai/IFBench evaluation_lib or instructions_registry if installed."""
    search_dirs = []
    if ifbench_dir:
        search_dirs.append(ifbench_dir)
    for env_k in ("IFBENCH_DIR", "IFBENCH_REPO", "IFBENCH_PATH"):
        if os.environ.get(env_k):
            search_dirs.append(os.environ[env_k])
    for cand in ("/opt/IFBench", "/ifbench", "/code/IFBench", "/work/IFBench", "/usr/local/IFBench", "/app/IFBench"):
        if Path(cand).exists():
            search_dirs.append(cand)
    for d in search_dirs:
        if d and d not in sys.path:
            sys.path.insert(0, d)

    # Priority 1: official evaluation_lib (runs exact test_instruction_following_strict & _loose!)
    for mod_name in ("ifbench.evaluation_lib", "evaluation_lib", "instruction_following_eval.evaluation_lib"):
        try:
            elib = importlib.import_module(mod_name)
            if hasattr(elib, "InputExample") and hasattr(elib, "test_instruction_following_strict"):
                return elib, None, f"official_eval_lib:{mod_name}"
        except Exception:
            continue

    # Priority 2: official instructions_registry.INSTRUCTION_DICT
    for mod_name in ("ifbench.instructions_registry", "instructions_registry", "instruction_following_eval.instructions_registry"):
        try:
            reg = importlib.import_module(mod_name)
            if hasattr(reg, "INSTRUCTION_DICT"):
                return None, reg.INSTRUCTION_DICT, f"official_registry:{mod_name}"
        except Exception:
            continue
    return None, None, "builtin_fallback"


def _loose_variants(text: str) -> list[str]:
    t = text.strip()
    lines = t.splitlines()
    base = [
        t,
        t.replace("*", ""),
        "\n".join(lines[1:]).strip() if len(lines) > 1 else t,
        "\n".join(lines[:-1]).strip() if len(lines) > 1 else t,
        "\n".join(lines[1:-1]).strip() if len(lines) > 2 else t,
    ]
    return base + [v.replace("*", "") for v in base[2:]]


def _check_official_one(
    instr_dict: dict, prompt: str, response: str, iid: str, kw: dict, err_counts: dict[str, int]
) -> tuple[bool, bool]:
    """Return (passed, known_id) using official allenai/IFBench INSTRUCTION_DICT with safe kw filtering & error logging."""
    cls = instr_dict.get(iid)
    if cls is None:
        return False, False
    inst = cls(iid)
    cleaned = {k: v for k, v in (kw or {}).items() if v is not None}
    try:
        sig = inspect.signature(inst.build_description)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        accepted = cleaned if has_varkw else {k: v for k, v in cleaned.items() if k in sig.parameters}
        inst.build_description(**accepted)
    except Exception as e:
        key = f"{iid}:build:{type(e).__name__}:{str(e)[:60]}"
        err_counts[key] = err_counts.get(key, 0) + 1
    try:
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=prompt)
    except Exception as e:
        key = f"{iid}:prompt:{type(e).__name__}:{str(e)[:60]}"
        err_counts[key] = err_counts.get(key, 0) + 1
    try:
        return bool(response.strip() and inst.check_following(response)), True
    except Exception as e:
        key = f"{iid}:check:{type(e).__name__}:{str(e)[:60]}"
        err_counts[key] = err_counts.get(key, 0) + 1
        return False, True


# Expanded zero-dependency fallback (IFEval 25 + common IFBench OOD rules)
def _fb_words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _fb_sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if x.strip()]


def _fb_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _fb_compare(val: int | float, relation: str, target: int | float) -> bool:
    rel = (relation or "at least").lower().strip()
    if rel in ("at least", ">=", "more than or equal"):
        return val >= target
    if rel in ("less than", "<"):
        return val < target
    if rel in ("at most", "<="):
        return val <= target
    if rel in ("more than", ">"):
        return val > target
    return val == target


def _check_fallback_one(prompt: str, text: str, iid: str, kw: dict) -> tuple[bool, bool]:
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    t = text.strip()
    tl = t.lower()
    if not t:
        return False, True

    # Classic IFEval
    if iid == "keywords:existence":
        return all(str(w).lower() in tl for w in (kw.get("keywords") or [])), True
    if iid == "keywords:forbidden_words":
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", tl) for w in (kw.get("forbidden_words") or [])), True
    if iid == "keywords:frequency":
        w = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", tl)) if w else 0
        return _fb_compare(cnt, kw.get("relation", "at least"), int(kw.get("frequency", 1))), True
    if iid == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        return _fb_compare(tl.count(ch) if ch else 0, kw.get("let_relation", "at least"), int(kw.get("let_frequency", 1))), True
    if iid == "length_constraints:number_words":
        return _fb_compare(len(_fb_words(t)), kw.get("relation", "at least"), int(kw.get("num_words", 1))), True
    if iid == "length_constraints:number_sentences":
        return _fb_compare(len(_fb_sentences(t)), kw.get("relation", "at least"), int(kw.get("num_sentences", 1))), True
    if iid == "length_constraints:number_paragraphs":
        ps = [p.strip() for p in t.split("***") if p.strip()] if "***" in t else _fb_paragraphs(t)
        return len(ps) == int(kw.get("num_paragraphs", 1)), True
    if iid == "length_constraints:nth_paragraph_first_word":
        ps = _fb_paragraphs(t)
        n, nth, fw = int(kw.get("num_paragraphs", 1)), int(kw.get("nth_paragraph", 1)), str(kw.get("first_word", "")).lower().strip()
        if len(ps) != n or nth < 1 or nth > len(ps):
            return False, True
        ws = _fb_words(ps[nth - 1])
        return bool(ws) and ws[0].lower() == fw, True
    if iid == "punctuation:no_comma":
        return ("," not in t), True
    if iid == "change_case:english_uppercase":
        ls = [c for c in t if c.isalpha()]
        return bool(ls) and all(c.isupper() for c in ls), True
    if iid == "change_case:english_lowercase":
        ls = [c for c in t if c.isalpha()]
        return bool(ls) and all(c.islower() for c in ls), True
    if iid == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", t) if w.isupper()]
        return _fb_compare(len(caps), kw.get("capital_relation", "at least"), int(kw.get("capital_frequency", 1))), True
    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip()
        return t.rstrip().endswith(ep) or t.rstrip().rstrip('"').endswith(ep), True
    if iid == "startend:quotation":
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"', True
    if iid == "detectable_format:number_bullet_lists":
        return len(re.findall(r"(?m)^\s*(?:\*|-|•)\s+\S", t)) == int(kw.get("num_bullets", 1)), True
    if iid == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^*\n]+\*", t)) >= int(kw.get("num_highlights", 1)), True
    if iid == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "SECTION"))
        return len(re.findall(rf"(?i)\b{re.escape(spl)}\s*\d+", t)) >= int(kw.get("num_sections", 1)), True
    if iid == "detectable_format:json_format":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I | re.S).strip()
        try:
            json.loads(s)
            return True, True
        except Exception:
            return False, True
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", t)), True
    if iid == "detectable_format:constrained_response":
        return any(o in tl for o in ("my answer is yes.", "my answer is no.", "my answer is maybe.")), True
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", t)) >= int(kw.get("num_placeholders", 1)), True
    if iid == "detectable_content:postscript":
        m = str(kw.get("postscript_marker", "P.S.")).lower()
        return (m in tl or m.replace(".", "") in tl), True
    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1], True
    if iid == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", "")).strip()
        return (tl.startswith(pr.lower()) if pr else False), True
    if iid == "language:response_language":
        lang = str(kw.get("language", "en")).lower()
        if lang == "en":
            return (sum(ord(c) < 128 for c in t) / max(1, len(t))) > 0.85, True
        return len(t) > 10, True

    # Common IFBench OOD constraints
    if iid == "count:word_count_range":
        n = len(_fb_words(t))
        lo = int(kw.get("min_words", 0))
        hi = int(kw.get("max_words", 10**9))
        return lo <= n <= hi, True
    if iid == "count:unique_word_count":
        n = len({w.lower() for w in _fb_words(t)})
        return _fb_compare(n, kw.get("relation", "at least"), int(kw.get("N", kw.get("num_words", 1)))), True
    if iid == "format:no_whitespace":
        return not any(c.isspace() for c in t), True
    if iid == "format:newline":
        lines = [l for l in t.splitlines() if l.strip()]
        return all(len(_fb_words(l)) == 1 for l in lines) and len(lines) > 0, True
    if iid == "format:title_case":
        ws = re.findall(r"\b[A-Za-z]+\b", t)
        return bool(ws) and all(w[0].isupper() for w in ws), True
    if iid == "words:no_consecutive":
        ws = [w.lower() for w in _fb_words(t)]
        return all(a[0] != b[0] for a, b in zip(ws, ws[1:])), True
    if iid == "words:last_first":
        ws = [w.lower() for w in _fb_words(t)]
        return len(ws) >= 2 and all(a[-1] == b[0] for a, b in zip(ws, ws[1:])), True
    if iid == "words:palindrome":
        pals = [w for w in _fb_words(t) if len(w) >= 3 and w.lower() == w.lower()[::-1]]
        return len(pals) >= int(kw.get("N", kw.get("num_palindromes", 1))), True

    return False, False


def grade_ifbench_record(
    text: str,
    item: dict,
    eval_lib,
    instr_dict: dict | None,
    unknown_ids: set[str],
    err_counts: dict[str, int],
) -> tuple[int, int]:
    """Return (strict_ok, loose_ok)."""
    iids = item.get("instruction_id_list") or []
    kws = item.get("kwargs") or [{} for _ in iids]
    prompt = str(item.get("prompt", ""))
    if not iids or not text.strip():
        return 0, 0

    if eval_lib is not None:
        try:
            key_val = item.get("key", item.get("id", 0))
            try:
                key_int = int(key_val)
            except Exception:
                key_int = 0
            # Strip None values from union-schema kwargs (matches official allenai/IFBench run_eval.py!)
            clean_kws = [
                {k: v for k, v in kw.items() if v is not None} if isinstance(kw, dict) else {}
                for kw in kws
            ]
            p2r = {prompt: text.strip()}
            inp = eval_lib.InputExample(
                key=key_int, instruction_id_list=list(iids), prompt=prompt, kwargs=[dict(k) for k in clean_kws]
            )
            out_s = eval_lib.test_instruction_following_strict(inp, p2r)
            out_l = eval_lib.test_instruction_following_loose(inp, p2r)
            return int(bool(out_s.follow_all_instructions)), int(bool(out_l.follow_all_instructions))
        except Exception as e:
            key = f"eval_lib:{type(e).__name__}:{str(e)[:80]}"
            err_counts[key] = err_counts.get(key, 0) + 1
            if instr_dict is None:
                return 0, 0

    variants = _loose_variants(text)
    strict_flags, loose_flags = [], []
    for iid, kw in zip(iids, kws):
        if instr_dict is not None:
            ok_s, known = _check_official_one(instr_dict, prompt, text, iid, kw, err_counts)
            if not known:
                ok_s, known_fb = _check_fallback_one(prompt, text, iid, kw)
                if not known_fb:
                    unknown_ids.add(iid)
                ok_l = any(_check_fallback_one(prompt, v, iid, kw)[0] for v in variants)
            else:
                ok_l = any(_check_official_one(instr_dict, prompt, v, iid, kw, err_counts)[0] for v in variants)
        else:
            ok_s, known_fb = _check_fallback_one(prompt, text, iid, kw)
            if not known_fb:
                unknown_ids.add(iid)
            ok_l = any(_check_fallback_one(prompt, v, iid, kw)[0] for v in variants)
        strict_flags.append(ok_s)
        loose_flags.append(ok_l)
    return int(all(strict_flags)), int(all(loose_flags))


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, help="math | mcq | lcb | ifbench | ifeval | numeric (or benchmark alias)")
    ap.add_argument("--records", required=True, help='Path to records JSON {"records":[{"id","text","truncated","sample_k"}]}')
    ap.add_argument("--test-jsonl", required=True, help="Path to hidden benchmark test JSONL")
    ap.add_argument("--out", required=True, help="Path to write blind output JSON (ids, bits, accuracies only)")
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4))), help="Worker processes for LCB")
    ap.add_argument("--lcb-test-timeout", type=float, default=6.0)
    ap.add_argument("--lcb-item-timeout", type=float, default=90.0)
    ap.add_argument("--ifbench-dir", default=None, help="Optional path to official allenai/IFBench checkout")
    args = ap.parse_args()

    task_norm = TASK_ALIASES.get(args.task.lower().strip())
    if task_norm is None:
        raise ValueError(f"Unknown --task {args.task!r}; expected one of {sorted(TASK_ALIASES)}")

    rec_path = Path(args.records)
    test_path = Path(args.test_jsonl)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_rec = json.loads(rec_path.read_text())
    records = raw_rec["records"] if isinstance(raw_rec, dict) and "records" in raw_rec else raw_rec
    assert isinstance(records, list), "records JSON must be a list or contain a 'records' list"

    test_rows = [json.loads(l) for l in test_path.read_text().split("\n") if l.strip()]
    item_by_id = {item_id_of(r, i): r for i, r in enumerate(test_rows)}

    t0 = time.time()
    n_records = len(records)
    n_truncated = 0
    n_missing_id = 0
    n_fallback_only = 0
    record_bits: list[dict] = []
    per_item_scores: dict[str, list[int]] = {}
    per_item_loose: dict[str, list[int]] = {}
    diagnostics: dict = {}

    if task_norm == "lcb":
        lcb_jobs = []
        meta_rows = []
        for idx, rec in enumerate(records):
            rid = str(rec.get("id", rec.get("item_id", "")))
            sk = int(rec.get("sample_k", 0))
            tr = int(bool(rec.get("truncated", 0)))
            txt = str(rec.get("text", rec.get("ans", "")) or "")
            n_truncated += tr
            item = item_by_id.get(rid)
            if item is None:
                n_missing_id += 1
            meta_rows.append((rid, sk, tr))
            if not tr and txt.strip() and item is not None:
                lcb_jobs.append((idx, txt, item, args.lcb_test_timeout, args.lcb_item_timeout))

        results_map: dict[int, tuple[int, int]] = {}
        if lcb_jobs:
            if args.workers <= 1 or len(lcb_jobs) == 1:
                for jb in lcb_jobs:
                    i, ok, nt = _grade_lcb_one(jb)
                    results_map[i] = (ok, nt)
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for i, ok, nt in ex.map(_grade_lcb_one, lcb_jobs):
                        results_map[i] = (ok, nt)

        n_tests_list = []
        n_zero_tests = 0
        for idx, (rid, sk, tr) in enumerate(meta_rows):
            ok, nt = results_map.get(idx, (0, 0))
            if idx in results_map:
                n_tests_list.append(nt)
                if nt == 0:
                    n_zero_tests += 1
            record_bits.append({"id": rid, "sample_k": sk, "correct": ok, "truncated": tr})
            per_item_scores.setdefault(rid, []).append(ok)

        diagnostics = {
            "all_public_and_private_tests": True,
            "mean_tests_per_graded_record": round(sum(n_tests_list) / max(1, len(n_tests_list)), 1),
            "min_tests": min(n_tests_list) if n_tests_list else 0,
            "max_tests": max(n_tests_list) if n_tests_list else 0,
            "n_zero_test_records": n_zero_tests,
            "n_missing_id": n_missing_id,
        }

    elif task_norm in ("ifbench", "ifeval"):
        eval_lib, instr_dict, engine_name = _try_load_official_ifbench(args.ifbench_dir)
        unknown_ids: set[str] = set()
        err_counts: dict[str, int] = {}
        for rec in records:
            rid = str(rec.get("id", rec.get("item_id", "")))
            sk = int(rec.get("sample_k", 0))
            tr = int(bool(rec.get("truncated", 0)))
            txt = str(rec.get("text", rec.get("ans", "")) or "")
            n_truncated += tr
            item = item_by_id.get(rid)
            if item is None:
                n_missing_id += 1
                s_ok, l_ok = 0, 0
            elif tr or not txt.strip():
                s_ok, l_ok = 0, 0
            else:
                s_ok, l_ok = grade_ifbench_record(txt, item, eval_lib, instr_dict, unknown_ids, err_counts)
            record_bits.append({"id": rid, "sample_k": sk, "correct": s_ok, "correct_strict": s_ok, "correct_loose": l_ok, "truncated": tr})
            per_item_scores.setdefault(rid, []).append(s_ok)
            per_item_loose.setdefault(rid, []).append(l_ok)

        diagnostics = {
            "ifbench_engine": engine_name,
            "unknown_instruction_ids": sorted(unknown_ids),
            "n_unknown_instruction_ids": len(unknown_ids),
            "ifbench_errors": err_counts,
            "n_ifbench_errors": sum(err_counts.values()),
            "n_missing_id": n_missing_id,
        }

    else:
        for rec in records:
            rid = str(rec.get("id", rec.get("item_id", "")))
            sk = int(rec.get("sample_k", 0))
            tr = int(bool(rec.get("truncated", 0)))
            txt = str(rec.get("text", rec.get("ans", "")) or "")
            n_truncated += tr
            item = item_by_id.get(rid)
            if item is None:
                n_missing_id += 1
                ok, fb = 0, False
            elif tr or not txt.strip():
                ok, fb = 0, False
            elif task_norm == "math":
                gold = item.get("gold", item.get("answer", ""))
                ok, fb = grade_math_record(txt, str(gold))
            elif task_norm == "numeric":
                gold = item.get("gold", item.get("answer", ""))
                ok, fb = grade_numeric_record(txt, str(gold))
            elif task_norm == "mcq":
                ok, fb = grade_mcq_record(txt, item)
            else:
                ok, fb = 0, False
            if ok and fb:
                n_fallback_only += 1
            record_bits.append({"id": rid, "sample_k": sk, "correct": ok, "truncated": tr})
            per_item_scores.setdefault(rid, []).append(ok)

        diagnostics = {
            "n_correct_by_fallback_only": n_fallback_only,
            "n_missing_id": n_missing_id,
        }

    item_bits = {rid: round(sum(vals) / len(vals), 6) for rid, vals in sorted(per_item_scores.items())}
    n_items = len(item_bits)
    n_correct_records = sum(r["correct"] for r in record_bits)
    n_correct_items_sum = sum(item_bits.values())
    rec_acc = n_correct_records / max(1, n_records)
    item_acc = n_correct_items_sum / max(1, n_items)
    trunc_pct = 100.0 * n_truncated / max(1, n_records)

    out_obj = {
        "task": task_norm,
        "task_arg": args.task,
        "grader_version": GRADER_VERSION,
        "grader_sha256": sha256_file(Path(__file__)),
        "records_sha256": sha256_file(rec_path),
        "test_sha256": sha256_file(test_path),
        "n_items": n_items,
        "n_records": n_records,
        "n_truncated": n_truncated,
        "trunc_pct": round(trunc_pct, 4),
        "n_correct_records": n_correct_records,
        "n_correct_items_sum": round(n_correct_items_sum, 4),
        "accuracy": round(rec_acc, 6),
        "accuracy_pct": round(100.0 * rec_acc, 2),
        "item_accuracy": round(item_acc, 6),
        "item_accuracy_pct": round(100.0 * item_acc, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "diagnostics": diagnostics,
        "item_bits": item_bits,
        "record_bits": record_bits,
    }
    if task_norm in ("ifbench", "ifeval"):
        loose_bits = {rid: round(sum(vals) / len(vals), 6) for rid, vals in sorted(per_item_loose.items())}
        n_c_loose = sum(r["correct_loose"] for r in record_bits)
        loose_acc = n_c_loose / max(1, n_records)
        out_obj["n_correct_strict"] = n_correct_records
        out_obj["accuracy_strict"] = round(rec_acc, 6)
        out_obj["accuracy_strict_pct"] = round(100.0 * rec_acc, 2)
        out_obj["n_correct_loose"] = n_c_loose
        out_obj["accuracy_loose"] = round(loose_acc, 6)
        out_obj["accuracy_loose_pct"] = round(100.0 * loose_acc, 2)
        out_obj["strict_item_bits"] = item_bits
        out_obj["loose_item_bits"] = loose_bits

    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(
        f"[GRADE {task_norm}] records={n_correct_records}/{n_records} ({100*rec_acc:.2f}%) "
        f"items={n_correct_items_sum:.2f}/{n_items} ({100*item_acc:.2f}%) "
        f"trunc={n_truncated}/{n_records} ({trunc_pct:.2f}%) diag={diagnostics}",
        flush=True,
    )


if __name__ == "__main__":
    main()
