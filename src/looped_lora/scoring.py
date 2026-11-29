"""Strict answer parsers and the scoring of generated replies.

parse_scalar(text) -> Fraction | None. The WHOLE reply must be one number: optional sign (ASCII or Unicode minus), an integer with
optional 3-digit comma groups, a decimal, a/b or \\frac{a}{b}. Allowed wrappers: $...$, \\(...\\), \\[...\\], \\boxed{} / \\fbox{},
one trailing period. Anything else (units, words, lists, expressions, scientific notation) is malformed and returns None, so it
counts as wrong. Values are exact Fractions.
parse_letter(text, n) -> "A".."J" | None: after the same unwrapping and stripping asterisks, one option letter, optionally in
parentheses or followed by "." or ":".
"""
import re
import sys
from collections import Counter
from fractions import Fraction

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import LETTER_PROMPT, PROMPT, render
from .generate import MAX_NEW, generate

# Python refuses int(str) above 4,300 digits by default, which would make a long reply raise; replies are bounded by MAX_NEW tokens,
# so exact parsing of any length is cheap and nothing is silently truncated.
sys.set_int_max_str_digits(0)

LETTERS = "ABCDEFGHIJ"
_INT = r"\d{1,3}(?:,\d{3})+|\d+"
_NUM = re.compile(rf"(?P<sign>[-+]?)(?:(?P<int>{_INT})(?:\.(?P<dec>\d+))?|\.(?P<dec_only>\d+))")
_FRAC = re.compile(r"(?P<sign>[-+]?)(?P<num>\d+)/(?P<den>\d+)")
_TEXFRAC = re.compile(r"(?P<sign>[-+]?)\\[dt]?frac\{(?P<nsign>[-+]?)(?P<num>\d+)\}\{(?P<den>\d+)\}")


def _unwrap(t: str) -> str:
    t = t.strip().replace("\u2212", "-").replace("\u2013", "-")
    if t.endswith(".") and not t.endswith(".."):  # at most one trailing sentence period; "12..." stays malformed
        t = t[:-1].strip()
    while True:
        before = t
        for a, b in (("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if t.startswith(a) and t.endswith(b) and len(t) >= len(a) + len(b) + 1:
                t = t[len(a):len(t) - len(b)].strip()
        m = re.fullmatch(r"\\(?:boxed|fbox)\s*\{(.*)\}", t, re.S)
        if m:
            t = m.group(1).strip()
        if t == before:
            return t


def parse_scalar(text: str) -> Fraction | None:
    t = _unwrap(text)
    if re.search(r",\s|\d\s+\d", t):  # "198, 221" is a list, not 198,221; "12 99" is two numbers
        return None
    t = t.replace(",\\!", ",").replace("{,}", ",").replace("\\!", "").replace(" ", "")
    m = _NUM.fullmatch(t)
    if m:
        sgn = -1 if m.group("sign") == "-" else 1
        if m.group("dec_only") is not None:
            return sgn * Fraction("0." + m.group("dec_only"))
        whole = m.group("int").replace(",", "")
        return sgn * Fraction(whole + ("." + m.group("dec") if m.group("dec") else ""))
    for rx in (_FRAC, _TEXFRAC):
        m = rx.fullmatch(t)
        if m and int(m.group("den")) != 0:
            sign = (-1 if m.group("sign") == "-" else 1) * (-1 if m.groupdict().get("nsign") == "-" else 1)
            return sign * Fraction(int(m.group("num")), int(m.group("den")))
    return None


def parse_letter(text: str, n_options: int) -> str | None:
    t = _unwrap(text).strip().strip("*").strip()
    m = re.fullmatch(r"\(?([A-J])\)?[.:]?", t)
    return m.group(1) if m and LETTERS.index(m.group(1)) < n_options else None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().strip(".").strip().lower()


def grade_number(item: dict, text: str, truncated: bool) -> dict:
    """Correct iff not truncated and the reply equals the gold exactly as a rational number."""
    v = None if truncated else parse_scalar(text)
    return {"id": item["id"], "family": item.get("family"), "correct": int(v is not None and v == parse_scalar(item["gold"])),
            "invalid": int(v is None), "truncated": int(bool(truncated)), "text": text}


def grade_letter(item: dict, text: str, truncated: bool) -> dict:
    """Correct iff the reply names the gold option; `lenient_correct` (the reply equals exactly one option's text) is descriptive."""
    v = None if truncated else parse_letter(text, item["n_options"])
    same = [L for L, o in zip(LETTERS, item["options"]) if _norm(o) == _norm(text)]
    lenient = v or (same[0] if len(same) == 1 and not truncated else None)
    return {"id": item["id"], "family": item.get("family"), "correct": int(v == item["gold"]), "invalid": int(v is None),
            "truncated": int(bool(truncated)), "lenient_correct": int(lenient == item["gold"]), "text": text}


def score_items(model: PreTrainedModel, tok: PreTrainedTokenizerBase, items: list[dict], answer: str, bs: int) -> list[dict]:
    """Greedy direct answers to `items` (answer "number" or "letter") through the shared generation path, graded strictly."""
    template, grade = {"number": (PROMPT, grade_number), "letter": (LETTER_PROMPT, grade_letter)}[answer]
    prompts = [render(tok, template.format(q=it["question"])) for it in items]
    texts, trunc, _ = generate(model, tok, prompts, MAX_NEW, bs=bs)
    return [grade(it, t, tr) for it, t, tr in zip(items, texts, trunc)]


def vote(items: list[dict], greedy: dict[str, dict], samples: list[list[str]], truncs: list[list[bool]]) -> list[dict]:
    """Majority of three votes (the greedy answer + 2 samples): an answer given by >= 2 parseable votes wins, else the greedy one."""
    recs = []
    for it, ss, tt in zip(items, samples, truncs):
        g = greedy[it["id"]]
        gv = None if g["truncated"] else parse_scalar(g["text"])
        votes = [gv] + [None if tr else parse_scalar(s) for s, tr in zip(ss, tt)]
        top = Counter(v for v in votes if v is not None).most_common(1)
        ans = top[0][0] if top and top[0][1] >= 2 else gv
        recs.append({"id": it["id"], "correct": int(ans is not None and ans == parse_scalar(it["gold"])), "invalid": int(ans is None),
                     "truncated": int(all(tt)), "greedy_correct": g["correct"], "samples": ss})
    return recs
