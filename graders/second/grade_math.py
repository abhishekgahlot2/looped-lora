r"""AIME 2026 and HMMT February 2026 grader. The answer is the last \boxed{...} of the final reply, after </think>. It
is correct if math-verify says it equals the gold, if it matches after light normalisation, or if it equals an
integer gold. math-verify runs in a Modal container without network. Truncated replies count as wrong. --selfcheck
checks every gold against itself.
  modal run -e main grade_math.py --test data/r3_tests/math_aime2026.jsonl --records a.records.json[,b.records.json...]"""
import re

import modal

MATH_VERIFY = "math-verify[antlr4_13_2]==0.9.0"
app = modal.App("r3-grade-math", image=modal.Image.debian_slim(python_version="3.12").pip_install(MATH_VERIFY))


@app.function(block_network=True, timeout=24 * 3600, cpu=2)
def verify_pair(gold: str, pred: str) -> dict:
    from math_verify import LatexExtractionConfig, parse, verify
    cfg = [LatexExtractionConfig()]  # answers are LaTeX; ExprExtractionConfig would hand model text to sympy's eval-based parser
    try:
        g, p = parse("\\boxed{" + gold + "}", extraction_config=cfg), parse("\\boxed{" + pred + "}", extraction_config=cfg)
        return {"mv": bool(g and p and verify(g, p)), "err": ""}
    except Exception as e:  # noqa: BLE001  a parse/verify failure is a non-match, but it is reported
        return {"mv": False, "err": repr(e)[:300]}


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} / \\fbox{...} with balanced braces."""
    best = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            best = text[m.end(): i - 1]
    return best


def norm(s: str) -> str:
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\(?:left|right|,|;|!|\s)", "", s)
    s = re.sub(r"\s+", "", s).strip("$").rstrip(".")
    return s


def as_int(s: str) -> int | None:
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", norm(s))
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    return int(s) if re.fullmatch(r"[-+]?\d+", s) else None


@app.local_entrypoint()
def main(test: str, records: str, selfcheck: bool = False):
    from common import acc, final_text, load, write

    tests, runs = load(test, records)
    if selfcheck:
        golds = [t["gold"] for t in tests.values()]
        bad = [i for i, r in zip(tests, list(verify_pair.map(golds, golds))) if not r["mv"]]
        print(f"SELFCHECK gold==gold via math-verify: {len(tests) - len(bad)}/{len(tests)} ok; failing ids: {bad}")
    for path, recs in runs:
        preds = [None if r["truncated"] else last_boxed(final_text(r["text"])) for r in recs]
        todo = [(tests[r["id"]]["gold"], p) for r, p in zip(recs, preds) if p is not None]
        mv = iter(list(verify_pair.starmap(todo)))  # one call per reply: block_network containers cannot fetch Modal input blobs (args over 2 MiB)
        items = []
        for r, p in zip(recs, preds):
            gold = tests[r["id"]]["gold"]
            it = {"id": r["id"], "truncated": r["truncated"], "pred": p, "math_verify": False, "exact": False, "int_match": False, "err": ""}
            if p is not None:
                v = next(mv)
                gi = as_int(gold)
                it |= {"math_verify": v["mv"], "err": v["err"], "exact": norm(p) == norm(gold), "int_match": gi is not None and as_int(p) == gi}
            it["correct"] = int(it["math_verify"] or it["exact"] or it["int_match"])
            items.append(it)
        write("math", test, path, tests, items, n_no_boxed=sum(i["pred"] is None and not i["truncated"] for i in items),
              n_verify_errors=sum(bool(i["err"]) for i in items),
              n_correct_by_fallback_only=sum(i["correct"] and not i["math_verify"] for i in items), **acc(items))
