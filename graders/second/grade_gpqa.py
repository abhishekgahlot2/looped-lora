r"""GPQA Diamond grader (regex only). The answer is the letter in the last \boxed{X} of the final reply, after </think>.
Without one, it is the last standalone "(X)" or "Answer: X". Truncated replies count as wrong.
  python grade_gpqa.py --test data/r3_tests/gpqa_diamond.jsonl --records a.records.json[,b.records.json...]"""
import argparse
import re

from common import acc, final_text, load, write

BOXED = re.compile(r"\\boxed\s*\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\s*\{\s*)?\(?\s*([A-D])\s*\)?\s*\}?\s*\}")
FALLBACK = re.compile(r"(?<![A-Za-z0-9])\(([A-D])\)(?![A-Za-z0-9])|\b(?i:answer)\s*[:：]\s*\**\s*\(?([A-D])\b")


def answer(text: str) -> str | None:
    t = final_text(text)
    if m := BOXED.findall(t):
        return m[-1]
    if m := FALLBACK.findall(t):
        return m[-1][0] or m[-1][1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--records", required=True, help="one or more records files, comma-separated")
    a = ap.parse_args()
    tests, runs = load(a.test, a.records)
    for path, recs in runs:
        items = []
        for r in recs:
            pred = None if r["truncated"] else answer(r["text"])
            items.append({"id": r["id"], "truncated": r["truncated"], "pred": pred,
                          "correct": int(pred is not None and pred == tests[r["id"]]["answer_letter"])})
        write("gpqa", a.test, path, tests, items, n_no_answer=sum(i["pred"] is None and not i["truncated"] for i in items), **acc(items))


if __name__ == "__main__":
    main()
