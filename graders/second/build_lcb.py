"""Rebuild lcb_v6.jsonl from the public LiveCodeBench release inside a grading sandbox and check its sha256. Standard
library only.
  python build_lcb.py /tests"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

LCB_REV = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"  # same revision as build_tests.py
LCB_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
LCB_FIELDS = ["question_id", "question_title", "question_content", "starter_code", "platform", "difficulty", "contest_date",
              "public_test_cases", "private_test_cases", "metadata"]
SHA256 = "722928a37d520346954c25d5a534e9373401d76d9dfb68d66548a6877e759b43"  # data/r3_tests/lcb_v6.jsonl on the Mac
URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{rev}/{fn}"


def main(out_dir: str) -> None:
    out = Path(out_dir)
    raw = out / "lcb_raw"
    raw.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (out / "lcb_v6.jsonl").open("w", encoding="utf-8") as f:
        for fn in LCB_FILES:
            p = raw / fn
            with urllib.request.urlopen(URL.format(rev=LCB_REV, fn=fn), timeout=600) as r, p.open("wb") as g:
                while b := r.read(1 << 24):
                    g.write(b)
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                if "2024-08-01" <= r["contest_date"] < "2025-05-01":
                    row = {"id": r["question_id"]} | {k: r[k] for k in LCB_FIELDS}
                    assert row["id"] not in seen, row["id"]
                    seen.add(row["id"])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            p.unlink()  # 10 GB disk per sandbox
    h = hashlib.sha256()
    with (out / "lcb_v6.jsonl").open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    assert h.hexdigest() == SHA256, f"lcb_v6.jsonl sha256 {h.hexdigest()} != {SHA256}"
    print(f"lcb_v6.jsonl rebuilt: {len(seen)} problems, sha256 matches", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
