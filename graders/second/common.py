"""Shared helpers for the second graders. They load a test file and records files, cut each reply to its final answer
and write grades. A records file looks like {"records": [{"id", "text", "truncated"}, ...]}. Ids may repeat when an
item has several samples. Every record is graded and accuracy is over records. Test items with no record are listed
as missing_test_ids."""
import hashlib
import json
from pathlib import Path


def sha(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(test_path: str, records_csv: str) -> tuple[dict[str, dict], list[tuple[Path, list[dict]]]]:
    tests = {}
    for line in Path(test_path).open():
        r = json.loads(line)
        assert r["id"] not in tests, f"duplicate test id {r['id']}"
        tests[r["id"]] = r
    runs = []
    for p in map(Path, records_csv.split(",")):
        recs = json.loads(p.read_text())["records"]
        for r in recs:
            assert r["id"] in tests, f"{p}: record id {r['id']!r} is not in {test_path}"
            assert isinstance(r["text"], str) and r["truncated"] in (True, False, 0, 1), f"{p}: bad record {r['id']}"
            r["truncated"] = bool(r["truncated"])  # the 9B records use 0/1
        runs.append((p, recs))
    return tests, runs


def final_text(text: str) -> str:
    """Reply after the last </think> (thinking replies; the whole text when there is none), without the blank lines the chat
    template puts after </think> (they would otherwise be the "first line" IFBench's loose mode drops)."""
    return text.rsplit("</think>", 1)[-1].strip()


def write(bench: str, test_path: str, rec_path: Path, tests: dict, items: list[dict], **summary) -> dict:
    """items: one dict per record, in record order, each with id, truncated and the bench's correct bit(s).
    Written next to the records file as <records stem>.<bench>_grade.json."""
    res = {"benchmark": bench, "test_file": str(test_path), "test_sha256": sha(test_path), "records_file": str(rec_path),
           "records_sha256": sha(rec_path), "n_records": len(items), "n_truncated": sum(i["truncated"] for i in items),
           "missing_test_ids": sorted(set(tests) - {i["id"] for i in items})} | summary | {"items": items}
    dest = rec_path.with_name(rec_path.stem + f".{bench}_grade.json")
    dest.write_text(json.dumps(res, indent=1))
    shown = {k: v for k, v in res.items() if k not in ("items", "missing_test_ids")} | {"n_missing_test_ids": len(res["missing_test_ids"])}
    print(json.dumps(shown | {"written": str(dest)}, indent=1))
    return res


def acc(items: list[dict], key: str = "correct") -> dict:
    n = len(items)
    c = sum(i[key] for i in items)
    return {f"n_{key}": c, f"accuracy_{key}" if key != "correct" else "accuracy": round(c / n, 6) if n else None}
