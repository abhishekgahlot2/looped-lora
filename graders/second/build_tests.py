"""Build the hard-test files in data/r3_tests/ (git-ignored) and their MANIFEST.json from the downloaded sources. The
sources are MathArena/aime_2026, MathArena/hmmt_feb_2026, allenai/IFBench_test, GPQA Diamond and
livecodebench/code_generation_lite (release_v6). LiveCodeBench private tests stay in their encoded form.
  python -I build_tests.py"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("<repo>/data")
OUT = ROOT / "r3_tests"
LCB_DIR = OUT / "livecodebench__code_generation_lite"
LCB_REV = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
LCB_FIELDS = ["question_id", "question_title", "question_content", "starter_code", "platform", "difficulty", "contest_date",
              "public_test_cases", "private_test_cases", "metadata"]
GPQA_SEED = 20261127


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def hf_rev(parquet: Path) -> str:  # huggingface_hub's local_dir metadata: line 1 = commit sha
    meta = parquet.parent.parent / ".cache/huggingface/download/data" / (parquet.name + ".metadata")
    return meta.read_text().splitlines()[0]


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


manifest = {"built_by": "graders/second/build_tests.py", "files": {}}


def record(name: str, n: int, sources: dict, **extra):
    manifest["files"][name] = {"n_items": n, "sha256": sha(OUT / name), "sources": sources} | extra


# math
for name, repo, prefix in [("math_aime2026.jsonl", "MathArena/aime_2026", "aime2026"),
                           ("math_hmmt_feb2026.jsonl", "MathArena/hmmt_feb_2026", "hmmt_feb2026")]:
    pqf = OUT / repo.replace("/", "__") / "data/train-00000-of-00001.parquet"
    rows = pq.read_table(pqf).to_pylist()
    ids = [f"{prefix}-{r['problem_idx']}" for r in rows]
    assert len(set(ids)) == len(rows)
    n = write_jsonl(OUT / name, ({"id": i, "question": r["problem"], "gold": str(r["answer"])} for i, r in zip(ids, rows)))
    record(name, n, {"repo": repo, "revision": hf_rev(pqf), "file": str(pqf.relative_to(OUT)), "file_sha256": sha(pqf)})

# gpqa: the source rows repeat the options at the end of `question`. Drop that block and reshuffle once with one seeded RNG in file order
src = ROOT / "rc27/gpqa_diamond.jsonl"
rng, rows, mapping = random.Random(GPQA_SEED), [], {}
for line in src.read_text().splitlines():
    r = json.loads(line)
    old = r["options"]
    suffix = "\n\nOptions:\n" + "\n".join(f"{L}. {o}" for L, o in zip("ABCD", old))
    assert r["n_options"] == 4 and r["question"].endswith(suffix) and r["gold"] in "ABCD", r["id"]
    perm = list(range(4))
    rng.shuffle(perm)  # new position i holds old option perm[i]
    letter = "ABCD"[perm.index("ABCD".index(r["gold"]))]
    rows.append({"id": r["id"], "question": r["question"][: -len(suffix)], "options": [old[j] for j in perm], "answer_letter": letter})
    mapping[r["id"]] = {"new_pos_to_rc27_pos": perm, "rc27_gold": r["gold"], "answer_letter": letter}
assert len({r["id"] for r in rows}) == len(rows)
n = write_jsonl(OUT / "gpqa_diamond.jsonl", rows)
(OUT / "gpqa_diamond_shuffle_map.json").write_text(json.dumps({"seed": GPQA_SEED, "rule": "one random.Random(seed), rng.shuffle(perm) per item in rc27 file order", "items": mapping}, indent=1))
record("gpqa_diamond.jsonl", n, {"repo": "Idavidrein/gpqa (gpqa_diamond.csv, terms accepted by the owner 2026-11-24)",
                                 "raw_csv_sha256": sha(ROOT / "rc27/raw_gpqa/gpqa_diamond.csv"),
                                 "file": "data/rc27/gpqa_diamond.jsonl", "file_sha256": sha(src)},
       shuffle_map="gpqa_diamond_shuffle_map.json", shuffle_map_sha256=sha(OUT / "gpqa_diamond_shuffle_map.json"),
       answer_letter_counts=dict(sorted(Counter(r["answer_letter"] for r in rows).items())))

# ifbench: keep the dataset's own fields (kwargs keep their None-filled keys, exactly as the parquet stores them)
pqf = OUT / "allenai__IFBench_test/data/train-00000-of-00001.parquet"
rows = pq.read_table(pqf).to_pylist()
assert len({r["key"] for r in rows}) == len(rows)
n = write_jsonl(OUT / "ifbench.jsonl", ({"id": f"ifbench-{r['key']}"} | r for r in rows))
record("ifbench.jsonl", n, {"repo": "allenai/IFBench_test", "revision": hf_rev(pqf), "file": str(pqf.relative_to(OUT)), "file_sha256": sha(pqf)})


# lcb: release_v6 = test.jsonl..test6.jsonl; keep contest_date in [2024-08-01, 2025-05-01)
def lcb_rows():
    for fn in LCB_FILES:
        for line in (LCB_DIR / fn).open():
            r = json.loads(line)
            if "2024-08-01" <= r["contest_date"] < "2025-05-01":
                yield {"id": r["question_id"]} | {k: r[k] for k in LCB_FIELDS}


diff, seen = Counter(), set()


def tally(rows):
    for r in rows:
        assert r["id"] not in seen, r["id"]
        seen.add(r["id"])
        diff[r["difficulty"]] += 1
        yield r


n = write_jsonl(OUT / "lcb_v6.jsonl", tally(lcb_rows()))
record("lcb_v6.jsonl", n, {"repo": "livecodebench/code_generation_lite", "revision": LCB_REV,
                           "files": {fn: sha(LCB_DIR / fn) for fn in LCB_FILES}},
       filter="2024-08-01 <= contest_date < 2025-05-01 over release_v6 (all six files)", difficulty=dict(sorted(diff.items())))

(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: {"n": v["n_items"]} | ({"difficulty": v["difficulty"]} if "difficulty" in v else {}) for k, v in manifest["files"].items()}))
