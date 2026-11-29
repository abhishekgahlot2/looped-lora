"""IFBench grader. It runs the official allenai/IFBench checkers (pinned commit) in a Modal container without network.
It reports prompt-level strict and loose accuracy on the final reply, after </think>. Truncated replies count as
wrong.
  modal run -e main grade_ifbench.py --test data/r3_tests/ifbench.jsonl --records a.records.json[,b.records.json...]"""
import modal

IFBENCH_COMMIT = "488918665d53f867fa908a293769ec6e71e74aec"  # main on 2026-11-13
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         # versions from IFBench's own uv.lock at that commit
         .pip_install("absl-py==2.3.1", "langdetect==1.0.9", "nltk==3.9.2", "immutabledict==4.2.2", "emoji==2.15.0", "syllapy==0.8.0")
         .run_commands(f"git clone https://github.com/allenai/IFBench.git /ifbench && cd /ifbench && git checkout {IFBENCH_COMMIT}",
                       "cd /ifbench && python -c 'import ifbench, evaluation_lib'"))  # import downloads the nltk data
app = modal.App("r3-grade-ifbench", image=image)


@app.function(block_network=True, timeout=24 * 3600, cpu=2)
def check(row: dict, response: str) -> dict:
    import os
    import subprocess
    import sys
    sys.path.insert(0, "/ifbench")
    os.chdir("/ifbench")
    import evaluation_lib as ev
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == IFBENCH_COMMIT, head
    inp = ev.InputExample(key=row["key"], instruction_id_list=list(row["instruction_id_list"]), prompt=row["prompt"],
                          kwargs=[dict(k) for k in row["kwargs"]])
    out = {"strict": False, "loose": False, "err": ""}
    for mode, fn in (("strict", ev.test_instruction_following_strict), ("loose", ev.test_instruction_following_loose)):
        try:  # run_eval.py order on the same input: strict first (it drops the None kwargs in place), then loose
            out[mode] = bool(fn(inp, {inp.prompt: response}).follow_all_instructions)
        except Exception as e:  # noqa: BLE001  run_eval.py would crash; we count it incorrect and report it
            out["err"] += f"{mode}: {e!r}"[:300]
    return out


@app.local_entrypoint()
def main(test: str, records: str):
    from common import acc, final_text, load, write

    tests, runs = load(test, records)
    for path, recs in runs:
        live = [r for r in recs if not r["truncated"]]
        # one call per reply: block_network containers cannot fetch Modal input blobs (args over 2 MiB)
        res = iter(list(check.map([tests[r["id"]] for r in live], [final_text(r["text"]) for r in live])))
        items = []
        for r in recs:
            v = {"strict": False, "loose": False, "err": ""} if r["truncated"] else next(res)
            items.append({"id": r["id"], "truncated": r["truncated"], "correct_strict": int(v["strict"]), "correct_loose": int(v["loose"]),
                          "err": v["err"]})
        write("ifbench", test, path, tests, items, ifbench_commit=IFBENCH_COMMIT, n_checker_errors=sum(bool(i["err"]) for i in items),
              **acc(items, "correct_strict"), **acc(items, "correct_loose"))
