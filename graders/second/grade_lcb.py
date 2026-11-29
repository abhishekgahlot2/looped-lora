"""LiveCodeBench v6 grader. The official lcb_runner evaluation (pinned commit) runs every public and private test of
each problem in Modal CPU containers without network. The code is the last ```python block of the final reply, after
</think>. Without one, LiveCodeBench's own rule applies. A solution passes only if every test passes within the
official time limits. Truncated replies and replies without code count as wrong.
  modal run -e main grade_lcb.py --test data/r3_tests/lcb_v6.jsonl --records a.records.json[,b.records.json...]"""
import re

import modal

LCB_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"  # main on 2025-07-15
TIMEOUT_S = 6  # lcb_runner/runner/parser.py --timeout default
WORKERS = 4  # solutions of one problem graded at once, one CPU each
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")  # LCB README: python 3.11
         # numpy/pandas/tqdm are imported by lcb_runner; scipy/networkx/sympy are in LCB's uv.lock, so solutions may use them there too
         .pip_install("numpy==2.2.5", "pandas==2.2.3", "tqdm==4.67.1", "scipy==1.15.2", "networkx==3.4.2", "sympy==1.13.1")
         .run_commands(f"git clone https://github.com/LiveCodeBench/LiveCodeBench.git /lcb && cd /lcb && git checkout {LCB_COMMIT}"))
app = modal.App("r3-grade-lcb", image=image)


@app.function(block_network=True, cpu=WORKERS, memory=16384, timeout=24 * 3600, max_containers=500)
def grade_problem(job_file: str) -> list[dict]:
    import base64
    import json
    import pickle
    import subprocess
    import sys
    import zlib
    job = json.loads(open(f"/jobs/{job_file}").read())
    row, codes = job["row"], job["codes"]
    sys.path.insert(0, "/lcb")
    import numpy as np
    from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations
    head = subprocess.run(["git", "-C", "/lcb", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == LCB_COMMIT, head
    # as lcb_runner/benchmarks/code_generation.py CodeGenerationProblem.__post_init__ + get_evaluation_sample
    public = json.loads(row["public_test_cases"])
    try:
        private = json.loads(row["private_test_cases"])
    except Exception:  # noqa: BLE001
        private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(row["private_test_cases"].encode("utf-8")))))
    tests = public + private
    sample = {"input_output": json.dumps({"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                                          "fn_name": json.loads(row["metadata"]).get("func_name", None)})}
    results, metadata = evaluate_generations([sample] * len(codes), [[c] for c in codes], debug=False,
                                             num_process_evaluate=WORKERS, timeout=TIMEOUT_S)
    out = []
    for i in range(len(codes)):
        res, meta = results[i][0], metadata[i][0]
        out.append({"pass": bool(np.all(np.array(res) > 0)),  # pass_k_utils.compute_metrics_from_results
                    "n_tests": len(tests), "n_run": len(res), "error_message": str(meta.get("error_message", ""))[:300]})
    return out


def extract_code(text: str) -> str:
    blocks = re.findall(r"```[ \t]*(?:python3?|py)[ \t]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    lines = text.split("\n")  # lcb_runner/utils/extraction_utils.py extract_code, generic-chat branch
    idx = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[idx[-2] + 1: idx[-1]]) if len(idx) >= 2 else ""


@app.local_entrypoint()
def main(test: str, records: str):
    import io
    import json
    import time

    from common import acc, final_text, load, write

    t0 = time.time()
    tests, runs = load(test, records)
    jobs: dict[str, list[tuple[int, int, str]]] = {}  # problem id -> [(run index, record index, code)]
    for ri, (_, recs) in enumerate(runs):
        for k, r in enumerate(recs):
            if not r["truncated"] and (code := extract_code(final_text(r["text"]))).strip():
                jobs.setdefault(r["id"], []).append((ri, k, code))
    pids = list(jobs)
    print(f"grading {sum(map(len, jobs.values()))} solutions over {len(pids)} problems", flush=True)
    verdict = {}
    with modal.Volume.ephemeral() as vol:
        with vol.batch_upload() as up:
            for n, p in enumerate(pids):
                up.put_file(io.BytesIO(json.dumps({"row": tests[p], "codes": [c for *_, c in jobs[p]]}).encode()), f"/{n}.json")
        print(f"uploaded jobs at {time.time() - t0:.0f} s", flush=True)
        fn = grade_problem.with_options(volumes={"/jobs": vol})
        for pid, res in zip(pids, list(fn.map([f"{n}.json" for n in range(len(pids))], return_exceptions=True))):
            for j, (ri, k, _) in enumerate(jobs[pid]):
                verdict[ri, k] = {"pass": False, "error_message": f"GRADER ERROR {res!r}"[:300]} if isinstance(res, BaseException) else res[j]
    for ri, (path, recs) in enumerate(runs):
        items = []
        for k, r in enumerate(recs):
            v = verdict.get((ri, k))
            items.append({"id": r["id"], "truncated": r["truncated"], "has_code": v is not None, "correct": int(bool(v and v["pass"])),
                          "error_message": v["error_message"] if v else "", "n_tests": v.get("n_tests") if v else None,
                          "n_run": v.get("n_run") if v else None})
        by_diff = {}
        for it in items:
            by_diff.setdefault(tests[it["id"]]["difficulty"], []).append(it["correct"])
        write("lcb", test, path, tests, items, lcb_commit=LCB_COMMIT, timeout_s=TIMEOUT_S,
              n_no_code=sum(not i["has_code"] and not i["truncated"] for i in items),
              n_grader_errors=sum(i["error_message"].startswith("GRADER ERROR") for i in items),
              accuracy_by_difficulty={d: round(sum(v) / len(v), 6) for d, v in sorted(by_diff.items())},
              wall_s=round(time.time() - t0, 1), **acc(items))
