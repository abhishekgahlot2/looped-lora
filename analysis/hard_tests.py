"""Recompute the hard-test numbers of the paper (Sections 4.6 and 5, Tables 4-5, and Appendices I, J, M and V of the extended version) from the grade files in
results/hard_tests/. Prints per-test accuracies, loop - all-layer and loop - untouched differences, per-seed differences,
problem-level win/loss counts with sign tests, two-level bootstrap intervals (seeds and problems), grader agreement, cut-off
counts and the same-checkpoint engine bridges.

Point estimates, counts and sign tests match the paper exactly. The paper's bootstrap intervals came from a separate run
of the same two-level method (20,000 resamples); this script's intervals agree with them to within about 0.3 points.
  python analysis/hard_tests.py [--reps 20000]
"""
import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results" / "hard_tests"
RUNS = {"untouched": ["untouched_s4"], "all_layer": ["all_layer_s4", "all_layer_s5"], "loop": ["loop_s4", "loop_s5"]}
ENGINE_9B = {"aime": "first_engine", "gpqa": "first_engine", "hmmt": "fast_engine", "ifbench": "fast_engine", "lcb": "fast_engine"}
TESTS_9B = list(ENGINE_9B)
TESTS_27B = ["aime", "gpqa", "hmmt", "lcb", "ifbench"]  # IFBench at 27B is excluded from the paper's pools


def item_scores(bits: list[dict], key: str) -> dict[str, float]:
    """Mean correctness per problem (AIME and HMMT have four samples per problem)."""
    d = defaultdict(list)
    for r in bits:
        d[r["id"]].append(int(r[key]))
    return {k: sum(v) / len(v) for k, v in d.items()}


def load_9b(grader: str, run: str, test: str, engine: str | None = None) -> list[dict]:
    eng = engine or ENGINE_9B[test]
    d = json.loads((ROOT / "9b" / eng / grader / f"{run}__{test}.json").read_text())
    return d["record_bits"] if grader == "primary" else d["items"]


def key_for(test: str) -> str:
    return "correct_strict" if test == "ifbench" else "correct"


def binom_p(w: int, l: int) -> float:
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def analyse(data: dict, tests: list[str], label: str, reps: int) -> None:
    acc = lambda run, t: 100 * statistics.fmean(data[(run, t)].values())
    arm = lambda a, t: statistics.fmean(acc(r, t) for r in RUNS[a])
    print(f"\n== {label}")
    for t in tests:
        u, al, lo = (arm(a, t) for a in RUNS)
        print(f"{t:8} untouched {u:6.2f}  all-layer {al:6.2f}  loop {lo:6.2f}  loop-all {lo - al:+.2f}  loop-unt {lo - u:+.2f}  all-unt {al - u:+.2f}")
    mac = {a: statistics.fmean(arm(a, t) for t in tests) for a in RUNS}
    print(f"average  untouched {mac['untouched']:.2f}  all-layer {mac['all_layer']:.2f}  loop {mac['loop']:.2f}  "
          f"loop-all {mac['loop'] - mac['all_layer']:+.2f}  loop-unt {mac['loop'] - mac['untouched']:+.2f}")
    for s in (4, 5):
        al = statistics.fmean(acc(f"all_layer_s{s}", t) for t in tests)
        lo = statistics.fmean(acc(f"loop_s{s}", t) for t in tests)
        print(f"  seed {s}: loop - all-layer {lo - al:+.2f}")

    def wl(a: str, c: str) -> tuple[int, int, float]:
        w = l = 0
        for t in tests:
            for i in data[(RUNS[a][0], t)]:
                x = statistics.fmean(data[(r, t)][i] for r in RUNS[a])
                y = statistics.fmean(data[(r, t)][i] for r in RUNS[c])
                w += x > y
                l += x < y
        return w, l, round(binom_p(w, l), 3)

    def boot(a: str, c: str, two: bool) -> tuple[float, float]:
        rng = random.Random(2026)
        ids = {t: list(data[(RUNS[a][0], t)]) for t in tests}
        out = []
        for _ in range(reps):
            sa, sc = RUNS[a], RUNS[c]
            if two:  # resample the paired seeds, then problems within each test
                pick = [rng.randrange(2) for _ in range(2)]
                sa = [RUNS[a][p % len(RUNS[a])] for p in pick]
                sc = [RUNS[c][p % len(RUNS[c])] for p in pick]
            diffs = []
            for t in tests:
                samp = [ids[t][rng.randrange(len(ids[t]))] for _ in ids[t]]
                diffs.append(statistics.fmean(statistics.fmean(data[(r, t)][i] for r in sa) - statistics.fmean(data[(r, t)][i] for r in sc) for i in samp))
            out.append(100 * statistics.fmean(diffs))
        out.sort()
        return round(out[int(0.025 * reps)], 2), round(out[int(0.975 * reps) - 1], 2)

    for a, c in (("loop", "all_layer"), ("loop", "untouched"), ("all_layer", "untouched")):
        print(f"  {a} - {c}: wins/losses/sign p {wl(a, c)}  item interval {boot(a, c, False)}  two-level interval {boot(a, c, True)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    reps = ap.parse_args().reps
    for grader in ("primary", "second"):
        data = {(r, t): item_scores(load_9b(grader, r, t), key_for(t)) for rs in RUNS.values() for r in rs for t in TESTS_9B}
        analyse(data, TESTS_9B, f"Qwen3.5-9B, {grader} grader", reps)
    print("\n== 9B grader agreement and cut-offs (primary / second)")
    for t in TESTS_9B:
        for rs in RUNS.values():
            for r in rs:
                a, b = load_9b("primary", r, t), load_9b("second", r, t)
                assert [x["id"] for x in a] == [x["id"] for x in b]
                k = key_for(t)
                print(f"{t:8} {r:13} {sum(int(x[k]) for x in a):4} / {sum(int(x[k]) for x in b):4}  differ {sum(int(x[k]) != int(y[k]) for x, y in zip(a, b)):3}"
                      f"  cut off {sum(int(bool(x['truncated'])) for x in a)}/{len(a)}")
    print("\n== Same checkpoint on both engines (primary / second grader)")
    for t, r in (("aime", "untouched_s4"), ("hmmt", "untouched_s4"), ("hmmt", "all_layer_s4"), ("hmmt", "loop_s5")):
        cnt = lambda g, e: sum(int(x["correct"]) for x in load_9b(g, r, t, e))
        print(f"{t:5} {r:13} first {cnt('primary', 'first_engine')} / {cnt('second', 'first_engine')}  fast {cnt('primary', 'fast_engine')} / {cnt('second', 'fast_engine')}")
    data27 = {}
    for rs in RUNS.values():
        for r in rs:
            for t in TESTS_27B:
                d = json.loads((ROOT / "27b" / "primary" / f"{r}__{t}.json").read_text())
                data27[(r, t)] = item_scores(d["record_bits"], "correct")
    analyse(data27, ["aime", "gpqa"], "Qwen3.8-27B, AIME and GPQA (under 1% cut off)", reps)
    analyse(data27, ["aime", "gpqa", "hmmt", "lcb"], "Qwen3.8-27B, four scored tests", reps)


if __name__ == "__main__":
    main()
