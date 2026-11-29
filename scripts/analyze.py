#!/usr/bin/env python3
"""Recompute the paper's tables and figure data from per-item results (default: results/ of this repository).

  python scripts/analyze.py                      every table below
  python scripts/analyze.py --table main         one of: arms, main, variants, passes, vote, text, picks,
                                                 runs, validity, seeds, transfer, competition, factorial

Accuracies are means over seeds in %; differences are in points, paired by seed and item, with two-level z 2.5 intervals
(100,000 draws, rng 17) and the number of seeds with a positive difference; * marks an established difference. Benchmark items
sharing an 8-gram with the experiment's training pool (configs/benchmarks.json "exclude") are left out, and on HARP only the clean
items of the competition experiment's families.json are compared.
"""
import argparse
import functools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from looped_lora import stats as S
from looped_lora.config import load_experiment

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"qwen3.5-0.8b": "Qwen3.5 0.8B", "qwen3.5-4b": "Qwen3.5 4B", "qwen3.5-9b": "Qwen3.5 9B", "granite-4.2-8b": "Granite 4.2 8B"}
MAIN = {"qwen3.5-0.8b": ("twin8", "loop8", "all_layer"), "qwen3.5-4b": ("twin8", "loop8", "all_layer"),
        "qwen3.5-9b": ("twin8", "loop8", "all_layer"), "granite-4.2-8b": ("twin10", "loop10", "all_layer")}  # (twin, loop, all-layer)
COMPETITION = "qwen3.5-9b-competition"  # the three 9B arms trained on competition problems, tested on HARP (test) and MATH-500
NAMES = MODELS | {COMPETITION: "Qwen3.5 9B, competition data"}
BENCH = json.loads((ROOT / "configs" / "benchmarks.json").read_text())
BENCH_NAMES = {"math500_scalar": "MATH-500", "aime2526": "AIME 2025-26", "gpqa_diamond": "GPQA Diamond", "mmlupro": "MMLU-Pro",
               "gsm8k_platinum": "GSM8K-Platinum"}


class Results:
    def __init__(self, root: Path):
        self.root = root
        self.family = json.loads((root / "families.json").read_text())  # the sealed test set
        self.exp = {e: load_experiment(ROOT / "configs" / f"{e}.json") for e in NAMES}
        self.k = {e: {a: arm.passes for a, arm in x.arms.items()} for e, x in self.exp.items()}

    @functools.cache
    def items(self, exp: str, tag: str) -> dict[str, str]:
        """{item id: family} of the items compared on `tag`: a benchmark's items minus those sharing an 8-gram with the experiment's
        training pool (each item its own family); else the experiment's families.json (HARP's clean items) or the sealed test set's."""
        if tag in BENCH["files"]:
            drop = set(BENCH["exclude"].get(self.exp[exp].data["train"], ()))
            ids = json.loads(min((self.root / exp).rglob(f"{tag}_p[1-4].json")).read_text())
            return {i: i for i in ids if i not in drop}
        own = self.root / exp / "families.json"
        return json.loads(own.read_text()) if own.exists() else self.family

    def seeds(self, exp: str, arm: str, tag: str = "test", k: int = 1) -> list[int]:
        """Seeds of `arm` scored on `tag` at `k` passes."""
        return sorted(int(p.parent.name[1:]) for p in (self.root / exp / arm).glob(f"s*/{tag}_p{k}.json"))

    @functools.cache
    def run(self, exp: str, arm: str, seed: int) -> dict:
        return json.loads((self.root / exp / arm / f"s{seed}" / "run.json").read_text())

    @functools.cache
    def correct(self, exp: str, arm: str, seed: int, k: int, tag: str = "test") -> dict[str, int]:
        return json.loads((self.root / exp / arm / f"s{seed}" / f"{tag}_p{k}.json").read_text())

    def acc(self, exp: str, arm: str, k: int, seeds: tuple[int, ...] | None = None, tag: str = "test") -> float:
        items = self.items(exp, tag)
        c = [self.correct(exp, arm, s, k, tag) for s in seeds or self.seeds(exp, arm, tag, k)]
        return 100 * float(np.mean([np.mean([x[i] for i in items]) for x in c]))

    @functools.cache
    def counts(self, exp: str, arm: str, seed: int, k: int, tag: str = "test") -> dict[str, int]:
        """n, invalid and truncated replies among the compared items: from <tag>_p<k>.flags.json where a comparison leaves scored
        items out (benchmark overlap hits, HARP's excluded items), else the run's counts (every scored item is compared)."""
        f = self.root / exp / arm / f"s{seed}" / f"{tag}_p{k}.flags.json"
        if not f.exists():
            return self.run(exp, arm, seed)[tag][str(k)]
        items, flags = self.items(exp, tag), json.loads(f.read_text())
        return {"n": len(items), **{x: sum(i in items for i in flags[x]) for x in ("invalid", "truncated")}}

    def untouched(self, exp: str, tag: str) -> tuple[float, bool] | None:
        """The untouched model's accuracy on the compared items and whether a receipt covers its file; None if it was not scored."""
        d = self.root / exp / "untouched"
        if not (d / f"{tag}_p1.json").exists():
            return None
        x = json.loads((d / f"{tag}_p1.json").read_text())
        return 100 * float(np.mean([x[i] for i in self.items(exp, tag)])), tag not in json.loads((d / "run.json").read_text()).get(
            "no_receipt", [])

    def common(self, exp: str, a: str, ka: int, b: str, kb: int, tag_a: str = "test", tag_b: str = "test") -> tuple[int, ...]:
        return tuple(s for s in self.seeds(exp, a, tag_a, ka) if s in self.seeds(exp, b, tag_b, kb))

    @functools.cache
    def contrast(self, exp: str, a: str, ka: int, b: str, kb: int, tag_a: str = "test", tag_b: str = "test",
                 seeds: tuple[int, ...] | None = None) -> dict:
        """a@ka - b@kb on the items of tag_a, paired over `seeds` (default: every seed scored for both)."""
        seeds = seeds or self.common(exp, a, ka, b, kb, tag_a, tag_b)
        D, n_f = S.family_diffs([self.correct(exp, a, s, ka, tag_a) for s in seeds], [self.correct(exp, b, s, kb, tag_b) for s in seeds],
                                self.items(exp, tag_a))
        return S.summarize(D, n_f) | {"seeds": seeds, "D": D, "n_f": n_f}


def diff(s: dict) -> str:
    r, n = s["raw"], len(s["per_seed"])
    return f"{'*' if S.established(s) else ''}{r['mean']:+.2f} ({r['lb']:+.2f}, {r['ub']:+.2f}) {s['seeds_positive']}/{n}"


def three(s: dict, better: str, worse: str) -> str:
    """Three-way label: interval and every seed above zero, below zero, or neither."""
    return better if S.RULES["a_better"](s) else worse if S.RULES["b_better"](s) else "NO DIFFERENCE SHOWN"


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def rank_of(a) -> str:
    return str(a.rank) if isinstance(a.rank, int) else ", ".join(f"{r} on {n} layers" for r, n in Counter(a.rank).most_common())


def t_arms(R: Results) -> str:
    rows = []
    for f in sorted((ROOT / "configs").glob("*.json")):
        if f.stem == "benchmarks":
            continue
        e = load_experiment(f)
        for name, a in e.arms.items():
            rows.append([e.name, name, a.kind + (f" ({a.gate})" if a.gate else ""), f"[{a.site}, {a.site + a.block})", rank_of(a),
                         f"{a.expected_trainable:,}", a.passes, ",".join(map(str, a.seeds))])
    return table(["experiment", "arm", "kind", "layers", "rank", "trainable", "passes", "seeds"], rows)


def t_main(R: Results) -> str:
    rows = []
    for e, (tw, lp, al) in MAIN.items():
        k = R.k[e][lp]
        lt, la = R.contrast(e, lp, k, tw, 1), R.contrast(e, lp, k, al, 1)
        rows.append([MODELS[e], len(lt["seeds"]), f"{R.acc(e, tw, 1):.2f}", f"{R.acc(e, lp, k):.2f} ({k})", f"{R.acc(e, al, 1):.2f}",
                     diff(lt), diff(la)])
    return table(["Model", "Seeds", "Twin", "Loop (passes)", "All-layer", "Loop - twin", "Loop - all-layer"], rows)


def t_variants(R: Results) -> str:
    e, k = "qwen3.5-4b", R.k["qwen3.5-4b"]
    spec = [("Loop, fixed re-injection", "loop8", "all_layer", 1, "all-layer adapter"),
            ("Loop, per-channel write gate", "loop8_gate_channel", "loop8", None, "plain loop"),
            ("Loop, per-token write gate", "loop8_gate_token", "loop8", None, "plain loop"),
            ("Loop, per-token gate with re-injection", "loop8_gate_token_ri", "loop8", None, "plain loop"),
            ("UpLoop recipe, rank 8 on all layers", "layerwise", "all_layer_r8", 1, "same adapter, one pass"),
            ("All-layer adapter, rank 8", "all_layer_r8", "all_layer", 1, "all-layer adapter, rank 2")]
    rows = []
    for label, a, b, kb, other in spec:
        ka = k[a]
        kb = kb or ka  # gated loops are compared with the plain loop at equal passes
        rows.append([label, f"{R.acc(e, a, ka):.2f}", f"{other} ({R.acc(e, b, kb):.2f})", diff(R.contrast(e, a, ka, b, kb))])
    return table(["Arm", "Accuracy", "Compared with", "Difference (interval) seeds"], rows)


def t_passes(R: Results) -> str:
    rows = [[MODELS[e], lp, *(f"{R.acc(e, lp, v):.2f}" for v in (1, 2, 3, 4)), f"{R.acc(e, tw, 1):.2f}", f"{R.acc(e, al, 1):.2f}"]
            for e, (tw, lp, al) in MAIN.items() if e != "qwen3.5-0.8b"]  # the figure shows 4B, 9B and Granite
    return table(["Model", "loop", "1 pass", "2", "3", "4", "twin", "all-layer"], rows)


def t_vote(R: Results) -> str:
    e = "qwen3.5-9b"
    k = R.k[e]["loop8"]
    return table(["", "value"], [["twin greedy", f"{R.acc(e, 'twin8', 1):.2f}"],
                                 ["twin majority vote", f"{R.acc(e, 'twin8', 1, tag='vote'):.2f}"],
                                 ["vote - twin", diff(R.contrast(e, "twin8", 1, "twin8", 1, tag_a="vote"))],
                                 [f"loop@{k} - vote", diff(R.contrast(e, "loop8", k, "twin8", 1, tag_b="vote"))]])


def t_text(R: Results) -> str:
    rows = []
    for e, (tw, lp, al) in MAIN.items():
        rows.append([MODELS[e], f"loop@2 - {tw}", diff(R.contrast(e, lp, 2, tw, 1))])
        rows.append([MODELS[e], f"loop@1 vs {tw}", f"{R.acc(e, lp, 1):.2f} vs {R.acc(e, tw, 1):.2f}"])
        if (R.root / e / "loop4").exists():
            rows.append([MODELS[e], f"loop4@{R.k[e]['loop4']} - twin4", diff(R.contrast(e, "loop4", R.k[e]["loop4"], "twin4", 1))])
        rows.append([MODELS[e], f"{tw} - all_layer", diff(R.contrast(e, tw, 1, al, 1))])
    e, k = "qwen3.5-4b", R.k["qwen3.5-4b"]
    for a, ka, b, kb in (("layerwise", k["layerwise"], "all_layer", 1), ("layerwise", k["layerwise"], "loop8", 4),
                         ("layerwise", 1, "all_layer_r8", 1), ("layerwise", 2, "all_layer_r8", 1)):
        rows.append([MODELS[e], f"{a}@{ka} - {b}@{kb}", diff(R.contrast(e, a, ka, b, kb))])
    for a in ("layerwise", "loop8_gate_token_ri"):
        rows.append([MODELS[e], f"{a} pass curve", " / ".join(f"{R.acc(e, a, v):.2f}" for v in (1, 2, 3, 4))])
    return table(["Model", "quantity", "value"], rows)


PICKS = {  # pick file -> (experiment, looped arms whose dev answers were pooled for the pass count)
    "pick_rc22_08.json": ("qwen3.5-0.8b", ("loop4", "loop8")), "pick_rc22_4.json": ("qwen3.5-4b", ("loop4", "loop8")),
    "pick_rc21.json": ("qwen3.5-9b", ("loop8",)), "pick_rc23_c.json": ("qwen3.5-4b", ("loop8_gate_channel",)),
    "pick_rc23_t.json": ("qwen3.5-4b", ("loop8_gate_token",)), "pick_rc23_r.json": ("qwen3.5-4b", ("loop8_gate_token_ri",)),
    "pick_rc25_w.json": ("qwen3.5-4b", ("layerwise",)), "pick_rc26.json": ("granite-4.2-8b", ("loop10",)),
    "pick_rc29.json": (COMPETITION, ("loop8",)),
}


def stored(R: Results, name: str) -> dict:
    return json.loads((R.root / "pass_picks" / name).read_text())


def pooled_dev(R: Results, exp: str, arms: tuple[str, ...]) -> tuple[dict[int, int], int]:
    """Dev answers correct at 1-4 passes, pooled over the arms' seeds, and the number of dev answers."""
    runs = [R.run(exp, a, s) for a in arms for s in R.seeds(exp, a)]
    return {v: sum(r["dev"][str(v)]["correct"] for r in runs) for v in (1, 2, 3, 4)}, sum(r["dev"]["1"]["n"] for r in runs)


def t_picks(R: Results) -> str:
    rows = []
    for f, (e, arms) in PICKS.items():
        dev, n = pooled_dev(R, e, arms)
        each = ", ".join(f"{a} {S.pick_passes(pooled_dev(R, e, (a,))[0])}" for a in arms)  # per looped arm and size
        rows.append([NAMES[e], ", ".join(arms), " / ".join(f"{100 * c / n:.2f}" for c in dev.values()), S.pick_passes(dev), each,
                     stored(R, f)["k"], R.k[e][arms[-1]]])
    return table(["Model", "pooled arms", "dev accuracy at 1 / 2 / 3 / 4 passes", "pick", "each arm alone", "stored pick",
                  "passes used"], rows)


def judged(R: Results, exp: str, cells: list[tuple[str, int]], label: str, tag: str = "test") -> str:
    """Comparison label with validity flags: invalid > 5% in a compared cell -> INVALID; truncated > 0.5% -> flagged."""
    bad, trunc = S.over_limits({f"{a}@{k}/s{s}": R.counts(exp, a, s, k, tag) for a, k in cells for s in R.seeds(exp, a, tag, k)})
    return ("INVALID" if bad else label) + (" (over 0.5% truncated)" if trunc else "")


def max_rates(R: Results, exp: str, arm: str, k: int, tag: str, seeds: list[int] | None = None) -> tuple[float, float]:
    """The largest invalid and truncated percentages over seeds (default: every scored seed), among the compared items."""
    c = [R.counts(exp, arm, s, k, tag) for s in seeds or R.seeds(exp, arm, tag, k)]
    return max(100 * x["invalid"] / x["n"] for x in c), max(100 * x["truncated"] / x["n"] for x in c)


def limits(R: Results, exp: str, tag: str, cells: list[tuple[str, int, list[int]]]) -> tuple[bool, bool]:
    """(FORMAT-LIMITED, final) of compared cells [(arm, passes, seeds)]: invalid > 5% in any of them, truncation > 0.5% in none."""
    bad, cut = S.over_limits({f"{a}@{v}/s{s}": R.counts(exp, a, s, v, tag) for a, v, ss in cells for s in ss})
    return bool(bad), not cut


def bench_cell(R: Results, e: str, b: str, al_seeds: tuple[int, ...] | None = None) -> dict:
    """One model and benchmark: accuracies, validity, and loop - twin / loop - all-layer at the chosen passes (the 9B loop at 4
    passes too, descriptive). Validity flags over the twin, loop and all-layer cells: invalid > 5% in a compared cell is
    FORMAT-LIMITED; truncated > 0.5% is flagged. al_seeds: the all-layer seeds compared, default every scored seed."""
    tw, lp, al = MAIN[e]
    k = R.k[e][lp]
    seeds = {(tw, 1): R.seeds(e, tw, b), (lp, k): R.seeds(e, lp, b, k)}
    if k != 4:
        seeds[(lp, 4)] = R.seeds(e, lp, b, 4)
    if al_seeds is None:
        al_seeds = tuple(R.seeds(e, al, b))
    if al_seeds:
        seeds[(al, 1)] = list(al_seeds)
    compared = [(a, v, seeds[(a, v)]) for a, v in seeds if v == 1 or v == k]
    c = {"items": len(R.items(e, b)), "acc": {f"{a}@{v}": R.acc(e, a, v, tuple(ss), b) for (a, v), ss in seeds.items()},
         "validity": {f"{a}@{v}": max_rates(R, e, a, v, b, ss) for (a, v), ss in seeds.items()},
         "loop_minus_twin": R.contrast(e, lp, k, tw, 1, b, b), "descriptive": BENCH["files"][b]["descriptive"],
         "untouched": R.untouched(e, b)}
    c["format_limited"], c["final"] = limits(R, e, b, compared)
    if k != 4:
        c["loop4_minus_twin"] = R.contrast(e, lp, 4, tw, 1, b, b)
    if al_seeds:
        c["loop_minus_all_layer"] = R.contrast(e, lp, k, al, 1, b, b, al_seeds)
    return c


def flags(c: dict) -> str:
    notes = [n for n, on in (("descriptive", c["descriptive"]), ("FORMAT-LIMITED", c["format_limited"]), ("over 0.5% truncated", not c["final"]))
             if on]
    return f" ({', '.join(notes)})" if notes else ""


def t_transfer(R: Results) -> str:
    rows, extra = [], []
    for e in MODELS:
        tw, lp, al = MAIN[e]
        k = R.k[e][lp]
        for b in BENCH["files"]:
            c = bench_cell(R, e, b)
            la, u = c.get("loop_minus_all_layer"), c["untouched"]
            rows.append([MODELS[e], BENCH_NAMES[b] + flags(c), c["items"], f"{c['acc'][f'{tw}@1']:.2f}",
                         f"{c['acc'][f'{lp}@{k}']:.2f} ({k})", f"{c['acc'][f'{al}@1']:.2f}" if la else "--",
                         f"{diff(c['loop_minus_twin'])} {three(c['loop_minus_twin'], 'LOOP BETTER', 'OTHER BETTER')}",
                         f"{diff(la)} {three(la, 'LOOP BETTER', 'OTHER BETTER')}" if la else "--",
                         "not scored" if u is None else f"{u[0]:.2f}{'' if u[1] else ' (no receipt)'}",
                         " / ".join(f"{a} {v[0]:.2f} / {v[1]:.2f}" for a, v in c["validity"].items())])
            if "loop4_minus_twin" in c:
                extra.append([MODELS[e], BENCH_NAMES[b], f"{c['acc'][f'{lp}@4']:.2f}", diff(c["loop4_minus_twin"])])
    head = ["Model", "Benchmark", "Items", "Twin", "Loop (passes)", "All-layer", "Loop - twin", "Loop - all-layer", "Untouched",
            "invalid / truncated %, largest over seeds"]
    return "\n\n".join([
        "Table 8 (all-layer: every scored seed; flags over the twin, loop and all-layer cells):", table(head, rows),
        "The loop at 4 passes (descriptive):", table(["Model", "Benchmark", "Loop@4", "Loop@4 - twin"], extra)])


def t_competition(R: Results) -> str:
    e, tw, lp, al = COMPETITION, "twin8", "loop8", "all_layer"
    k = R.k[e][lp]
    rows = []
    for tag, name in (("test", "HARP"), ("math500_scalar", "MATH-500")):
        items = R.items(e, tag)
        rows.append([name, "items / families", f"{len(items):,} / {len(set(items.values())):,}"])
        for a, v in [(tw, 1), (al, 1)] + [(lp, x) for x in (1, 2, 3, 4) if R.seeds(e, lp, tag, x)]:
            per = " / ".join(f"{R.acc(e, a, v, (s,), tag):.2f}" for s in R.seeds(e, a, tag, v))
            rows.append([name, f"{a}@{v} accuracy (per seed)", f"{R.acc(e, a, v, tag=tag):.2f} ({per})"])
        for b in (tw, al):
            s = R.contrast(e, lp, k, b, 1, tag, tag)
            rows.append([name, f"{lp}@{k} - {b}", f"{diff(s)}; per seed {', '.join(f'{x:+.2f}' for x in s['raw']['per_seed'])}; "
                         + judged(R, e, [(lp, k), (tw, 1), (al, 1)], three(s, "LOOP BETTER", "OTHER BETTER"), tag)])
    return table(["Test", "quantity", "value"], rows)


def factorial(R: Results, e: str) -> dict:
    """One model: the twin's adapter run in its loop's structure (<twin>_as_loop, passes 1-4) against the twin at one pass (A)
    and the loop-trained adapter at the chosen passes k (B); at 9B, A again against the twin's batch-256 replies. Cells with
    invalid > 5% or truncated > 0.5% replies are flagged."""
    tw, lp, _ = MAIN[e]
    tl, k = f"{tw}_as_loop", R.k[e][lp]
    cells = [(tw, 1), *((tl, v) for v in (1, 2, 3, 4)), (lp, k)]
    c = {"k": k, "acc": {f"{a}@{v}": R.acc(e, a, v) for a, v in cells},
         "validity": {f"{a}@{v}": max_rates(R, e, a, v, "test") for a, v in cells},
         "A": R.contrast(e, tl, k, tw, 1) | {}, "B": R.contrast(e, lp, k, tl, k) | {},
         "descriptive": {v: R.contrast(e, tl, v, tw, 1) for v in (2, 3, 4)}}
    c["A"]["label"] = three(c["A"], "LOOPING HELPS", "LOOPING HURTS")
    c["B"]["label"] = three(c["B"], "TRAINING IN THE LOOP HELPS", "TWIN-IN-LOOP BETTER")
    bad, cut = S.over_limits({f"{a}@{v}/s{s}": R.counts(e, a, s, v) for a, v in ((tw, 1), (tl, k), (lp, k)) for s in R.seeds(e, a, k=v)})
    c["flags"] = sorted({n.split("/")[0] for n in bad | cut})
    if (R.root / e / f"{tw}_bs256").exists():
        r = R.contrast(e, tl, k, f"{tw}_bs256", 1) | {}
        r["label"] = three(r, "LOOPING HELPS", "LOOPING HURTS")
        c["robustness"], c["robust"] = r, r["label"] == c["A"]["label"]
    return c


def t_factorial(R: Results) -> str:
    rows, notes = [], []
    for e, (tw, lp, _) in MAIN.items():
        c, tl = factorial(R, e), f"{tw}_as_loop"
        acc = {a: f"{x:.2f}" for a, x in c["acc"].items()}
        rows.append([f"{MODELS[e]} ({c['k']})", acc[f"{tw}@1"], " / ".join(acc[f"{tl}@{v}"] for v in (1, 2, 3, 4)), acc[f"{lp}@{c['k']}"],
                     f"{diff(c['A'])} {c['A']['label']}", f"{diff(c['B'])} {c['B']['label']}"])
        if "robustness" in c:
            r = c["robustness"]
            notes.append(f"{MODELS[e]}: A against the twin's batch-256 replies {diff(r)} {r['label']}; robust: {c['robust']}")
        for name in c["flags"]:
            notes.append(f"{MODELS[e]}: {name} over a validity limit, invalid {c['validity'][name][0]:.2f}% and truncated "
                         f"{c['validity'][name][1]:.2f}% in the worst seed")
    head = ["Model (k)", "Twin, 1 pass", "Twin's adapter looped, P = 1 / 2 / 3 / 4", "Loop-trained, k passes",
            "A: twin-in-loop@k - twin", "B: loop@k - twin-in-loop@k"]
    return table(head, rows) + "\n\n" + "\n".join(notes)


def t_validity(R: Results) -> str:
    def rate(e: str, a: str, k: int, key: str) -> str:
        x = [100 * R.run(e, a, s)["test"][str(k)][key] / R.run(e, a, s)["test"][str(k)]["n"] for s in R.seeds(e, a)]
        return f"{np.mean(x):.2f} / {max(x):.2f}"
    rows = []
    for e, (tw, lp, al) in MAIN.items():
        rows.append([MODELS[e], *(f"{rate(e, a, k, 'invalid')} (cut off {rate(e, a, k, 'truncated')})"
                                  for a, k in ((tw, 1), (lp, R.k[e][lp]), (al, 1)))])
    k = R.k["qwen3.5-4b"]
    for a in ("all_layer_r8", "layerwise", "loop8_gate_token_ri"):
        rows.append([f"Qwen3.5 4B {a}", rate("qwen3.5-4b", a, k[a], "invalid"), "", ""])
    return table(["Model", "Twin: invalid % mean / max", "Loop", "All-layer adapter"], rows)


def t_seeds(R: Results) -> str:
    rows = []
    for e, (tw, lp, al) in MAIN.items():
        for b in (tw, al):
            s = R.contrast(e, lp, R.k[e][lp], b, 1)
            lo, hi = S.seed_t(s["raw"]["per_seed"])
            loo = S.leave_one_out(s["D"], s["n_f"])
            excl = [str(seed) for seed, (lb, ub) in zip(s["seeds"], loo) if lb > 0 or ub < 0]
            only = S.disagreements([R.correct(e, lp, x, R.k[e][lp]) for x in s["seeds"]], [R.correct(e, b, x, 1) for x in s["seeds"]])
            rows.append([f"{b}, {MODELS[e]}", ", ".join(f"{x:+.2f}" for x in s["raw"]["per_seed"]),
                         f"{s['raw']['lb']:+.2f}, {s['raw']['ub']:+.2f}", f"{lo:+.2f}, {hi:+.2f}",
                         f"lower bounds {min(lb for lb, _ in loo):+.2f} to {max(lb for lb, _ in loo):+.2f}; excludes 0 without seed: "
                         f"{', '.join(excl) or 'none'} ({'; '.join(f'{lb:+.2f}, {ub:+.2f}' for lb, ub in loo)})",
                         f"{int(only[0] + 0.5)} / {int(only[1] + 0.5)}"])  # half up, as the paper (the 4-seed 9B all-layer 374.5 -> 375)
    head = ["Loop minus", "Per-seed differences", "Two-level", "Seed-only t", "Leave-one-out", "Right answers (loop only / other only)"]
    return table(head, rows)


TABLES = {"arms": t_arms, "main": t_main, "variants": t_variants, "passes": t_passes, "vote": t_vote, "text": t_text, "picks": t_picks,
          "validity": t_validity, "seeds": t_seeds, "transfer": t_transfer, "competition": t_competition,
          "factorial": t_factorial}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--table", choices=sorted(TABLES), action="append")
    args = ap.parse_args()
    R = Results(args.results)
    for name in args.table or TABLES:
        print(f"## {name}\n\n{TABLES[name](R)}\n", flush=True)


if __name__ == "__main__":
    main()
