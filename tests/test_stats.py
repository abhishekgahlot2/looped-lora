"""stats.py on the shipped per-item results reproduces the paper's tables and the stored pass counts.
Full-size bootstrap (100,000 draws, rng 17): this module takes several minutes."""
import importlib.util
import json

import numpy as np
import pytest

from conftest import ROOT
from looped_lora import stats as S

spec = importlib.util.spec_from_file_location("analyze", ROOT / "scripts" / "analyze.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
E8, E4, E9, EG, EC = "qwen3.5-0.8b", "qwen3.5-4b", "qwen3.5-9b", "granite-4.2-8b", A.COMPETITION


@pytest.fixture(scope="module")
def R():
    return A.Results(ROOT / "results")


def stored(name: str) -> dict:
    return json.loads((ROOT / "results" / "pass_picks" / name).read_text())


def plain(s: dict) -> str:
    return A.diff(s).lstrip("*")


TABLE2 = {  # (experiment, loop, passes, other): the paper's Table 2 cell
    (E8, "loop8", 4, "twin8"): "+1.17 (+0.16, +2.19) 3/3", (E8, "loop8", 4, "all_layer"): "+1.17 (+0.04, +2.30) 3/3",
    (E4, "loop8", 4, "twin8"): "+3.09 (+1.57, +4.61) 3/3", (E4, "loop8", 4, "all_layer"): "+0.40 (-0.98, +1.77) 2/3",
    (E9, "loop8", 3, "twin8"): "+2.30 (+1.28, +3.33) 8/8", (E9, "loop8", 3, "all_layer"): "+0.11 (-1.00, +1.23) 5/8",
    (EG, "loop10", 4, "twin10"): "+0.68 (-0.40, +1.75) 3/3", (EG, "loop10", 4, "all_layer"): "-1.00 (-2.50, +0.51) 0/3",
}
TABLE3 = {  # (arm, passes, other, passes): the paper's Table 3 difference
    ("loop8_gate_channel", 4, "loop8", 4): "-0.35 (-1.49, +0.79)", ("loop8_gate_token", 4, "loop8", 4): "-0.41 (-1.57, +0.75)",
    ("loop8_gate_token_ri", 4, "loop8", 4): "-0.06 (-1.32, +1.19)", ("layerwise", 3, "all_layer_r8", 1): "-1.39 (-2.81, +0.04)",
    ("all_layer_r8", 1, "all_layer", 1): "+1.20 (+0.17, +2.23)",
}
ACCURACY = {  # Tables 2 and 3, Figure 3, Appendix A: (experiment, arm, passes, seeds) -> accuracy
    (E8, "twin8", 1, None): 17.11, (E8, "loop8", 4, None): 18.29, (E8, "all_layer", 1, None): 17.11, (E4, "twin8", 1, None): 41.98,
    (E4, "loop8", 4, None): 45.07, (E4, "all_layer", 1, None): 44.68, (E9, "twin8", 1, None): 49.69, (E9, "loop8", 3, None): 51.99,
    (E9, "all_layer", 1, None): 51.88, (E9, "all_layer", 1, (4, 5, 6, 7)): 52.07, (EG, "twin10", 1, None): 37.77,
    (EG, "loop10", 4, None): 38.44, (EG, "all_layer", 1, None): 39.44, (E4, "loop8_gate_channel", 4, None): 44.73,
    (E4, "loop8_gate_token", 4, None): 44.66, (E4, "loop8_gate_token_ri", 4, None): 45.01, (E4, "layerwise", 3, None): 44.49,
    (E4, "all_layer_r8", 1, None): 45.88, (E4, "loop8", 1, None): 36.82, (E4, "loop8", 2, None): 43.35, (E4, "loop8", 3, None): 44.84,
    (E9, "loop8", 1, None): 42.70, (E9, "loop8", 2, None): 50.20, (EG, "loop10", 1, None): 33.28, (EG, "loop10", 2, None): 37.98,
    (EG, "loop10", 3, None): 38.50,
}


def test_paper_accuracies(R):
    for (e, arm, k, seeds), want in ACCURACY.items():
        assert round(R.acc(e, arm, k, seeds), 2) == want, (e, arm, k, seeds)


def test_table2_intervals(R):
    for (e, a, k, b), want in TABLE2.items():
        assert plain(R.contrast(e, a, k, b, 1)) == want, (e, a, b)


def test_table3_intervals(R):
    for (a, ka, b, kb), want in TABLE3.items():
        assert plain(R.contrast(E4, a, ka, b, kb)).rsplit(" ", 1)[0] == want, (a, b)


def test_pass_counts(R):
    for f, (e, arms) in A.PICKS.items():
        dev, n = A.pooled_dev(R, e, arms)
        pick = stored(f)
        assert S.pick_passes(dev) == pick["k"] and {str(v): c / n for v, c in dev.items()} == pick["dev_acc_pooled"], f
        if e != E9:  # 9B uses 3 passes, while its own dev data picks 4
            assert all(R.k[e][a] == pick["k"] for a in arms), f


def test_each_looped_arm_alone_picks_the_same_passes(R):
    """The stored pick files pool loop4 and loop8 within a size. Each arm's own dev data gives the stored pick and its pass
    count. The 9B loop is the exception: it uses 3 passes, while its dev data picks 4."""
    for f, (e, arms) in A.PICKS.items():
        for a in arms:
            pick = S.pick_passes(A.pooled_dev(R, e, (a,))[0])
            assert pick == stored(f)["k"], (f, a, pick)
            assert pick == R.k[e][a] or (e, a, pick, R.k[e][a]) == (E9, "loop8", 4, 3), (f, a, pick, R.k[e][a])


SEEDS_TABLE = {  # Appendix Table "per-seed results": per-seed differences, seed-only t, right answers (loop only / other only)
    (E8, "loop8", 4, "twin8"): ("+1.32, +0.83, +1.36", "+0.44, +1.91", "258 / 203"),
    (E4, "loop8", 4, "twin8"): ("+3.58, +2.20, +3.50", "+1.16, +5.02", "439 / 294"),
    (E8, "loop8", 4, "all_layer"): ("+0.72, +1.60, +1.19", "+0.09, +2.26", "274 / 219"),
    (E4, "loop8", 4, "all_layer"): ("+0.92, +0.00, +0.28", "-0.77, +1.57", "399 / 380"),
    (E9, "loop8", 3, "twin8"): ("+2.32, +2.62, +1.96, +2.24, +1.77, +2.75, +2.79, +1.96", "+1.98, +2.63", "400 / 292"),
    (E9, "loop8", 3, "all_layer"): ("+0.00, +0.55, +0.87, -1.04, -0.15, +0.21, +0.17, +0.28", "-0.36, +0.58", "369 / 364"),
    (EG, "loop10", 4, "twin10"): ("+0.62, +0.58, +0.83", "+0.33, +1.02", "304 / 273"),
    (EG, "loop10", 4, "all_layer"): ("-0.15, -1.60, -1.24", "-2.87, +0.88", "338 / 384"),
}


def test_seed_sensitivity(R):
    for (e, a, k, b), (per, t, right) in SEEDS_TABLE.items():
        s = R.contrast(e, a, k, b, 1)
        assert ", ".join(f"{x:+.2f}" for x in s["raw"]["per_seed"]) == per, (e, a, b)
        assert "{:+.2f}, {:+.2f}".format(*S.seed_t(s["raw"]["per_seed"])) == t, (e, a, b)
        only = S.disagreements([R.correct(e, a, x, k) for x in s["seeds"]], [R.correct(e, b, x, 1) for x in s["seeds"]])
        assert f"{int(only[0] + 0.5)} / {int(only[1] + 0.5)}" == right, (e, a, b)  # mean per seed, rounded half up
    loo = S.leave_one_out(*(R.contrast(E8, "loop8", 4, "twin8", 1)[x] for x in ("D", "n_f")))
    assert (round(min(lo for lo, _ in loo), 2), round(max(lo for lo, _ in loo), 2)) == (-0.06, 0.32)  # "lower bounds -0.06 to +0.32"
    loo = S.leave_one_out(*(R.contrast(EG, "loop10", 4, "all_layer", 1)[x] for x in ("D", "n_f")))
    assert [round(x, 2) for x in loo[0]] == [-2.77, -0.07] and all(lo < 0 < hi for lo, hi in loo[1:])  # "without seed 1: -2.77, -0.07"
    loo = S.leave_one_out(*(R.contrast(E8, "loop8", 4, "all_layer", 1)[x] for x in ("D", "n_f")))
    assert (round(min(lo for lo, _ in loo), 2), round(max(lo for lo, _ in loo), 2)) == (-0.21, 0.25)  # "lower bounds -0.21 to +0.25"
    loo = S.leave_one_out(*(R.contrast(E9, "loop8", 3, "all_layer", 1)[x] for x in ("D", "n_f")))
    assert all(lo < 0 < hi for lo, hi in loo)  # "all include 0"


TABLE4 = {  # the paper's Table 8: (model, benchmark) -> items, twin, loop, all-layer (1 decimal), loop - twin, loop - all-layer
    (E8, "math500_scalar"): (370, "8.4", "7.6", "9.5", "-0.81 (-3.52, +1.90)", "-1.89 (-5.19, +1.41)"),
    (E8, "gpqa_diamond"): (198, "26.4", "23.7", "23.4", "-2.69 (-10.21, +4.82)", "+0.34 (-6.72, +7.39)"),
    (E8, "mmlupro"): (12009, "21.9", "19.0", "22.7", "*-2.87 (-4.16, -1.57)", "*-3.63 (-5.45, -1.82)"),
    (E4, "math500_scalar"): (370, "25.6", "25.4", "27.5", "-0.18 (-5.53, +5.17)", "-2.07 (-6.84, +2.69)"),
    (E4, "gpqa_diamond"): (198, "42.6", "37.5", "40.6", "-5.05 (-12.41, +2.31)", "-3.03 (-10.24, +4.17)"),
    (E4, "mmlupro"): (12009, "47.9", "47.5", "49.2", "-0.39 (-1.22, +0.43)", "*-1.71 (-2.55, -0.87)"),
    (E9, "math500_scalar"): (370, "33.1", "30.4", "33.7", "-2.67 (-6.75, +1.41)", "-3.24 (-7.27, +0.78)"),
    (E9, "gpqa_diamond"): (198, "47.8", "45.4", "47.1", "-2.40 (-8.24, +3.45)", "-1.70 (-7.62, +4.21)"),
    (E9, "mmlupro"): (12009, "54.9", "56.5", "55.9", "*+1.59 (+0.72, +2.47)", "+0.57 (-0.29, +1.43)"),
    (EG, "math500_scalar"): (370, "25.7", "23.0", "26.0", "-2.70 (-6.47, +1.06)", "-3.06 (-7.73, +1.61)"),
    (EG, "gpqa_diamond"): (198, "33.5", "32.7", "32.0", "-0.84 (-7.95, +6.27)", "+0.67 (-6.86, +8.21)"),
    (EG, "mmlupro"): (12009, "42.4", "40.9", "42.2", "*-1.51 (-2.39, -0.63)", "*-1.32 (-2.24, -0.40)"),
}


def test_table4(R):
    for (e, b), (n, tw, lp, al, lt, la) in TABLE4.items():
        c, (a_tw, a_lp, a_al) = A.bench_cell(R, e, b), A.MAIN[e]
        acc = {a.split("@")[0]: f"{x:.1f}" for a, x in c["acc"].items() if not a.endswith("@4") or R.k[e][a_lp] == 4}
        assert (c["items"], acc[a_tw], acc[a_lp], acc.get(a_al)) == (n, tw, lp, al), (e, b)
        assert A.diff(c["loop_minus_twin"]).rsplit(" ", 1)[0] == lt, (e, b)
        assert (A.diff(c["loop_minus_all_layer"]).rsplit(" ", 1)[0] if "loop_minus_all_layer" in c else None) == la, (e, b)
        assert c["format_limited"] == (e == E8 and b != "math500_scalar" or (e, b) == (EG, "gpqa_diamond")), (e, b)  # the dagger rows
        assert c["final"] == (b != "math500_scalar"), (e, b)  # MATH-500 has over 0.5% truncated replies
        cut = max(R.counts(e, a, s, v, b)["truncated"] for a, v in ((a_tw, 1), (a_lp, R.k[e][a_lp]), (a_al, 1))
                  for s in R.seeds(e, a, b, v))
        assert b != "math500_scalar" or 2 <= cut <= 6, (e, b, cut)  # "2 to 6 of 370 replies per compared cell were cut off"
    for e in A.MODELS:  # AIME 2025-26: 0% for every arm
        assert all(x == 0 for x in A.bench_cell(R, e, "aime2526")["acc"].values()), e


