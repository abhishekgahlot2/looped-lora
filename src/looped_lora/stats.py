"""Paired contrasts between arms: point estimates, the two-level bootstrap, sensitivity checks and the established test.

A contrast a - b pairs the two arms by seed (same data order and adapter init) and by item. D [seeds, families] holds the per-family
sums of item differences; the point estimate is the mean over seeds of the item-weighted difference. The two-level bootstrap
resamples seed pairs and families jointly; intervals are point +/- Z bootstrap SDs (a normal approximation, not percentiles).
"""
import numpy as np

Z = 2.50
DRAWS = 100_000
RNG_SEED = 17
MAX_INVALID = 0.05  # a compared cell with more invalid replies makes a test INVALID
TRUNC_LIMIT = 0.5  # percent truncated replies above which a result is flagged
T975 = {2: 4.302652729749462, 3: 3.1824463052837078, 7: 2.364624251592784}  # two-sided 95% Student-t quantiles by degrees of freedom

Correct = dict[str, int]  # item id -> 0 / 1


def family_diffs(a: list[Correct], b: list[Correct], family: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """(D, n_f) for seed-paired correctness maps a[j], b[j]; items are the keys of `family` (sorted), n_f = items per family."""
    items = sorted(family)
    fams = sorted(set(family.values()))
    fidx = {f: j for j, f in enumerate(fams)}
    col = np.array([fidx[family[i]] for i in items])
    n_f = np.bincount(col, minlength=len(fams)).astype(float)
    D = np.zeros((len(a), len(fams)))
    for j, (x, y) in enumerate(zip(a, b)):
        np.add.at(D[j], col, np.array([x[i] - y[i] for i in items], dtype=float))
    return D, n_f


def two_level(D: np.ndarray, n_f: np.ndarray, draws: int = DRAWS, rng_seed: int = RNG_SEED) -> tuple[float, float]:
    """(point estimate, bootstrap SD): seed pairs and families resampled jointly, in chunks of 2,000 draws."""
    S_, F_ = D.shape
    point = float((D.sum(axis=1) / n_f.sum()).mean())
    rng, out = np.random.default_rng(rng_seed), []
    for start in range(0, draws, 2000):
        m = min(2000, draws - start)
        u = rng.multinomial(S_, np.full(S_, 1.0 / S_), size=m).astype(np.float64)  # seed weights
        w = rng.multinomial(F_, np.full(F_, 1.0 / F_), size=m).astype(np.float64)  # family weights
        out.append(((u @ D) * w).sum(axis=1) / (u.sum(axis=1) * (w @ n_f)))
    return point, float(np.concatenate(out).std(ddof=1))


def family_only(D: np.ndarray, n_f: np.ndarray, draws: int = DRAWS, rng_seed: int = RNG_SEED) -> float:
    """Bootstrap SD with seeds fixed (seed-mean per family) and families resampled, in chunks of 5,000 draws."""
    num, rng, boot = D.mean(axis=0), np.random.default_rng(rng_seed), []
    for start in range(0, draws, 5000):
        w = rng.multinomial(len(n_f), np.full(len(n_f), 1.0 / len(n_f)), size=min(5000, draws - start)).astype(np.float64)
        boot.append((w @ num) / (w @ n_f))
    return float(np.concatenate(boot).std(ddof=1))


def family_interval(D: np.ndarray, n_f: np.ndarray) -> tuple[float, float]:
    """The seeds-fixed interval in points (descriptive)."""
    point, sd = float((D.sum(axis=1) / n_f.sum()).mean()), family_only(D, n_f)
    return 100 * (point - Z * sd), 100 * (point + Z * sd)


def summarize(D: np.ndarray, n_f: np.ndarray) -> dict:
    """Per-seed differences, mean and two-level interval in points (rounded to 3 decimals); "raw" keeps the
    unrounded values the established test uses."""
    point, sd2 = two_level(D, n_f)
    per = [100 * float(x) for x in D.sum(axis=1) / n_f.sum()]
    lb, ub = 100 * (point - Z * sd2), 100 * (point + Z * sd2)
    return {"per_seed": [round(x, 3) for x in per], "mean": round(100 * point, 3), "seeds_positive": sum(x > 0 for x in per),
            "seeds_negative": sum(x < 0 for x in per), "two_level": {"lb": round(lb, 3), "ub": round(ub, 3), "sd": round(100 * sd2, 3)},
            "raw": {"mean": 100 * point, "lb": lb, "ub": ub, "per_seed": per}}


def _all(s: dict, sign: int) -> bool:
    return s["seeds_positive" if sign > 0 else "seeds_negative"] == len(s["per_seed"])


# The established test, applied to unrounded values.
RULES = {
    "a_better": lambda s: s["raw"]["lb"] > 0 and _all(s, 1),  # interval above zero and every seed positive
    "b_better": lambda s: s["raw"]["ub"] < 0 and _all(s, -1),  # interval below zero and every seed negative
}


def established(s: dict) -> bool:
    """The paper's reading: the whole interval on one side of zero and every seed agreeing in sign."""
    return RULES["a_better"](s) or RULES["b_better"](s)


def over_limits(cells: dict[str, dict]) -> tuple[dict[str, float], dict[str, float]]:
    """(invalid over 5%, truncated over 0.5%) among compared cells {name: {"n", "invalid", "truncated"}}, rates in percent."""
    pct = {name: {k: round(100 * c[k] / c["n"], 2) for k in ("invalid", "truncated")} for name, c in cells.items()}
    return ({n: r["invalid"] for n, r in pct.items() if r["invalid"] > 100 * MAX_INVALID},
            {n: r["truncated"] for n, r in pct.items() if r["truncated"] > TRUNC_LIMIT})


def pick_passes(dev_correct: dict[int, int]) -> int:
    """The pass count: the most dev answers correct, pooled over seeds and looped arms; fewest passes on ties."""
    best = max(dev_correct.values())
    return min(v for v, c in dev_correct.items() if c == best)


def seed_t(per_seed: list[float]) -> tuple[float, float]:
    """95% Student-t interval over seeds (items held fixed)."""
    x = np.array(per_seed)
    h = T975[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def leave_one_out(D: np.ndarray, n_f: np.ndarray) -> list[tuple[float, float]]:
    """Two-level interval (points) with each seed left out in turn."""
    out = []
    for j in range(D.shape[0]):
        point, sd = two_level(np.delete(D, j, axis=0), n_f)
        out.append((100 * (point - Z * sd), 100 * (point + Z * sd)))
    return out


def disagreements(a: list[Correct], b: list[Correct]) -> tuple[float, float]:
    """Mean per seed of the items only a got right and only b got right."""
    only_a = [sum(x[i] and not y[i] for i in x) for x, y in zip(a, b)]
    only_b = [sum(y[i] and not x[i] for i in x) for x, y in zip(a, b)]
    return float(np.mean(only_a)), float(np.mean(only_b))
