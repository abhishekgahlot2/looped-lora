"""Score a trained arm (or the untouched model) on a pinned split, at each requested pass count.

Writes into the run directory: <tag>_p<k>.records.json (every reply), <tag>_p<k>.json ({item id: 0/1}), <tag>_p<k>.flags.json (the ids
of invalid and of truncated replies) and the counts under run.json[<tag>][<k>]; <tag> is "dev", "test", "vote" or the benchmark's
name. results/ in this repository has the same layout without the reply records (flags files only where a comparison leaves scored
items out: benchmark overlap hits and HARP's excluded items).
"""
import hashlib
import json
from pathlib import Path

from .config import Experiment
from .data import PROMPT, read_jsonl, render
from .generate import sample
from .loop import set_passes
from .models import install, load
from .scoring import score_items, vote

UNTOUCHED_BENCHMARK_BATCH = 64  # the untouched models write long replies; larger batches thrashed on an 80 GB H100
VOTE_SAMPLES, VOTE_TEMPERATURE = 2, 0.7


def _write(out: Path, tag: str, k: int, header: dict, recs: list[dict]) -> dict:
    (out / f"{tag}_p{k}.records.json").write_text(json.dumps({"passes": k, **header, "records": recs}))
    (out / f"{tag}_p{k}.json").write_text(json.dumps({r["id"]: r["correct"] for r in recs}))
    (out / f"{tag}_p{k}.flags.json").write_text(json.dumps({x: [r["id"] for r in recs if r[x]] for x in ("invalid", "truncated")}))
    counts = {"n": len(recs), "correct": sum(r["correct"] for r in recs), "invalid": sum(r["invalid"] for r in recs),
              "truncated": sum(r["truncated"] for r in recs)}
    run = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    run.setdefault(tag, {})[str(k)] = counts
    (out / "run.json").write_text(json.dumps(run, indent=1))
    return counts


def _model(exp: Experiment, arm_name: str | None, seed: int | None, checkpoint: str | Path | None, as_loop: bool = False):
    tok, model = load(exp.model_id, exp.revision)
    if arm_name is not None:
        install(model, exp.arms[arm_name], seed, checkpoint, as_loop)
    return tok, model.eval()


def run(exp: Experiment, arm_name: str | None, seed: int | None, checkpoint: str | Path | None, split: str, data_file: str | Path,
        out: str | Path, passes: list[int] | None = None, benchmarks: dict | None = None, as_loop: bool = False) -> dict:
    """split "dev" / "test" (number answers, pinned by the experiment) or "benchmark" (pinned in `benchmarks`, the parsed
    configs/benchmarks.json, by the file's name). arm_name None scores the untouched model. Default passes: 1-4 for looped arms on
    dev / test, the experiment's benchmark passes on benchmarks. as_loop: a twin's checkpoint run in the loop's
    structure (models.install), at the twin's batch and by default at passes 1-4."""
    arm, out = (exp.arms[arm_name] if arm_name else None), Path(out)
    if split == "benchmark":
        tag = Path(data_file).stem
        sha, answer = benchmarks["files"][tag]["sha256"], benchmarks["files"][tag]["answer"]
        passes = passes or exp.benchmark.get(arm_name, [1])
        bs = exp.benchmark_batch if arm else UNTOUCHED_BENCHMARK_BATCH
    else:
        tag, sha, answer = split, exp.data[split], "number"
        passes = passes or ([1, 2, 3, 4] if as_loop else list(arm.eval_passes if arm else (1,)))
        bs = arm.eval_batch if arm else exp.untouched_batch
    items = read_jsonl(data_file, sha)
    tok, model = _model(exp, arm_name, seed, checkpoint, as_loop)
    out.mkdir(parents=True, exist_ok=True)
    header = {"data_sha256": sha, "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None}
    summary = {}
    for k in passes:
        set_passes(model, k)
        summary[k] = _write(out, tag, k, header, score_items(model, tok, items, answer, bs))
    return summary


def run_vote(exp: Experiment, arm_name: str, seed: int, checkpoint: str | Path, data_file: str | Path, out: str | Path) -> dict:
    """Majority vote on the test split: the arm's greedy reply (test_p1.records.json, scored first) + 2 samples at temperature 0.7,
    torch seed 1000 x seed + batch offset."""
    out = Path(out)
    items = read_jsonl(data_file, exp.data["test"])
    greedy = {r["id"]: r for r in json.loads((out / "test_p1.records.json").read_text())["records"]}
    tok, model = _model(exp, arm_name, seed, checkpoint)
    prompts = [render(tok, PROMPT.format(q=it["question"])) for it in items]
    samples, truncs = sample(model, tok, prompts, n=VOTE_SAMPLES, temperature=VOTE_TEMPERATURE, seed=1000 * seed)
    header = {"data_sha256": exp.data["test"], "rule": "greedy + 2 samples at T 0.7, majority of 3 else greedy"}
    return _write(out, "vote", 1, header, vote(items, greedy, samples, truncs))
