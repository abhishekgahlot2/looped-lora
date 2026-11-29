#!/usr/bin/env python3
"""Score a trained arm (or, with --config and no --checkpoint, the untouched model) on a pinned split.

  python scripts/evaluate.py --checkpoint runs/qwen3.5-9b/loop8/s4/final.pt --split dev --data dev.jsonl
  python scripts/evaluate.py --checkpoint runs/qwen3.5-9b/loop8/s4/final.pt --split test --data test.jsonl --passes 3
  python scripts/evaluate.py --checkpoint runs/qwen3.5-4b/twin8/s1/final.pt --split benchmark --data mmlupro.jsonl
  python scripts/evaluate.py --checkpoint runs/qwen3.5-9b/twin8/s4/final.pt --split test --data test.jsonl --vote
  python scripts/evaluate.py --config configs/qwen3.5-4b.json --split test --data test.jsonl --out runs/qwen3.5-4b/untouched
  python scripts/evaluate.py --checkpoint runs/qwen3.5-9b/twin8/s4/final.pt --as-loop --out runs/qwen3.5-9b/twin8_as_loop/s4 \\
      --split test --data test.jsonl

The experiment, arm and seed of a checkpoint are read from the run.json next to it. Outputs go to the checkpoint's directory (or
--out): <tag>_p<k>.records.json with every reply, <tag>_p<k>.json with per-item correctness, <tag>_p<k>.flags.json with the ids of
invalid and truncated replies, and the counts in run.json."""
import argparse
import json
from pathlib import Path

from looped_lora import evaluate
from looped_lora.config import load_experiment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, help="final.pt of a trained arm")
    src.add_argument("--config", type=Path, help="score the untouched model of this experiment")
    ap.add_argument("--split", choices=("dev", "test", "benchmark"), required=True)
    ap.add_argument("--data", type=Path, required=True, help="the pinned file of the split (sha256 in the configs)")
    ap.add_argument("--passes", type=int, nargs="+", help="pass counts to score (default: 1-4 for looped arms, else 1)")
    ap.add_argument("--vote", action="store_true", help="test split: majority vote over the greedy reply and 2 samples")
    ap.add_argument("--as-loop", action="store_true",
                    help="a twin's checkpoint run in the loop's structure (same block and rank, no training), passes 1-4; needs --out")
    ap.add_argument("--out", type=Path, help="output directory (default: the checkpoint's directory)")
    args = ap.parse_args()
    assert not args.as_loop or (args.checkpoint and args.out and not args.vote), "--as-loop takes a twin's --checkpoint and an --out"
    if args.checkpoint:
        run = json.loads((args.checkpoint.parent / "run.json").read_text())
        exp, arm, seed = load_experiment(CONFIGS / f"{run['experiment']}.json"), run["arm"], run["seed"]
        out = args.out or args.checkpoint.parent
    else:
        exp, arm, seed, out = load_experiment(args.config), None, None, args.out
        assert out is not None and not args.vote, "the untouched model needs --out and has no vote"
    if args.vote:
        assert args.split == "test" and arm is not None
        print(json.dumps(evaluate.run_vote(exp, arm, seed, args.checkpoint, args.data, out), indent=1))
        return
    benchmarks = json.loads((CONFIGS / "benchmarks.json").read_text())
    summary = evaluate.run(exp, arm, seed, args.checkpoint, args.split, args.data, out, args.passes, benchmarks, args.as_loop)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
