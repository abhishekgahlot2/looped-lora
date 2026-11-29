#!/usr/bin/env python3
"""Train one arm and seed of an experiment on one GPU.

  python scripts/train.py --config configs/qwen3.5-9b.json --arm loop8 --seed 4 --data train.jsonl --out runs/qwen3.5-9b/loop8/s4

Writes <out>/log.jsonl, <out>/final.pt (the trainable tensors, FP32) and <out>/run.json (the training receipt)."""
import argparse
import json
from pathlib import Path

from looped_lora.config import load_experiment
from looped_lora.train import run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", type=Path, required=True, help="the pinned training file (sha256 in the config)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    receipt = run(load_experiment(args.config), args.arm, args.seed, args.data, args.out)
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
