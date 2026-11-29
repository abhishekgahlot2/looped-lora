"""Evaluate an initial-design checkpoint (Qwen3.5-9B) on the grade-school dev or test file. It writes
<out>/<tag>_p<k>.json ({item_id: 0/1}), .flags.json, .records.json and run.json, like src/looped_lora/evaluate.py.
  python evaluate.py --seed 4 --data test.jsonl --out out/s4 --tag test --passes 3 --bs 128"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from common import (
    MAX_NEW,
    MAX_TRAINABLE,
    PROMPT,
    check_cache_parity,
    generate_greedy,
    grade_number,
    load_base,
    read_jsonl,
    render,
)
from loops import build_loop, get_preset, remove_hooks, set_depth

PRESET = "s4_nonunif_loop8_16_p4"
PASSES = 3
TRAINABLE = 3_656_688

CKPTS = {
    4: ("/work/ckpts/s4_nonunif_loop8_16_p4-s4/final.pt", "8654049e3a6a6ec551a4d66843fba2dfea83d7be4de058eb54661346ecaf0f67"),
    5: ("/work/ckpts/s4_nonunif_loop8_16_p4-s5/final.pt", "b72c8e808c48039ec936aca7e3a60b3393fffc3ab6611fdd3a2ae48a3eaab5d6"),
    6: ("/work/ckpts/s4_nonunif_loop8_16_p4-s6/final.pt", "947a902c09fc1418a5f1c33805c10613889d2ebfdb322cd76df40771b9afef16"),
    7: ("/work/ckpts/s4_nonunif_loop8_16_p4-s7/final.pt", "d823ec17bf1f533d8d49239028a79b4684e159fa5b5a0046a7b35a0a238b1b51"),
    8: ("/work/ckpts/s4_nonunif_loop8_16_p4-s8/final.pt", "a26d292034f6a9a854c5f7aab9f2cba8b653a4e758aa2d8f8c0740f5995e904f"),
    9: ("/work/ckpts/s4_nonunif_loop8_16_p4-s9/final.pt", "6a949247e2c6a15d42d72d90e84e25cba80aba17ec8f1b5da51f1dbd8310844c"),
    10: ("/work/ckpts/s4_nonunif_loop8_16_p4-s10/final.pt", "e86ea5580419e11e8c1cb144158f2de3fe1814709c218896b3187fea03584f2d"),
    11: ("/work/ckpts/s4_nonunif_loop8_16_p4-s11/final.pt", "f029a44a31ea421bf4109de27e8d9ab1fb707f9daf702a6ca4b09e60705d45b5"),
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_all_ckpts() -> dict:
    report = {}
    for s, (p_str, expected_sha) in sorted(CKPTS.items()):
        p = Path(p_str)
        assert p.exists(), f"Missing checkpoint for seed {s}: {p}"
        got_sha = file_sha256(p)
        assert got_sha == expected_sha, f"SHA256 mismatch on seed {s}: {got_sha} != {expected_sha}"
        sd = torch.load(p, map_location="cpu", weights_only=True)
        numel = sum(t.numel() for t in sd.values())
        assert numel == TRAINABLE, f"Param count mismatch on seed {s}: {numel} != {TRAINABLE}"
        report[str(s)] = {"path": p_str, "sha256": got_sha, "numel": numel, "n_tensors": len(sd)}
        print(f"[verify_ckpt] seed {s:2d} OK: numel={numel:,} tensors={len(sd)} sha256={got_sha[:16]}", flush=True)
    return report


def load_model(preset: str, ckpt_path: Path, seed: int = 4, expected_sha256: str | None = None,
                      device: str = "cuda:0"):
    ckpt_sha = file_sha256(ckpt_path)
    if expected_sha256 is not None:
        assert ckpt_sha == expected_sha256, f"Checkpoint SHA256 mismatch: {ckpt_sha} != {expected_sha256}"

    tok, model = load_base(device=device)
    cfg = get_preset(preset)
    info = build_loop(model, cfg, seed=seed)
    assert info["n_trainable"] <= MAX_TRAINABLE, f"Over trainable budget: {info['n_trainable']} > {MAX_TRAINABLE}"
    if preset == PRESET:
        assert info["n_trainable"] == TRAINABLE, f"Unexpected trainable count: {info['n_trainable']}"

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    trainable = info["trainable"]
    assert set(sd.keys()) == set(trainable.keys()), (
        f"Checkpoint keys mismatch: missing={sorted(set(trainable) - set(sd))[:5]} "
        f"extra={sorted(set(sd) - set(trainable))[:5]}"
    )
    with torch.no_grad():
        for name, param in trainable.items():
            t = sd[name]
            assert t.shape == param.shape, f"Shape mismatch on {name}: {t.shape} vs {param.shape}"
            param.copy_(t.to(device=param.device, dtype=param.dtype))

    remove_hooks(info)
    model.eval()
    return tok, model, info, cfg, ckpt_sha


def write_eval_outputs(out_dir: Path, tag: str, k: int, header: dict, recs: list[dict], ntok: list[int],
                       eval_s: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}_p{k}.records.json").write_text(json.dumps({"passes": k, **header, "records": recs}))
    (out_dir / f"{tag}_p{k}.json").write_text(json.dumps({r["id"]: r["correct"] for r in recs}))
    (out_dir / f"{tag}_p{k}.flags.json").write_text(
        json.dumps({x: [r["id"] for r in recs if r[x]] for x in ("invalid", "truncated")})
    )
    n = len(recs)
    correct = sum(r["correct"] for r in recs)
    counts = {
        "n": n,
        "correct": correct,
        "acc": round(correct / max(1, n) * 100.0, 2),
        "invalid": sum(r["invalid"] for r in recs),
        "truncated": sum(r["truncated"] for r in recs),
        "mean_new_tok": round(sum(ntok) / max(1, n), 2),
        "eval_s": round(eval_s, 1),
    }
    run_path = out_dir / "run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    run.update({k_: v_ for k_, v_ in header.items() if k_ != "data_sha256"})
    run.setdefault(tag, {})[str(k)] = counts
    run_path.write_text(json.dumps(run, indent=1))
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=None, help="Path to final.pt (default: checkpoint for --seed)")
    ap.add_argument("--data", required=True, help="Path to JSONL evaluation split (id, question, gold)")
    ap.add_argument("--out", default=None, help="Output directory (default: $JOB_OUT/s<seed>)")
    ap.add_argument("--tag", default="test", help="Split tag for output filenames (e.g. test or dev)")
    ap.add_argument("--preset", default=PRESET, help="Architecture preset name in loops.py")
    ap.add_argument("--passes", default=str(PASSES), help="Pass count(s), e.g. '3' or '1,2,3,4'")
    ap.add_argument("--bs", type=int, default=128, help="Batch size for greedy generation (halves automatically on OOM)")
    ap.add_argument("--seed", type=int, default=4, help="Seed (4..11) for checkpoint lookup & run.json")
    ap.add_argument("--expected-sha256", default=None, help="Optional expected SHA256 hex digest of --ckpt")
    ap.add_argument("--verify-all-ckpts", action="store_true", help="Verify all 8 checkpoints on /work/")
    ap.add_argument("--check-parity", action="store_true", help="Run bf16 cached-vs-uncached generation parity check")
    ap.add_argument("--check-fp32-parity", action="store_true", help="Also run fp32 exact cached-vs-uncached parity check")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (Path(os.environ["JOB_OUT"]) / f"s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_all_ckpts:
        rep = verify_all_ckpts()
        (out_dir / "ckpts_verified.json").write_text(json.dumps(rep, indent=1))

    if args.ckpt is None:
        assert args.seed in CKPTS, f"Seed {args.seed} not in CKPTS (4..11); pass --ckpt explicitly"
        ckpt_path = Path(CKPTS[args.seed][0])
        expected_sha = args.expected_sha256 or CKPTS[args.seed][1]
    else:
        ckpt_path = Path(args.ckpt)
        expected_sha = args.expected_sha256

    data_path = Path(args.data)
    pass_list = [int(x.strip()) for x in args.passes.split(",") if x.strip()]

    items = read_jsonl(data_path)
    data_sha = file_sha256(data_path)
    tok, model, info, cfg, ckpt_sha = load_model(
        preset=args.preset, ckpt_path=ckpt_path, seed=args.seed, expected_sha256=expected_sha
    )
    print(f"[evaluate] preset={args.preset} seed={args.seed} trainable={info['n_trainable']:,} "
          f"ckpt_sha256={ckpt_sha[:16]} data={data_path} (n={len(items)}) passes={pass_list}", flush=True)

    prompts = [render(tok, PROMPT.format(q=it["question"])) for it in items]
    header = {
        "preset": args.preset,
        "seed": args.seed,
        "trainable": info["n_trainable"],
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "data_sha256": data_sha,
    }

    parity_out = {}
    for k in pass_list:
        assert 1 <= k <= cfg.max_passes, f"Requested passes {k} out of range 1..{cfg.max_passes}"
        set_depth(info, k, a=1.0)
        if args.check_parity:
            par = check_cache_parity(model, tok, prompts[:8], max_new=12)
            parity_out[f"bf16_p{k}"] = par
            print(f"  [bf16 parity @{k}] {par}", flush=True)
        t0 = time.time()
        texts, trunc, ntok = generate_greedy(model, tok, prompts, MAX_NEW, bs=args.bs)
        eval_s = time.time() - t0
        recs = [grade_number(it, t, tr) for it, t, tr in zip(items, texts, trunc)]
        counts = write_eval_outputs(out_dir, args.tag, k, header, recs, ntok, eval_s)
        print(f"  [{args.tag} @{k}] acc={counts['acc']:.2f}% ({counts['correct']}/{counts['n']}) "
              f"inv={counts['invalid']} trc={counts['truncated']} mean_tok={counts['mean_new_tok']} "
              f"eval_s={counts['eval_s']}s", flush=True)

    if args.check_fp32_parity:
        model.float()
        torch.cuda.empty_cache()
        for k in pass_list:
            set_depth(info, k, a=1.0)
            par32 = check_cache_parity(model, tok, prompts[:4], max_new=12)
            parity_out[f"fp32_p{k}"] = par32
            print(f"  [fp32 parity @{k}] {par32}", flush=True)

    if parity_out:
        (out_dir / "parity.json").write_text(json.dumps(parity_out, indent=1))


if __name__ == "__main__":
    main()
