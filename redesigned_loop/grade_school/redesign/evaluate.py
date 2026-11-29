"""Evaluate a redesign checkpoint on the grade-school dev or test file. The arm is s4_nonunif_loop8_16_p4 on
Qwen3.5-9B, with 3,656,688 trainable parameters. The answer averages the probabilities after passes 2, 3 and 4.
Decoding is greedy with at most 4,096 new tokens. It writes the same files as ../initial_design/evaluate.py.
  python evaluate.py --seed 4 --data test.jsonl --out out/s4 --tag test --bs 128"""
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
from eval_multidepth import install_multidepth_tails
from loops_r2 import build_loop_r2, get_preset_r2, remove_hooks, set_depths

PRESET = "s4_nonunif_loop8_16_p4"
MODE = "prob_234_eq"
PASSES = 4
DEPTHS = [2, 3, 4]
WEIGHTS = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
TRAINABLE = 3_656_688
TENSORS = 298

CKPTS = {
    4: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s4/final.pt", "1a7885a774dd4e9e64760a84fc9e90f5d5e16e594ec838a130f57c4353b1a76b"),
    5: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s5/final.pt", "eaf9a13ba7d340bab541252a84231d955d0800e515cd74d4b87a8e77e9244230"),
    6: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s6/final.pt", "ab3968e19edd4bd4343f272e45b5410b25bb7806b1903e810925014ad51aeb7b"),
    7: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s7/final.pt", "4c13648c25a6aa951d0dfac07abad4ae80145d5caea161fcc43f8b9587328a7a"),
    8: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s8/final.pt", "7d18f6a38c983b0ae5fb8d8fbec3bb335c2ee071ace0470bc4ee0d76d1664b7d"),
    9: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s9/final.pt", "9dd547b2d54ea50f223c48f4ad698b98c6ec5f9ee471c80103da3dee100b284f"),
    10: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s10/final.pt", "9d19161d1fb8d6d35c46103bc1cd5d6c0cdc8f2d0518eccb91037240b3e79176"),
    11: ("/work/ckpts_r2/s4_nonunif_loop8_16_p4-lr2e-04-s11/final.pt", "2a6f82a65c13d84b2050860feb8da4541a7b2b74810a1681b266284321d6ded1"),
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
        assert len(sd) == TENSORS, f"Tensor count mismatch on seed {s}: {len(sd)} != {TENSORS}"
        report[str(s)] = {"path": p_str, "sha256": got_sha, "numel": numel, "n_tensors": len(sd)}
        print(f"[verify_ckpt_r2] seed {s:2d} OK: numel={numel:,} tensors={len(sd)} sha256={got_sha[:16]}", flush=True)
    return report


def load_model(
    preset: str,
    ckpt_path: Path,
    mode: str = MODE,
    seed: int = 4,
    expected_sha256: str | None = None,
    device: str = "cuda:0",
):
    ckpt_sha = file_sha256(ckpt_path)
    if expected_sha256 is not None:
        assert ckpt_sha == expected_sha256, f"Checkpoint SHA256 mismatch: {ckpt_sha} != {expected_sha256}"

    tok, model = load_base(device=device)
    cfg = get_preset_r2(preset)
    info = build_loop_r2(model, cfg, seed=seed)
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

    if mode == "prob_234_eq":
        head = install_multidepth_tails(model, info, DEPTHS)
        head.mode = "prob_avg"
        head.weights = list(WEIGHTS)
        head.single_depth = 3
        set_depths(info, [4])
        k_passes = 4
        readout_meta = {
            "mode": "prob_234_eq",
            "head_mode": "prob_avg",
            "depths": list(DEPTHS),
            "weights": list(WEIGHTS),
            "loop_passes": 4,
        }
    elif mode == "logprob_234_eq":
        head = install_multidepth_tails(model, info, DEPTHS)
        head.mode = "logprob_avg"
        head.weights = list(WEIGHTS)
        head.single_depth = 3
        set_depths(info, [4])
        k_passes = 4
        readout_meta = {
            "mode": "logprob_234_eq",
            "head_mode": "logprob_avg",
            "depths": list(DEPTHS),
            "weights": list(WEIGHTS),
            "loop_passes": 4,
        }
    elif mode == "single_p3":
        set_depths(info, [3])
        k_passes = 3
        readout_meta = {
            "mode": "single_p3",
            "head_mode": "single",
            "depths": [3],
            "weights": [1.0],
            "loop_passes": 3,
        }
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Verify installing parallel cached tails & MultiDepthLMHead added zero trainable parameters
    n_req_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_req_after == info["n_trainable"], f"Param count changed after readout install: {n_req_after} != {info['n_trainable']}"
    assert n_req_after <= MAX_TRAINABLE, f"Over trainable budget after readout install: {n_req_after} > {MAX_TRAINABLE}"

    return tok, model, info, cfg, ckpt_sha, k_passes, readout_meta


def write_eval_outputs(
    out_dir: Path, tag: str, k: int, header: dict, recs: list[dict], ntok: list[int], eval_s: float
) -> dict:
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
    ap.add_argument("--preset", default=PRESET, help="Architecture preset name in loops_r2.py")
    ap.add_argument(
        "--mode",
        default=MODE,
        choices=["prob_234_eq", "logprob_234_eq", "single_p3"],
        help="Locked inference readout mode (default: prob_234_eq)",
    )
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
    items = read_jsonl(data_path)
    data_sha = file_sha256(data_path)

    tok, model, info, cfg, ckpt_sha, k_passes, readout_meta = load_model(
        preset=args.preset, ckpt_path=ckpt_path, mode=args.mode, seed=args.seed, expected_sha256=expected_sha
    )
    print(
        f"[evaluate] preset={args.preset} mode={args.mode} passes={k_passes} seed={args.seed} "
        f"trainable={info['n_trainable']:,} ckpt_sha256={ckpt_sha[:16]} data={data_path} (n={len(items)})",
        flush=True,
    )

    prompts = [render(tok, PROMPT.format(q=it["question"])) for it in items]
    header = {
        "preset": args.preset,
        "seed": args.seed,
        "lr": 2e-4,
        "trainable": info["n_trainable"],
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "data_sha256": data_sha,
        "readout": readout_meta,
    }

    parity_out = {}
    if args.check_parity:
        par = check_cache_parity(model, tok, prompts[:8], max_new=12)
        parity_out[f"bf16_{args.mode}"] = par
        print(f"  [bf16 parity {args.mode}] {par}", flush=True)

    t0 = time.time()
    texts, trunc, ntok = generate_greedy(model, tok, prompts, MAX_NEW, bs=args.bs)
    eval_s = time.time() - t0
    recs = [grade_number(it, t, tr) for it, t, tr in zip(items, texts, trunc)]
    counts = write_eval_outputs(out_dir, args.tag, k_passes, header, recs, ntok, eval_s)
    print(
        f"  [{args.tag} {args.mode} (p{k_passes})] acc={counts['acc']:.2f}% ({counts['correct']}/{counts['n']}) "
        f"inv={counts['invalid']} trc={counts['truncated']} mean_tok={counts['mean_new_tok']} eval_s={counts['eval_s']}s",
        flush=True,
    )

    if args.check_fp32_parity:
        model.float()
        torch.cuda.empty_cache()
        par32 = check_cache_parity(model, tok, prompts[:4], max_new=12)
        parity_out[f"fp32_{args.mode}"] = par32
        print(f"  [fp32 parity {args.mode}] {par32}", flush=True)

    if parity_out:
        (out_dir / "parity.json").write_text(json.dumps(parity_out, indent=1))


if __name__ == "__main__":
    main()
