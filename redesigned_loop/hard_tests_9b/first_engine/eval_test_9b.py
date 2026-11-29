"""Generate hard-test replies with the first engine, for the untouched Qwen3.5-9B, the all-layer adapter or the loop.
It checks trainable-parameter counts and checkpoint sha256 before generating. Replies run to the full context
(--max-new 0) on every item (--limit 0), and the script reports cut-off counts and stop reasons. --check-parity
compares the model with the loop off against model.generate, and cached against uncached decoding."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
from fractions import Fraction
from pathlib import Path

import torch

from engine_9b import (
    REV_9B,
    generate_batch_compact,
    load_base_9b,
    render_9b,
    split_think_final,
    stop_ids_9b,
    verify_loop_off_parity,
)
from eval_dev_9b import (
    build_prompt_for_task,
    extract_boxed,
    grade_lcb_item,
    grade_math,
    grade_mcq,
)
from ifeval_grader import grade_ifeval_prompt
from loops_9b import (
    NUM_LAYERS_9B,
    PARAMS_PER_RANK_LAYER_9B,
    build_loop_9b,
    get_preset_9b,
    install_multidepth_tails,
    remove_hooks,
    set_depths,
)

# --- Qwen3.5-9B hard-test settings ---
HARD9B_CANDIDATE = "D4-loop_12_20_p3-r4-logprob_avg12"
HARD9B_PRESET = "loop_12_20_p3"
HARD9B_BUDGET_R = 4
HARD9B_MAX_TRAINABLE = HARD9B_BUDGET_R * NUM_LAYERS_9B * PARAMS_PER_RANK_LAYER_9B  # 7,340,032
HARD9B_TRAINABLE = 7_327_284
HARD9B_ALPHA_INIT = 0.20
HARD9B_MODE = "logprob_avg"
HARD9B_PASSES = 2
HARD9B_MD_DEPTHS = [1, 2]
HARD9B_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_9b_hard/d4b-lp1220-s4/final.pt", "9f06226b0c6a9217be00d0747a5cad578d655ef6987cff5b01b4ef8e6f1bb883"),
    5: ("/work/ckpts_9b_hard/d4b-lp1220-s5/final.pt", "7c1fa671497e14ff10c30cba4cca2a2ff6626cff3f7eb888b92af6784f89ee75"),
    6: ("/work/ckpts_9b_hard/d4b-lp1220-s6/final.pt", "03b27f94118e2c24c9bee28692d4c4bee13f1040d023afd58f3f6b38eb545711"),
    7: ("/work/ckpts_9b_hard/d4b-lp1220-s7/final.pt", "c70198ec5686a3e3510c99791d7bd97f5171f945f400b3d74e3cb94dc864fd03"),
}
HARD9B_ALL_LAYER_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_9b_hard/d4b-al-s4/final.pt", "3f7adfe2d751f539889d6c3407fe02d6c4754f0195f0966d98e50fd09dc710b3"),
    5: ("/work/ckpts_9b_hard/d4b-al-s5/final.pt", "a438058f8f0cd1b2283c7163d03a96644cc2d55f60f7b956ab00504151fbe65c"),
    6: ("/work/ckpts_9b_hard/d4b-al-s6/final.pt", "3da14d197b3ec18846a6213372fd969d804d2f25de33675eb096aa6c0e8c57a7"),
    7: ("/work/ckpts_9b_hard/d4b-al-s7/final.pt", "dec65eceb039bcf921f1f93fb39f4b2a63b206bbd61653c8e37b71f32775a23b"),
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_rational_scalar(text: str) -> Fraction | None:
    cand = extract_boxed(text) or text.strip()
    cand = cand.replace(",", "").strip().strip("$").strip().rstrip(".")
    m = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", cand)
    if not m:
        return None
    try:
        return Fraction(m[-1])
    except Exception:
        return None


def grade_numeric(pred_text: str, gold: str) -> int:
    p = parse_rational_scalar(pred_text)
    g = parse_rational_scalar(str(gold))
    return int(p is not None and g is not None and p == g)


def verify_all_ckpts() -> dict:
    assert HARD9B_CKPTS, "HARD9B_CKPTS has not been populated yet!"
    report = {"loop": {}, "all_layer": {}}
    for s, (p_str, expected_sha) in sorted(HARD9B_CKPTS.items()):
        p = Path(p_str)
        assert p.exists(), f"Missing 9B loop checkpoint for seed {s}: {p}"
        got_sha = file_sha256(p)
        assert got_sha == expected_sha, f"SHA256 mismatch on loop seed {s}: {got_sha} != {expected_sha}"
        sd = torch.load(p, map_location="cpu", weights_only=True)
        numel = sum(t.numel() for t in sd.values())
        assert numel == HARD9B_TRAINABLE, f"Param count mismatch on loop seed {s}: {numel} != {HARD9B_TRAINABLE}"
        assert numel <= HARD9B_MAX_TRAINABLE, f"Over trainable budget on loop seed {s}: {numel} > {HARD9B_MAX_TRAINABLE}"
        report["loop"][str(s)] = {"path": p_str, "sha256": got_sha, "numel": numel, "n_tensors": len(sd)}
        print(f"[verify_ckpt_9b_hard loop] seed {s} OK: numel={numel:,} tensors={len(sd)} sha256={got_sha[:16]}", flush=True)
    for s, (p_str, expected_sha) in sorted(HARD9B_ALL_LAYER_CKPTS.items()):
        p = Path(p_str)
        assert p.exists(), f"Missing 9B all_layer checkpoint for seed {s}: {p}"
        got_sha = file_sha256(p)
        assert got_sha == expected_sha, f"SHA256 mismatch on all_layer seed {s}: {got_sha} != {expected_sha}"
        sd = torch.load(p, map_location="cpu", weights_only=True)
        numel = sum(t.numel() for t in sd.values())
        assert numel == HARD9B_MAX_TRAINABLE, f"Param count mismatch on all_layer seed {s}: {numel} != {HARD9B_MAX_TRAINABLE}"
        report["all_layer"][str(s)] = {"path": p_str, "sha256": got_sha, "numel": numel, "n_tensors": len(sd)}
        print(f"[verify_ckpt_9b_hard all_layer] seed {s} OK: numel={numel:,} tensors={len(sd)} sha256={got_sha[:16]}", flush=True)
    return report


@torch.no_grad()
def verify_cached_vs_uncached_9b(model, tok, prompts: list[str], max_new: int = 16) -> dict:
    """Verify exact greedy token-for-token parity between our cached compact decoder (bs=1) and uncached forward."""
    tok.padding_side = "left"
    stops = set(stop_ids_9b(tok))
    dev = next(model.parameters()).device

    t_cached, _, _ = generate_batch_compact(model, tok, prompts, max_new_tokens=max_new, bs=1, do_sample=False)
    t_uncached = []
    for p in prompts:
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        gen_ids = []
        for _ in range(max_new):
            out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
            nxt = int(out.logits[0, -1, :].argmax().item())
            if nxt in stops:
                break
            gen_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=dev, dtype=ids.dtype)], dim=1)
        t_uncached.append(tok.decode(gen_ids, skip_special_tokens=True))

    exact = sum(a == b for a, b in zip(t_cached, t_uncached))
    return {"prompts": len(prompts), "exact_matches": exact, "parity": exact == len(prompts)}


def load_arm_9b(args_dict: dict, device: str):
    tok, model = load_base_9b(device=device)
    arm = args_dict["arm"]
    preset = "untouched" if arm == "untouched" else ("all_layer" if arm == "all_layer" else args_dict["preset"])
    max_budget = args_dict["budget_r"] * NUM_LAYERS_9B * PARAMS_PER_RANK_LAYER_9B

    cfg = get_preset_9b(preset, budget_r_all=args_dict["budget_r"], alpha_init=args_dict["alpha_init"])
    info = build_loop_9b(model, cfg, seed=args_dict["seed"])
    assert info["n_trainable"] <= max_budget, f"Over trainable budget: {info['n_trainable']} > {max_budget}"

    ckpt_sha = None
    if arm != "untouched":
        ckpt_str = args_dict["ckpt"]
        expected_sha = args_dict.get("expected_sha256")
        if not ckpt_str and arm == "loop":
            s = args_dict["seed"]
            assert s in HARD9B_CKPTS, f"Seed {s} not in HARD9B_CKPTS; pass --ckpt explicitly"
            ckpt_str, expected_sha = HARD9B_CKPTS[s]
        elif not ckpt_str and arm == "all_layer":
            s = args_dict["seed"]
            assert s in HARD9B_ALL_LAYER_CKPTS, f"Seed {s} not in HARD9B_ALL_LAYER_CKPTS; pass --ckpt explicitly"
            ckpt_str, expected_sha = HARD9B_ALL_LAYER_CKPTS[s]
        assert ckpt_str, f"--ckpt required for arm={arm}"
        ckpt_path = Path(ckpt_str)
        ckpt_sha = file_sha256(ckpt_path)
        if expected_sha:
            assert ckpt_sha == expected_sha, f"Checkpoint SHA256 mismatch: {ckpt_sha} != {expected_sha}"
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        trainable = info["trainable"]
        assert set(sd.keys()) == set(trainable.keys()), "Checkpoint key mismatch!"
        with torch.no_grad():
            for n, p in trainable.items():
                assert sd[n].shape == p.shape, f"Shape mismatch on {n}"
                p.copy_(sd[n].to(device=p.device, dtype=p.dtype))

    remove_hooks(info)
    model.eval()

    mode = args_dict["mode"]
    if cfg.blocks:
        if mode == "single":
            set_depths(info, [args_dict["passes"]] * len(cfg.blocks))
        elif mode in ("prob_avg", "logprob_avg", "loopcd"):
            depths = [int(x) for x in args_dict["md_depths"].split(",")]
            head = install_multidepth_tails(model, info, depths)
            head.mode = mode
            head.weights = [1.0 / len(depths)] * len(depths)
            set_depths(info, [max(depths)] * len(cfg.blocks))
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    n_req_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_req_after == info["n_trainable"], f"Trainable count changed after readout install: {n_req_after} != {info['n_trainable']}"
    assert n_req_after <= max_budget, f"Over trainable budget after readout install: {n_req_after}"
    return tok, model, info, ckpt_sha


def worker_fn(gpu_id: int, world: int, args_dict: dict, payload: list[dict], ret_dir: str):
    torch.cuda.set_device(gpu_id)
    tok, model, info, ckpt_sha = load_arm_9b(args_dict, device=f"cuda:{gpu_id}")

    parity = {}
    if gpu_id == 0 and args_dict["check_parity"]:
        sample_ps = [render_9b(tok, x["prompt_text"], enable_thinking=True) for x in payload[:4]]
        if args_dict["arm"] == "untouched":
            parity["loop_off_vs_hf"] = verify_loop_off_parity(model, tok, sample_ps, max_new=24)
            print(f"[parity untouched 9B vs HF] {parity['loop_off_vs_hf']}", flush=True)
        else:
            parity["cached_vs_uncached"] = verify_cached_vs_uncached_9b(model, tok, sample_ps[:2], max_new=16)
            print(f"[parity {args_dict['arm']} cached_vs_uncached] {parity['cached_vs_uncached']}", flush=True)

    my_jobs = [x for i, x in enumerate(payload) if i % world == gpu_id]
    my_jobs = sorted(my_jobs, key=lambda r: len(r["prompt_text"]) + len(r.get("prefix_token_ids", [])))
    t0 = time.time()
    recs = []
    stragglers = []
    if my_jobs:
        prompts = [render_9b(tok, x["prompt_text"], enable_thinking=True) for x in my_jobs]
        pref_ids = [x["prefix_token_ids"] for x in my_jobs] if "prefix_token_ids" in my_jobs[0] else None
        # 0 => the model's maximum context from its config (max_position_embeddings - prefill_len)
        mnew = args_dict["max_new"] if args_dict["max_new"] > 0 else 0
        ho = args_dict.get("handoff_tokens", 0)
        print(f"[gpu {gpu_id}] arm={args_dict['arm']} n={len(my_jobs)} bs={args_dict['bs']} "
              f"max_new={'MODEL_REAL_MAX_CTX' if mnew == 0 else mnew} handoff={ho} resume={pref_ids is not None}", flush=True)
        texts, truncs, ntoks, reasons, oids = generate_batch_compact(
            model, tok, prompts,
            max_new_tokens=mnew, bs=args_dict["bs"],
            do_sample=(not args_dict["greedy"]),
            temperature=args_dict["temp"], top_p=0.95, top_k=20,
            seed=args_dict["eval_seed"] + gpu_id * 10007,
            compact_every=16,
            return_stop_reasons=True,
            handoff_tokens=ho,
            prefix_token_ids=pref_ids,
            return_token_ids=True,
        )
        for x, txt, tr, nt, sr, tok_ids in zip(my_jobs, texts, truncs, ntoks, reasons, oids):
            if sr == "handoff":
                stragglers.append({
                    "task": x["task"], "id": x["id"], "sample_k": x["sample_k"],
                    "prompt_text": x["prompt_text"], "prefix_token_ids": tok_ids, "n_tok_so_far": nt,
                })
            else:
                _, ans = split_think_final(txt)
                recs.append({
                    "task": x["task"], "id": x["id"], "sample_k": x["sample_k"],
                    "truncated": int(tr), "stop_reason": sr, "n_tok": nt, "has_think_end": int("</think>" in txt),
                    "ans": ans, "raw_len": len(txt),
                })

    dt = time.time() - t0
    Path(ret_dir, f"shard_{gpu_id}.json").write_text(json.dumps({
        "gpu": gpu_id, "sec": round(dt, 1), "n": len(recs), "n_handoff": len(stragglers),
        "n_trainable": info["n_trainable"], "ckpt_sha256": ckpt_sha,
        "parity": parity or None, "recs": recs, "stragglers": stragglers,
    }))
    print(f"[gpu {gpu_id}] done {len(recs)} finished + {len(stragglers)} handoff in {dt:.1f}s (trunc={sum(r['truncated'] for r in recs)})", flush=True)


def grade_record(task: str, ans: str, truncated: int, item: dict) -> int:
    if truncated or not ans:
        return 0
    if task in ("math2025", "math"):
        return grade_math(ans, item.get("gold", item.get("answer", "")))
    if task in ("supergpqa", "mcq"):
        return grade_mcq(ans, item.get("answer_letter", item.get("gold", "")))
    if task in ("lcb_prev6", "lcb"):
        return grade_lcb_item(ans, item)
    if task in ("ifeval", "ifbench"):
        _, c = grade_ifeval_prompt(ans, item.get("instruction_id_list", []), item.get("kwargs", []))
        return int(c)
    if task == "numeric":
        return grade_numeric(ans, item.get("gold", item.get("answer", "")))
    return 0


def build_prompt_generic(task: str, item: dict) -> str:
    if task in ("math2025", "supergpqa", "lcb_prev6", "ifeval"):
        return build_prompt_for_task(task, item)
    if task in ("math", "numeric"):
        q = item.get("question") or item.get("problem") or item.get("prompt")
        return f"{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if task == "mcq":
        opts = "\n".join(f"({chr(65+i)}) {o}" for i, o in enumerate(item["options"]))
        return f"{item['question']}\n\nOptions:\n{opts}\n\nReason step by step and put only the final option letter inside \\boxed{{}}."
    if task == "lcb":
        return build_prompt_for_task("lcb_prev6", item)
    if task == "ifbench":
        return str(item["prompt"])
    raise ValueError(f"Unknown task: {task}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="loop", choices=["untouched", "all_layer", "loop"])
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--preset", default=HARD9B_PRESET)
    ap.add_argument("--budget-r", type=int, default=HARD9B_BUDGET_R)
    ap.add_argument("--alpha-init", type=float, default=HARD9B_ALPHA_INIT)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--mode", default=HARD9B_MODE, choices=["single", "prob_avg", "logprob_avg", "loopcd"])
    ap.add_argument("--passes", type=int, default=HARD9B_PASSES)
    ap.add_argument("--md-depths", default=",".join(str(d) for d in HARD9B_MD_DEPTHS))
    ap.add_argument("--tasks", default="math2025,supergpqa,lcb_prev6,ifeval")
    ap.add_argument("--dev-dir", default="/work/data_r3/dev")
    ap.add_argument("--custom-jsonl", default=None)
    ap.add_argument("--custom-task", default="math", choices=["math", "mcq", "lcb", "ifeval", "ifbench", "numeric"])
    ap.add_argument("--k-rollouts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--effort", default="default", help="Ignored on Qwen3.5-9B (kept for CLI parity with 27B)")
    ap.add_argument("--max-new", type=int, default=0, help="0 = model real max_position_embeddings - prefill_len (262,144)")
    ap.add_argument("--handoff-tokens", type=int, default=0, help=">0: Stage-1 zero-cap straggler handoff threshold (unfinished items saved to *_stragglers.json for Stage-2 packed resume to 262,144)")
    ap.add_argument("--resume-handoff", default=None, help="Comma-separated Stage-1 *_stragglers.json paths to resume & pack in one batch to 262,144")
    ap.add_argument("--merge-stage1", default=None, help="Comma-separated Stage-1/Stage-2 *_records.json paths to merge with resumed outputs (or alone with --merge-only)")
    ap.add_argument("--merge-only", action="store_true", help="CPU-only merge + grade of comma-separated --merge-stage1 *_records.json files (no GPU required)")
    ap.add_argument("--save-records-json", default=None, help="Write blind-grader-compatible {'records': [...]} JSON here (also saved in out_dir/<tag>_records.json)")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--eval-seed", type=int, default=2026)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only-ids", default=None, help="Optional comma-separated task:id filter for clean targeted reruns")
    ap.add_argument("--verify-all-ckpts", action="store_true")
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="hard9b")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else Path(os.environ["JOB_OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_all_ckpts:
        rep = verify_all_ckpts()
        (out_dir / "ckpts_verified.json").write_text(json.dumps(rep, indent=2))

    items_by_task = {}
    total_in_file = {}
    payload = []
    if args.resume_handoff:
        for hp in [p.strip() for p in args.resume_handoff.split(",") if p.strip()]:
            srows = json.loads(Path(hp).read_text())
            payload.extend(srows)
        print(f"[STAGE-2 RESUME] loaded {len(payload)} packed stragglers from {args.resume_handoff}", flush=True)
    if args.custom_jsonl:
        fp = Path(args.custom_jsonl)
        rows = [json.loads(l) for l in fp.read_text().split("\n") if l.strip()]
        tname = args.custom_task
        total_in_file[tname] = len(rows)
        if args.limit > 0:
            print(f"[NOTICE] Explicit --limit={args.limit} on {tname}: evaluating {min(args.limit, len(rows))}/{len(rows)}", flush=True)
            rows = rows[:args.limit]
        items_by_task[tname] = {str(r.get("id") or r.get("uuid") or r.get("question_id") or r.get("key") or i): r for i, r in enumerate(rows)}
        if not args.resume_handoff:
            for i, r in enumerate(rows):
                rid = str(r.get("id") or r.get("uuid") or r.get("question_id") or r.get("key") or i)
                pt = build_prompt_generic(tname, r)
                for sk in range(args.k_rollouts):
                    payload.append({"task": tname, "id": rid, "sample_k": sk, "prompt_text": pt})
    else:
        dev_dir = Path(args.dev_dir)
        for tname in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            fp = dev_dir / f"dev_{tname}.jsonl"
            rows = [json.loads(l) for l in fp.read_text().split("\n") if l.strip()]
            total_in_file[tname] = len(rows)
            if args.limit > 0:
                print(f"[NOTICE] Explicit --limit={args.limit} on {tname}: evaluating {min(args.limit, len(rows))}/{len(rows)}", flush=True)
                rows = rows[:args.limit]
            items_by_task[tname] = {str(r.get("id") or r.get("uuid") or r.get("question_id") or r.get("key") or i): r for i, r in enumerate(rows)}
            if not args.resume_handoff:
                k_rep = args.k_rollouts if tname in ("math2025", "math") else 1
                for i, r in enumerate(rows):
                    rid = str(r.get("id") or r.get("uuid") or r.get("question_id") or r.get("key") or i)
                    pt = build_prompt_generic(tname, r)
                    for sk in range(k_rep):
                        payload.append({"task": tname, "id": rid, "sample_k": sk, "prompt_text": pt})

    if args.only_ids:
        keep_ids = set()
        for tok_id in args.only_ids.split(","):
            tok_id = tok_id.strip()
            if ":" in tok_id:
                tk, rid = tok_id.split(":", 1)
                keep_ids.add((tk, rid))
        payload = [x for x in payload if (x["task"], str(x["id"])) in keep_ids]
        print(f"[FILTER --only-ids] kept {len(payload)} items", flush=True)
    if args.num_shards > 1:
        payload = [x for i, x in enumerate(payload) if i % args.num_shards == args.shard_id]

    if args.verify_only:
        tok, model, info, ckpt_sha = load_arm_9b(vars(args), device="cuda:0")
        sample_ps = [render_9b(tok, x["prompt_text"], enable_thinking=True) for x in payload[:4]]
        par = (
            verify_loop_off_parity(model, tok, sample_ps, max_new=24)
            if args.arm == "untouched"
            else verify_cached_vs_uncached_9b(model, tok, sample_ps[:2], max_new=16)
        )
        res = {
            "candidate": HARD9B_CANDIDATE, "arm": args.arm, "seed": args.seed,
            "preset": args.preset, "mode": args.mode, "passes": args.passes, "md_depths": args.md_depths,
            "n_trainable": info["n_trainable"], "max_trainable": args.budget_r * NUM_LAYERS_9B * PARAMS_PER_RANK_LAYER_9B,
            "ckpt_sha256": ckpt_sha, "base_rev": REV_9B, "parity": par,
        }
        (out_dir / f"verify_{args.tag}.json").write_text(json.dumps(res, indent=2))
        print(f"[VERIFY_ONLY {args.tag}] {json.dumps(res)}", flush=True)
        assert par["parity"], f"Parity check failed: {par}"
        return

    t0 = time.time()
    all_recs, all_stragglers, parity, n_trainable, ckpt_sha = [], [], None, 0, None
    if args.merge_only:
        assert args.merge_stage1, "--merge-only requires --merge-stage1 <comma-separated *_records.json>"
    else:
        n_gpus = max(1, torch.cuda.device_count())
        ret_dir = out_dir / f"shards_{args.tag}"
        ret_dir.mkdir(parents=True, exist_ok=True)
        args_dict = vars(args)
        if n_gpus == 1:
            worker_fn(0, 1, args_dict, payload, str(ret_dir))
        else:
            ctx = mp.get_context("spawn")
            procs = [ctx.Process(target=worker_fn, args=(g, n_gpus, args_dict, payload, str(ret_dir))) for g in range(n_gpus)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
                assert p.exitcode == 0

        for g in range(n_gpus):
            d = json.loads((ret_dir / f"shard_{g}.json").read_text())
            if d.get("parity") is not None:
                parity = d["parity"]
            n_trainable = d.get("n_trainable", n_trainable)
            ckpt_sha = d.get("ckpt_sha256", ckpt_sha)
            all_recs.extend(d["recs"])
            all_stragglers.extend(d.get("stragglers", []))

    if args.merge_stage1:
        seen_idx = {(r["task"], str(r["id"]), int(r["sample_k"])): i for i, r in enumerate(all_recs)}
        for mp_s in [p.strip() for p in args.merge_stage1.split(",") if p.strip()]:
            md = json.loads(Path(mp_s).read_text())
            if isinstance(md, dict) and ckpt_sha is None and md.get("ckpt_sha256"):
                ckpt_sha = md["ckpt_sha256"]
            s1_recs = md["records"] if isinstance(md, dict) and "records" in md else md
            for r in s1_recs:
                if "ans" not in r and "text" in r:
                    r = dict(r, ans=r["text"])
                if "has_think_end" not in r:
                    r = dict(r, has_think_end=1)
                k = (r.get("task", args.custom_task), str(r["id"]), int(r["sample_k"]))
                if k in seen_idx:
                    pi = seen_idx[k]
                    prev_sr = all_recs[pi].get("stop_reason")
                    new_sr = r.get("stop_reason")
                    if prev_sr == "repetition_loop" and new_sr != "repetition_loop":
                        all_recs[pi] = r
                        continue
                    if new_sr == "repetition_loop" and prev_sr != "repetition_loop":
                        continue
                    raise AssertionError(f"Duplicate record key on Stage-1/Stage-2 merge: {k}")
                seen_idx[k] = len(all_recs)
                all_recs.append(r)

    if all_stragglers or args.handoff_tokens > 0:
        sp = out_dir / f"{args.tag}_stragglers.json"
        sp.write_text(json.dumps(all_stragglers))
        print(f"[STAGE-1 HANDOFF] saved {len(all_stragglers)} unfinished stragglers -> {sp}", flush=True)

    # Emit blind-grader-compatible records JSON (matches the primary grader's schema)
    blind_records = {
        "candidate": HARD9B_CANDIDATE, "arm": args.arm, "seed": args.seed,
        "preset": args.preset, "mode": args.mode, "passes": args.passes,
        "ckpt_sha256": ckpt_sha, "base_rev": REV_9B, "n_handoff_pending": len(all_stragglers),
        "records": [
            {
                "task": r.get("task", args.custom_task), "id": r["id"], "sample_k": r["sample_k"],
                "text": r["ans"], "truncated": int(r["truncated"]),
                "stop_reason": r.get("stop_reason", "unknown"), "n_tok": r["n_tok"],
                "has_think_end": int(r.get("has_think_end", 1)),
            }
            for r in all_recs
        ],
    }
    rec_out = out_dir / f"{args.tag}_records.json"
    rec_out.write_text(json.dumps(blind_records))
    if args.save_records_json:
        Path(args.save_records_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_records_json).write_text(json.dumps(blind_records))

    summary = {
        "candidate": HARD9B_CANDIDATE, "tag": args.tag, "arm": args.arm, "seed": args.seed,
        "preset": args.preset, "mode": args.mode, "passes": args.passes, "md_depths": args.md_depths,
        "n_trainable": n_trainable, "max_trainable": args.budget_r * NUM_LAYERS_9B * PARAMS_PER_RANK_LAYER_9B,
        "ckpt_sha256": ckpt_sha, "base_rev": REV_9B, "parity": parity,
        "n_handoff_pending": len(all_stragglers),
        "total_s": round(time.time() - t0, 1), "tasks": {},
    }
    tot_c, tot_n, tot_tr, tot_r = 0.0, 0, 0, 0
    for tname in items_by_task:
        trecs = [r for r in all_recs if r["task"] == tname]
        if not trecs:
            continue
        bits = {}
        trunc_tot = sum(r["truncated"] for r in trecs)
        no_end = sum(1 - r.get("has_think_end", 1) for r in trecs)
        mean_tok = round(sum(r["n_tok"] for r in trecs) / len(trecs), 1)
        if tname in ("lcb_prev6", "lcb") and len(trecs) > 4:
            from concurrent.futures import ThreadPoolExecutor
            n_w = min(16, max(4, os.cpu_count() or 8))
            with ThreadPoolExecutor(max_workers=n_w) as ex:
                cs = list(ex.map(lambda r: grade_record(tname, r["ans"], r["truncated"], items_by_task[tname][r["id"]]), trecs))
            for r, c in zip(trecs, cs):
                r["correct"] = c
                bits.setdefault(r["id"], []).append(c)
        else:
            for r in trecs:
                item = items_by_task[tname][r["id"]]
                c = grade_record(tname, r["ans"], r["truncated"], item)
                r["correct"] = c
                bits.setdefault(r["id"], []).append(c)
        item_scores = {k: sum(v) / len(v) for k, v in bits.items()}
        c_sum = sum(item_scores.values())
        n_it = len(item_scores)
        tot_c += c_sum
        tot_n += n_it
        tot_tr += trunc_tot
        tot_r += len(trecs)
        acc = round(100.0 * c_sum / max(1, n_it), 2)
        tr_pct = round(100.0 * trunc_tot / max(1, len(trecs)), 2)
        sr_counts = {}
        for r in trecs:
            sr = r.get("stop_reason", "unknown")
            sr_counts[sr] = sr_counts.get(sr, 0) + 1
        summary["tasks"][tname] = {
            "correct": round(c_sum, 2), "n_items": n_it, "n_total_in_file": total_in_file.get(tname, n_it),
            "n_rollouts": len(trecs), "acc": acc,
            "trunc": trunc_tot, "trunc_pct": tr_pct, "stop_reasons": sr_counts,
            "no_think_end": no_end, "mean_tok": mean_tok, "max_tok": max(r["n_tok"] for r in trecs),
        }
        (out_dir / f"{args.tag}_{tname}_bits.json").write_text(json.dumps(item_scores))
        print(f"[RESULT {args.tag} {tname:10s}] {c_sum:5.1f}/{n_it:3d} (of {total_in_file.get(tname, n_it)}) = {acc:6.2f}% | trunc={trunc_tot}/{len(trecs)} ({tr_pct:.2f}%) sr={sr_counts} mean_tok={mean_tok}", flush=True)
    summary["pooled"] = {
        "correct": round(tot_c, 2), "n_items": tot_n,
        "acc": round(100.0 * tot_c / max(1, tot_n), 2),
        "trunc": tot_tr, "n_rollouts": tot_r,
        "trunc_pct": round(100.0 * tot_tr / max(1, tot_r), 2),
    }
    (out_dir / f"summary_{args.tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE {args.tag}] pooled={summary['pooled']} total_s={summary['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
