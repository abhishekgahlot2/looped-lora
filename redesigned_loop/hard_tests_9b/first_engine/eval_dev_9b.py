"""Dev evaluation for Qwen3.5-9B on the 2025 hard dev sets: math, SuperGPQA, LiveCodeBench before v6 and IFEval.
Answers are checked by programs. Replies run to the full context by default, and every stop reason is logged."""
import argparse
import base64
import json
import multiprocessing as mp
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import sympy as sp
import torch

from engine_9b import (
    generate_batch_compact,
    load_base_9b,
    render_9b,
    split_think_final,
    verify_loop_off_parity,
)
from ifeval_grader import grade_ifeval_prompt
from loops_9b import (
    build_loop_9b,
    get_preset_9b,
    install_multidepth_tails,
    remove_hooks,
    set_depths,
)


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth, i = 0, idx + 7
        start = i
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
            i += 1
    m = re.findall(r"(?:final answer is|answer:|therefore,?)\s*\$?([^\n$.]+)", text, re.I)
    if m:
        return m[-1].strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.rstrip(".")


def grade_math(pred_text: str, gold: str) -> int:
    pred = extract_boxed(pred_text)
    if not pred:
        return 0
    np_, ng_ = norm_math(pred), norm_math(str(gold))
    if np_ == ng_:
        return 1
    try:
        def to_expr(x: str):
            x = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", x)
            x = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", x)
            x = x.replace("^", "**").replace("\\pi", "pi").replace("\\cdot", "*")
            return sp.sympify(x)
        ep, eg = to_expr(np_), to_expr(ng_)
        if sp.simplify(ep - eg) == 0:
            return 1
    except Exception:
        pass
    return 0


def grade_mcq(pred_text: str, gold_letter: str) -> int:
    gold = gold_letter.strip().upper()
    b = extract_boxed(pred_text).strip().upper()
    m = re.search(r"\b([A-J])\b", b)
    if m:
        return int(m.group(1) == gold)
    m2 = re.findall(r"(?:answer|option|choice)\s*(?:is|:)\s*\(?([A-J])\)?", pred_text, re.I)
    if m2:
        return int(m2[-1].upper() == gold)
    m3 = re.findall(r"\b([A-J])\b", pred_text[-120:])
    return int(bool(m3) and m3[-1].upper() == gold)


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _decode_lcb_tests(raw) -> list[dict]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        for fn in (
            lambda s: json.loads(s),
            lambda s: json.loads(zlib.decompress(base64.b64decode(s.encode())).decode()),
            lambda s: pickle.loads(zlib.decompress(base64.b64decode(s.encode()))),
        ):
            try:
                obj = fn(raw)
                if isinstance(obj, str):
                    obj = json.loads(obj)
                if isinstance(obj, list):
                    return obj
            except Exception:
                pass
    return []


def grade_lcb_item(pred_text: str, item: dict, timeout_s: float = 6.0) -> int:
    """Grade against all public and all private test cases (zero test-count slice/cap)."""
    code = extract_python_code(pred_text)
    if not code:
        return 0
    raw_tests = _decode_lcb_tests(item.get("public_test_cases")) + _decode_lcb_tests(item.get("private_test_cases"))
    tests, seen = [], set()
    for tc in raw_tests:
        if not isinstance(tc, dict):
            continue
        sig = (str(tc.get("input", "")), str(tc.get("output", "")), str(tc.get("testtype", "stdin")))
        if sig not in seen:
            seen.add(sig)
            tests.append(tc)
    if not tests:
        return 0
    meta = item.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    func_name = (meta or {}).get("func_name")

    LCB_PRELUDE = (
        "from typing import *\nfrom collections import *\nfrom itertools import *\n"
        "from functools import *\nfrom bisect import *\nfrom heapq import *\n"
        "from math import *\nimport math, bisect, heapq, itertools, functools, collections, operator, re, string, sys\n"
        "sys.setrecursionlimit(200000)\n"
        "if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sol_p = td_p / "sol.py"
        sol_p.write_text((LCB_PRELUDE + code) if func_name else code)
        run_p = td_p / "run_fn.py"
        if func_name:
            run_p.write_text(
                f"import json, sys\nfrom pathlib import Path\nfrom sol import *\n"
                f"sys.setrecursionlimit(200000)\n"
                f"if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
                f"raw = Path('inp.txt').read_text()\n"
                f"args = [json.loads(l) for l in raw.splitlines() if l.strip()]\n"
                f"fn = globals().get({func_name!r})\n"
                f"if fn is None and 'Solution' in globals(): fn = getattr(Solution(), {func_name!r})\n"
                f"res = fn(*args)\nprint(json.dumps(res))\n"
            )
        for tc in tests:
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            t_type = tc.get("testtype", "stdin")
            try:
                if t_type == "functional" and func_name:
                    (td_p / "inp.txt").write_text(inp)
                    r = subprocess.run([sys.executable, str(run_p)], cwd=td, capture_output=True, text=True, timeout=timeout_s)
                    if r.returncode != 0:
                        return 0
                    try:
                        if json.loads(r.stdout.strip()) != json.loads(exp):
                            return 0
                    except Exception:
                        if r.stdout.strip() != exp:
                            return 0
                else:
                    r = subprocess.run([sys.executable, str(sol_p)], input=inp, cwd=td, capture_output=True, text=True, timeout=timeout_s)
                    if r.returncode != 0:
                        return 0
                    got_lines = [l.strip() for l in r.stdout.strip().splitlines() if l.strip()]
                    exp_lines = [l.strip() for l in exp.splitlines() if l.strip()]
                    if got_lines != exp_lines:
                        return 0
            except Exception:
                return 0
    return 1


def build_prompt_for_task(task: str, item: dict) -> str:
    if task == "math2025":
        return f"{item['question']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    if task == "supergpqa":
        opts = "\n".join(f"({chr(65+i)}) {o}" for i, o in enumerate(item["options"]))
        return (
            f"{item['question']}\n\nOptions:\n{opts}\n\n"
            "Reason step by step and put only the final option letter inside \\boxed{}."
        )
    if task == "lcb_prev6":
        starter = item.get("starter_code") or ""
        extra = f"\nStarter code:\n```python\n{starter}\n```\n" if starter.strip() else "\nRead from standard input and write to standard output.\n"
        return (
            f"Solve the following competitive programming problem in Python 3.\n\n"
            f"{item['question_content']}\n{extra}"
            "Provide your final complete Python 3 solution inside a ```python ... ``` code block."
        )
    if task == "ifeval":
        return str(item["prompt"])
    raise ValueError(task)


def worker_fn(gpu_id: int, world: int, args_dict: dict, tasks_payload: list[dict], ret_dir: str):
    torch.cuda.set_device(gpu_id)
    tok, model = load_base_9b(device=f"cuda:{gpu_id}")
    preset = args_dict["preset"]
    cfg = get_preset_9b(preset, budget_r_all=args_dict["budget_r"], alpha_init=args_dict["alpha_init"])
    info = build_loop_9b(model, cfg, seed=args_dict["seed"])

    if args_dict["ckpt"]:
        sd = torch.load(args_dict["ckpt"], map_location="cpu", weights_only=True)
        trainable = info["trainable"]
        assert set(sd.keys()) == set(trainable.keys()), "Checkpoint key mismatch!"
        with torch.no_grad():
            for n, p in trainable.items():
                p.copy_(sd[n].to(device=p.device, dtype=p.dtype))
    remove_hooks(info)
    model.eval()

    mode = args_dict["mode"]
    if cfg.blocks:
        P = cfg.blocks[-1].max_passes
        if mode == "single":
            set_depths(info, [args_dict["passes"]] * len(cfg.blocks))
        elif mode in ("prob_avg", "logprob_avg", "loopcd"):
            depths = [int(x) for x in args_dict["md_depths"].split(",")]
            head = install_multidepth_tails(model, info, depths)
            head.mode = mode
            head.weights = [1.0 / len(depths)] * len(depths)
            head.cd_lam = args_dict["cd_lam"]
            set_depths(info, [max(depths)] * len(cfg.blocks))

    parity = None
    if gpu_id == 0 and args_dict["check_parity"] and preset == "untouched":
        sample_ps = [render_9b(tok, x["prompt_text"], enable_thinking=True) for x in tasks_payload[:4]]
        parity = verify_loop_off_parity(model, tok, sample_ps, max_new=24)
        print(f"[parity untouched 9B vs HF] {parity}", flush=True)

    my_jobs = [x for i, x in enumerate(tasks_payload) if i % world == gpu_id]
    my_jobs = sorted(my_jobs, key=lambda r: len(r["prompt_text"]))
    t0 = time.time()
    recs = []
    prompts = [render_9b(tok, x["prompt_text"], enable_thinking=True) for x in my_jobs]
    # 0 => the model's maximum context from its config (262,144 - prefill_len)
    mnew = args_dict["max_new"] if args_dict["max_new"] > 0 else 0
    print(f"[gpu {gpu_id}] mixed_tasks n={len(my_jobs)} bs={args_dict['bs']} max_new={'MODEL_REAL_MAX_CTX' if mnew == 0 else mnew}", flush=True)
    texts, truncs, ntoks, reasons = generate_batch_compact(
        model, tok, prompts,
        max_new_tokens=mnew, bs=args_dict["bs"],
        do_sample=(not args_dict["greedy"]),
        temperature=args_dict["temp"], top_p=0.95, top_k=20,
        seed=args_dict["eval_seed"] + gpu_id * 10007,
        compact_every=16,
        return_stop_reasons=True,
    )
    for x, txt, tr, nt, sr in zip(my_jobs, texts, truncs, ntoks, reasons):
        _, ans = split_think_final(txt)
        recs.append({
            "task": x["task"], "id": x["id"], "sample_k": x["sample_k"],
            "truncated": int(tr), "stop_reason": sr, "n_tok": nt, "has_think_end": int("</think>" in txt),
            "ans": ans, "raw_len": len(txt),
        })
    dt = time.time() - t0
    ntoks_all = [r["n_tok"] for r in recs]
    truncs_all = [r["truncated"] for r in recs]
    Path(ret_dir, f"shard_{gpu_id}.json").write_text(json.dumps({
        "gpu": gpu_id, "sec": round(dt, 1), "n": len(recs), "parity": parity, "recs": recs,
    }))
    print(f"[gpu {gpu_id}] finished {len(recs)} items in {dt:.1f}s (mean_tok={sum(ntoks_all)/max(1,len(ntoks_all)):.0f}, trunc={sum(truncs_all)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--budget-r", type=int, default=4)
    ap.add_argument("--alpha-init", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--mode", default="single", choices=["single", "prob_avg", "logprob_avg", "loopcd"])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--md-depths", default="1,2")
    ap.add_argument("--cd-lam", type=float, default=0.25)
    ap.add_argument("--tasks", default="math2025,supergpqa,lcb_prev6,ifeval")
    ap.add_argument("--limit", type=int, default=0, help="0 = ALL items in dev file (no silent slice)")
    ap.add_argument("--math-k", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=0, help="0 = model real max_position_embeddings - prefill_len (262,144)")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--eval-seed", type=int, default=2026)
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tag", default="eval9b")
    args = ap.parse_args()

    out_dir = Path(os.environ["JOB_OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_dir = Path("/work/data_r3/dev")

    items_by_task = {}
    total_in_file = {}
    payload = []
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        fp = dev_dir / f"dev_{task}.jsonl"
        rows = [json.loads(l) for l in fp.read_text().split("\n") if l.strip()]
        total_in_file[task] = len(rows)
        if args.limit > 0:
            print(f"[NOTICE] Explicit --limit={args.limit} requested on {task}: evaluating {min(args.limit, len(rows))}/{len(rows)} rows", flush=True)
            rows = rows[:args.limit]
        items_by_task[task] = {str(r.get("id") or r.get("uuid") or r.get("question_id") or r.get("key") or i): r for i, r in enumerate(rows)}
        k_rep = args.math_k if task == "math2025" else 1
        for i, r in enumerate(rows):
            rid = str(r.get("id") or r.get("uuid") or r.get("question_id") or r.get("key") or i)
            pt = build_prompt_for_task(task, r)
            for sk in range(k_rep):
                payload.append({"task": task, "id": rid, "sample_k": sk, "prompt_text": pt})

    if args.num_shards > 1:
        payload = [x for i, x in enumerate(payload) if i % args.num_shards == args.shard_id]

    n_gpus = max(1, torch.cuda.device_count())
    ret_dir = out_dir / f"shards_{args.tag}"
    ret_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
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

    all_recs, parity = [], None
    for g in range(n_gpus):
        d = json.loads((ret_dir / f"shard_{g}.json").read_text())
        if d.get("parity") is not None:
            parity = d["parity"]
        all_recs.extend(d["recs"])

    summary = {
        "tag": args.tag, "preset": args.preset, "ckpt": args.ckpt, "mode": args.mode,
        "passes": args.passes, "md_depths": args.md_depths, "parity": parity,
        "total_s": round(time.time() - t0, 1), "tasks": {},
    }
    tot_c, tot_n, tot_tr, tot_r = 0.0, 0, 0, 0
    for tname in items_by_task:
        trecs = [r for r in all_recs if r["task"] == tname]
        if not trecs:
            continue
        bits = {}
        trunc_tot = sum(r["truncated"] for r in trecs)
        no_end = sum(1 - r["has_think_end"] for r in trecs)
        mean_tok = round(sum(r["n_tok"] for r in trecs) / len(trecs), 1)
        for r in trecs:
            item = items_by_task[tname][r["id"]]
            if r["truncated"] or not r["ans"]:
                c = 0
            elif tname == "math2025":
                c = grade_math(r["ans"], item["gold"])
            elif tname == "supergpqa":
                c = grade_mcq(r["ans"], item["answer_letter"])
            elif tname == "lcb_prev6":
                c = grade_lcb_item(r["ans"], item)
            elif tname == "ifeval":
                _, ok = grade_ifeval_prompt(r["ans"], item["instruction_id_list"], item["kwargs"])
                c = int(ok)
            else:
                c = 0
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
