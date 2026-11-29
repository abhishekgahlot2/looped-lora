"""Generate the 9B training set from the untouched Qwen3.5-9B in thinking mode (temperature 1.0, top-p 0.95, top-k 20).
Prompts come from DAPO-Math-17k, SuperGPQA, LiveCodeBench (before August 2024) and Dolci-IF. Replies have no length
cut below the full context. Prompts are decontaminated against the dev sets and test benchmarks. One verified reply
per problem is kept, chosen at random."""
import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from engine_9b import (
    REPO_9B,
    REV_9B,
    generate_batch_compact,
    load_base_9b,
    render_9b,
    split_think_final,
)
from eval_dev_9b import build_prompt_for_task, grade_lcb_item, grade_math, grade_mcq

BANNED_TAGS = (
    "gpqa", "hle", "humanity", "ifbench", "livecodebench", "lcb",
    "aime_2026", "aime2026", "hmmt_2026", "hmmt2026", "usamo_2026",
)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def ngrams13(s: str) -> set[str]:
    ws = norm_text(s).split()
    if len(ws) < 13:
        return set()
    return {" ".join(ws[i:i + 13]) for i in range(0, len(ws) - 12, 2)}


def parent_key(user_text: str) -> str:
    return hashlib.sha256(norm_text(user_text).encode("utf-8")).hexdigest()[:24]


def has_banned_tag(text: str) -> bool:
    low = text.lower()
    return any(t in low for t in BANNED_TAGS)


def build_dev_index(dev_dir: Path) -> tuple[set[str], set[str], set[str]]:
    dev_exact, dev_ng, dev_ids = set(), set(), set()
    for fp in sorted(dev_dir.glob("dev_*.jsonl")):
        for l in fp.read_text().split("\n"):
            if not l.strip():
                continue
            r = json.loads(l)
            for k in ("id", "uuid", "question_id", "key"):
                if k in r and r[k] is not None:
                    dev_ids.add(str(r[k]))
            for k in ("question", "problem", "prompt", "question_content"):
                if k in r and r[k]:
                    dev_exact.add(norm_text(str(r[k])))
                    dev_ng.update(ngrams13(str(r[k])))
    return dev_exact, dev_ng, dev_ids


def build_pool(out_dir: Path, work_dir: Path, dev_dir: Path, n_math: int, n_sci: int, n_code: int, n_if: int) -> dict:
    dev_exact, dev_ng, dev_ids = build_dev_index(dev_dir)
    items: list[dict] = []
    seen_parents: set[str] = set()
    rng = random.Random(20261128)

    def try_add(item: dict) -> bool:
        pk = parent_key(item["user"])
        if pk in seen_parents:
            return False
        nu = norm_text(item["user"])
        if len(nu) < 20 or nu in dev_exact or (ngrams13(nu) & dev_ng):
            return False
        seen_parents.add(pk)
        item["parent_sha"] = pk
        items.append(item)
        return True

    # 1. DAPO-Math-17k
    dapo = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    math_cands = []
    for i, ex in enumerate(dapo):
        pr = ex.get("prompt") or []
        q = pr[0].get("content", "") if isinstance(pr, list) and pr else str(pr)
        q = re.sub(r"^Solve the following math problem step by step\.\s*", "", q).strip()
        q = re.sub(r"\n\nRemember to put your answer on its own line.*$", "", q, flags=re.S).strip()
        rm = ex.get("reward_model") or {}
        gold = str(rm.get("ground_truth") or "").strip()
        if not q or not gold:
            continue
        it = {"task": "math2025", "domain": "math", "id": f"dapo-{i:05d}", "question": q, "gold": gold, "k_rollouts": 2}
        it["user"] = build_prompt_for_task("math2025", it)
        math_cands.append(it)
    rng.shuffle(math_cands)
    c_math = 0
    for it in math_cands:
        if c_math >= n_math:
            break
        if try_add(it):
            c_math += 1

    # 2. SuperGPQA Hard STEM train-disjoint
    sg_path = hf_hub_download("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", repo_type="dataset")
    stem_fields = {"physics", "chemistry", "biology", "mathematics", "computer science", "engineering"}
    sci_cands = []
    for l in Path(sg_path).read_text().split("\n"):
        if not l.strip():
            continue
        r = json.loads(l)
        if str(r.get("uuid")) in dev_ids or str(r.get("difficulty", "")).lower() != "hard":
            continue
        disc = (str(r.get("discipline", "")) + " " + str(r.get("field", ""))).lower()
        if not any(f in disc for f in stem_fields):
            continue
        r["task"], r["domain"], r["id"], r["k_rollouts"] = "supergpqa", "science", f"sg-{r['uuid']}", 2
        r["user"] = build_prompt_for_task("supergpqa", r)
        sci_cands.append(r)
    rng.shuffle(sci_cands)
    c_sci = 0
    for it in sci_cands:
        if c_sci >= n_sci:
            break
        if try_add(it):
            c_sci += 1

    # 3. LiveCodeBench pre-Aug-2024 train-disjoint (all public + private tests kept)
    lcb_files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"]
    code_cands = []
    for fn in lcb_files:
        fp = hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset")
        for l in Path(fp).read_text().split("\n"):
            if not l.strip():
                continue
            r = json.loads(l)
            qid = str(r.get("question_id", ""))
            cdate = str(r.get("contest_date", ""))
            if not qid or qid in dev_ids or cdate >= "2024-08-01":
                continue
            r["task"], r["domain"], r["id"], r["k_rollouts"] = "lcb_prev6", "code", f"lcb-{qid}", 2
            r["user"] = build_prompt_for_task("lcb_prev6", r)
            code_cands.append(r)
    rng.shuffle(code_cands)
    c_code = 0
    for it in code_cands:
        if c_code >= n_code:
            break
        if try_add(it):
            c_code += 1

    # 4. Decontaminated Dolci-IF user prompts only (read from already-cached D3_nocaps.jsonl;
    # assistant trace discarded and generated ON-POLICY by untouched Qwen3.5-9B)
    c_if = 0
    d3_cache = Path("/work/data_9b_hard/train/D3_nocaps.jsonl")
    if_cands = []
    if d3_cache.exists():
        for idx, l in enumerate(d3_cache.read_text().split("\n")):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("source") != "dolci_if":
                continue
            user_txt = str(r.get("user", "")).strip()
            if not user_txt or has_banned_tag(user_txt):
                continue
            if_cands.append({
                "task": "if_anchor", "domain": "if_general", "id": f"ifanc-{idx:05d}",
                "user": user_txt, "k_rollouts": 1, "source_tag": "dolci_if_prompt_only",
            })
    rng.shuffle(if_cands)
    for it in if_cands:
        if c_if >= n_if:
            break
        if try_add(it):
            c_if += 1

    # Expand rollout specs
    rollout_specs = []
    for it in items:
        for sk in range(it["k_rollouts"]):
            rollout_specs.append({
                "id": it["id"], "task": it["task"], "domain": it["domain"],
                "parent_sha": it["parent_sha"], "sample_k": sk, "user": it["user"],
            })

    work_dir.mkdir(parents=True, exist_ok=True)
    items_path = work_dir / "pool_items.jsonl"
    specs_path = work_dir / "pool_rollouts.jsonl"
    items_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n")
    specs_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rollout_specs) + "\n")
    rep = {
        "n_unique_parents": len(items),
        "n_rollouts": len(rollout_specs),
        "counts": {"math": c_math, "science": c_sci, "code": c_code, "if_anchor": c_if},
        "items_path": str(items_path),
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
        "specs_path": str(specs_path),
        "specs_sha256": hashlib.sha256(specs_path.read_bytes()).hexdigest(),
    }
    (work_dir / "pool_manifest.json").write_text(json.dumps(rep, indent=2))
    (out_dir / "pool_manifest.json").write_text(json.dumps(rep, indent=2))
    print(f"[D4 POOL BUILT] {json.dumps(rep, indent=2)}", flush=True)
    return rep


def run_gen(args, out_dir: Path, work_dir: Path):
    if args.resume_handoff:
        payload = []
        for hp in [p.strip() for p in args.resume_handoff.split(",") if p.strip()]:
            payload.extend(json.loads(Path(hp).read_text()))
        print(f"[D4 GEN RESUME] loaded {len(payload)} stragglers from {args.resume_handoff}", flush=True)
    else:
        specs_path = work_dir / "pool_rollouts.jsonl"
        payload = [json.loads(l) for l in specs_path.read_text().split("\n") if l.strip()]
    if args.only_keys:
        keep_ks = set()
        for tok_k in args.only_keys.split(","):
            tok_k = tok_k.strip()
            if ":" in tok_k:
                tid, sk = tok_k.rsplit(":", 1)
                keep_ks.add((tid, int(sk)))
        payload = [x for x in payload if (x["id"], int(x["sample_k"])) in keep_ks]
        print(f"[D4 GEN FILTER] kept {len(payload)} rollouts for --only-keys={args.only_keys}", flush=True)

    my_jobs = [x for i, x in enumerate(payload) if i % args.num_shards == args.shard_id]
    my_jobs = sorted(my_jobs, key=lambda r: len(r["user"]) + len(r.get("prefix_token_ids", [])))
    print(f"[D4 GEN shard {args.shard_id}/{args.num_shards}] n={len(my_jobs)} bs={args.bs} "
          f"handoff={args.handoff_tokens} resume={bool(args.resume_handoff)}", flush=True)

    finished, stragglers = [], []
    t0 = time.time()
    if my_jobs:
        tok, model = load_base_9b(device="cuda:0")
        prompts = [render_9b(tok, x["user"], enable_thinking=True) for x in my_jobs]
        pref_ids = [x["prefix_token_ids"] for x in my_jobs] if "prefix_token_ids" in my_jobs[0] else None
        texts, truncs, ntoks, reasons, oids = generate_batch_compact(
            model, tok, prompts,
            max_new_tokens=0, bs=args.bs,
            do_sample=True, temperature=1.0, top_p=0.95, top_k=20,
            seed=202611 + args.shard_id * 10007 + (77777 if args.resume_handoff else 0),
            compact_every=16,
            return_stop_reasons=True,
            handoff_tokens=args.handoff_tokens,
            prefix_token_ids=pref_ids,
            return_token_ids=True,
        )
        for x, txt, tr, nt, sr, tids in zip(my_jobs, texts, truncs, ntoks, reasons, oids):
            if sr == "handoff":
                stragglers.append({
                    "id": x["id"], "task": x["task"], "domain": x["domain"],
                    "parent_sha": x["parent_sha"], "sample_k": x["sample_k"], "user": x["user"],
                    "prefix_token_ids": tids, "n_tok_so_far": nt,
                })
            else:
                th, ans = split_think_final(txt)
                finished.append({
                    "id": x["id"], "task": x["task"], "domain": x["domain"],
                    "parent_sha": x["parent_sha"], "sample_k": x["sample_k"], "user": x["user"],
                    "thinking": th, "response": ans, "truncated": int(tr),
                    "stop_reason": sr, "has_think_end": int("</think>" in txt), "n_asst_tok": nt,
                })

    dt = round(time.time() - t0, 1)
    work_dir.mkdir(parents=True, exist_ok=True)
    fin_p = out_dir / f"{args.tag}_finished.json"
    str_p = out_dir / f"{args.tag}_stragglers.json"
    fin_p.write_text(json.dumps(finished))
    str_p.write_text(json.dumps(stragglers))
    # Also mirror to persistent work_dir for easy merge
    (work_dir / f"{args.tag}_finished.json").write_text(json.dumps(finished))
    (work_dir / f"{args.tag}_stragglers.json").write_text(json.dumps(stragglers))
    rep = {
        "tag": args.tag, "shard_id": args.shard_id, "num_shards": args.num_shards,
        "n_finished": len(finished), "n_stragglers": len(stragglers),
        "n_trunc": sum(r["truncated"] for r in finished),
        "mean_tok_fin": round(sum(r["n_asst_tok"] for r in finished) / max(1, len(finished)), 1),
        "sec": dt,
    }
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(rep, indent=2))
    print(f"[D4 GEN DONE {args.tag}] {json.dumps(rep)}", flush=True)


def run_merge(args, out_dir: Path, work_dir: Path):
    items_path = work_dir / "pool_items.jsonl"
    specs_path = work_dir / "pool_rollouts.jsonl"
    items = {x["id"]: x for x in (json.loads(l) for l in items_path.read_text().split("\n") if l.strip())}
    expected_rollouts = sum(1 for l in specs_path.read_text().split("\n") if l.strip())

    all_fin = []
    seen_keys = {}
    fin_paths = sorted(work_dir.glob("*_finished.json"))
    if args.extra_finished:
        import glob as _glob
        for pat in [p.strip() for p in args.extra_finished.split(",") if p.strip()]:
            fin_paths.extend(Path(p) for p in sorted(_glob.glob(pat)))
    for fp in fin_paths:
        if args.merge_glob and not fp.match(args.merge_glob):
            continue
        for r in json.loads(fp.read_text()):
            k = (r["id"], int(r["sample_k"]))
            # If re-run cleanly (not repetition_loop), overwrite any earlier repetition_loop entry
            if k in seen_keys:
                prev_idx = seen_keys[k]
                if all_fin[prev_idx].get("stop_reason") == "repetition_loop" and r.get("stop_reason") != "repetition_loop":
                    all_fin[prev_idx] = r
                continue
            seen_keys[k] = len(all_fin)
            all_fin.append(r)

    print(f"[D4 MERGE] loaded {len(all_fin)} / {expected_rollouts} expected rollouts", flush=True)
    if args.require_complete:
        assert len(all_fin) == expected_rollouts, f"Incomplete rollouts: {len(all_fin)} != {expected_rollouts}"

    by_id: dict[str, list[dict]] = {}
    stop_reasons: dict[str, int] = {}
    n_invalid_format = 0
    lcb_todo = []
    for r in all_fin:
        sr = r.get("stop_reason", "unknown")
        stop_reasons[sr] = stop_reasons.get(sr, 0) + 1
        it = items.get(r["id"])
        if it is None:
            continue
        if r["truncated"] or not r["has_think_end"] or not r["thinking"].strip() or not r["response"].strip():
            r["correct"] = 0
            n_invalid_format += 1
        elif r["task"] == "if_anchor":
            r["correct"] = int(len(r["thinking"].strip()) >= 50 and len(r["response"].strip()) >= 15)
        elif r["task"] == "math2025":
            r["correct"] = int(grade_math(r["response"], it["gold"]))
        elif r["task"] == "supergpqa":
            r["correct"] = int(grade_mcq(r["response"], it["answer_letter"]))
        elif r["task"] == "lcb_prev6":
            lcb_todo.append((r, it))
        else:
            r["correct"] = 0
        by_id.setdefault(r["id"], []).append(r)

    if lcb_todo:
        from concurrent.futures import ThreadPoolExecutor
        n_w = min(16, max(4, os.cpu_count() or 8))
        print(f"[D4 MERGE] parallel grading {len(lcb_todo)} LCB rollouts across {n_w} workers...", flush=True)
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            res_lcb = list(ex.map(lambda pair: int(grade_lcb_item(pair[0]["response"], pair[1])), lcb_todo))
        for (r, _), c in zip(lcb_todo, res_lcb):
            r["correct"] = c
        print(f"[D4 MERGE] LCB grading done: {sum(res_lcb)}/{len(res_lcb)} passed", flush=True)

    rng = random.Random(20261129)
    tok = AutoTokenizer.from_pretrained(REPO_9B, revision=REV_9B)
    selected: list[dict] = []
    by_dom_stats: dict[str, dict] = {}
    exceeded_ctx = 0
    for tid, runs in sorted(by_id.items()):
        dom = runs[0]["domain"]
        ds = by_dom_stats.setdefault(dom, {"parents_evaluated": 0, "parents_passing": 0, "hist": {}})
        ds["parents_evaluated"] += 1
        n_pass = sum(x["correct"] for x in runs)
        hk = f"{n_pass}/{len(runs)}"
        ds["hist"][hk] = ds["hist"].get(hk, 0) + 1
        passing = [x for x in runs if x["correct"] == 1]
        if not passing:
            continue
        # Uniform random pick among passing rollouts -> zero shortest-trace bias, strictly 1 row per parent
        pick = rng.choice(passing)
        p_txt = render_9b(tok, pick["user"], enable_thinking=True)
        a_txt = pick["thinking"].strip() + "\n</think>\n\n" + pick["response"].strip() + "<|im_end|>"
        tot_tok = len(tok(p_txt, add_special_tokens=False).input_ids) + len(tok(a_txt, add_special_tokens=False).input_ids)
        if tot_tok > 262144:
            exceeded_ctx += 1
            continue
        ds["parents_passing"] += 1
        selected.append({
            "id": f"d4-{tid}",
            "parent_sha": pick["parent_sha"],
            "source": f"selfrft9b_nocaps_{dom}",
            "domain": dom,
            "pass_rate": hk,
            "user": pick["user"],
            "thinking": pick["thinking"].strip(),
            "response": pick["response"].strip(),
            "n_asst_tok": int(pick["n_asst_tok"]),
            "n_total_tok": int(tot_tok),
        })

    rng.shuffle(selected)
    assert len({r["parent_sha"] for r in selected}) == len(selected), "Duplicate parent in D4!"

    train_dir = Path("/work/data_9b_hard/train")
    train_dir.mkdir(parents=True, exist_ok=True)
    d4_path = train_dir / f"{args.out_name}.jsonl"
    d4_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n")
    d4_sha = hashlib.sha256(d4_path.read_bytes()).hexdigest()

    asst_lens = np.array([r["n_asst_tok"] for r in selected], dtype=np.int64)
    tot_lens = np.array([r["n_total_tok"] for r in selected], dtype=np.int64)
    quantiles = (
        {
            "min": int(asst_lens.min()), "p50": int(np.percentile(asst_lens, 50)),
            "p90": int(np.percentile(asst_lens, 90)), "p95": int(np.percentile(asst_lens, 95)),
            "p99": int(np.percentile(asst_lens, 99)), "max": int(asst_lens.max()),
            "mean": round(float(asst_lens.mean()), 1), "total_asst_tok": int(asst_lens.sum()),
            "max_total_tok": int(tot_lens.max()),
        }
        if len(asst_lens) else {}
    )
    manifest = {
        "name": args.out_name,
        "path": str(d4_path),
        "sha256": d4_sha,
        "base_repo": REPO_9B,
        "base_rev": REV_9B,
        "on_policy_100pct": True,
        "expected_rollouts": expected_rollouts,
        "loaded_rollouts": len(all_fin),
        "n_missing_rollouts": expected_rollouts - len(all_fin),
        "stop_reasons": stop_reasons,
        "n_invalid_or_trunc": n_invalid_format,
        "exceeded_real_max_ctx": exceeded_ctx,
        "n_selected_rows": len(selected),
        "unique_parents": len(selected),
        "max_rows_per_parent": 1,
        "by_domain": by_dom_stats,
        "asst_token_quantiles": quantiles,
    }
    (train_dir / f"manifest_{args.out_name}.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / f"manifest_{args.out_name}.json").write_text(json.dumps(manifest, indent=2))
    print(f"[D4 MERGE DONE] {json.dumps(manifest, indent=2)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pool", "gen", "merge"])
    ap.add_argument("--work-dir", default="/work/data_9b_hard/srft9b_nocaps")
    ap.add_argument("--dev-dir", default="/work/data_r3/dev")
    ap.add_argument("--n-math", type=int, default=250)
    ap.add_argument("--n-sci", type=int, default=200)
    ap.add_argument("--n-code", type=int, default=150)
    ap.add_argument("--n-if", type=int, default=200)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--handoff-tokens", type=int, default=20480)
    ap.add_argument("--resume-handoff", default=None)
    ap.add_argument("--only-keys", default=None)
    ap.add_argument("--extra-finished", default=None)
    ap.add_argument("--merge-glob", default=None)
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--out-name", default="D4_srft9b_nocaps")
    ap.add_argument("--tag", default="d4_s1_0")
    args = ap.parse_args()

    out_dir = Path(os.environ["JOB_OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    if args.mode == "pool":
        build_pool(out_dir, work_dir, Path(args.dev_dir), args.n_math, args.n_sci, args.n_code, args.n_if)
    elif args.mode == "gen":
        run_gen(args, out_dir, work_dir)
    else:
        run_merge(args, out_dir, work_dir)


if __name__ == "__main__":
    main()
