"""Build the Qwen3.5-9B training corpora from other models' verified solutions (D2_nocaps.jsonl and D3_nocaps.jsonl).
Each problem gives one row, with no length cut below the 262,144-token context. Rows are decontaminated against the
dev sets (exact and 13-gram matches) and the test benchmarks. manifest_nocaps.json records counts, token-length
quantiles and sha256 hashes."""
import hashlib
import json
import os
import random
import re
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

from engine_9b import REPO_9B, REV_9B, render_9b
from eval_dev_9b import grade_lcb_item, grade_math, grade_mcq

BANNED_TAGS = (
    "gpqa", "hle", "humanity", "ifbench", "livecodebench", "lcb",
    "aime_2026", "aime2026", "hmmt_2026", "hmmt2026", "usamo_2026",
)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def parent_key(u: str) -> str:
    return hashlib.sha256(norm_text(u).encode("utf-8")).hexdigest()[:16]


def ngrams13(s: str) -> set[str]:
    ws = norm_text(s).split()
    if len(ws) < 13:
        return set()
    return {" ".join(ws[i:i + 13]) for i in range(0, len(ws) - 12, 2)}


def split_think_response(text: str) -> tuple[str, str]:
    text = text.strip()
    m = re.search(r"<think>(.*?)</think>(.*)", text, re.S)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", text


def extract_user_think_resp(row: dict, mode: str) -> tuple[str, str, str, str] | None:
    if mode == "openmath":
        u = str(row.get("problem") or "").strip()
        gen = str(row.get("generated_solution") or "").strip()
        th, rp = split_think_response(gen)
        if u and th and rp:
            return u, th, rp, str(row.get("problem_source") or "openmath")
        return None
    if mode == "opencode":
        u = str(row.get("input") or "").strip()
        gen = str(row.get("output") or "").strip()
        th, rp = split_think_response(gen)
        src = str(row.get("source") or row.get("dataset") or "opencode")
        if u and th and rp:
            return u, th, rp, src
        return None
    if mode == "openthoughts":
        conv = row.get("conversations") or []
        if len(conv) < 2:
            return None
        u = str(conv[0].get("value") or "").strip()
        gen = str(conv[1].get("value") or "").strip()
        th, rp = split_think_response(gen)
        src = f"{row.get('domain', '')}:{row.get('source', '')}"
        if u and th and rp:
            return u, th, rp, src
        return None
    if mode == "dolci":
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            return None
        u = next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), "")
        a = next((m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"), "")
        th, rp = split_think_response(str(a))
        src = str(row.get("source") or "dolci")
        if u and th and rp:
            return str(u).strip(), th, rp, src
        return None
    return None


def token_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    lens = sorted(r["n_tot_tok_9b"] for r in rows)
    n = len(lens)
    return {
        "n": n,
        "tot_asst_tok": sum(r["n_asst_tok_9b"] for r in rows),
        "min": lens[0],
        "p50": lens[n // 2],
        "p90": lens[int(0.90 * (n - 1))],
        "p95": lens[int(0.95 * (n - 1))],
        "p99": lens[int(0.99 * (n - 1))],
        "max": lens[-1],
        "mean": round(sum(lens) / n, 1),
    }


def measure_9b_tokens(tok, u: str, th: str, rp: str) -> tuple[int, int, int]:
    p_txt = render_9b(tok, u, enable_thinking=True)
    if p_txt.endswith("<think>\n") or p_txt.endswith("<think>"):
        a_txt = th.strip() + "\n</think>\n\n" + rp.strip() + "<|im_end|>"
    else:
        a_txt = "<think>\n" + th.strip() + "\n</think>\n\n" + rp.strip() + "<|im_end|>"
    n_p = len(tok(p_txt, add_special_tokens=False).input_ids)
    n_a = len(tok(a_txt, add_special_tokens=False).input_ids)
    return n_p, n_a, n_p + n_a


def main():
    out = Path(os.environ["JOB_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    train_r3 = Path("/work/data_r3/train")
    dev_r3 = Path("/work/data_r3/dev")
    train_9b = Path("/work/data_9b_hard/train")
    train_9b.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(REPO_9B, revision=REV_9B)
    cfg = AutoConfig.from_pretrained(REPO_9B, revision=REV_9B)
    real_max_ctx = int(getattr(cfg.get_text_config(), "max_position_embeddings", 262144))
    print(f"[nocaps] Qwen3.5-9B real max_position_embeddings = {real_max_ctx}", flush=True)

    # 1. Strict decontamination index across all 5 disjoint dev splits
    dev_exact, dev_ng, dev_ids = set(), set(), set()
    dev_counts = {}
    for fp in sorted(dev_r3.glob("dev_*.jsonl")):
        rows = [json.loads(l) for l in fp.read_text().split("\n") if l.strip()]
        dev_counts[fp.name] = len(rows)
        for r in rows:
            for k in ("id", "uuid", "question_id", "key"):
                if r.get(k):
                    dev_ids.add(str(r[k]))
            q = r.get("question") or r.get("prompt") or r.get("question_content") or ""
            nq = norm_text(str(q))
            if nq:
                dev_exact.add(nq)
                dev_ng.update(ngrams13(nq))
    print(f"[decontam] dev_counts={dev_counts} exact={len(dev_exact)} ng13={len(dev_ng)}", flush=True)

    # 2. Rebuild deterministic prompt lookup for upstream 27B Self-RFT shards (zero length filter)
    item_by_id = {}
    dapo = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    dapo_rows, seen_m = [], set()
    for i, ex in enumerate(dapo):
        pr = ex.get("prompt")
        q = pr[0]["content"] if isinstance(pr, list) and pr else str(pr or "")
        q = re.sub(r"^Solve the following math problem step by step\..*?\n\n", "", q, flags=re.S).strip()
        q = re.sub(r"\n\nRemember to put your answer on its own line.*$", "", q, flags=re.S).strip()
        rm = ex.get("reward_model") or {}
        gold = str(rm.get("ground_truth") or "").strip()
        nq = norm_text(q)
        if not q or not gold or len(nq) < 20 or nq in seen_m or nq in dev_exact or (ngrams13(nq) & dev_ng):
            continue
        seen_m.add(nq)
        dapo_rows.append({"task": "math2025", "domain": "math", "id": f"dapo-{i:05d}", "question": q, "gold": gold})
    rng_p = random.Random(202631)
    rng_p.shuffle(dapo_rows)
    for r in dapo_rows[:900]:
        item_by_id[r["id"]] = r

    sg_path = hf_hub_download("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", repo_type="dataset")
    stem_fields = {"Physics", "Chemistry", "Biology", "Mathematics", "Computer Science", "Engineering"}
    sg_rows = []
    for l in Path(sg_path).read_text().split("\n"):
        if not l.strip():
            continue
        r = json.loads(l)
        if str(r.get("uuid")) in dev_ids or str(r.get("difficulty", "")).lower() != "hard":
            continue
        if not any(f.lower() in str(r.get("discipline", "")).lower() or f.lower() in str(r.get("field", "")).lower() for f in stem_fields):
            continue
        nq = norm_text(str(r.get("question", "")))
        if nq in dev_exact or (ngrams13(nq) & dev_ng):
            continue
        r["task"], r["domain"], r["id"] = "supergpqa", "science", f"sg-{r['uuid']}"
        sg_rows.append(r)
    rng_p.shuffle(sg_rows)
    for r in sg_rows[:700]:
        item_by_id[r["id"]] = r

    lcb_rows, seen_q = [], set(dev_ids)
    for fn in ("test.jsonl", "test2.jsonl", "test3.jsonl"):
        fp = hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset")
        for l in Path(fp).read_text().split("\n"):
            if not l.strip():
                continue
            r = json.loads(l)
            cdate, qid = str(r.get("contest_date", ""))[:10], str(r.get("question_id", ""))
            if not cdate or cdate >= "2024-08-01" or qid in seen_q:
                continue
            nq = norm_text(str(r.get("question_content", "")))
            if nq in dev_exact or (ngrams13(nq) & dev_ng):
                continue
            seen_q.add(qid)
            r["task"], r["domain"], r["id"] = "lcb_prev6", "code", f"lcbpre-{qid}"
            lcb_rows.append(r)
    rng_p.shuffle(lcb_rows)
    for r in lcb_rows[:350]:
        item_by_id[r["id"]] = r

    # 3. Grade all verified passing Qwen3.8-27B rollouts with zero length filter and all LCB tests
    shards_dir = train_r3 / "selfrft_shards_v2"
    all_raw = []
    for p in sorted(shards_dir.glob("ext_shard_*.json")):
        all_raw.extend(json.loads(p.read_text()))

    st_27b = {
        "upstream_pool_note": (
            "selfrft_shards_v2 was generated at max_new=6144 on Qwen3.8-27B; "
            "rollouts truncated at 6144 are marked truncated upstream and excluded as unverified. "
            "ZERO additional length cutoff is applied here; ALL LCB public+private tests are executed."
        ),
        "raw_rollouts": len(all_raw),
        "missing_item": 0,
        "upstream_truncated_or_unclosed": 0,
        "failed_verifier": 0,
        "passed_verifier_rollouts": 0,
        "unique_passing_parents": 0,
        "exceeded_real_max_ctx": 0,
    }
    by_tid = {}
    for r in all_raw:
        item = item_by_id.get(r["id"])
        if item is None:
            st_27b["missing_item"] += 1
            continue
        if r["truncated"] or not r["has_think_end"] or not r["response"]:
            st_27b["upstream_truncated_or_unclosed"] += 1
            continue
        if r["task"] == "math2025":
            ok = grade_math(r["response"], item["gold"])
        elif r["task"] == "supergpqa":
            ok = grade_mcq(r["response"], item["answer_letter"])
        elif r["task"] == "lcb_prev6":
            ok = grade_lcb_item(r["response"], item)
        else:
            ok = 0
        if ok:
            st_27b["passed_verifier_rollouts"] += 1
            by_tid.setdefault(r["id"], []).append(r)
        else:
            st_27b["failed_verifier"] += 1

    # Select strictly 1 verified trace per unique parent (median length among passing traces -> no short-trace bias)
    distill_27b = []
    seen_parents_global = set()
    dom_27b = {}
    for tid, passes in sorted(by_tid.items()):
        passes = sorted(passes, key=lambda x: x["n_asst_tok"])
        row = passes[len(passes) // 2]
        pk = parent_key(row["user"])
        if pk in seen_parents_global:
            continue
        n_p, n_a, n_tot = measure_9b_tokens(tok, row["user"], row["thinking"], row["response"])
        if n_tot > real_max_ctx:
            st_27b["exceeded_real_max_ctx"] += 1
            continue
        seen_parents_global.add(pk)
        dom = row["domain"]
        dom_27b[dom] = dom_27b.get(dom, 0) + 1
        distill_27b.append({
            "id": f"d27b-{tid}",
            "parent_id": pk,
            "source": f"qwen38_27b_{dom}",
            "domain": dom,
            "user": row["user"],
            "thinking": row["thinking"],
            "response": row["response"],
            "n_prompt_tok_9b": n_p,
            "n_asst_tok_9b": n_a,
            "n_tot_tok_9b": n_tot,
        })
    st_27b["unique_passing_parents"] = len(distill_27b)
    st_27b["by_domain"] = dom_27b
    print(f"[27B zero-cap 1-per-parent] {st_27b}", flush=True)

    # 4. Stream uncapped frontier reasoning + Dolci-IF directly from HF (zero length filter, zero char filter)
    # Note: we collect into source pools first with global parent deduplication against 27B & each other.
    HF_SOURCES = [
        ("dolci_if", "allenai/Dolci-Think-SFT-32B", None, "train", "dolci", "if_general", 500, 30000,
         lambda r: any(k in str(r.get("source", "")).lower() for k in ("if", "precise", "persona", "python", "code", "math"))),
        ("openmath_cot", "nvidia/OpenMathReasoning", None, "cot", "openmath", "math", 700, 20000, None),
        ("opencode_py", "nvidia/OpenCodeReasoning", "split_0", "split_0", "opencode", "code", 600, 20000, None),
        ("openthoughts_sci", "open-thoughts/OpenThoughts3-1.2M", None, "train", "openthoughts", "science", 500, 30000,
         lambda r: str(r.get("domain", "")).lower() in ("science", "math", "code")),
    ]

    hf_pools = {}
    hf_ledger = {}
    for sname, repo, cfg_n, split, mode, domain, target_n, max_scan, ffn in HF_SOURCES:
        st = {
            "scanned": 0, "filter_skip": 0, "invalid_format": 0, "banned_tag": 0,
            "decontam_drop": 0, "duplicate_parent": 0, "exceeded_real_max_ctx": 0, "selected": 0,
        }
        pool = []
        ds = load_dataset(repo, cfg_n, split=split, streaming=True) if cfg_n else load_dataset(repo, split=split, streaming=True)
        for row in ds:
            if st["selected"] >= target_n or st["scanned"] >= max_scan:
                break
            st["scanned"] += 1
            if ffn is not None and not ffn(row):
                st["filter_skip"] += 1
                continue
            ext = extract_user_think_resp(row, mode)
            if ext is None:
                st["invalid_format"] += 1
                continue
            u, th, rp, meta_src = ext
            meta_l = (meta_src + " " + sname).lower()
            if any(bt in meta_l for bt in BANNED_TAGS):
                st["banned_tag"] += 1
                continue
            nu = norm_text(u)
            if len(nu) < 10:
                st["invalid_format"] += 1
                continue
            if nu in dev_exact or (ngrams13(nu) & dev_ng):
                st["decontam_drop"] += 1
                continue
            pk = parent_key(u)
            if pk in seen_parents_global:
                st["duplicate_parent"] += 1
                continue
            n_p, n_a, n_tot = measure_9b_tokens(tok, u, th, rp)
            if n_tot > real_max_ctx:
                st["exceeded_real_max_ctx"] += 1
                continue
            seen_parents_global.add(pk)
            pool.append({
                "id": f"nc-{sname}-{st['selected']:05d}",
                "parent_id": pk,
                "source": sname,
                "subsource": meta_src[:80],
                "domain": domain,
                "user": u,
                "thinking": th,
                "response": rp,
                "n_prompt_tok_9b": n_p,
                "n_asst_tok_9b": n_a,
                "n_tot_tok_9b": n_tot,
            })
            st["selected"] += 1
        hf_pools[sname] = pool
        st["token_stats_9b"] = token_stats(pool)
        hf_ledger[sname] = st
        print(f"[hf {sname:18s}] {st}", flush=True)

    # 5. Assemble D2_nocaps (27B verified 1-per-parent + 400 uncapped Dolci-IF) & D3_nocaps (all 4 domains uncapped)
    rng = random.Random(202692)
    d2_rows = list(distill_27b) + list(hf_pools["dolci_if"][:400])
    rng.shuffle(d2_rows)
    assert len({r["parent_id"] for r in d2_rows}) == len(d2_rows), "Duplicate parent_id in D2_nocaps!"

    d3_rows = (
        list(distill_27b)
        + list(hf_pools["openmath_cot"])
        + list(hf_pools["opencode_py"])
        + list(hf_pools["openthoughts_sci"])
        + list(hf_pools["dolci_if"])
    )
    rng.shuffle(d3_rows)
    assert len({r["parent_id"] for r in d3_rows}) == len(d3_rows), "Duplicate parent_id in D3_nocaps!"

    d2_path = train_9b / "D2_nocaps.jsonl"
    d2_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in d2_rows) + "\n")
    d2_sha = hashlib.sha256(d2_path.read_bytes()).hexdigest()

    d3_path = train_9b / "D3_nocaps.jsonl"
    d3_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in d3_rows) + "\n")
    d3_sha = hashlib.sha256(d3_path.read_bytes()).hexdigest()

    manifest = {
        "real_max_ctx_9b": real_max_ctx,
        "length_filter_applied": "NONE (only real max_position_embeddings = 262144 checked)",
        "max_rows_per_parent": 1,
        "dev_counts": dev_counts,
        "distill_27b_ledger": st_27b,
        "hf_sources_ledger": hf_ledger,
        "D2_nocaps": {
            "path": str(d2_path), "n_rows": len(d2_rows),
            "unique_parents": len({r["parent_id"] for r in d2_rows}),
            "sha256": d2_sha, "token_stats_9b": token_stats(d2_rows),
        },
        "D3_nocaps": {
            "path": str(d3_path), "n_rows": len(d3_rows),
            "unique_parents": len({r["parent_id"] for r in d3_rows}),
            "sha256": d3_sha, "token_stats_9b": token_stats(d3_rows),
        },
    }
    (train_9b / "manifest_nocaps.json").write_text(json.dumps(manifest, indent=2))
    (out / "manifest_nocaps.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
