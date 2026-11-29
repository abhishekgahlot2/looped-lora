"""Trainer for the Qwen3.5-9B hard-test arms on one or more GPUs. Loop and all-layer runs see the same example order
(order_sha)."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from engine_9b import REPO_9B, REV_9B, load_base_9b, render_9b
from loops_9b import (
    build_loop_9b,
    get_preset_9b,
    is_gate_param,
    set_depths,
    text_stack,
)

CLIP = 1.0
CE_CHUNK = 2048


def ce_sum(head, h, tg, ch=CE_CHUNK):
    def f(a, b):
        return torch.nn.functional.cross_entropy(head(a).float(), b, reduction="sum")
    return sum(checkpoint(f, h[k:k + ch], tg[k:k + ch], use_reentrant=False) for k in range(0, len(tg), ch))


def run_tail_ckpt(lm, tail_start_pos: int, h_in: torch.Tensor, ctx: dict) -> torch.Tensor:
    h = h_in
    types = lm.config.layer_types
    pos_emb = ctx["position_embeddings"]
    pos_ids = ctx["position_ids"]
    for pos in range(tail_start_pos, len(lm.layers)):
        layer = lm.layers[pos]
        amask = ctx[types[pos]]
        def _run(x, _l=layer, _am=amask):
            return _l(x, position_embeddings=pos_emb, attention_mask=_am, position_ids=pos_ids, use_cache=False)
        h = checkpoint(_run, h, use_reentrant=False)
    return lm.norm(h)


def encode_corpus(tok, rows: list[dict], max_len: int = 0) -> tuple[list[tuple[list[int], int]], list[str]]:
    """Encode all rows without silent length dropping unless exceeding the model's real context limit."""
    out, dropped_ids = [], []
    for idx, r in enumerate(rows):
        p_txt = render_9b(tok, r["user"], enable_thinking=True)
        if p_txt.endswith("<think>\n") or p_txt.endswith("<think>"):
            a_txt = r["thinking"].strip() + "\n</think>\n\n" + r["response"].strip() + "<|im_end|>"
        else:
            a_txt = "<think>\n" + r["thinking"].strip() + "\n</think>\n\n" + r["response"].strip() + "<|im_end|>"
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        a_ids = tok(a_txt, add_special_tokens=False).input_ids
        if max_len > 0 and len(p_ids) + len(a_ids) > max_len:
            dropped_ids.append(str(r.get("id", idx)))
            continue
        out.append((p_ids + a_ids, len(p_ids)))
    return out, dropped_ids


def build_global_steps(enc: list[tuple[list[int], int]], seed: int, steps: int, max_tokens_per_mb: int = 8192,
                       max_rows_per_mb: int = 4, epochs: int = 1, balance_steps: bool = False) -> tuple[list[list[list[int]]], int, int, str]:
    all_mbs = []
    for ep in range(epochs):
        rng = random.Random(seed + 1000 * ep)
        order = list(range(len(enc)))
        rng.shuffle(order)
        ep_mbs = []
        for c0 in range(0, len(order), 256):
            chunk = sorted(order[c0:c0 + 256], key=lambda i: len(enc[i][0]))
            cur = []
            for i in chunk:
                w = max([len(enc[j][0]) for j in cur] + [len(enc[i][0])])
                if cur and (w * (len(cur) + 1) > max_tokens_per_mb or len(cur) == max_rows_per_mb):
                    ep_mbs.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                ep_mbs.append(cur)
        if not balance_steps:
            rng.shuffle(ep_mbs)
        all_mbs.extend(ep_mbs)

    m = len(all_mbs)
    assert m >= steps, f"Only {m} micro-batches < {steps} steps"
    if balance_steps:
        rng_b = random.Random(seed + 7777)
        # Sort micro-batches by length so every DDP step pairs nearly-identical sequence lengths (zero rank-stall),
        # then shuffle the step groups in i.i.d. random order (world-size-invariant & bit-identical order_sha).
        all_mbs.sort(key=lambda mb: (max(len(enc[i][0]) for i in mb), rng_b.random()))
    step_groups = []
    prev = 0
    for g in range(steps):
        end = round((g + 1) * m / steps)
        step_groups.append(all_mbs[prev:end])
        prev = end
    assert prev == m
    if balance_steps:
        rng_s = random.Random(seed + 8888)
        rng_s.shuffle(step_groups)
    tot_sup = sum(len(ids) - s for ids, s in enc) * epochs
    sup_per_step = max(1, tot_sup // steps)
    flat_order = [i for grp in step_groups for mb in grp for i in mb]
    osha = hashlib.sha256("\n".join(str(i) for i in flat_order).encode()).hexdigest()[:16]
    return step_groups, sup_per_step, tot_sup, osha


def forward_mb(model, info, cfg, enc, idx, pad_id, sup_per_step: int, verify_tail=False):
    rows = [enc[i] for i in idx]
    width = max(len(ids) for ids, _ in rows)
    if width > 40000:
        torch.cuda.empty_cache()
    dev = next(model.parameters()).device
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for b, (r, _) in enumerate(rows):
        ids[b, :len(r)] = torch.tensor(r)
        mask[b, :len(r)] = 1
    ids_d, mask_d = ids.to(dev), mask.to(dev)

    sel_r, sel_p, tgt = [], [], []
    for b, (r, s) in enumerate(rows):
        sel_r += [b] * (len(r) - s)
        sel_p += list(range(s - 1, len(r) - 1))
        tgt += r[s:]
    sr = torch.tensor(sel_r, device=dev)
    sp = torch.tensor(sel_p, device=dev)
    tg = torch.tensor(tgt, device=dev)
    n_tg = len(tgt)

    h_final = model.model(input_ids=ids_d, attention_mask=mask_d, use_cache=False).last_hidden_state
    loss_final = ce_sum(model.lm_head, h_final[sr, sp], tg)

    if not cfg.blocks or not cfg.deep_sup_weights:
        val = loss_final.item()
        (loss_final / sup_per_step).backward()
        del h_final, loss_final
        if width > 40000:
            torch.cuda.empty_cache()
        return val, {1: val}, n_tg

    last_p = cfg.blocks[-1].max_passes
    lm = text_stack(model)
    tail_pos = info["tail_start_pos"]
    ctx = info["ctx"]
    holder = info["holder"]
    w = cfg.deep_sup_weights
    assert len(w) == last_p and abs(sum(w) - 1.0) < 1e-6

    if verify_tail:
        with torch.no_grad():
            h_check = run_tail_ckpt(lm, tail_pos, holder[f"h{last_p}"], ctx)
            a_f = h_check[sr, sp].float()
            b_f = h_final[sr, sp].float()
            diff = (a_f - b_f).abs()
            rel_err = float(diff.norm() / b_f.norm().clamp_min(1e-6))
            ce_check = float(ce_sum(model.lm_head, h_check[sr, sp], tg).item())
            ce_diff = abs(ce_check - loss_final.item()) / max(1, n_tg)
            print(
                f"[self-test] 9B exact tail runner max_err={float(diff.max()):.2e} "
                f"rel_err={rel_err:.2e} ce_diff={ce_diff:.2e}",
                flush=True,
            )
            assert rel_err < 2e-2 and ce_diff < 2e-2, f"tail runner mismatch: rel={rel_err} ce_diff={ce_diff}"

    # Sequential per-pass backward frees each tail graph before building the next (saves ~50GB on 100k+ rows, bit-exact gradients)
    lf_val = loss_final.item()
    per_loss = {last_p: lf_val}
    total_val = w[last_p - 1] * lf_val
    hs_saved = {k: holder[f"h{k}"] for k in range(1, last_p) if w[k - 1] > 0.0}
    for k in range(1, last_p):
        if k not in hs_saved:
            continue
        hk_out = run_tail_ckpt(lm, tail_pos, hs_saved.pop(k), ctx)
        lk = ce_sum(model.lm_head, hk_out[sr, sp], tg)
        lk_val = lk.item()
        per_loss[k] = lk_val
        total_val += w[k - 1] * lk_val
        (w[k - 1] * lk / sup_per_step).backward(retain_graph=True)
        del hk_out, lk
    (w[last_p - 1] * loss_final / sup_per_step).backward()
    del h_final, loss_final
    for hk in list(holder.keys()):
        if hk != "depth":
            holder.pop(hk, None)
    if width > 40000:
        torch.cuda.empty_cache()
    return total_val, per_loss, n_tg


def summarize_gates_9b(trainable: dict, alpha_min: float = 0.05) -> dict:
    out = {}
    m_divs = []
    for name, p in trainable.items():
        if name.endswith(".g_alpha"):
            v = alpha_min + (1.0 - alpha_min) * torch.sigmoid(p.detach().float())
            out[name] = [round(float(v.mean()), 4), round(float(v.min()), 4), round(float(v.max()), 4)]
        elif name.endswith(".g_ri"):
            v = torch.sigmoid(p.detach().float())
            out[name] = [round(float(v.mean()), 4), round(float(v.min()), 4), round(float(v.max()), 4)]
        elif name.endswith(".e"):
            out[name] = round(float(p.detach().float().norm()), 4)
        elif name.endswith(".M"):
            t = p.detach().float()
            if t.shape[0] >= 2:
                eye = torch.eye(t.shape[1], device=t.device)
                m_divs.append(float((t[0] - t[-1]).norm() / eye.norm()))
    if m_divs:
        out["M_p1_vs_pLast_rel_mean"] = round(sum(m_divs) / len(m_divs), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--budget-r", type=int, default=4)
    ap.add_argument("--alpha-init", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate-lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=0, help="0 = model real max context (NO silent dropping)")
    ap.add_argument("--max-tokens-mb", type=int, default=8192, help="Microbatch packing target (long rows run as singleton mb, never dropped)")
    ap.add_argument("--max-rows-mb", type=int, default=4)
    ap.add_argument("--balance-steps", action="store_true", help="Length-balance micro-batches within each step before shuffling steps")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = f"cuda:{local_rank}"
    is_main = (rank == 0)

    cfg = get_preset_9b(args.preset, budget_r_all=args.budget_r, alpha_init=args.alpha_init)
    cfg.gate_lr = args.gate_lr
    data_path = Path(args.data)
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    run_name = args.run_name or f"{cfg.name}-r{args.budget_r}-{data_path.stem}-lr{args.lr:.0e}-s{args.seed}"
    out_dir = Path(os.environ["JOB_OUT"])
    ckpt_dir = Path("/work/ckpts_9b_hard") / run_name
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok, model = load_base_9b(device=device)
    model_real_max_ctx = int(getattr(model.config.get_text_config(), "max_position_embeddings", 262144))
    eff_max_len = args.max_len if args.max_len > 0 else model_real_max_ctx
    rows = [json.loads(l) for l in data_path.read_text().split("\n") if l.strip()]
    enc, dropped_ids = encode_corpus(tok, rows, max_len=eff_max_len)
    max_row_tok = max((len(ids) for ids, _ in enc), default=0)
    parent_counts = {}
    for r in rows:
        pk = str(r.get("parent_id") or r.get("parent_sha") or r.get("user", ""))
        parent_counts[pk] = parent_counts.get(pk, 0) + 1
    max_rows_per_parent = max(parent_counts.values()) if parent_counts else 0
    step_groups, sup_per_step, tot_sup, osha = build_global_steps(
        enc, seed=args.seed, steps=args.steps, max_tokens_per_mb=args.max_tokens_mb,
        max_rows_per_mb=args.max_rows_mb, epochs=args.epochs, balance_steps=args.balance_steps,
    )
    info = build_loop_9b(model, cfg, seed=args.seed)
    trainable = info["trainable"]
    if is_main:
        print(f"[init 9B-hard] {run_name} world={world} rows={len(enc)}/{len(rows)} dropped_by_len={len(dropped_ids)} "
              f"eff_max_len={eff_max_len} max_row_tok={max_row_tok} unique_parents={len(parent_counts)} "
              f"max_exposures={max_rows_per_parent * args.epochs} tot_sup={tot_sup/1e6:.2f}M "
              f"steps={args.steps} sup/step={sup_per_step} trainable={info['n_trainable']:,}/{cfg.max_trainable:,} "
              f"order_sha={osha} data_sha={data_sha[:12]}", flush=True)

    lora_params = [p for n, p in trainable.items() if not is_gate_param(n)]
    gate_params = [p for n, p in trainable.items() if is_gate_param(n)]
    all_params = lora_params + gate_params
    groups = [{"params": lora_params, "lr": args.lr}]
    if gate_params:
        groups.append({"params": gate_params, "lr": cfg.gate_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)
    warmup = max(10, min(50, args.steps // 10))

    def lr_scale(step_idx: int) -> float:
        if step_idx < warmup:
            return (step_idx + 1) / warmup
        prog = (step_idx - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 248044
    if cfg.blocks:
        set_depths(info, [b.max_passes for b in cfg.blocks])

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    t_train = time.time()
    train_log = []
    win_obj, win_sup, win_per = 0.0, 0, {}
    verified = False

    for step_idx, grp in enumerate(step_groups, start=1):
        opt.zero_grad(set_to_none=True)
        local_mbs = grp[rank::world]
        step_obj = 0.0
        step_sup = 0
        step_per = {}
        for mb in local_mbs:
            obj_val, per_l, n_tg = forward_mb(
                model, info, cfg, enc, mb, pad_id, sup_per_step=sup_per_step,
                verify_tail=(is_main and not verified and bool(cfg.blocks)),
            )
            verified = True
            step_obj += obj_val
            step_sup += n_tg
            for k, v in per_l.items():
                step_per[k] = step_per.get(k, 0.0) + v

        if world > 1:
            for p in all_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            keys_p = sorted(set(step_per.keys()) | (set(range(1, cfg.blocks[-1].max_passes + 1)) if cfg.blocks else {1}))
            vec = torch.tensor([step_obj, float(step_sup)] + [step_per.get(k, 0.0) for k in keys_p], device=device, dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            step_obj, step_sup = float(vec[0]), int(vec[1])
            step_per = {k: float(vec[2 + i]) for i, k in enumerate(keys_p)}

        gn = float(torch.nn.utils.clip_grad_norm_(all_params, CLIP))
        opt.step()
        sched.step()

        win_obj += step_obj
        win_sup += step_sup
        for k, v in step_per.items():
            win_per[k] = win_per.get(k, 0.0) + v

        if is_main and (step_idx % 25 == 0 or step_idx in (1, warmup, args.steps)):
            dt = time.time() - t_train
            row = {
                "step": step_idx, "of": args.steps,
                "obj": round(win_obj / max(1, win_sup), 4),
                "per_pass_loss": {str(k): round(v / max(1, win_sup), 4) for k, v in sorted(win_per.items())},
                "gn": round(gn, 3), "lr": round(sched.get_last_lr()[0], 7),
                "elapsed_s": round(dt, 1),
                "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            }
            train_log.append(row)
            print(f"[step {step_idx:4d}/{args.steps}] obj={row['obj']:.4f} by_p={row['per_pass_loss']} "
                  f"gn={row['gn']:.2f} lr={row['lr']:.2e} t={row['elapsed_s']}s mem={row['mem_gb']}GB", flush=True)
            win_obj, win_sup, win_per = 0.0, 0, {}

    if world > 1:
        dist.barrier()

    if is_main:
        train_s = time.time() - t_train
        ckpt_path = ckpt_dir / "final.pt"
        sd = {n: p.detach().cpu() for n, p in trainable.items()}
        torch.save(sd, ckpt_path)
        torch.save(sd, out_dir / "final.pt")
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        alpha_min = cfg.blocks[0].alpha_min if cfg.blocks else 0.05
        gates = summarize_gates_9b(trainable, alpha_min=alpha_min)
        summary = {
            "run_name": run_name, "preset": cfg.name, "budget_r_all": args.budget_r,
            "data_path": str(data_path), "data_sha256": data_sha,
            "n_rows_raw": len(rows), "n_rows_used": len(enc), "n_dropped_by_len": len(dropped_ids),
            "dropped_ids": dropped_ids, "eff_max_len": eff_max_len, "model_real_max_ctx": model_real_max_ctx,
            "max_row_tokens": max_row_tok, "unique_parents": len(parent_counts),
            "max_rows_per_parent": max_rows_per_parent, "max_item_exposures": max_rows_per_parent * args.epochs,
            "tot_sup_tokens": tot_sup, "sup_per_step": sup_per_step, "order_sha": osha,
            "seed": args.seed, "lr": args.lr, "gate_lr": cfg.gate_lr, "steps": args.steps, "epochs": args.epochs,
            "n_trainable": info["n_trainable"], "max_trainable": cfg.max_trainable,
            "n_tensors": len(sd), "ckpt_path": str(ckpt_path), "ckpt_sha256": ckpt_sha,
            "base_repo": REPO_9B, "base_rev": REV_9B, "train_s": round(train_s, 1),
            "gates": gates, "train_log": train_log,
        }
        (ckpt_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[DONE 9B-hard] {run_name} train_s={train_s:.1f}s ckpt_sha={ckpt_sha[:16]} gates={gates}", flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
