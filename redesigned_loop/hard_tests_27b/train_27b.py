"""Trainer for the Qwen3.8-27B all-layer and loop arms on 8 GPUs (torchrun --nproc_per_node=8 train_27b.py ...). Only
adapter gradients are all-reduced. The micro-batch order is the same for every GPU count and arm (order_sha)."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from engine_27b import REPO_27B, REV_27B, load_base_27b, render_27b
from loops_27b import (
    build_loop_27b,
    get_preset_27b,
    is_gate_param,
    remove_hooks,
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
    """Gradient-checkpointed exact tail runner [tail_start_pos, len(lm.layers)) for memory-safe 27B deep supervision."""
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


def encode_corpus(tok, rows: list[dict], reasoning_effort: str = "medium", max_len: int = 6144) -> list[tuple[list[int], int]]:
    out = []
    for r in rows:
        p_txt = render_27b(tok, r["user"], enable_thinking=True, reasoning_effort=reasoning_effort)
        a_txt = r["thinking"].strip() + "\n</think>\n\n" + r["response"].strip() + "<|im_end|>"
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        a_ids = tok(a_txt, add_special_tokens=False).input_ids
        if len(p_ids) + len(a_ids) > max_len:
            continue
        out.append((p_ids + a_ids, len(p_ids)))
    return out


def build_global_steps(enc: list[tuple[list[int], int]], seed: int, steps: int, max_tokens_per_mb: int = 6144,
                       max_rows_per_mb: int = 4, epochs: int = 1) -> tuple[list[list[list[int]]], int, int, str]:
    """Deterministic global step plan: list of steps, each step is a list of micro-batches of row indices."""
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
        rng.shuffle(ep_mbs)
        all_mbs.extend(ep_mbs)

    m = len(all_mbs)
    assert m >= steps, f"Only {m} micro-batches < {steps} steps"
    step_groups = []
    prev = 0
    for g in range(steps):
        end = round((g + 1) * m / steps)
        step_groups.append(all_mbs[prev:end])
        prev = end
    assert prev == m
    tot_sup = sum(len(ids) - s for ids, s in enc) * epochs
    sup_per_step = max(1, tot_sup // steps)
    flat_order = [i for grp in step_groups for mb in grp for i in mb]
    osha = hashlib.sha256("\n".join(str(i) for i in flat_order).encode()).hexdigest()[:16]
    return step_groups, sup_per_step, tot_sup, osha


def forward_mb(model, info, cfg, enc, idx, pad_id, verify_tail=False):
    rows = [enc[i] for i in idx]
    width = max(len(ids) for ids, _ in rows)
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
        return loss_final, {1: loss_final.item()}, n_tg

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
            diff = (h_check[sr, sp].float() - h_final[sr, sp].float()).abs()
            max_err = float(diff.max())
            mean_err = float(diff.mean())
            print(f"[self-test] 27B exact tail runner max_err={max_err:.2e} mean_err={mean_err:.2e}", flush=True)
            assert mean_err < 5e-3 and max_err < 2.0, f"tail runner mismatch: max={max_err} mean={mean_err}"

    per_loss = {last_p: loss_final.item()}
    total_obj = w[last_p - 1] * loss_final
    for k in range(1, last_p):
        if w[k - 1] <= 0.0:
            continue
        hk_out = run_tail_ckpt(lm, tail_pos, holder[f"h{k}"], ctx)
        lk = ce_sum(model.lm_head, hk_out[sr, sp], tg)
        per_loss[k] = lk.item()
        total_obj = total_obj + w[k - 1] * lk
    return total_obj, per_loss, n_tg


def summarize_gates_27b(trainable: dict, alpha_min: float = 0.05) -> dict:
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
    ap.add_argument("--preset", required=True, help="e.g. all_layer, loop_24_40_p4, loop_20_36_p3, dual_16_28_40_p3")
    ap.add_argument("--data", required=True, help="Path to JSONL corpus on /work/data_r3/train/")
    ap.add_argument("--budget-r", type=int, default=4, help="Matched all_layer rank budget (2, 4, or 8)")
    ap.add_argument("--alpha-init", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate-lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--max-tokens-mb", type=int, default=6144)
    ap.add_argument("--max-rows-mb", type=int, default=4)
    ap.add_argument("--effort", default="medium")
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

    t0 = time.time()
    cfg = get_preset_27b(args.preset, budget_r_all=args.budget_r, alpha_init=args.alpha_init)
    cfg.gate_lr = args.gate_lr
    data_path = Path(args.data)
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    run_name = args.run_name or f"{cfg.name}-r{args.budget_r}-{data_path.stem}-lr{args.lr:.0e}-s{args.seed}"
    out_dir = Path(os.environ["JOB_OUT"])
    ckpt_dir = Path("/work/ckpts_27b") / run_name
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok, model = load_base_27b(device=device)
    rows = [json.loads(l) for l in data_path.read_text().split("\n") if l.strip()]
    enc = encode_corpus(tok, rows, reasoning_effort=args.effort, max_len=args.max_len)
    step_groups, sup_per_step, tot_sup, osha = build_global_steps(
        enc, seed=args.seed, steps=args.steps, max_tokens_per_mb=args.max_tokens_mb,
        max_rows_per_mb=args.max_rows_mb, epochs=args.epochs,
    )
    info = build_loop_27b(model, cfg, seed=args.seed)
    trainable = info["trainable"]
    if is_main:
        print(f"[init 27B] {run_name} world={world} rows={len(enc)}/{len(rows)} tot_sup={tot_sup/1e6:.2f}M "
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
            obj, per_l, n_tg = forward_mb(
                model, info, cfg, enc, mb, pad_id, verify_tail=(is_main and not verified and bool(cfg.blocks))
            )
            verified = True
            (obj / sup_per_step).backward()
            step_obj += obj.item()
            step_sup += n_tg
            for k, v in per_l.items():
                step_per[k] = step_per.get(k, 0.0) + v

        # All-reduce trainable grads across all ranks (tiny ~80MB payload over NVLink)
        if world > 1:
            for p in all_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            # Reduce logging scalars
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
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        alpha_min = cfg.blocks[0].alpha_min if cfg.blocks else 0.05
        gates = summarize_gates_27b(trainable, alpha_min=alpha_min)
        summary = {
            "run_name": run_name, "preset": cfg.name, "budget_r_all": args.budget_r,
            "data_path": str(data_path), "data_sha256": data_sha, "n_rows_used": len(enc),
            "tot_sup_tokens": tot_sup, "sup_per_step": sup_per_step, "order_sha": osha,
            "seed": args.seed, "lr": args.lr, "gate_lr": cfg.gate_lr, "steps": args.steps, "epochs": args.epochs,
            "effort": args.effort, "n_trainable": info["n_trainable"], "max_trainable": cfg.max_trainable,
            "ckpt_path": str(ckpt_path), "ckpt_sha256": ckpt_sha,
            "train_s": round(train_s, 1), "total_s": round(time.time() - t0, 1),
            "config": asdict(cfg), "gates_summary": gates, "train_log": train_log,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[SAVED] {ckpt_path} sha256={ckpt_sha} gates={gates} train_s={summary['train_s']}s", flush=True)

    remove_hooks(info)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
