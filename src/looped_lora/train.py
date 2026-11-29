"""Training: answer-token cross-entropy over one planned pass of the data, AdamW, warm-up x cosine, clipping, the loop's exit ramp
and, for the layer-wise loop, UpLoop's loss at every depth with a depth curriculum."""
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import Arm, Experiment
from .data import Encoded, Plan, encode_rows, encoded_sha, make_plan, order_sha, read_jsonl, turn_end_id
from .loop import PASSES, ExitGate, build
from .lora import text_stack
from .models import load
from .scoring import parse_scalar

GATE_LR = 1e-3  # learning rate of the layer-wise loop's branch gates (their own group; not clipped)
CLIP = 1.0
CE_CHUNK = 4096  # positions per checkpointed FP32-logit chunk of the loss


def ce_sum(head: torch.nn.Module, h: torch.Tensor, tg: torch.Tensor, ch: int = CE_CHUNK) -> torch.Tensor:
    """Summed next-token cross-entropy over chunks of `ch` positions, each chunk checkpointed so its FP32 logits are rebuilt in
    backward one chunk at a time."""
    def f(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(head(a).float(), b, reduction="sum")
    return sum(checkpoint(f, h[k:k + ch], tg[k:k + ch], use_reentrant=False) for k in range(0, len(tg), ch))


def reply_hidden(model: PreTrainedModel, enc: list[Encoded], idx: list[int], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Final hidden states at the positions that predict answer tokens, those tokens, and the number of real input tokens."""
    rows = [enc[i] for i in idx]
    width = max(len(ids) for ids, _ in rows)
    dev = next(model.parameters()).device
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for b, (r, _) in enumerate(rows):
        ids[b, :len(r)] = torch.tensor(r)
        mask[b, :len(r)] = 1
    h = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
    sel_r, sel_p, tgt = [], [], []
    for b, (r, s) in enumerate(rows):
        sel_r += [b] * (len(r) - s)
        sel_p += list(range(s - 1, len(r) - 1))
        tgt += r[s:]
    hs = h[torch.tensor(sel_r, device=dev), torch.tensor(sel_p, device=dev)]
    return hs, torch.tensor(tgt, device=dev), int(mask.sum())


def batch_loss(model: PreTrainedModel, enc: list[Encoded], idx: list[int], pad_id: int) -> tuple[torch.Tensor, int, int]:
    hs, tgt, n_in = reply_hidden(model, enc, idx, pad_id)
    return ce_sum(model.lm_head, hs, tgt), len(tgt), n_in


def train(model: PreTrainedModel, tok: PreTrainedTokenizerBase, arm: Arm, trainable: dict[str, torch.nn.Parameter], enc: list[Encoded],
          plan: Plan, ids: list[str], lr: float, ramp: float, log: Callable[[dict], None]) -> dict:
    """Consume `plan` once: one optimizer step per planned group; every micro-batch's summed answer loss is divided by the constant
    plan.tokens_per_step. Loops exit after visit PASSES with the exit gate a = min(1, step / (ramp x steps)). The layer-wise loop
    is scored at every depth 1..R(step) (R = 1 + curriculum fractions passed) with objective
    l_R + w_int mean(l_1..l_(R-1)) + w_imp mean(relu(l_d - detach(l_(d-1)) + margin)). Returns the consumption receipt."""
    layerwise = arm.kind == "layerwise"
    gate_g = [p for n, p in trainable.items() if n.endswith(".g")] if layerwise else []
    params = [p for n, p in trainable.items() if not (layerwise and n.endswith(".g"))]
    egates = [m for m in text_stack(model).layers if isinstance(m, ExitGate)]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # recompute every layer visit
    model.train()
    groups = [{"params": params}] + ([{"params": gate_g, "lr": GATE_LR}] if gate_g else [])
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    pad = tok.pad_token_id if tok.pad_token_id is not None else turn_end_id(tok)
    total_steps, tps = plan.steps, plan.tokens_per_step
    warm = min(50, max(1, total_steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))))
    log({"event": "encoded", "sha256": encoded_sha(enc), "input_tokens": plan.input_tokens, "supervised_tokens": plan.supervised_tokens})
    stream = [list(mb) for mb in plan.stream]
    used, order, pos = [0] * len(enc), [], -1
    exit_tok = {}
    step, seen, acc_loss, acc_tg, t0 = 0, 0, 0.0, 0, time.time()
    gn_max, n_clip = 0.0, 0
    dl, dn = {}, {}  # layer-wise loop: per-depth answer loss since the previous log line
    opt.zero_grad(set_to_none=True)
    while step < total_steps and stream:
        idx = stream.pop()
        for i in idx:
            used[i] += 1
        order += idx
        pos += 1
        if layerwise:
            depth, per = 1 + sum(step >= c * total_steps for c in arm.curriculum), []
            for d in range(1, depth + 1):
                egates[0].holder["depth"] = d
                l_sum, n_tg, n_in = batch_loss(model, enc, idx, pad)
                per.append(l_sum / n_tg)
            w_int, w_imp, margin = arm.depth_loss
            obj = per[-1] + (w_int * sum(per[:-1]) / (depth - 1)
                             + w_imp * sum(torch.relu(per[d] - per[d - 1].detach() + margin) for d in range(1, depth)) / (depth - 1)
                             if depth > 1 else 0.0)
            for d, loss_d in enumerate(per, 1):
                dl[d], dn[d] = dl.get(d, 0.0) + loss_d.item() * n_tg, dn.get(d, 0) + n_tg
            loss_sum = per[-1].detach() * n_tg
            (obj * n_tg / tps).backward()
        else:
            depth = PASSES  # loops train with the loss only on the exit-gate output after the last visit
            for g in egates:
                g.holder["depth"] = depth
                g.a = min(1.0, step / max(1.0, ramp * total_steps))
            loss_sum, n_tg, n_in = batch_loss(model, enc, idx, pad)
            (loss_sum / tps).backward()
        if egates:
            exit_tok[depth] = exit_tok.get(depth, 0) + n_tg
        acc_loss += loss_sum.item()
        acc_tg += n_tg
        seen += n_in
        if pos in plan.ends:
            gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))  # pre-clip total norm
            gn_max, n_clip = max(gn_max, gn), n_clip + (gn > CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total_steps:
                log({"step": step, "of": total_steps, "tokens": seen, "loss": round(acc_loss / max(1, acc_tg), 4),
                     "grad_norm": round(gn, 4),
                     "grad_norm_max": round(gn_max, 4), "clipped": n_clip,  # since the previous log line
                     "lr": sched.get_last_lr()[0], "tok_per_s": round(seen / (time.time() - t0)),
                     "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else 0,
                     **({"exit_a": round(egates[0].a, 4), "exit_tokens": dict(sorted(exit_tok.items()))} if egates else {}),
                     **({"depth_loss": {d: round(dl[d] / dn[d], 4) for d in sorted(dl)},
                         "gate_mean": round(float(torch.sigmoid(8 * torch.cat([g.detach().flatten() for g in gate_g])).mean()), 4)}
                        if layerwise else {})})
                acc_loss, acc_tg, gn_max, n_clip, dl, dn = 0.0, 0, 0.0, 0, {}, {}
    assert step == total_steps and not stream and set(used) == {1}, (step, total_steps, len(stream), sorted(set(used)))
    consumed = {"event": "consumed", "examples": len(enc), "all_once": True, "steps": step, "input_tokens": seen,
                "supervised_tokens": sum(len(enc[i][0]) - enc[i][1] for i in order), "order_sha": order_sha(plan, ids)}
    log(consumed)
    model.eval()
    return consumed


def run(exp: Experiment, arm_name: str, seed: int, train_file: str | Path, out: str | Path) -> dict:
    """Train one arm and seed on the pinned training file; writes out/{log.jsonl, final.pt, run.json} and returns the receipt."""
    arm, out = exp.arms[arm_name], Path(out)
    assert seed in arm.seeds, (arm_name, seed, arm.seeds)
    rows = read_jsonl(train_file, exp.data["train"])
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids) and all(parse_scalar(r["gold"]) is not None for r in rows), "duplicate ids or a non-scalar gold"
    tok, model = load(exp.model_id, exp.revision)
    enc = encode_rows(tok, rows)
    plan = make_plan(enc, seed, exp.steps, exp.max_tokens, exp.max_rows)
    _, trainable = build(model, arm.kind, arm.site, arm.site + arm.block, arm.rank, seed, gate=arm.gate)
    n_tr = sum(p.numel() for p in trainable.values())
    assert n_tr == arm.expected_trainable, f"trainable {n_tr} != expected {arm.expected_trainable} (checked before any update)"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.jsonl", "w") as f:
        def log(d: dict) -> None:
            f.write(json.dumps(d) + "\n")
            f.flush()
        log({"event": "start", "experiment": exp.name, "arm": arm_name, "seed": seed, "model": exp.model_id, "revision": exp.revision})
        consumed = train(model, tok, arm, trainable, enc, plan, ids, exp.lr, exp.ramp, log)
    assert (consumed["steps"], consumed["input_tokens"], consumed["supervised_tokens"]) == \
        (plan.steps, plan.input_tokens, plan.supervised_tokens), consumed
    torch.save({n: p.detach().float().cpu() for n, p in trainable.items()}, out / "final.pt.tmp")
    (out / "final.pt.tmp").replace(out / "final.pt")  # final.pt exists only when complete
    receipt = {"experiment": exp.name, "arm": arm_name, "seed": seed,
               "trained": {"trainable": n_tr, "tokens_per_step": plan.tokens_per_step,
                           **{k: v for k, v in consumed.items() if k not in ("event", "all_once")}}}
    (out / "run.json").write_text(json.dumps(receipt, indent=1))
    return receipt
