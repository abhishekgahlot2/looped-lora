"""Multi-depth readout. Each depth gets a cached copy of the layers after the loop, sharing weights and adapters. The
LM head combines their outputs (average of probabilities or log-probabilities) during greedy generation."""
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn

from common import PROMPT, check_cache_parity, load_base, read_jsonl, render, score_dev
from loops_r2 import (
    BlockSpec,
    LoadState,
    LoopConfigR2,
    SaveState,
    build_loop_r2,
    get_preset_r2,
    remove_hooks,
    set_depths,
    shallow_copy_layer,
    text_stack,
)


def clone_tail_layer_shared_lora(tail_layer: nn.Module, pos: int) -> nn.Module:
    """Shallow-copy a tail layer (preserving all LoRA modules by reference) with its own KV/GDN cache slot `pos`."""
    return shallow_copy_layer(tail_layer, pos)


class MultiDepthLMHead(nn.Module):
    """Combines per-depth final hidden states via shared lm.norm + lm_head inside model.forward (0 extra params)."""

    def __init__(self, base_head: nn.Module, norm: nn.Module, holder: dict, depths: list[int]):
        super().__init__()
        self.base_head = base_head
        self.norm = norm
        self.holder = holder
        self.depths = depths
        self.mode = "single"
        self.weights = [1.0 / len(depths)] * len(depths)
        self.single_depth = depths[-1]
        self.temp = 1.0
        self.ent_power = 1.0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        if self.mode == "single":
            h_s = self.holder[f"tail_{self.single_depth}"][:, -seq_len:, :]
            return self.base_head(self.norm(h_s))

        active = [(w, d) for w, d in zip(self.weights, self.depths) if w > 0.0]
        logits_list = [self.base_head(self.norm(self.holder[f"tail_{d}"][:, -seq_len:, :])).float() for _, d in active]
        ws = [w for w, _ in active]
        if self.mode == "logit_avg":
            out = sum(w * z for w, z in zip(ws, logits_list))
            return out.to(hidden_states.dtype)

        if self.mode == "logprob_avg":
            lps = [torch.log_softmax(z / self.temp, dim=-1) for z in logits_list]
            out = sum(w * lp for w, lp in zip(ws, lps))
            return out.to(hidden_states.dtype)

        if self.mode == "prob_avg":
            ps = [torch.softmax(z / self.temp, dim=-1) for z in logits_list]
            p_mix = sum(w * p for w, p in zip(ws, ps))
            return torch.log(p_mix.clamp_min(1e-12)).to(hidden_states.dtype)

        if self.mode == "inv_ent_logprob":
            # Weight each depth inversely by its predictive entropy H(p_d) (more confident depth gets higher weight)
            lps = [torch.log_softmax(z / self.temp, dim=-1) for z in logits_list]
            ps = [lp.exp() for lp in lps]
            ents = [-(p * lp).sum(dim=-1, keepdim=True).clamp_min(1e-4) for p, lp in zip(ps, lps)]
            raw_w = [w / (e.pow(self.ent_power) + 0.1) for w, e in zip(ws, ents)]
            w_sum = sum(raw_w)
            out = sum((rw / w_sum) * lp for rw, lp in zip(raw_w, lps))
            return out.to(hidden_states.dtype)

        if self.mode == "max_prob":
            # Pick the depth with highest max-token probability at each token position (among active depths)
            lps = [torch.log_softmax(z / self.temp, dim=-1) for z in logits_list]
            confs = torch.stack([lp.max(dim=-1).values for lp in lps], dim=0)  # (K, B, T)
            best_idx = confs.argmax(dim=0)  # (B, T)
            stacked = torch.stack(lps, dim=0)  # (K, B, T, V)
            idx_exp = best_idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, stacked.shape[-1])
            out = stacked.gather(0, idx_exp).squeeze(0)
            return out.to(hidden_states.dtype)

        raise ValueError(self.mode)


def install_multidepth_tails(model: nn.Module, info: dict, depths: list[int]) -> MultiDepthLMHead:
    """Replace the single tail [tail_start_pos, end) with parallel cached tail copies for every depth in `depths`."""
    lm = text_stack(model)
    holder = info["holder"]
    tail_pos = info["tail_start_pos"]
    orig_types = list(lm.config.layer_types)
    pseudo = "linear_attention" if "linear_attention" in orig_types else orig_types[0]

    prefix_mods = list(lm.layers[:tail_pos])
    prefix_types = list(orig_types[:tail_pos])
    tail_mods = list(lm.layers[tail_pos:])
    tail_types = list(orig_types[tail_pos:])

    new_mods = list(prefix_mods)
    new_types = list(prefix_types)

    for d in depths:
        new_mods.append(LoadState(holder, f"h{d}"))
        new_types.append(pseudo)
        for tm, tt in zip(tail_mods, tail_types):
            new_mods.append(clone_tail_layer_shared_lora(tm, len(new_mods)))
            new_types.append(tt)
        new_mods.append(SaveState(holder, f"tail_{d}", rep=1))
        new_types.append(pseudo)

    lm.layers = nn.ModuleList(new_mods)
    for c in model._parent[2]:
        c.num_hidden_layers = len(new_mods)
        c.layer_types = new_types

    head = MultiDepthLMHead(model.lm_head, lm.norm, holder, depths)
    model.lm_head = head
    return head


def load_attempt1_ckpt(model: nn.Module, start: int, end: int, ckpt_path: Path):
    """Build the arm layout (s1_nonunif_loop9_17 or s4_nonunif_loop8_16_p4) and load final.pt."""
    ranks = [1] * 32
    ranks[start] = 4
    for s in range(start + 1, end):
        ranks[s] = 5
    cfg = LoopConfigR2(
        name=f"load_{start}_{end}", ranks=ranks,
        blocks=[BlockSpec(start=start, end=end, max_passes=4, alpha_inits=[0.35, 0.35, 0.35], reinject_w=0.25)],
        deep_sup_weights=[0.15, 0.20, 0.25, 0.40],
    )
    info = build_loop_r2(model, cfg, seed=4)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    trainable = info["trainable"]
    assert set(sd.keys()) == set(trainable.keys()), (
        f"Key mismatch: {sorted(set(trainable) - set(sd))[:5]} vs {sorted(set(sd) - set(trainable))[:5]}"
    )
    with torch.no_grad():
        for n, p in trainable.items():
            p.copy_(sd[n].to(device=p.device, dtype=p.dtype))
    remove_hooks(info)
    model.eval()
    return info


def run_diag(name: str, start: int, end: int, ckpt_path: Path, dev_rows: list[dict], out_dir: Path):
    tok, model = load_base()
    info = load_attempt1_ckpt(model, start, end, ckpt_path)
    depths = [1, 2, 3, 4]
    head = install_multidepth_tails(model, info, depths)
    set_depths(info, [4])

    sample_prompts = [render(tok, PROMPT.format(q=r["question"])) for r in dev_rows[:8]]

    configs = [
        ("single_p3", "single", [0, 0, 1, 0], 3, 1.0),
        ("single_p4", "single", [0, 0, 0, 1], 4, 1.0),
        ("logit_234_eq", "logit_avg", [0.0, 1/3, 1/3, 1/3], 3, 1.0),
        ("logit_234_peak3", "logit_avg", [0.0, 0.25, 0.50, 0.25], 3, 1.0),
        ("logit_1234", "logit_avg", [0.10, 0.25, 0.40, 0.25], 3, 1.0),
        ("logprob_234_eq", "logprob_avg", [0.0, 1/3, 1/3, 1/3], 3, 1.0),
        ("logprob_234_peak3", "logprob_avg", [0.0, 0.25, 0.50, 0.25], 3, 1.0),
        ("logprob_1234", "logprob_avg", [0.10, 0.25, 0.40, 0.25], 3, 1.0),
        ("prob_234_eq", "prob_avg", [0.0, 1/3, 1/3, 1/3], 3, 1.0),
        ("prob_234_peak3", "prob_avg", [0.0, 0.25, 0.50, 0.25], 3, 1.0),
        ("prob_1234", "prob_avg", [0.10, 0.25, 0.40, 0.25], 3, 1.0),
        ("invent_234_eq", "inv_ent_logprob", [0.0, 1/3, 1/3, 1/3], 3, 1.0),
        ("invent_1234", "inv_ent_logprob", [0.15, 0.25, 0.35, 0.25], 3, 1.0),
        ("maxprob_234", "max_prob", [0.0, 1/3, 1/3, 1/3], 3, 1.0),
    ]

    results = {}
    for cname, mode, weights, sd_d, ep in configs:
        head.mode = mode
        head.weights = weights
        head.single_depth = sd_d
        head.ent_power = ep
        t0 = time.time()
        par = check_cache_parity(model, tok, sample_prompts, max_new=10) if cname in ("single_p3", "logprob_234_peak3", "invent_234_eq") else None
        res = score_dev(model, tok, dev_rows, bs=128)
        results[cname] = {
            "acc": res["acc"], "correct": res["correct"], "invalid": res["invalid"],
            "truncated": res["truncated"], "eval_s": round(time.time() - t0, 1), "parity": par,
        }
        print(f"[{name}] {cname:20s}: acc={res['acc']:.2f}% ({res['correct']}/1000) inv={res['invalid']} trc={res['truncated']} par={par['agreement'] if par else '-'} ({results[cname]['eval_s']}s)", flush=True)

    (out_dir / f"{name}_multidepth.json").write_text(json.dumps(results, indent=1))
    del model
    torch.cuda.empty_cache()
    return results


def main():
    out_dir = Path(os.environ["JOB_OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_rows = read_jsonl("/data/dev.jsonl")

    all_res = {}
    all_res["s3_9_17_lr2e4_s4"] = run_diag(
        "s3_9_17_lr2e4_s4", 9, 17, Path("/work/ckpts/s3-nonunif-9-17-lr2e4-s4/final.pt"), dev_rows, out_dir
    )
    all_res["s4_8_16_lr1e4_s4"] = run_diag(
        "s4_8_16_lr1e4_s4", 8, 16, Path("/work/ckpts/s4_nonunif_loop8_16_p4-s4/final.pt"), dev_rows, out_dir
    )
    (out_dir / "summary_multidepth.json").write_text(json.dumps(all_res, indent=1))
    print("DONE MULTIDEPTH", flush=True)


if __name__ == "__main__":
    main()
