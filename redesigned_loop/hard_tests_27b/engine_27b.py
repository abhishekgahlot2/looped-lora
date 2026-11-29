"""Decoder and loader for Qwen3.8-27B. It runs the untouched model, a single-depth loop or the multi-depth readout on
the model's own forward pass. It samples in thinking mode (temperature 1.0, top-p 0.95, top-k 20) or decodes
greedily. Finished sequences leave the batch, and the batch halves after an out-of-memory error."""
import hashlib
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

REPO_27B = "Qwen/Qwen3.8-27B"
REV_27B = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
TURN_END = "<|im_end|>"


def load_base_27b(device: str = "cuda:0"):
    torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(REPO_27B, revision=REV_27B)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        REPO_27B, revision=REV_27B, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa"
    ).eval()
    assert getattr(model.config, "_commit_hash", None) == REV_27B, "27B base revision mismatch"
    lm = model.model.language_model
    types0 = list(lm.config.layer_types)
    cfgs = list({id(c): c for c in (lm.config, model.config.get_text_config())}.values())
    model._parent = (list(lm.layers), types0, cfgs)
    return tok, model


def stop_ids_27b(tok) -> list[int]:
    eos = tok.eos_token_id
    tid = tok.convert_tokens_to_ids(TURN_END)
    vals = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
    if isinstance(tid, int) and tid >= 0:
        vals.add(tid)
    return sorted(vals)


def render_27b(tok, user_content: str, enable_thinking: bool = True, reasoning_effort: str = "medium",
               system_content: str | None = None) -> str:
    msgs = []
    if system_content:
        msgs.append({"role": "system", "content": system_content})
    msgs.append({"role": "user", "content": user_content})
    kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking}
    if enable_thinking:
        kw["reasoning_effort"] = reasoning_effort
    return tok.apply_chat_template(msgs, **kw)


def split_think_final(text: str) -> tuple[str, str]:
    """Extract (thinking, final_response) from Qwen3.8-27B generation (prompt already opens '<think>\\n')."""
    if "</think>" in text:
        th, ans = text.split("</think>", 1)
        return th.strip(), ans.strip()
    return text.strip(), ""


def _slice_cache(cache, keep_idx: torch.Tensor, old_bs: int) -> bool:
    """Recursively slice all tensors with shape[0] == old_bs in Qwen3_5DynamicCache (KV + GDN conv/recurrent)."""
    sliced = 0
    seen = set()

    def _walk(obj, depth: int = 0):
        nonlocal sliced
        if obj is None or id(obj) in seen or depth > 4:
            return
        seen.add(id(obj))
        if isinstance(obj, list):
            for i, x in enumerate(obj):
                if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == old_bs:
                    obj[i] = x.index_select(0, keep_idx.to(x.device))
                    sliced += 1
                else:
                    _walk(x, depth + 1)
        elif isinstance(obj, dict):
            for k, x in list(obj.items()):
                if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == old_bs:
                    obj[k] = x.index_select(0, keep_idx.to(x.device))
                    sliced += 1
                else:
                    _walk(x, depth + 1)
        elif hasattr(obj, "__dict__"):
            for k, x in list(vars(obj).items()):
                if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == old_bs:
                    setattr(obj, k, x.index_select(0, keep_idx.to(x.device)))
                    sliced += 1
                else:
                    _walk(x, depth + 1)

    try:
        _walk(cache)
        return sliced >= 64
    except Exception:
        return False


def _sample_next(logits: torch.Tensor, do_sample: bool, temperature: float, top_p: float, top_k: int,
                 gen: torch.Generator | None) -> torch.Tensor:
    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1)
    x = logits.float() / temperature
    if top_k > 0 and top_k < x.shape[-1]:
        kth = torch.topk(x, top_k, dim=-1).values[:, -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_x, sorted_idx = torch.sort(x, descending=True, dim=-1)
        probs = torch.softmax(sorted_x, dim=-1)
        cum = probs.cumsum(dim=-1)
        drop = (cum - probs) >= top_p
        drop[:, 0] = False
        sorted_x = sorted_x.masked_fill(drop, float("-inf"))
        x = torch.empty_like(x).scatter_(-1, sorted_idx, sorted_x)
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)


def _has_period_loop(tokens: list[int], min_tok: int = 160, max_p: int = 256) -> bool:
    n = len(tokens)
    if n < 3 * min_tok:
        return False
    tail = tokens[-min(n, 3 * max_p):]
    m = len(tail)
    for p in range(8, min(max_p, m // 3) + 1):
        span = max(3 * p, min_tok)
        if span <= m and tail[m - span:m - p] == tail[m - span + p:]:
            return True
    return False


@torch.no_grad()
def generate_batch_compact(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int = 32768,
    bs: int = 32,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
    compact_every: int = 32,
) -> tuple[list[str], list[bool], list[int]]:
    """Fast left-padded batched generation with dynamic active-set KV/GDN compaction."""
    tok.padding_side = "left"
    stops = set(stop_ids_27b(tok))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stops)
    dev = next(model.parameters()).device

    def run_chunk(ps: list[str], chunk_seed: int):
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        B = len(ps)
        gen = torch.Generator(device=dev)
        gen.manual_seed(chunk_seed)

        active_orig = list(range(B))
        out_tokens: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        trunc = [False] * B

        t_chunk0 = time.time()
        try:
            attn_mask = enc.attention_mask
            prefill_len = enc.input_ids.shape[1]
            pos_2d = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)
            pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
            cache_pos = torch.arange(prefill_len, device=dev, dtype=torch.long)
            out = model(
                input_ids=enc.input_ids,
                attention_mask=attn_mask,
                position_ids=pos_3d,
                cache_position=cache_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            next_tok = _sample_next(out.logits[:, -1, :], do_sample, temperature, top_p, top_k, gen)
            last_pos = pos_2d[:, -1:]
            del out

            for step in range(max_new_tokens):
                nxt_list = next_tok.tolist()
                for loc_i, tid in enumerate(nxt_list):
                    oi = active_orig[loc_i]
                    if done[oi]:
                        continue
                    if tid in stops:
                        done[oi] = True
                    else:
                        out_tokens[oi].append(tid)
                        if (step + 1) % 512 == 0 and _has_period_loop(out_tokens[oi]):
                            done[oi] = True
                            trunc[oi] = True

                if all(done):
                    break

                # Compact active batch whenever >=25% of current batch is done or every compact_every steps
                keep_loc = [i for i, oi in enumerate(active_orig) if not done[oi]]
                if len(keep_loc) < len(active_orig) and (
                    (step + 1) % compact_every == 0 or len(keep_loc) * 4 <= len(active_orig) * 3
                ):
                    keep_t = torch.tensor(keep_loc, device=dev, dtype=torch.long)
                    if _slice_cache(cache, keep_t, old_bs=len(active_orig)):
                        active_orig = [active_orig[i] for i in keep_loc]
                        next_tok = next_tok.index_select(0, keep_t)
                        attn_mask = attn_mask.index_select(0, keep_t)
                        last_pos = last_pos.index_select(0, keep_t)

                if (step + 1) % 512 == 0:
                    dt_c = max(1e-3, time.time() - t_chunk0)
                    tot_t = sum(len(x) for x in out_tokens)
                    print(
                        f"    [chunk step {step+1}/{max_new_tokens}] active={len(active_orig)}/{B} "
                        f"tok/s={tot_t/dt_c:.0f} elapsed={dt_c:.1f}s mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                        flush=True,
                    )

                if step + 1 >= max_new_tokens:
                    for oi in active_orig:
                        if not done[oi]:
                            trunc[oi] = True
                    break

                attn_mask = torch.cat([attn_mask, torch.ones((len(active_orig), 1), device=dev, dtype=attn_mask.dtype)], dim=1)
                last_pos = last_pos + 1
                step_pos_3d = last_pos.unsqueeze(0).expand(3, -1, -1).contiguous()
                step_cache_pos = torch.tensor([prefill_len + step], device=dev, dtype=torch.long)
                out = model(
                    input_ids=next_tok.unsqueeze(1),
                    attention_mask=attn_mask,
                    position_ids=step_pos_3d,
                    cache_position=step_cache_pos,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                next_tok = _sample_next(out.logits[:, -1, :], do_sample, temperature, top_p, top_k, gen)
                del out

            del cache, enc
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"    [OOM] halving chunk bs={len(ps)} -> {len(ps)//2}", flush=True)
            del enc
            torch.cuda.empty_cache()
            if len(ps) == 1:
                raise
            mid = len(ps) // 2
            t1, tr1, n1 = run_chunk(ps[:mid], chunk_seed)
            t2, tr2, n2 = run_chunk(ps[mid:], chunk_seed + 100003)
            return t1 + t2, tr1 + tr2, n1 + n2

        texts = [tok.decode(toks, skip_special_tokens=True) for toks in out_tokens]
        ntoks = [len(toks) for toks in out_tokens]
        return texts, trunc, ntoks

    all_t, all_tr, all_n = [], [], []
    t_gen0 = time.time()
    for i0 in range(0, len(prompts), bs):
        t, tr, n = run_chunk(prompts[i0:i0 + bs], seed + i0 * 997)
        all_t.extend(t)
        all_tr.extend(tr)
        all_n.extend(n)
        print(f"  [gen progress] {len(all_t)}/{len(prompts)} done in {time.time()-t_gen0:.1f}s (mean_tok={sum(all_n)/len(all_n):.0f}, trunc={sum(all_tr)})", flush=True)
    return all_t, all_tr, all_n


@torch.no_grad()
def verify_loop_off_parity(model, tok, prompts: list[str], max_new: int = 32) -> dict:
    """Verify exact token-for-token parity between our compact decoder and standard HF model.generate (greedy)."""
    tok.padding_side = "left"
    stops = stop_ids_27b(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stops)
    dev = next(model.parameters()).device

    t_fast, _, _ = generate_batch_compact(model, tok, prompts, max_new_tokens=max_new, bs=len(prompts), do_sample=False)
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops, pad_token_id=pad_id)
    t_hf = []
    for row in o[:, enc.input_ids.shape[1]:].tolist():
        cut = next((j for j, x in enumerate(row) if x in stops), len(row))
        t_hf.append(tok.decode(row[:cut], skip_special_tokens=True))
    exact = sum(a == b for a, b in zip(t_fast, t_hf))
    return {"prompts": len(prompts), "exact_matches": exact, "parity": exact == len(prompts)}
