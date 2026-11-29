"""Data, strict scoring and greedy generation helpers. Prompts, token order and scoring match src/looped_lora."""
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

sys.set_int_max_str_digits(0)

MODEL_ID = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MAX_TRAINABLE = 3_670_016
PROMPT = "{q}\nReply with only the final number."
TURN_END = "<|im_end|>"
MAX_NEW = 4096

_INT = r"\d{1,3}(?:,\d{3})+|\d+"
_NUM = re.compile(rf"(?P<sign>[-+]?)(?:(?P<int>{_INT})(?:\.(?P<dec>\d+))?|\.(?P<dec_only>\d+))")
_FRAC = re.compile(r"(?P<sign>[-+]?)(?P<num>\d+)/(?P<den>\d+)")
_TEXFRAC = re.compile(r"(?P<sign>[-+]?)\\[dt]?frac\{(?P<nsign>[-+]?)(?P<num>\d+)\}\{(?P<den>\d+)\}")


def load_base(device: str = "cuda:0"):
    torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa"
    ).eval()
    assert getattr(model.config, "_commit_hash", None) == REVISION, "base model revision mismatch"
    lm = model.model.language_model
    types0 = list(lm.config.layer_types)
    cfgs = list({id(c): c for c in (lm.config, model.config.get_text_config())}.values())
    model._parent = (list(lm.layers), types0, cfgs)
    return tok, model


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def render(tok, content: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def turn_end_id(tok) -> int:
    tid = tok.convert_tokens_to_ids(TURN_END)
    assert isinstance(tid, int) and tid >= 0
    return tid


def stop_ids(tok) -> list[int]:
    eos = tok.eos_token_id
    return sorted({*(eos if isinstance(eos, list) else ([eos] if eos is not None else [])), turn_end_id(tok)})


def encode_rows(tok, rows: list[dict]) -> list[tuple[list[int], int]]:
    end_id = turn_end_id(tok)
    out = []
    for r in rows:
        p = tok(render(tok, PROMPT.format(q=r["question"])), add_special_tokens=False).input_ids
        t = tok(r["gold"], add_special_tokens=False).input_ids + [end_id]
        out.append((p + t, len(p)))
    return out


def micro_batches(enc: list[tuple[list[int], int]], max_tokens: int, max_rows: int, rng: random.Random) -> list[list[int]]:
    order = list(range(len(enc)))
    rng.shuffle(order)
    out = []
    for c0 in range(0, len(order), 512):
        chunk = sorted(order[c0:c0 + 512], key=lambda i: len(enc[i][0]))
        cur = []
        for i in chunk:
            w = max([len(enc[j][0]) for j in cur] + [len(enc[i][0])])
            if cur and (w * (len(cur) + 1) > max_tokens or len(cur) == max_rows):
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


@dataclass(frozen=True)
class Plan:
    stream: list[list[int]]
    ends: frozenset[int]
    steps: int
    tokens_per_step: int
    input_tokens: int
    supervised_tokens: int


def make_plan(enc: list[tuple[list[int], int]], seed: int, steps: int = 1465, max_tokens: int = 2048,
              max_rows: int = 64, epochs: int = 1) -> Plan:
    """For epochs=1, gives the same plan and order_sha as src/looped_lora/data.py:make_plan. For epochs>1, concatenates
    independently shuffled passes (seeds seed, seed+1000, ...)."""
    n_in = sum(len(ids) for ids, _ in enc)
    n_sup = sum(len(ids) - s for ids, s in enc)
    if epochs == 1:
        stream = micro_batches(enc, max_tokens, max_rows, random.Random(seed))
    else:
        # stream is consumed from the END via .pop(), so reverse epoch order so epoch 0 runs first
        ep_streams = [micro_batches(enc, max_tokens, max_rows, random.Random(seed + 1000 * ep)) for ep in range(epochs)]
        stream = []
        for st in reversed(ep_streams):
            stream.extend(st)
    m = len(stream)
    total_steps = steps * epochs
    assert m >= total_steps, f"{m} micro-batches < {total_steps} steps"
    ends = {round((g + 1) * m / total_steps) - 1 for g in range(total_steps)}
    assert len(ends) == total_steps and max(ends) == m - 1
    return Plan(stream, frozenset(ends), total_steps, max(1, n_in // steps), n_in * epochs, n_sup * epochs)


def order_sha(plan: Plan, ids: list[str]) -> str:
    order = [i for mb in reversed(plan.stream) for i in mb]
    return hashlib.sha256("\n".join(ids[i] for i in order).encode()).hexdigest()[:16]


def _unwrap(t: str) -> str:
    t = t.strip().replace("\u2212", "-").replace("\u2013", "-")
    if t.endswith(".") and not t.endswith(".."):
        t = t[:-1].strip()
    while True:
        before = t
        for a, b in (("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if t.startswith(a) and t.endswith(b) and len(t) >= len(a) + len(b) + 1:
                t = t[len(a):len(t) - len(b)].strip()
        m = re.fullmatch(r"\\(?:boxed|fbox)\s*\{(.*)\}", t, re.S)
        if m:
            t = m.group(1).strip()
        if t == before:
            return t


def parse_scalar(text: str) -> Fraction | None:
    t = _unwrap(text)
    if re.search(r",\s|\d\s+\d", t):
        return None
    t = t.replace(",\\!", ",").replace("{,}", ",").replace("\\!", "").replace(" ", "")
    m = _NUM.fullmatch(t)
    if m:
        sgn = -1 if m.group("sign") == "-" else 1
        if m.group("dec_only") is not None:
            return sgn * Fraction("0." + m.group("dec_only"))
        whole = m.group("int").replace(",", "")
        return sgn * Fraction(whole + ("." + m.group("dec") if m.group("dec") else ""))
    for rx in (_FRAC, _TEXFRAC):
        m = rx.fullmatch(t)
        if m and int(m.group("den")) != 0:
            sign = (-1 if m.group("sign") == "-" else 1) * (-1 if m.groupdict().get("nsign") == "-" else 1)
            return sign * Fraction(int(m.group("num")), int(m.group("den")))
    return None


def grade_number(item: dict, text: str, truncated: bool) -> dict:
    v = None if truncated else parse_scalar(text)
    return {
        "id": item["id"],
        "family": item.get("family"),
        "correct": int(v is not None and v == parse_scalar(item["gold"])),
        "invalid": int(v is None),
        "truncated": int(bool(truncated)),
        "text": text,
    }


def looping(text: str, min_chars: int = 200, max_period: int = 800) -> bool:
    n = len(text)
    for p in range(1, min(max_period, n // 3) + 1):
        span = max(3 * p, min_chars)
        if span <= n and text[n - span:n - p] == text[n - span + p:]:
            return True
    return False


class LoopStop:
    def __init__(self, tok, prompt_len: int, every: int = 256, tail_tokens: int = 1200):
        self.tok, self.prompt_len, self.every, self.tail = tok, prompt_len, every, tail_tokens

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kw) -> torch.Tensor:
        new = input_ids.shape[1] - self.prompt_len
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if new < self.every or new % self.every:
            return done
        for i, row in enumerate(input_ids[:, -min(new, self.tail):].tolist()):
            done[i] = looping(self.tok.decode(row, skip_special_tokens=True))
        return done


def generate_greedy(model, tok, prompts: list[str], max_new: int = MAX_NEW, bs: int = 128):
    """Deterministic greedy left-padded batched generation with LoopStop."""
    tok.padding_side = "left"
    stops = stop_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    dev = next(model.parameters()).device

    def rows(ps: list[str]) -> list[list[int]]:
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        try:
            with torch.no_grad():
                o = model.generate(
                    **enc, max_new_tokens=max_new, do_sample=False,
                    eos_token_id=stops, pad_token_id=pad,
                    stopping_criteria=[LoopStop(tok, enc.input_ids.shape[1])],
                )
            out = o[:, enc.input_ids.shape[1]:].tolist()
            del o
        except torch.cuda.OutOfMemoryError:
            if len(ps) == 1:
                raise
            out = None
        del enc
        torch.cuda.empty_cache()
        return out if out is not None else rows(ps[:len(ps) // 2]) + rows(ps[len(ps) // 2:])

    texts, trunc, ntok = [], [], []
    for s0 in range(0, len(prompts), bs):
        for row in rows(prompts[s0:s0 + bs]):
            cut = next((j for j, x in enumerate(row) if x in stops), None)
            trunc.append(cut is None)
            ntok.append(cut if cut is not None else len(row))
            texts.append(tok.decode(row[:cut] if cut is not None else row, skip_special_tokens=True))
    return texts, trunc, ntok


def score_dev(model, tok, items: list[dict], bs: int = 128) -> dict:
    prompts = [render(tok, PROMPT.format(q=it["question"])) for it in items]
    texts, trunc, ntok = generate_greedy(model, tok, prompts, MAX_NEW, bs=bs)
    recs = [grade_number(it, t, tr) for it, t, tr in zip(items, texts, trunc)]
    n = len(recs)
    return {
        "n": n,
        "correct": sum(r["correct"] for r in recs),
        "acc": round(sum(r["correct"] for r in recs) / n * 100.0, 2),
        "invalid": sum(r["invalid"] for r in recs),
        "truncated": sum(r["truncated"] for r in recs),
        "mean_new_tok": round(sum(ntok) / n, 2),
        "bits": {r["id"]: r["correct"] for r in recs},
    }


def check_cache_parity(model, tok, prompts: list[str], max_new: int = 16) -> dict:
    """Verify cached greedy generation matches step-by-step uncached forward pass (bf16)."""
    tok.padding_side = "left"
    stops = stop_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    dev = next(model.parameters()).device
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.no_grad():
        cached = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops, pad_token_id=pad, use_cache=True
        )[:, enc.input_ids.shape[1]:]
        # Uncached step-by-step greedy
        ids = enc.input_ids.clone()
        mask = enc.attention_mask.clone()
        uncached_cols = []
        for _ in range(cached.shape[1]):
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            uncached_cols.append(nxt)
            ids = torch.cat([ids, nxt], dim=1)
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        uncached = torch.cat(uncached_cols, dim=1)
    # Compare up to first stop token per row
    tot = eq = 0
    for r in range(cached.shape[0]):
        c_row, u_row = cached[r].tolist(), uncached[r].tolist()
        for ct, ut in zip(c_row, u_row):
            tot += 1
            eq += int(ct == ut)
            if ct in stops or ut in stops:
                break
    return {"tokens_checked": tot, "tokens_equal": eq, "agreement": round(eq / max(1, tot), 4)}
