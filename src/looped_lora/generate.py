"""Greedy batched generation with explicit stop ids, a repetition stop and out-of-memory halving; plus the majority-vote sampler."""
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import stop_ids

MAX_NEW = 4096  # far above a bare-number reply; a reply with no stop token within it is truncated and scored wrong


def looping(text: str, min_chars: int = 200, max_period: int = 800) -> bool:
    """True when an unfinished reply ends in an exact repetition: for some period p <= max_period, its last max(3p, min_chars)
    characters are p-periodic (a degenerate greedy loop, not long reasoning)."""
    n = len(text)
    for p in range(1, min(max_period, n // 3) + 1):
        span = max(3 * p, min_chars)
        if span <= n and text[n - span:n - p] == text[n - span + p:]:
            return True
    return False


class LoopStop:
    """Per-row stopping criterion: every `every` new tokens, a row whose decoded tail (at most `tail_tokens`) is caught by looping()
    stops. It has no stop token, so it comes back truncated."""

    def __init__(self, tok: PreTrainedTokenizerBase, prompt_len: int, every: int = 256, tail_tokens: int = 1200):
        self.tok, self.prompt_len, self.every, self.tail = tok, prompt_len, every, tail_tokens

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kw) -> torch.Tensor:
        new = input_ids.shape[1] - self.prompt_len
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if new < self.every or new % self.every:
            return done
        for i, row in enumerate(input_ids[:, -min(new, self.tail):].tolist()):
            done[i] = looping(self.tok.decode(row, skip_special_tokens=True))
        return done


def generate(model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompts: list[str], max_new: int,
             bs: int) -> tuple[list[str], list[bool], list[int]]:
    """Greedy left-padded batched generation of already-rendered prompts, with LoopStop. Returns texts (the tokens before the first
    stop id, special tokens skipped), truncated flags and new-token counts. A batch that runs out of memory is split in half and
    retried. Batch composition (left padding, matrix shapes) can change bf16 rounding and hence replies: in the twin-in-loop runs the 9B
    split changed about 4% of the replies and 0.85% of the correctness bits (164 gained, 155 lost over 8 seeds x 4,690)."""
    tok.padding_side = "left"
    stops = stop_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    dev = next(model.parameters()).device

    def rows(ps: list[str]) -> list[list[int]]:
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        try:
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops, pad_token_id=pad,
                                   stopping_criteria=[LoopStop(tok, enc.input_ids.shape[1])])
            out = o[:, enc.input_ids.shape[1]:].tolist()
            del o
        except torch.cuda.OutOfMemoryError:
            if len(ps) == 1:
                raise
            out = None  # split outside the except block, so the failed attempt's tensors are freed first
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


def sample(model: PreTrainedModel, tok: PreTrainedTokenizerBase, prompts: list[str], n: int, temperature: float, seed: int,
           bs: int = 128) -> tuple[list[list[str]], list[list[bool]]]:
    """Left-padded batched sampling, n replies per prompt (top-p 1, top-k 0), same stop ids and limit as generate(). The torch seed
    is seed + batch offset over a fixed prompt order, so every prompt's samples repeat."""
    tok.padding_side = "left"
    stops = stop_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    dev = next(model.parameters()).device
    texts, trunc = [], []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        torch.manual_seed(seed + i)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                               num_return_sequences=n, eos_token_id=stops, pad_token_id=pad)
        for row in o[:, enc["input_ids"].shape[1]:].tolist():
            end = next((t for t, x in enumerate(row) if x in stops), None)
            texts.append(tok.decode(row[:end] if end is not None else row, skip_special_tokens=True))
            trunc.append(end is None)
    return [texts[k * n:(k + 1) * n] for k in range(len(prompts))], [trunc[k * n:(k + 1) * n] for k in range(len(prompts))]
