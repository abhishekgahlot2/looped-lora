"""Prompts, tokenisation and the seed-driven, once-through data plan.

The plan: rows are shuffled with random.Random(seed), sorted by length within chunks of 512 and packed into micro-batches of at most
`max_rows` rows and `max_tokens` padded tokens; the micro-batch order is shuffled with the same RNG and consumed from the end. The
consumption order is cut into exactly `steps` contiguous groups of near-equal micro-batch counts, one optimizer step per group, so
every row is used exactly once. Arms with the same seed and tokenizer therefore see the same data in the same order.
"""
import functools
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from transformers import PreTrainedTokenizerBase

PROMPT = "{q}\nReply with only the final number."
LETTER_PROMPT = "{q}\nReply with only the letter of the correct option."
TURN_END = "<|im_end|>"  # end of a chat turn for Qwen3.5 and Granite 4.2 (also their training target's last token)

Encoded = tuple[list[int], int]  # (prompt + target token ids, index of the first target token)


def read_jsonl(path: str | Path, sha256: str) -> list[dict]:
    """Rows of a pinned JSONL file; refuses any other bytes."""
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha256, f"{path} is not the pinned file (sha256 {sha256})"
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


@functools.cache  # get_vocab() rebuilds the whole vocabulary; encode calls this once per training row
def turn_end_id(tok: PreTrainedTokenizerBase) -> int:
    return tok.get_vocab()[TURN_END]


def stop_ids(tok: PreTrainedTokenizerBase) -> list[int]:
    """Token ids that end a reply: end of turn and eos."""
    return sorted({x for x in (tok.eos_token_id, turn_end_id(tok)) if isinstance(x, int) and x >= 0})


def render(tok: PreTrainedTokenizerBase, user: str) -> str:
    """One user turn through the model's chat template, generation prompt added, thinking off, no system message."""
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def encode(tok: PreTrainedTokenizerBase, prompt: str, target: str) -> Encoded:
    """Prompt and target tokenised separately (no special tokens), target + end-of-turn; the loss covers positions start.."""
    p = tok(render(tok, prompt), add_special_tokens=False).input_ids
    t = tok(target, add_special_tokens=False).input_ids + [turn_end_id(tok)]
    return p + t, len(p)


def encode_rows(tok: PreTrainedTokenizerBase, rows: list[dict]) -> list[Encoded]:
    return [encode(tok, PROMPT.format(q=r["question"]), r["gold"]) for r in rows]


def micro_batches(enc: list[Encoded], max_tokens: int, max_rows: int, rng: random.Random) -> list[list[int]]:
    """Shuffle, then group neighbours of similar length so padding stays small; rows * longest <= max_tokens."""
    order = list(range(len(enc)))
    rng.shuffle(order)
    out = []
    for c0 in range(0, len(order), 512):  # sort within chunks of 512: similar lengths together, order still random overall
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
    stream: list[list[int]]  # micro-batches of row indices, consumed from the END
    ends: frozenset[int]  # consumption positions after which an optimizer step is taken
    steps: int
    tokens_per_step: int  # constant loss divisor: floor(input tokens / steps)
    input_tokens: int
    supervised_tokens: int


def make_plan(enc: list[Encoded], seed: int, steps: int, max_tokens: int, max_rows: int) -> Plan:
    n_in = sum(len(ids) for ids, _ in enc)
    stream = micro_batches(enc, max_tokens, max_rows, random.Random(seed))
    m = len(stream)
    assert m >= steps, f"{m} micro-batches cannot form {steps} optimizer groups; lower max_tokens"
    ends = {round((g + 1) * m / steps) - 1 for g in range(steps)}
    assert len(ends) == steps and max(ends) == m - 1
    return Plan(stream, frozenset(ends), steps, max(1, n_in // steps), n_in, sum(len(ids) - s for ids, s in enc))


def order_sha(plan: Plan, ids: list[str]) -> str:
    """First 16 hex digits of sha256 over the row ids in consumption order (the receipts' data-order hash)."""
    order = [i for mb in reversed(plan.stream) for i in mb]
    return hashlib.sha256("\n".join(ids[i] for i in order).encode()).hexdigest()[:16]


def encoded_sha(enc: list[Encoded]) -> str:
    """sha256 of every row's token ids and target start (the receipts' tokenisation hash)."""
    return hashlib.sha256(json.dumps([[ids, s] for ids, s in enc]).encode()).hexdigest()
