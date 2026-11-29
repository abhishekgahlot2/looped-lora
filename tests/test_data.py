"""The once-through data plan: exact step count, every row once, and the recorded data-order hashes of the grade-school pool (seeds
1-5) and of the competition pool (run 29, seeds 1-3)."""
import hashlib
import os
import random
from pathlib import Path

import pytest

from looped_lora.data import PROMPT, encode_rows, make_plan, order_sha, read_jsonl

TRAIN_SHA = "bdec434899fc230a31c2881901cfc78f987a1361a399e78f9f8e370cee8fb742"
POOLS = {  # pinned training file -> rows, input tokens, answer tokens, tokens per step, recorded data-order hash by seed
    TRAIN_SHA: (51_525, 4_303_913, 191_223, 2937, {1: "0aef8184268069e4", 2: "6ace1082a024d36e", 3: "2c43f300b776a801",
                                                     4: "6c1213417624d6cc", 5: "19cff3611f73447d"}),
    "18b69e02c4512b233bbd06b112519dac4871c9085465bd57433129a004628d44": (92_002, 9_363_992, 407_000, 6391, {
        1: "575de3f436374be4", 2: "318fd08ce099bf00", 3: "02c08161b8084333"}),
}


def test_plan_uses_every_row_once_in_exactly_the_planned_steps():
    rng = random.Random(0)
    enc = [([0] * rng.randint(20, 250), 10) for _ in range(3000)]
    plan = make_plan(enc, 7, 97, 2048, 64)
    assert sorted(i for mb in plan.stream for i in mb) == list(range(3000))
    assert len(plan.ends) == 97 and max(plan.ends) == len(plan.stream) - 1
    assert all(len(mb) <= 64 and len(mb) * max(len(enc[i][0]) for i in mb) <= 2048 for mb in plan.stream)
    assert plan.tokens_per_step == sum(len(ids) for ids, _ in enc) // 97
    assert make_plan(enc, 7, 97, 2048, 64) == plan and make_plan(enc, 8, 97, 2048, 64).stream != plan.stream


ENCODED: dict[str, tuple[list[dict], list]] = {}  # encoded once per session


def pool(sha: str, tok) -> tuple[list[dict], list]:
    """Rows and encoding of the pinned training file with this sha256, from the files on LOOPED_LORA_POOL (os.pathsep-separated)."""
    if sha not in ENCODED:
        files = [Path(p) for p in os.environ.get("LOOPED_LORA_POOL", "").split(os.pathsep) if p and Path(p).exists()]
        path = next((p for p in files if hashlib.sha256(p.read_bytes()).hexdigest() == sha), None)
        if path is None:
            pytest.skip(f"put the training file with sha256 {sha[:8]}... on LOOPED_LORA_POOL to run this test")
        rows = read_jsonl(path, sha)
        ENCODED[sha] = rows, encode_rows(tok, rows)
    return ENCODED[sha]


@pytest.mark.parametrize("sha", list(POOLS), ids=["grade-school", "competition"])
def test_plan_reproduces_the_recorded_order_hashes(sha, tok):
    rows, enc = pool(sha, tok)
    n, n_in, n_answer, per_step, recorded = POOLS[sha]
    assert (len(rows), sum(len(ids) for ids, _ in enc), sum(len(ids) - s for ids, s in enc)) == (n, n_in, n_answer)
    for seed, want in recorded.items():
        plan = make_plan(enc, seed, 1465, 2048, 64)
        assert plan.tokens_per_step == per_step
        assert order_sha(plan, [r["id"] for r in rows]) == want, seed


