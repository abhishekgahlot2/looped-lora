"""The loop's identities, cached generation and the trainable counts, on tiny random models (CPU, fp32)."""
from pathlib import Path

import pytest
import torch
from transformers import GraniteConfig, GraniteForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from conftest import ROOT, logits, randomize_adapters, tiny_granite, tiny_qwen
from looped_lora.config import Arm, load_experiment
from looped_lora.loop import build, set_passes
from looped_lora.models import install

GATES = (None, "channel", "token", "token+ri")
PAPER_COUNTS = {"qwen3.5-0.8b": 1_081_344, "qwen3.5-4b": 2_686_976, "qwen3.5-9b": 3_670_016, "qwen3.5-9b-harp": 3_670_016,
                "qwen3.5-9b-competition": 3_670_016, "granite-4.2-8b": 4_710_400}  # Table 1: twin = loop = all-layer within a model


def lora_tensors(trainable: dict) -> list[torch.Tensor]:
    return [p for n, p in trainable.items() if n.endswith((".A", ".B"))]


def copy_adapters(src: dict, dst: dict) -> None:
    a, b = lora_tensors(src), lora_tensors(dst)
    assert [x.shape for x in a] == [x.shape for x in b]
    with torch.no_grad():
        for x, y in zip(a, b):
            y.copy_(x)


@pytest.mark.parametrize("make", [tiny_qwen, tiny_granite], ids=["qwen", "granite"])
def test_loop_at_one_pass_and_closed_exit_equal_twin(make):
    ids = torch.randint(0, 500, (1, 13), generator=torch.Generator().manual_seed(1))
    twin = make()
    _, tw = build(twin, "twin", 2, 6, 4, seed=1)
    randomize_adapters(tw)
    ref = logits(twin, ids)
    for gate in GATES:
        loop = make()
        _, lp = build(loop, "loop", 2, 6, 4, seed=1, gate=gate)
        randomize_adapters(lp)  # gates move off their init too
        copy_adapters(tw, lp)
        set_passes(loop, 1)
        assert torch.equal(logits(loop, ids), ref), (gate, "loop at 1 pass = twin")
        for depth in (2, 3, 4):
            set_passes(loop, depth, a=0.0)
            assert torch.equal(logits(loop, ids), ref), (gate, depth, "exit mix a = 0 = twin")
        set_passes(loop, 4)
        assert (logits(loop, ids) - ref).abs().max() > 1e-4, (gate, "the open loop changes the output")


@pytest.mark.parametrize("make", [tiny_qwen, tiny_granite], ids=["qwen", "granite"])
def test_twin_checkpoint_in_the_loop_layout(make, tmp_path):
    """run 30 plumbing 1: a twin's trained checkpoint installed in the loop's structure gives the twin's logits exactly at one
    pass and different logits at 2-4 passes; its tensors fill the loop's adapter one to one; a checkpoint missing a tensor is refused."""
    ids = torch.randint(0, 500, (2, 13), generator=torch.Generator().manual_seed(6))
    model = make()
    _, tw = build(model, "twin", 2, 6, 4, seed=1)
    randomize_adapters(tw)
    ref = logits(model, ids)
    sd = {n: p.detach().clone() for n, p in tw.items()}
    torch.save(sd, tmp_path / "final.pt")
    arm = Arm("twin", "twin", 2, 4, 4, (1,), 0)
    lp = install(model, arm, 1, tmp_path / "final.pt", as_loop=True)
    assert len(lp) == len(sd) and sorted(x.numel() for x in lp.values()) == sorted(x.numel() for x in sd.values())
    set_passes(model, 1)
    assert torch.equal(logits(model, ids), ref)
    for depth in (2, 3, 4):
        set_passes(model, depth)
        assert (logits(model, ids) - ref).abs().max() > 1e-4, depth
    torch.save(dict(list(sd.items())[1:]), tmp_path / "missing.pt")
    with pytest.raises(AssertionError, match="does not match the twin's layout"):
        install(model, arm, 1, tmp_path / "missing.pt", as_loop=True)


@pytest.mark.parametrize("make", [tiny_qwen, tiny_granite], ids=["qwen", "granite"])
def test_layerwise_at_one_pass_equals_all_layer(make):
    ids = torch.randint(0, 500, (1, 13), generator=torch.Generator().manual_seed(2))
    every = make()
    _, ev = build(every, "twin", 0, 8, 4, seed=1)
    lw = make()
    _, lt = build(lw, "layerwise", 1, 7, 4, seed=1)
    assert all(torch.equal(x, y) for x, y in zip(lora_tensors(ev), lora_tensors(lt))), "same seed and shapes: same initial adapters"
    randomize_adapters(ev)
    randomize_adapters(lt)
    copy_adapters(ev, lt)
    set_passes(lw, 1)
    assert torch.equal(logits(lw, ids), logits(every, ids))
    set_passes(lw, 3)
    assert (logits(lw, ids) - logits(every, ids)).abs().max() > 1e-4


def greedy_uncached(model, ids: torch.Tensor, n: int) -> list[int]:
    cur = ids
    for _ in range(n):
        nxt = logits(model, cur)[0, -1].argmax().item()
        cur = torch.cat([cur, torch.tensor([[nxt]])], 1)
    return cur[0, ids.shape[1]:].tolist()


@pytest.mark.parametrize("make", [tiny_qwen, tiny_granite], ids=["qwen", "granite"])
@pytest.mark.parametrize("arm", [("twin", None), *(("loop", g) for g in GATES), ("layerwise", None)], ids=lambda a: f"{a[0]}-{a[1]}")
def test_cached_generation_equals_uncached_forward(make, arm):
    kind, gate = arm
    model = make()
    _, tr = build(model, kind, 2, 6, 4, seed=1, gate=gate)
    randomize_adapters(tr)
    model.generation_config.eos_token_id = None  # run every step; the random model must not stop early
    ids = torch.randint(0, 500, (1, 11), generator=torch.Generator().manual_seed(3))
    for depth in ((1,) if kind == "twin" else (1, 2, 3, 4)):
        set_passes(model, depth)
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False, pad_token_id=0)
        assert g[0, ids.shape[1]:].tolist() == greedy_uncached(model, ids, 6), (kind, gate, depth)


def meta_model(exp):
    with torch.device("meta"):
        if exp.model_id.startswith("Qwen/"):
            vision = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": exp.shapes["hidden_size"]}
            return Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=dict(exp.shapes), vision_config=vision))
        return GraniteForCausalLM(GraniteConfig(**exp.shapes))


@pytest.mark.parametrize("path", sorted(p for p in (ROOT / "configs").glob("*.json") if p.stem != "benchmarks"), ids=lambda p: p.stem)
def test_trainable_counts_match_the_paper(path: Path):
    exp = load_experiment(path)
    model = meta_model(exp)
    for name, arm in exp.arms.items():
        _, tr = build(model, arm.kind, arm.site, arm.site + arm.block, arm.rank, seed=1, gate=arm.gate)
        assert sum(p.numel() for p in tr.values()) == arm.expected_trainable, (exp.name, name)
        if name.startswith(("twin", "loop", "all_layer")) and "gate" not in name and name != "all_layer_r8":
            assert arm.expected_trainable == PAPER_COUNTS[exp.name], (exp.name, name)
    if exp.name == "qwen3.5-4b":  # Section 3.2: gates add 7,680 / 7,683; rank 8 on every layer is 4x; UpLoop gates add 399,360
        a = {n: x.expected_trainable for n, x in exp.arms.items()}
        assert a["loop8_gate_channel"] - a["loop8"] == 7_680 and a["loop8_gate_token"] - a["loop8"] == 7_683
        assert a["all_layer_r8"] == 4 * a["all_layer"] and a["layerwise"] - a["all_layer_r8"] == 399_360


@pytest.mark.parametrize("make", [tiny_qwen, tiny_granite], ids=["qwen", "granite"])
def test_rank_list_of_equal_ranks_equals_int_rank(make):
    ids = torch.randint(0, 500, (1, 13), generator=torch.Generator().manual_seed(5))
    models, adapters = [], []
    for rank in (2, [2] * 8, (2,) * 8):
        m = make()
        _, tr = build(m, "twin", 0, 8, rank, seed=1)
        models.append(m)
        adapters.append(tr)
    for tr in adapters[1:]:  # same names, order, shapes, dtypes and initial values
        assert list(tr) == list(adapters[0]) and all(torch.equal(tr[n], adapters[0][n]) and tr[n].dtype == adapters[0][n].dtype
                                                     for n in tr)
    for tr in adapters:
        randomize_adapters(tr)  # same seed: the same random B and gate values in every model
    ref = logits(models[0], ids)
    assert all(torch.equal(logits(m, ids), ref) for m in models[1:])
    with pytest.raises(AssertionError):
        build(make(), "loop", 2, 6, [4] * 8, seed=1)  # per-layer ranks are a twin option only


def test_mixed_rank_all_layer_count_at_08b():
    """run 28: rank 2 on layers 2, 5, ..., 23 and 3 on the other 16 gives the twin's 1,081,344 on the 0.8B shapes."""
    exp = load_experiment(ROOT / "configs" / "qwen3.5-0.8b.json")
    arm = exp.arms["all_layer"]
    assert arm.rank == tuple(2 if i % 3 == 2 else 3 for i in range(24)) and (arm.site, arm.block) == (0, 24)
    _, tr = build(meta_model(exp), "twin", 0, 24, list(arm.rank), seed=1)
    assert sum(p.numel() for p in tr.values()) == 1_081_344 == exp.arms["twin8"].expected_trainable
    ranks = [p.shape[0] for n, p in tr.items() if n.endswith("mlp.down_proj.A")]
    assert ranks == list(arm.rank)
