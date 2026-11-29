"""train.run -> evaluate.run -> evaluate.run_vote end to end on a tiny random model (models.load replaced: nothing is downloaded,
and generation is capped at 8 new tokens to keep the test short)."""
import dataclasses
import hashlib
import json
from pathlib import Path

import torch

from conftest import ROOT, randomize_adapters, tiny_qwen
from looped_lora import evaluate, generate, scoring, train
from looped_lora.config import Arm, load_experiment
from looped_lora.loop import build
from looped_lora.models import install


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_train_evaluate_vote(tmp_path, tok, monkeypatch):
    rows = [{"id": f"r{i}", "question": f"Compute {i} + {i + 3}.", "gold": str(2 * i + 3)} for i in range(40)]
    items = [{"id": f"t{i}", "family": f"t{i}", "question": f"What is {i} times 2?", "gold": str(2 * i)} for i in range(3)]
    train_file, test_file = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    data = {"train": write_jsonl(train_file, rows), "test": write_jsonl(test_file, items)}
    n = sum(p.numel() for p in build(tiny_qwen(), "loop", 2, 6, 4, seed=1)[1].values())
    arm = Arm("loop", "loop", 2, 4, 4, (1,), n, passes=4)
    exp = dataclasses.replace(load_experiment(ROOT / "configs" / "qwen3.5-4b.json"), data=data, steps=4, max_tokens=600, max_rows=8,
                              arms={"loop": arm})
    out = tmp_path / "run"
    monkeypatch.setattr(train, "load", lambda *_: (tok, tiny_qwen()))
    receipt = train.run(exp, "loop", 1, train_file, out)
    assert (receipt["trained"]["steps"], receipt["trained"]["examples"], receipt["trained"]["trainable"]) == (4, 40, n)
    saved = torch.load(out / "final.pt", weights_only=True)
    assert any(not torch.equal(v, torch.zeros_like(v)) for k, v in saved.items() if k.endswith(".B")), "training moved the adapters"
    installed = install(tiny_qwen(), arm, 1, out / "final.pt")
    assert all(torch.equal(installed[k], saved[k]) for k in saved)

    monkeypatch.setattr(evaluate, "load", lambda *_: (tok, tiny_qwen()))
    monkeypatch.setattr(scoring, "MAX_NEW", 8)
    monkeypatch.setattr(generate, "MAX_NEW", 8)
    summary = evaluate.run(exp, "loop", 1, out / "final.pt", "test", test_file, out, passes=[1, 4])
    assert sorted(summary) == [1, 4] and all(c["n"] == 3 for c in summary.values())
    assert json.loads((out / "test_p4.json").read_text()).keys() == {"t0", "t1", "t2"}
    flags = json.loads((out / "test_p4.flags.json").read_text())
    assert set(flags) == {"invalid", "truncated"} and len(flags["invalid"]) == summary[4]["invalid"]
    records = json.loads((out / "test_p4.records.json").read_text())
    assert records["data_sha256"] == data["test"] and len(records["records"]) == 3
    evaluate.run_vote(exp, "loop", 1, out / "final.pt", test_file, out)
    run = json.loads((out / "run.json").read_text())
    assert run["trained"] == receipt["trained"] and set(run["test"]) == {"1", "4"} and run["vote"]["1"]["n"] == 3


def test_evaluate_twin_as_loop(tmp_path, tok, monkeypatch):
    """run 30 through evaluate.run: a twin's checkpoint scored in the loop's structure (default passes 1-4) gives, at one
    pass, the replies the twin gives in its own layout."""
    items = [{"id": f"t{i}", "family": f"t{i}", "question": f"What is {i} times 2?", "gold": str(2 * i)} for i in range(3)]
    test_file = tmp_path / "test.jsonl"
    data = {"test": write_jsonl(test_file, items)}
    _, tw = build(tiny_qwen(), "twin", 2, 6, 4, seed=1)
    randomize_adapters(tw)
    torch.save({n: p.detach().clone() for n, p in tw.items()}, tmp_path / "final.pt")
    exp = dataclasses.replace(load_experiment(ROOT / "configs" / "qwen3.5-4b.json"), data=data,
                              arms={"twin": Arm("twin", "twin", 2, 4, 4, (1,), 0)})
    monkeypatch.setattr(evaluate, "load", lambda *_: (tok, tiny_qwen()))
    monkeypatch.setattr(scoring, "MAX_NEW", 8)
    monkeypatch.setattr(generate, "MAX_NEW", 8)
    assert sorted(evaluate.run(exp, "twin", 1, tmp_path / "final.pt", "test", test_file, tmp_path / "twin")) == [1]
    summary = evaluate.run(exp, "twin", 1, tmp_path / "final.pt", "test", test_file, tmp_path / "as_loop", as_loop=True)
    assert sorted(summary) == [1, 2, 3, 4] and all((tmp_path / "as_loop" / f"test_p{k}.flags.json").exists() for k in summary)

    def replies(d: Path) -> list[str]:
        return [r["text"] for r in json.loads((d / "test_p1.records.json").read_text())["records"]]

    assert replies(tmp_path / "as_loop") == replies(tmp_path / "twin")
