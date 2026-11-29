"""Experiment configs: one JSON file per model in configs/ (model pin, data pins, recipe, arms, seeds, chosen pass counts)."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Kind = Literal["twin", "loop", "layerwise"]


@dataclass(frozen=True)
class Arm:
    name: str
    kind: Kind
    site: int  # first adapted layer (zero-based); the block is [site, site + block)
    block: int
    rank: int | tuple[int, ...]  # a twin may give one rank per layer of the model (indexed by layer)
    seeds: tuple[int, ...]
    expected_trainable: int  # asserted before the first update
    gate: str | None = None  # loop only: None = fixed 0.5 re-injection; "channel" / "token" write gate; "token+ri" = both
    passes: int = 1  # pass count of a looped arm (dev pick); one-pass arms are read at 1
    eval_batch: int = 512  # generation batch for dev and test scoring
    depth_loss: tuple[float, float, float] | None = None  # layerwise: (intermediate weight, improvement weight, margin)
    curriculum: tuple[float, ...] | None = None  # layerwise: step fractions after which one more depth is trained

    @property
    def eval_passes(self) -> tuple[int, ...]:
        return (1, 2, 3, 4) if self.kind != "twin" else (1,)


@dataclass(frozen=True)
class Experiment:
    name: str
    model_id: str
    revision: str
    shapes: dict[str, int]  # dimensions from the pinned config.json (used by the trainable-count test)
    data: dict[str, str]  # split -> sha256 of the pinned file ("train", "dev", "test")
    steps: int
    lr: float
    ramp: float  # share of the steps over which the loop's exit gate opens from 0 to 1
    max_tokens: int  # padded tokens per micro-batch
    max_rows: int  # rows per micro-batch
    untouched_batch: int  # generation batch of the untouched model
    arms: dict[str, Arm]
    benchmark: dict[str, list[int]]  # arm -> pass counts scored on the transfer benchmarks
    benchmark_batch: int


def load_experiment(path: str | Path) -> Experiment:
    raw = json.loads(Path(path).read_text())
    arms = {}
    for name, a in raw.pop("arms").items():
        for key in ("seeds", "depth_loss", "curriculum", "rank"):
            if isinstance(a.get(key), list):
                a[key] = tuple(a[key])
        arms[name] = Arm(name=name, **a)
    return Experiment(**raw, arms=arms)
