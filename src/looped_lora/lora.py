"""LoRA adapters and per-visit copies of decoder layers.

Every visit of a decoder layer is a shallow copy of the parent layer: it shares the parent's frozen weights but has its own module
dicts and its own `layer_idx`, so each visit (repeats included) owns a separate KV-cache / Gated DeltaNet state slot in generation.
"""
import copy
import math

import torch
from torch import nn

# Adapted projections per layer: the MLP's three projections and the mixer's output projection (GDN `linear_attn.out_proj` or
# attention `self_attn.o_proj`). Query / key / value, GDN input projections, norms, embeddings and the LM head stay frozen.
TARGETS = {"mlp": ("gate_proj", "up_proj", "down_proj"), "linear_attn": ("out_proj",), "self_attn": ("o_proj",)}
MIXERS = ("linear_attn", "self_attn")


class LoRALinear(nn.Module):
    """base(x) + scale * (x A^T) B^T. `base` is the parent's frozen nn.Linear (shared, never copied). A and B are FP32, the low-rank
    path runs in FP32 and is cast back to the activation dtype. A is Kaiming-uniform (a = sqrt(5)), B = 0, so every arm starts as
    the untouched model."""

    def __init__(self, base: nn.Linear, r: int, scale: float):
        super().__init__()
        self.base, self.scale = base, scale
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)


def text_stack(model: nn.Module) -> nn.Module:
    """The decoder stack: `model.model.language_model` for Qwen3.5's multimodal wrapper, else `model.model` (Granite)."""
    return getattr(model.model, "language_model", model.model)


def mixer_of(layer: nn.Module) -> nn.Module:
    return layer._modules.get("linear_attn") or layer._modules.get("self_attn")


def shallow_copy_layer(layer: nn.Module, idx: int) -> nn.Module:
    """A visit of `layer` at stack position `idx`: shares every weight, owns its module dicts, and its mixer's layer_idx is `idx`."""
    new = copy.copy(layer)
    new._modules = dict(layer._modules)
    for name in ("self_attn", "linear_attn"):
        if hasattr(layer, name):
            sub = copy.copy(getattr(layer, name))
            sub._modules = dict(getattr(layer, name)._modules)
            sub.layer_idx = idx
            new._modules[name] = sub
    if hasattr(layer, "layer_idx"):
        new.layer_idx = idx
    return new


def lora_visit(layer: nn.Module, pos: int, r: int, scale: float) -> nn.Module:
    """Visit of `layer` at `pos` whose MLP and mixer output projections are LoRA-wrapped; the parent's modules are untouched."""
    v = shallow_copy_layer(layer, pos)
    mlp = copy.copy(layer.mlp)
    mlp._modules = dict(layer.mlp._modules)
    for n in TARGETS["mlp"]:
        mlp._modules[n] = LoRALinear(layer.mlp._modules[n], r, scale)
    v._modules["mlp"] = mlp
    for name in MIXERS:
        if name in v._modules:
            for n in TARGETS[name]:
                v._modules[name]._modules[n] = LoRALinear(v._modules[name]._modules[n], r, scale)
    return v


def lora_visit_shared(layer: nn.Module, pos: int, tmpl: nn.Module) -> nn.Module:
    """Repeat visit of `layer` at `pos` (own wrapper and cache slot) whose LoRA modules ARE `tmpl`'s (the first visit's)."""
    v = shallow_copy_layer(layer, pos)
    mlp = copy.copy(tmpl.mlp)
    mlp._modules = dict(tmpl.mlp._modules)
    v._modules["mlp"] = mlp
    for name in MIXERS:
        if name in v._modules:
            for n in TARGETS[name]:
                v._modules[name]._modules[n] = tmpl._modules[name]._modules[n]
    return v
