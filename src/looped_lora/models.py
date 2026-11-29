"""Model loading at a pinned revision, and arm installation from a config (optionally with trained adapter weights)."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from .config import Arm
from .loop import build, twin_in_loop


def load(model_id: str, revision: str) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """bf16 weights on cuda:0 with sdpa attention (cuDNN SDPA off). Qwen3.5 loads with its own multimodal class (text stack at
    model.model.language_model); Granite with AutoModelForCausalLM. Model and tokenizer must come from the pinned revision."""
    torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    cls = Qwen3_5ForConditionalGeneration if "Qwen3.5" in model_id else AutoModelForCausalLM
    model = cls.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, device_map={"": "cuda:0"},
                                attn_implementation="sdpa").eval()
    assert getattr(model.config, "_commit_hash", None) == revision, "base model revision differs from the pinned revision"
    assert tok.init_kwargs.get("_commit_hash") in (None, revision), "tokenizer revision differs from the pinned revision"
    return tok, model


def install(model: PreTrainedModel, arm: Arm, seed: int, checkpoint: str | Path, as_loop: bool = False) -> dict[str, torch.nn.Parameter]:
    """Build `arm` (same seed as training) and copy the trained tensors in; the checkpoint must name exactly the arm's tensors.
    as_loop: a twin's tensors are installed in the loop's structure on the twin's block and rank instead."""
    if as_loop:
        assert arm.kind == "twin" and arm.gate is None, (arm.kind, arm.gate)
        return twin_in_loop(model, arm.site, arm.site + arm.block, arm.rank, seed, torch.load(checkpoint, weights_only=True))
    _, trainable = build(model, arm.kind, arm.site, arm.site + arm.block, arm.rank, seed, gate=arm.gate)
    sd = torch.load(checkpoint, weights_only=True)
    assert set(sd) == set(trainable), sorted(set(sd) ^ set(trainable))[:5]
    with torch.no_grad():
        for n, p in trainable.items():
            p.copy_(sd[n].to(p.device, p.dtype))
    return trainable
