"""Shared helpers: tiny random models (CPU, fp32) and the pinned tokenizer from the local Hugging Face cache.

Optional environment variables (tests that need them are skipped when they are unset):
  LOOPED_LORA_POOL      os.pathsep-separated pinned training files (grade-school pool sha256 bdec4348..., competition pool 18b69e02...)
"""
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the local cache only; set before huggingface_hub reads it at import

import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, GraniteConfig, GraniteForCausalLM  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QWEN4B = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")


def snapshot() -> Path:
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(QWEN4B[0], revision=QWEN4B[1], local_files_only=True))
    except Exception:  # noqa: BLE001 - not in the local cache
        pytest.skip("the pinned Qwen3.5-4B tokenizer / config is not in the local Hugging Face cache")


@pytest.fixture(scope="session")
def tok():
    return AutoTokenizer.from_pretrained(str(snapshot()))


def tiny_qwen() -> Qwen3_5ForConditionalGeneration:
    """The pinned Qwen3.5-4B config shrunk to 8 layers (GDN, GDN, GDN, attention) x 2, random weights, fp32."""
    cfg = json.loads((snapshot() / "config.json").read_text())
    t = cfg["text_config"]
    t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, mtp_num_hidden_layers=0,
             layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2)
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, deepstack_visual_indexes=[])
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(**cfg)).float().eval()
    _perturb(model)
    return model


def tiny_granite() -> GraniteForCausalLM:
    """A plain attention-only Granite stack, 8 layers, random weights, fp32."""
    torch.manual_seed(0)
    cfg = GraniteConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=512)
    model = GraniteForCausalLM(cfg).float().eval()
    _perturb(model)
    return model


def _perturb(model: torch.nn.Module) -> None:
    """Random init leaves some norms at exactly 1 / 0; perturb every parameter so no layer is a near-identity by chance."""
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)


def randomize_adapters(trainable: dict[str, torch.nn.Parameter], seed: int = 3) -> None:
    """Give B (zero at init) and every gate random values so adapters and gates change the output."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n in sorted(trainable):
            p = trainable[n]
            if n.endswith(".B") or n.endswith("g"):
                p.add_(torch.randn(p.shape, generator=g) * 0.05)


def logits(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
