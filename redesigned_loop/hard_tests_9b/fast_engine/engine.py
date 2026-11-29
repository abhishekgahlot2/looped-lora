"""Continuous-batching engine for Qwen3.5-9B and Qwen3.8-27B. It runs the untouched model, the all-layer adapter, the
loop and the multi-depth readout on the model's own forward pass. It keeps a paged bf16 KV pool and per-slot GDN
state. It decodes with Triton paged kernels (PyTorch fallback) and CUDA graphs per batch bucket. Requests can be
preempted and resumed, and replies can run to the full 262,144-token context."""
from __future__ import annotations

import gc
import hashlib
import signal
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    F = None      # type: ignore

try:
    import transformers.models.qwen3_5.modeling_qwen3_5 as q35
    from transformers import AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
except Exception:
    q35 = None    # type: ignore
    AutoTokenizer = None  # type: ignore
    ALL_ATTENTION_FUNCTIONS = None  # type: ignore
    Qwen3_5ForConditionalGeneration = None  # type: ignore

try:
    from .cache_pool import (
        DEFAULT_BUCKETS,
        DEFAULT_PAGE_SIZE,
        HybridCachePool,
        ModelCacheSpec,
        PagedHybridDecodeCache,
        PagedHybridPrefillCache,
        PagedHybridVerifyCache,
        build_bucket_list,
        choose_bucket,
        fallback_paged_flash_decode,
        fallback_paged_flash_verify,
        fallback_paged_kv_scatter_decode,
        fallback_paged_kv_scatter_prefill,
        fallback_paged_kv_scatter_verify,
        fallback_slot_indexed_causal_conv1d_rollback,
        fallback_slot_indexed_causal_conv1d_verify,
        fallback_slot_indexed_gdn_rollback_replay,
        fallback_slot_indexed_gdn_verify,
    )
    from .graders import split_think_final
    from .mtp_drafter import MTPDrafter
    from .scheduler import RequestState, SlotScheduler
    from .speculative import AdaptiveNgramDrafter, speculative_verify_and_sample
except ImportError:
    from cache_pool import (
        DEFAULT_BUCKETS,
        DEFAULT_PAGE_SIZE,
        HybridCachePool,
        ModelCacheSpec,
        PagedHybridDecodeCache,
        PagedHybridPrefillCache,
        PagedHybridVerifyCache,
        build_bucket_list,
        choose_bucket,
        fallback_paged_flash_decode,
        fallback_paged_flash_verify,
        fallback_paged_kv_scatter_decode,
        fallback_paged_kv_scatter_prefill,
        fallback_paged_kv_scatter_verify,
        fallback_slot_indexed_causal_conv1d_rollback,
        fallback_slot_indexed_causal_conv1d_verify,
        fallback_slot_indexed_gdn_rollback_replay,
        fallback_slot_indexed_gdn_verify,
    )
    from graders import split_think_final
    from mtp_drafter import MTPDrafter
    from scheduler import RequestState, SlotScheduler
    from speculative import AdaptiveNgramDrafter, speculative_verify_and_sample

try:
    from . import triton_kernels as _tk_mod
except Exception:
    try:
        import triton_kernels as _tk_mod
    except Exception:
        _tk_mod = None

_triton_paged_flash_decode = getattr(_tk_mod, "paged_flash_decode", None)
_triton_paged_kv_scatter_decode = getattr(_tk_mod, "paged_kv_scatter_decode", None)
_triton_paged_kv_scatter_prefill = getattr(_tk_mod, "paged_kv_scatter_prefill", None)
_triton_paged_kv_scatter_verify = getattr(_tk_mod, "paged_kv_scatter_verify", None)
_triton_paged_flash_verify = getattr(_tk_mod, "paged_flash_verify", None)
_triton_pick_num_splits = getattr(_tk_mod, "pick_num_splits", None)
_HAS_TRITON_KERNELS = (
    _triton_paged_flash_decode is not None
    and _triton_paged_kv_scatter_decode is not None
    and _triton_paged_kv_scatter_prefill is not None
)

try:
    from . import triton_gdn as _tg_mod
except Exception:
    try:
        import triton_gdn as _tg_mod
    except Exception:
        _tg_mod = None

_slot_indexed_conv1d_update = getattr(_tg_mod, "slot_indexed_causal_conv1d_update", None)
_slot_indexed_gdn_decode = getattr(_tg_mod, "slot_indexed_gdn_decode", None)
_slot_indexed_conv1d_verify = getattr(_tg_mod, "slot_indexed_causal_conv1d_verify", None)
_slot_indexed_conv1d_rollback = getattr(_tg_mod, "slot_indexed_causal_conv1d_rollback", None)
_slot_indexed_gdn_verify = getattr(_tg_mod, "slot_indexed_gdn_verify", None)
_slot_indexed_gdn_rollback_replay = getattr(_tg_mod, "slot_indexed_gdn_rollback_replay", None)
_HAS_TRITON_GDN = _slot_indexed_conv1d_update is not None and _slot_indexed_gdn_decode is not None


def _no_grad():
    if torch is not None:
        return torch.no_grad()
    return lambda fn: fn


# ---------------------------------------------------------------------------
# Model and checkpoint registry (read-only)
# ---------------------------------------------------------------------------

REPO_9B = "Qwen/Qwen3.5-9B"
REV_9B = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
REPO_27B = "Qwen/Qwen3.8-27B"
REV_27B = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
TURN_END = "<|im_end|>"

LOOP_9B_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_9b_hard/d4b-lp1220-s4/final.pt", "9f06226b0c6a9217be00d0747a5cad578d655ef6987cff5b01b4ef8e6f1bb883"),
    5: ("/work/ckpts_9b_hard/d4b-lp1220-s5/final.pt", "7c1fa671497e14ff10c30cba4cca2a2ff6626cff3f7eb888b92af6784f89ee75"),
    6: ("/work/ckpts_9b_hard/d4b-lp1220-s6/final.pt", "03b27f94118e2c24c9bee28692d4c4bee13f1040d023afd58f3f6b38eb545711"),
    7: ("/work/ckpts_9b_hard/d4b-lp1220-s7/final.pt", "c70198ec5686a3e3510c99791d7bd97f5171f945f400b3d74e3cb94dc864fd03"),
}
ALL_LAYER_9B_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_9b_hard/d4b-al-s4/final.pt", "3f7adfe2d751f539889d6c3407fe02d6c4754f0195f0966d98e50fd09dc710b3"),
    5: ("/work/ckpts_9b_hard/d4b-al-s5/final.pt", "a438058f8f0cd1b2283c7163d03a96644cc2d55f60f7b956ab00504151fbe65c"),
    6: ("/work/ckpts_9b_hard/d4b-al-s6/final.pt", "3da14d197b3ec18846a6213372fd969d804d2f25de33675eb096aa6c0e8c57a7"),
    7: ("/work/ckpts_9b_hard/d4b-al-s7/final.pt", "dec65eceb039bcf921f1f93fb39f4b2a63b206bbd61653c8e37b71f32775a23b"),
}
LOOP_27B_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_27b/c2_loop_32_48_p3-s4/final.pt", "2297f3c21f004cc96e496a6b3b1be95e502da62e500b94be05dfcc3c9b1252ad"),
    5: ("/work/ckpts_27b/c2_loop_32_48_p3-s5/final.pt", "85dff87a0e7184285a23da1548534528b4f4acca6963ba2c2021517052552c64"),
    6: ("/work/ckpts_27b/c2_loop_32_48_p3-s6/final.pt", "dcf1c3930b9120b11652f0a84cdc0feb355024a67a6db48af019beb49b45c237"),
    7: ("/work/ckpts_27b/c2_loop_32_48_p3-s7/final.pt", "45c51f78ea2e517305ea55d2debe588677683851292102cf018f9d369787dad2"),
}


# ---------------------------------------------------------------------------
# Global runtime patches (compatible with first_engine/engine_9b.py)
# ---------------------------------------------------------------------------

_FLA_CONV_PATCHED = False
_PAGED_SDPA_PATCHED = False
_FUSED_GDN_PATCHED = False
_PREV_SDPA_FN = None
_ORIG_GDN_FORWARD = None
# Active context during paged CUDAGraph/eager decode:
# (slot_ids_i32, block_table, seq_lens_i32, mid_o, mid_lse, num_splits, page_size, dummy_slot, flash_decode_fn)
_ACTIVE_PAGED_CTX = None


def ensure_fused_gdn_patched() -> bool:
    """Patch Qwen3_5GatedDeltaNet.forward to run zero-copy in-place Triton conv1d + GDN on PagedHybridDecodeCache (K=1)
    and PagedHybridVerifyCache (K>=1 speculative verify)."""
    global _FUSED_GDN_PATCHED, _ORIG_GDN_FORWARD, q35
    if _FUSED_GDN_PATCHED:
        return True
    if torch is None:
        return False
    if q35 is None:
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as _q35_mod
            q35 = _q35_mod
        except Exception:
            return False
    if not hasattr(q35, "Qwen3_5GatedDeltaNet"):
        return False

    orig_fwd = q35.Qwen3_5GatedDeltaNet.forward
    _ORIG_GDN_FORWARD = orig_fwd

    def _fused_gdn_forward(
        self,
        hidden_states,
        cache_params=None,
        attention_mask=None,
        **kwargs,
    ):
        if (
            cache_params is not None
            and isinstance(cache_params, PagedHybridDecodeCache)
            and cache_params.use_fused_gdn
            and _HAS_TRITON_GDN
            and hidden_states.shape[1] == 1
            and not self.training
        ):
            if attention_mask is not None:
                hidden_states = q35.apply_mask_to_padding_states(hidden_states, attention_mask)

            batch_size, seq_len, _ = hidden_states.shape
            lp = cache_params.layers[self.layer_idx]
            pool = lp._pool
            gdn_slot = lp.gdn_slot
            slot_ids = lp._slot_ids_i32
            dummy_slot = pool.dummy_slot

            mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
            z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

            mixed_qkv = _slot_indexed_conv1d_update(
                mixed_qkv,
                pool.conv_pools[gdn_slot],
                slot_ids,
                self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                dummy_slot=dummy_slot,
            )

            mixed_qkv = mixed_qkv.transpose(1, 2)
            query, key, value = torch.split(
                mixed_qkv,
                [self.key_dim, self.key_dim, self.value_dim],
                dim=-1,
            )
            query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
            key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
            value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

            beta = b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

            core_attn_out = _slot_indexed_gdn_decode(
                query,
                key,
                value,
                g,
                beta,
                pool.recurrent_pools[gdn_slot],
                slot_ids,
                scale=None,
                dummy_slot=dummy_slot,
                use_qk_l2norm_in_kernel=True,
                l2norm_eps=1e-6,
            )

            core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
            z = z.reshape(-1, self.head_v_dim)
            core_attn_out = self.norm(core_attn_out, z)
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
            return self.out_proj(core_attn_out)

        if (
            cache_params is not None
            and isinstance(cache_params, PagedHybridVerifyCache)
            and not self.training
        ):
            if attention_mask is not None:
                hidden_states = q35.apply_mask_to_padding_states(hidden_states, attention_mask)

            batch_size, seq_len, _ = hidden_states.shape
            lp = cache_params.layers[self.layer_idx]
            pool = lp._pool
            gdn_slot = lp.gdn_slot
            slot_ids = lp._slot_ids_i32
            dummy_slot = pool.dummy_slot

            mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, C, K]
            z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

            # Save pre-conv inputs into static flat rollback scratch (CUDA-Graph safe, 0 alloc)
            if lp.verify_x_buf is not None:
                lp.verify_x_buf.copy_(mixed_qkv)

            conv_v_fn = _slot_indexed_conv1d_verify or fallback_slot_indexed_causal_conv1d_verify
            mixed_qkv = conv_v_fn(
                mixed_qkv,
                pool.conv_pools[gdn_slot],
                slot_ids,
                self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                dummy_slot=dummy_slot,
            )

            mixed_qkv = mixed_qkv.transpose(1, 2)
            query, key, value = torch.split(
                mixed_qkv,
                [self.key_dim, self.key_dim, self.value_dim],
                dim=-1,
            )
            query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
            key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
            value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

            beta = b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

            if lp.verify_k_buf is not None:
                lp.verify_k_buf.copy_(key)
                lp.verify_v_buf.copy_(value)
                lp.verify_g_buf.copy_(g)
                lp.verify_beta_buf.copy_(beta)

            gdn_v_fn = _slot_indexed_gdn_verify or fallback_slot_indexed_gdn_verify
            core_attn_out = gdn_v_fn(
                query,
                key,
                value,
                g,
                beta,
                pool.recurrent_pools[gdn_slot],
                slot_ids,
                use_qk_l2norm_in_kernel=True,
                dummy_slot=dummy_slot,
                scale=None,
                l2norm_eps=1e-6,
            )

            core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
            z = z.reshape(-1, self.head_v_dim)
            core_attn_out = self.norm(core_attn_out, z)
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
            return self.out_proj(core_attn_out)

        return orig_fwd(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

    q35.Qwen3_5GatedDeltaNet.forward = _fused_gdn_forward
    _FUSED_GDN_PATCHED = True
    return True


def _try_patch_fla_conv(device: str = "cuda:0") -> bool:
    """Patch q35.causal_conv1d_update -> fla Triton kernel after live numerical parity check."""
    global _FLA_CONV_PATCHED
    if _FLA_CONV_PATCHED:
        return True
    if torch is None or q35 is None or not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return False
    try:
        from fla.modules.convolution import causal_conv1d_update as fla_upd
    except Exception:
        return False

    orig_upd = q35.causal_conv1d_update

    def patched_upd(hidden_states, conv_state, weight, bias=None, activation=None):
        x_t = hidden_states.transpose(1, 2).contiguous()
        out = fla_upd(x_t, conv_state, weight=weight, bias=bias, activation=activation)
        y = out[0] if isinstance(out, tuple) else out
        if isinstance(out, tuple) and len(out) > 1 and out[1] is not conv_state:
            conv_state.copy_(out[1])
        return y.transpose(1, 2)

    try:
        x = torch.randn(4, 128, 1, device=device, dtype=torch.bfloat16)
        w = torch.randn(128, 4, device=device, dtype=torch.bfloat16)
        b = torch.randn(128, device=device, dtype=torch.bfloat16)
        s1 = torch.randn(4, 128, 4, device=device, dtype=torch.bfloat16)
        s2 = s1.clone()
        y1 = orig_upd(x.clone(), s1, w, b, "silu")
        y2 = patched_upd(x.clone(), s2, w, b, "silu")
        if (y1 - y2).abs().max().item() <= 5e-2 and (s1 - s2).abs().max().item() <= 1e-3:
            q35.causal_conv1d_update = patched_upd
            _FLA_CONV_PATCHED = True
            print("[serving.engine] Patched q35.causal_conv1d_update -> fla Triton kernel (verified)", flush=True)
            return True
    except Exception as e:
        print(f"[serving.engine] fla conv1d patch skipped: {e}", flush=True)
    return False


def _ensure_paged_sdpa_patched() -> bool:
    """Wrap ALL_ATTENTION_FUNCTIONS['sdpa'] so paged decode runs int64 Triton Paged FlashDecoding."""
    global _PAGED_SDPA_PATCHED, _PREV_SDPA_FN, ALL_ATTENTION_FUNCTIONS
    if _PAGED_SDPA_PATCHED:
        return True
    if ALL_ATTENTION_FUNCTIONS is None:
        try:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _aaf
            ALL_ATTENTION_FUNCTIONS = _aaf
        except Exception:
            return False
    prev_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa")
    if prev_fn is None:
        return False
    _PREV_SDPA_FN = prev_fn

    def _serving_sdpa_wrapper(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        ctx = _ACTIVE_PAGED_CTX
        if ctx is not None and attention_mask is None and not module.training:
            (
                is_verify,
                slot_ids_i32,
                block_table,
                seq_or_base_lens_i32,
                mid_o,
                mid_lse,
                num_splits,
                page_size,
                dummy_slot,
                attn_fn,
            ) = ctx
            if is_verify or query.shape[2] == 1:
                sc = scaling if scaling is not None else (1.0 / (query.shape[-1] ** 0.5))
                out = attn_fn(
                    query,
                    key,
                    value,
                    slot_ids_i32,
                    block_table,
                    seq_or_base_lens_i32,
                    sc,
                    mid_o,
                    mid_lse,
                    num_splits,
                    page_size=page_size,
                    dummy_slot=dummy_slot,
                )
                return out, None
        return _PREV_SDPA_FN(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS["sdpa"] = _serving_sdpa_wrapper
    _PAGED_SDPA_PATCHED = True
    return True


def _pick_num_splits(b_pad: int, h_kv: int = 4, num_sms: int = 132) -> int:
    if _triton_pick_num_splits is not None:
        try:
            return int(_triton_pick_num_splits(b_pad, h_kv=h_kv, num_sms=num_sms))
        except TypeError:
            return int(_triton_pick_num_splits(b_pad))
    if b_pad <= 2:
        return 128
    if b_pad <= 8:
        return 64
    if b_pad <= 32:
        return 32
    if b_pad <= 96:
        return 16
    return 8


def _resolve_model_scale(model_scale: str) -> tuple[str, str, str]:
    ms = str(model_scale).strip().lower()
    if ms in ("9b", "qwen3.5-9b", "qwen/qwen3.5-9b"):
        return "9b", REPO_9B, REV_9B
    if ms in ("27b", "qwen3.8-27b", "qwen/qwen3.8-27b", "qwen3.5-27b"):
        return "27b", REPO_27B, REV_27B
    raise ValueError(f"Unsupported model_scale={model_scale!r}; expected '9b' or '27b'")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stop_ids_for_tok(tok) -> list[int]:
    eos = tok.eos_token_id
    tid = tok.convert_tokens_to_ids(TURN_END)
    vals = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
    if isinstance(tid, int) and tid >= 0:
        vals.add(tid)
    return sorted(vals)


def render_prompt(
    tok,
    user_content: str,
    model_scale: str = "9b",
    enable_thinking: bool = True,
    reasoning_effort: str = "medium",
    system_content: str | None = None,
) -> str:
    msgs = []
    if system_content:
        msgs.append({"role": "system", "content": system_content})
    msgs.append({"role": "user", "content": user_content})
    kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking}
    ms = str(model_scale).strip().lower()
    if enable_thinking and "27" in ms:
        kw["reasoning_effort"] = reasoning_effort
    return tok.apply_chat_template(msgs, **kw)


def load_base_model(model_scale: str = "9b", device: str = "cuda:0", repo: str | None = None, rev: str | None = None):
    """Load untouched base Qwen3.5-9B or Qwen3.8-27B in bf16 with verified patches."""
    assert torch is not None, "load_base_model requires PyTorch"
    scale_key, def_repo, def_rev = _resolve_model_scale(model_scale)
    use_repo = repo or def_repo
    use_rev = rev or def_rev

    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
    _try_patch_fla_conv(device=device)
    _ensure_paged_sdpa_patched()
    ensure_fused_gdn_patched()

    tok = AutoTokenizer.from_pretrained(use_repo, revision=use_rev)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        use_repo, revision=use_rev, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa"
    ).eval()
    if getattr(model.config, "_commit_hash", None) is not None:
        assert model.config._commit_hash == use_rev, (
            f"Base revision mismatch: {model.config._commit_hash} != {use_rev}"
        )
    lm = model.model.language_model
    types0 = list(lm.config.layer_types)
    cfgs = list({id(c): c for c in (lm.config, model.config.get_text_config())}.values())
    model._parent = (list(lm.layers), types0, cfgs)
    model._scale_key = scale_key
    return tok, model


def load_model_and_arm(
    model_scale: str,
    arm: str,
    seed: int = 4,
    preset: str | None = None,
    budget_r: int = 4,
    alpha_init: float = 0.20,
    ckpt: str | None = None,
    expected_sha256: str | None = None,
    mode: str | None = None,
    passes: int | None = None,
    md_depths: list[int] | str | None = None,
    device: str = "cuda:0",
):
    """Unified loader for Qwen3.5-9B & Qwen3.8-27B across untouched, all_layer, and loop arms."""
    try:
        from .loops import (
            build_loop,
            get_preset_for_model,
            get_text_config,
            infer_params_per_rank_layer,
            install_multidepth_tails,
            remove_hooks,
            set_depths,
        )
    except ImportError:
        from loops import (
            build_loop,
            get_preset_for_model,
            get_text_config,
            infer_params_per_rank_layer,
            install_multidepth_tails,
            remove_hooks,
            set_depths,
        )

    scale_key, repo, rev = _resolve_model_scale(model_scale)
    arm_l = str(arm).strip().lower()
    assert arm_l in ("untouched", "all_layer", "loop"), f"Unknown arm={arm!r}"

    tok, model = load_base_model(model_scale=scale_key, device=device)
    num_layers, hidden_size, p_per_rank = infer_params_per_rank_layer(model)
    max_budget = int(budget_r) * num_layers * p_per_rank

    if arm_l == "untouched":
        eff_preset = "untouched"
    elif arm_l == "all_layer":
        eff_preset = "all_layer"
    else:
        eff_preset = preset or ("loop_12_20_p3" if scale_key == "9b" else "loop_32_48_p3")

    eff_alpha = alpha_init
    cfg = get_preset_for_model(model, eff_preset, budget_r_all=budget_r, alpha_init=eff_alpha)
    info = build_loop(model, cfg, seed=seed)
    assert info["n_trainable"] <= max_budget, f"Over trainable budget: {info['n_trainable']} > {max_budget}"

    ckpt_str = ckpt
    exp_sha = expected_sha256
    ckpt_sha = None
    if arm_l != "untouched":
        if not ckpt_str:
            if scale_key == "9b" and arm_l == "loop" and seed in LOOP_9B_CKPTS:
                ckpt_str, exp_sha = LOOP_9B_CKPTS[seed]
            elif scale_key == "9b" and arm_l == "all_layer" and seed in ALL_LAYER_9B_CKPTS:
                ckpt_str, exp_sha = ALL_LAYER_9B_CKPTS[seed]
            elif scale_key == "27b" and arm_l == "loop" and seed in LOOP_27B_CKPTS:
                ckpt_str, exp_sha = LOOP_27B_CKPTS[seed]
        assert ckpt_str, f"ckpt path required for model_scale={scale_key}, arm={arm_l}, seed={seed}"
        ckpt_path = Path(ckpt_str)
        assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"
        ckpt_sha = file_sha256(ckpt_path)
        if exp_sha:
            assert ckpt_sha == exp_sha, f"Checkpoint SHA256 mismatch: {ckpt_sha} != {exp_sha}"
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        trainable = info["trainable"]
        assert set(sd.keys()) == set(trainable.keys()), (
            f"Checkpoint key mismatch! extra={len(set(sd)-set(trainable))}, missing={len(set(trainable)-set(sd))}"
        )
        with torch.no_grad():
            for n, p in trainable.items():
                assert sd[n].shape == p.shape, f"Shape mismatch on {n}: {sd[n].shape} != {p.shape}"
                p.copy_(sd[n].to(device=p.device, dtype=p.dtype))

    remove_hooks(info)
    model.eval()

    if mode is None:
        if arm_l == "loop":
            eff_mode = "logprob_avg" if scale_key == "9b" else "single"
        else:
            eff_mode = "single"
    else:
        eff_mode = str(mode)

    eff_passes = int(passes) if passes is not None else 2
    if md_depths is None:
        eff_md_depths = [1, 2]
    elif isinstance(md_depths, str):
        eff_md_depths = [int(x.strip()) for x in md_depths.split(",") if x.strip()]
    else:
        eff_md_depths = [int(x) for x in md_depths]

    if cfg.blocks:
        if eff_mode == "single":
            set_depths(info, [eff_passes] * len(cfg.blocks))
        elif eff_mode in ("prob_avg", "logprob_avg", "loopcd"):
            head = install_multidepth_tails(model, info, eff_md_depths)
            head.mode = eff_mode
            head.weights = [1.0 / len(eff_md_depths)] * len(eff_md_depths)
            set_depths(info, [max(eff_md_depths)] * len(cfg.blocks))
        else:
            raise ValueError(f"Unsupported readout mode: {eff_mode}")

    n_req_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_req_after == info["n_trainable"], (
        f"Trainable count changed after readout install: {n_req_after} != {info['n_trainable']}"
    )
    assert n_req_after <= max_budget, f"Over trainable budget after readout install: {n_req_after}"

    tc = get_text_config(model)
    cfg_meta = {
        "model_scale": scale_key,
        "repo": repo,
        "rev": rev,
        "arm": arm_l,
        "preset": eff_preset,
        "seed": int(seed),
        "budget_r": int(budget_r),
        "n_trainable": int(info["n_trainable"]),
        "max_trainable": int(max_budget),
        "mode": eff_mode,
        "passes": eff_passes,
        "md_depths": eff_md_depths,
        "ckpt_path": ckpt_str,
        "ckpt_sha256": ckpt_sha,
        "num_layers": int(num_layers),
        "hidden_size": int(hidden_size),
        "num_attention_heads": int(tc.num_attention_heads),
        "num_key_value_heads": int(tc.num_key_value_heads),
        "head_dim": int(getattr(tc, "head_dim", hidden_size // int(tc.num_attention_heads))),
        "max_position_embeddings": int(getattr(tc, "max_position_embeddings", 262144)),
    }
    return tok, model, info, ckpt_sha, cfg_meta


# ---------------------------------------------------------------------------
# Fast Vectorized Preemption-Invariant Sampling
# ---------------------------------------------------------------------------

def stateless_uniform_u01(seeds: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Stateless SplitMix64 hash -> uniform float32 in (0, 1), invariant to batching & preemption."""
    x = (seeds.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (
        (positions.astype(np.uint64) + np.uint64(1)) * np.uint64(0xBF58476D1CE4E5B9)
    )
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    # Map 24 top bits to strictly interior (0, 1) so 0-probability buckets are never selected
    u = ((x >> np.uint64(40)).astype(np.float64) + 0.5) / float(1 << 24)
    return u.astype(np.float32)


def sample_next_tokens(
    logits: Any,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    req_seeds: list[int],
    req_positions: list[int],
) -> tuple[list[int], list[bool]]:
    """Fast vectorized top-k + top-p sampling (with exact greedy fast path & nonfinite detection)."""
    finite_mask = torch.isfinite(logits).all(dim=-1)
    nonfinite_flags = (~finite_mask).tolist()
    if any(nonfinite_flags):
        logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)

    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1).tolist(), nonfinite_flags

    u_np = stateless_uniform_u01(
        np.asarray(req_seeds, dtype=np.int64),
        np.asarray(req_positions, dtype=np.int64),
    )
    u = torch.from_numpy(u_np).to(device=logits.device, dtype=torch.float32).unsqueeze(-1)

    vocab_size = logits.shape[-1]
    if top_k > 0 and top_k < vocab_size:
        # Run topk directly on bf16/fp16 logits (strictly monotonic for T>0; 0 full-vocab fp32 cast)
        vals_raw, idx = torch.topk(logits, top_k, dim=-1)
        vals = vals_raw.float() / float(temperature)
        if 0.0 < top_p < 1.0:
            probs = torch.softmax(vals, dim=-1)
            cum = probs.cumsum(dim=-1)
            drop = (cum - probs) >= top_p
            drop[:, 0] = False
            vals = vals.masked_fill(drop, float("-inf"))
        probs = torch.softmax(vals, dim=-1)
        cdf = probs.cumsum(dim=-1)
        cdf[:, -1] = 1.0
        choice = (cdf < u).sum(dim=-1).clamp(max=top_k - 1).unsqueeze(-1)
        toks = idx.gather(-1, choice).squeeze(-1)
        return toks.tolist(), nonfinite_flags

    x = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_x, sorted_idx = torch.sort(x, descending=True, dim=-1)
        probs = torch.softmax(sorted_x, dim=-1)
        cum = probs.cumsum(dim=-1)
        drop = (cum - probs) >= top_p
        drop[:, 0] = False
        sorted_x = sorted_x.masked_fill(drop, float("-inf"))
        probs = torch.softmax(sorted_x, dim=-1)
        cdf = probs.cumsum(dim=-1)
        cdf[:, -1] = 1.0
        choice = (cdf < u).sum(dim=-1).clamp(max=vocab_size - 1).unsqueeze(-1)
        toks = sorted_idx.gather(-1, choice).squeeze(-1)
        return toks.tolist(), nonfinite_flags

    probs = torch.softmax(x, dim=-1)
    cdf = probs.cumsum(dim=-1)
    cdf[:, -1] = 1.0
    toks = (cdf < u).sum(dim=-1).clamp(max=vocab_size - 1)
    return toks.tolist(), nonfinite_flags


# ---------------------------------------------------------------------------
# Per-Bucket CUDAGraph Decode State
# ---------------------------------------------------------------------------

def _run_batched_dual_tail_pass(
    model: Any,
    pool: HybridCachePool,
    g_inp: Any,
    g_pos3: Any,
    trunk_cache: Any,
    tail_cache_2b: Any,
    ctx_trunk: tuple,
    ctx_tail_2b: tuple,
    b_pad: int,
) -> tuple[Any, Any]:
    """Run trunk layers at batch B, then concatenate [h_d1; h_d2] -> [2B] to run tail+norm+lm_head once."""
    global _ACTIVE_PAGED_CTX
    try:
        from .loops import combine_dual_depth_logits, text_stack
    except ImportError:
        from loops import combine_dual_depth_logits, text_stack

    dual_tail = pool.dual_tail
    assert dual_tail is not None
    lm = text_stack(model)
    head = model.lm_head
    d1, d2 = dual_tail.depths

    _ACTIVE_PAGED_CTX = ctx_trunk
    hidden_states = lm.embed_tokens(g_inp)
    position_embeddings = lm.rotary_emb(hidden_states, g_pos3)
    for i in range(dual_tail.trunk_end_pos):
        hidden_states = lm.layers[i](
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_ids=None,
            past_key_values=trunk_cache,
            use_cache=True,
        )

    h_d1 = head.holder[f"h{d1}"]
    h_d2 = head.holder[f"h{d2}"]
    h_2b = torch.cat([h_d1, h_d2], dim=0)
    cos, sin = position_embeddings
    pos_emb_2b = (torch.cat([cos, cos], dim=0), torch.cat([sin, sin], dim=0))

    _ACTIVE_PAGED_CTX = ctx_tail_2b
    for pos in dual_tail.tail1_positions:
        h_2b = lm.layers[pos](
            h_2b,
            position_embeddings=pos_emb_2b,
            attention_mask=None,
            position_ids=None,
            past_key_values=tail_cache_2b,
            use_cache=True,
        )

    h_norm_2b = lm.norm(h_2b)
    z_2b = head.base_head(h_norm_2b)
    z_d1 = z_2b[:b_pad]
    z_d2 = z_2b[b_pad:]
    logits = combine_dual_depth_logits(head, z_d1, z_d2, out_dtype=z_2b.dtype)
    return logits, h_norm_2b[b_pad:]


class _BucketRunner:
    """Static GPU buffers + lazy warmup + CUDAGraph capture/replay for one padded batch size `B_pad` (K=1)."""

    def __init__(
        self,
        b_pad: int,
        pool: HybridCachePool,
        model: Any,
        flash_decode_fn: Callable,
        use_cudagraph: bool,
        graph_pool_handle: Any,
        num_sms: int = 132,
        mtp_drafter: Any | None = None,
    ):
        self.b_pad = int(b_pad)
        self.pool = pool
        self.model = model
        self.flash_decode_fn = flash_decode_fn
        self.use_cudagraph = bool(use_cudagraph and pool.device.type == "cuda")
        self.graph_pool_handle = graph_pool_handle
        self.mtp_drafter = mtp_drafter

        dev = pool.device
        dtype = pool.kv_dtype
        spec = pool.spec
        self.num_splits = _pick_num_splits(b_pad, h_kv=spec.num_key_value_heads, num_sms=num_sms)

        # Static GPU input/output tensors (addresses never change after init)
        self.g_inp = torch.zeros((b_pad, 1), dtype=torch.long, device=dev)
        self.g_pos3 = torch.zeros((3, b_pad, 1), dtype=torch.long, device=dev)
        self.g_cache_pos = torch.zeros((1,), dtype=torch.long, device=dev)
        self.g_slot_ids_i32 = torch.full((b_pad,), pool.dummy_slot, dtype=torch.int32, device=dev)
        self.g_slot_ids_i64 = torch.full((b_pad,), pool.dummy_slot, dtype=torch.long, device=dev)
        self.g_write_pos_i32 = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
        self.g_seq_lens_i32 = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
        self.g_active_mask_b = torch.zeros((b_pad,), dtype=torch.float32, device=dev)
        self.g_logits = torch.zeros((b_pad, spec.vocab_size), dtype=dtype, device=dev)
        self.g_last_hidden = (
            torch.zeros((b_pad, spec.hidden_size), dtype=dtype, device=dev)
            if mtp_drafter is not None
            else None
        )

        # Split-KV FlashDecode workspace
        self.mid_o = torch.empty(
            (b_pad, spec.num_attention_heads, self.num_splits, spec.head_dim), dtype=torch.float32, device=dev
        )
        self.mid_lse = torch.empty(
            (b_pad, spec.num_attention_heads, self.num_splits), dtype=torch.float32, device=dev
        )

        # Pinned host staging buffers for zero-alloc H2D updates
        pin = dev.type == "cuda"
        self._h_inp = torch.zeros((b_pad, 1), dtype=torch.long, pin_memory=pin)
        self._h_pos3 = torch.zeros((3, b_pad, 1), dtype=torch.long, pin_memory=pin)
        self._h_slots = torch.full((b_pad,), pool.dummy_slot, dtype=torch.int32, pin_memory=pin)
        self._h_wpos = torch.zeros((b_pad,), dtype=torch.int32, pin_memory=pin)
        self._h_slens = torch.zeros((b_pad,), dtype=torch.int32, pin_memory=pin)
        self._h_mask = torch.zeros((b_pad,), dtype=torch.float32, pin_memory=pin)

        self.decode_cache = PagedHybridDecodeCache(
            pool=pool,
            b_pad=b_pad,
            slot_ids_i32=self.g_slot_ids_i32,
            slot_ids_i64=self.g_slot_ids_i64,
            write_pos_i32=self.g_write_pos_i32,
            active_mask_b=self.g_active_mask_b,
            use_fused_gdn=pool.use_fused_gdn,
        )

        # Batched 2B dual-tail static buffers (halves 6.8GB tail + 2.0GB lm_head weight reads)
        if pool.is_batched_dual_tail:
            b2 = 2 * b_pad
            self.num_splits_2b = _pick_num_splits(b2, h_kv=spec.num_key_value_heads, num_sms=num_sms)
            self.g_slot_ids_2b_i32 = torch.full((b2,), pool.dummy_slot, dtype=torch.int32, device=dev)
            self.g_slot_ids_2b_i64 = torch.full((b2,), pool.dummy_slot, dtype=torch.long, device=dev)
            self.g_write_pos_2b_i32 = torch.zeros((b2,), dtype=torch.int32, device=dev)
            self.g_seq_lens_2b_i32 = torch.zeros((b2,), dtype=torch.int32, device=dev)
            self.g_active_mask_2b = torch.zeros((b2,), dtype=torch.float32, device=dev)
            self.mid_o_2b = torch.empty(
                (b2, spec.num_attention_heads, self.num_splits_2b, spec.head_dim), dtype=torch.float32, device=dev
            )
            self.mid_lse_2b = torch.empty(
                (b2, spec.num_attention_heads, self.num_splits_2b), dtype=torch.float32, device=dev
            )
            self._h_slots_2b = torch.full((b2,), pool.dummy_slot, dtype=torch.int32, pin_memory=pin)
            self._h_wpos_2b = torch.zeros((b2,), dtype=torch.int32, pin_memory=pin)
            self._h_slens_2b = torch.zeros((b2,), dtype=torch.int32, pin_memory=pin)
            self._h_mask_2b = torch.zeros((b2,), dtype=torch.float32, pin_memory=pin)
            self.decode_cache_2b = PagedHybridDecodeCache(
                pool=pool,
                b_pad=b2,
                slot_ids_i32=self.g_slot_ids_2b_i32,
                slot_ids_i64=self.g_slot_ids_2b_i64,
                write_pos_i32=self.g_write_pos_2b_i32,
                active_mask_b=self.g_active_mask_2b,
                use_fused_gdn=pool.use_fused_gdn,
            )
        else:
            self.decode_cache_2b = None

        self._mask_dict = {"full_attention": None, "linear_attention": None}
        self._warmup_count = 0
        self.graph = None

    def _run_forward_once(self) -> None:
        global _ACTIVE_PAGED_CTX
        ctx_trunk = (
            False,
            self.g_slot_ids_i32,
            self.pool.block_table,
            self.g_seq_lens_i32,
            self.mid_o,
            self.mid_lse,
            self.num_splits,
            self.pool.page_size,
            self.pool.dummy_slot,
            self.flash_decode_fn,
        )
        try:
            if self.pool.is_batched_dual_tail and self.decode_cache_2b is not None:
                ctx_tail = (
                    False,
                    self.g_slot_ids_2b_i32,
                    self.pool.block_table,
                    self.g_seq_lens_2b_i32,
                    self.mid_o_2b,
                    self.mid_lse_2b,
                    self.num_splits_2b,
                    self.pool.page_size,
                    self.pool.dummy_slot,
                    self.flash_decode_fn,
                )
                logits, h_norm_d2 = _run_batched_dual_tail_pass(
                    self.model,
                    self.pool,
                    self.g_inp,
                    self.g_pos3,
                    self.decode_cache,
                    self.decode_cache_2b,
                    ctx_trunk,
                    ctx_tail,
                    self.b_pad,
                )
                self.g_logits.copy_(logits[:, -1, :])
                if self.g_last_hidden is not None:
                    self.g_last_hidden.copy_(h_norm_d2[:, -1, :])
            else:
                _ACTIVE_PAGED_CTX = ctx_trunk
                if self.mtp_drafter is not None:
                    self.mtp_drafter.capture_enabled = True
                try:
                    out = self.model(
                        input_ids=self.g_inp,
                        attention_mask=self._mask_dict,
                        position_ids=self.g_pos3,
                        cache_position=self.g_cache_pos,
                        past_key_values=self.decode_cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                finally:
                    if self.mtp_drafter is not None:
                        self.mtp_drafter.capture_enabled = False
                self.g_logits.copy_(out.logits[:, -1, :])
                if self.g_last_hidden is not None and self.mtp_drafter is not None:
                    h_cap = self.mtp_drafter.pop_captured_hidden()
                    if h_cap is not None:
                        self.g_last_hidden.copy_(h_cap[:, -1, :])
        finally:
            _ACTIVE_PAGED_CTX = None

    @_no_grad()
    def step(
        self,
        tokens: list[int],
        slot_ids: list[int],
        write_positions: list[int],
    ) -> Any:
        """Execute 1 decode step for `len(tokens) <= b_pad` active requests, returning `[B_active, V]` logits."""
        n_act = len(tokens)
        assert 1 <= n_act <= self.b_pad
        dummy = self.pool.dummy_slot

        # Populate pinned host staging buffers (zero transient GPU allocations)
        pos_t = torch.tensor(write_positions, dtype=torch.long)
        slots_t = torch.tensor(slot_ids, dtype=torch.int32)
        wpos_t = torch.tensor(write_positions, dtype=torch.int32)
        slens_t = torch.tensor([p + 1 for p in write_positions], dtype=torch.int32)
        self._h_inp[:n_act, 0] = torch.tensor(tokens, dtype=torch.long)
        self._h_pos3[:, :n_act, 0] = pos_t.unsqueeze(0)
        self._h_slots[:n_act] = slots_t
        self._h_wpos[:n_act] = wpos_t
        self._h_slens[:n_act] = slens_t
        self._h_mask[:n_act] = 1.0
        if n_act < self.b_pad:
            self._h_inp[n_act:, 0] = 0
            self._h_pos3[:, n_act:, 0] = 0
            self._h_slots[n_act:] = dummy
            self._h_wpos[n_act:] = 0
            self._h_slens[n_act:] = 0
            self._h_mask[n_act:] = 0.0

        nb = self.pool.device.type == "cuda"
        self.g_inp.copy_(self._h_inp, non_blocking=nb)
        self.g_pos3.copy_(self._h_pos3, non_blocking=nb)
        self.g_slot_ids_i32.copy_(self._h_slots, non_blocking=nb)
        self.g_slot_ids_i64.copy_(self.g_slot_ids_i32)
        self.g_write_pos_i32.copy_(self._h_wpos, non_blocking=nb)
        self.g_seq_lens_i32.copy_(self._h_slens, non_blocking=nb)
        self.g_active_mask_b.copy_(self._h_mask, non_blocking=nb)

        if self.pool.is_batched_dual_tail and self.decode_cache_2b is not None:
            bp = self.b_pad
            off = int(self.pool.tail2_offset)
            self._h_slots_2b[:n_act] = slots_t
            self._h_slots_2b[bp : bp + n_act] = slots_t + off
            self._h_wpos_2b[:n_act] = wpos_t
            self._h_wpos_2b[bp : bp + n_act] = wpos_t
            self._h_slens_2b[:n_act] = slens_t
            self._h_slens_2b[bp : bp + n_act] = slens_t
            self._h_mask_2b[:n_act] = 1.0
            self._h_mask_2b[bp : bp + n_act] = 1.0
            if n_act < bp:
                self._h_slots_2b[n_act:bp] = dummy
                self._h_slots_2b[bp + n_act :] = dummy
                self._h_wpos_2b[n_act:bp] = 0
                self._h_wpos_2b[bp + n_act :] = 0
                self._h_slens_2b[n_act:bp] = 0
                self._h_slens_2b[bp + n_act :] = 0
                self._h_mask_2b[n_act:bp] = 0.0
                self._h_mask_2b[bp + n_act :] = 0.0
            self.g_slot_ids_2b_i32.copy_(self._h_slots_2b, non_blocking=nb)
            self.g_slot_ids_2b_i64.copy_(self.g_slot_ids_2b_i32)
            self.g_write_pos_2b_i32.copy_(self._h_wpos_2b, non_blocking=nb)
            self.g_seq_lens_2b_i32.copy_(self._h_slens_2b, non_blocking=nb)
            self.g_active_mask_2b.copy_(self._h_mask_2b, non_blocking=nb)

        if not self.use_cudagraph:
            self._run_forward_once()
        elif self.graph is not None:
            self.graph.replay()
        elif self._warmup_count < 2:
            self._run_forward_once()
            self._warmup_count += 1
        else:
            torch.cuda.synchronize(self.pool.device)
            g = torch.cuda.CUDAGraph()
            if self.graph_pool_handle is not None:
                with torch.cuda.graph(g, pool=self.graph_pool_handle):
                    self._run_forward_once()
            else:
                with torch.cuda.graph(g):
                    self._run_forward_once()
            self.graph = g
            self.graph.replay()
            self._warmup_count += 1

        return self.g_logits[:n_act]

    def close(self) -> None:
        self.graph = None


class _VerifyBucketRunner:
    """Lazy CUDAGraph-capable runner for K-token speculative verify `(b_pad, k_steps)` sharing graph pool."""

    def __init__(
        self,
        b_pad: int,
        k_steps: int,
        pool: HybridCachePool,
        model: Any,
        flash_verify_fn: Callable,
        use_cudagraph: bool,
        graph_pool_handle: Any,
        num_sms: int = 132,
        mtp_drafter: Any | None = None,
    ):
        self.b_pad = int(b_pad)
        self.k_steps = int(k_steps)
        self.pool = pool
        self.model = model
        self.flash_verify_fn = flash_verify_fn
        self.use_cudagraph = bool(use_cudagraph and pool.device.type == "cuda")
        self.graph_pool_handle = graph_pool_handle
        self.mtp_drafter = mtp_drafter

        dev = pool.device
        dtype = pool.kv_dtype
        spec = pool.spec
        self.num_splits = _pick_num_splits(b_pad, h_kv=spec.num_key_value_heads, num_sms=num_sms)

        self.g_inp = torch.zeros((b_pad, k_steps), dtype=torch.long, device=dev)
        self.g_pos3 = torch.zeros((3, b_pad, k_steps), dtype=torch.long, device=dev)
        self.g_cache_pos = torch.arange(k_steps, dtype=torch.long, device=dev)
        self.g_slot_ids_i32 = torch.full((b_pad,), pool.dummy_slot, dtype=torch.int32, device=dev)
        self.g_slot_ids_i64 = torch.full((b_pad,), pool.dummy_slot, dtype=torch.long, device=dev)
        self.g_write_pos_i32 = torch.zeros((b_pad,), dtype=torch.int32, device=dev)
        self.g_accept_lens_i32 = torch.full((b_pad,), k_steps, dtype=torch.int32, device=dev)
        self.g_logits = torch.zeros((b_pad, k_steps, spec.vocab_size), dtype=dtype, device=dev)
        self.g_last_hidden = (
            torch.zeros((b_pad, k_steps, spec.hidden_size), dtype=dtype, device=dev)
            if mtp_drafter is not None
            else None
        )

        # Shared flat FlashVerify workspace across all (b_pad, K) runners -> 0 per-bucket workspace bloat
        self.mid_o, self.mid_lse = pool.get_verify_flash_workspace(b_pad, k_steps, self.num_splits)

        pin = dev.type == "cuda"
        self._h_inp = torch.zeros((b_pad, k_steps), dtype=torch.long, pin_memory=pin)
        self._h_pos3 = torch.zeros((3, b_pad, k_steps), dtype=torch.long, pin_memory=pin)
        self._h_slots = torch.full((b_pad,), pool.dummy_slot, dtype=torch.int32, pin_memory=pin)
        self._h_wpos = torch.zeros((b_pad,), dtype=torch.int32, pin_memory=pin)
        self._h_acc = torch.full((b_pad,), k_steps, dtype=torch.int32, pin_memory=pin)
        self._k_offsets = torch.arange(k_steps, dtype=torch.long)

        self.verify_cache = PagedHybridVerifyCache(
            pool=pool,
            b_pad=b_pad,
            k_steps=k_steps,
            slot_ids_i32=self.g_slot_ids_i32,
            write_pos_i32=self.g_write_pos_i32,
        )

        if pool.is_batched_dual_tail:
            b2 = 2 * b_pad
            self.num_splits_2b = _pick_num_splits(b2, h_kv=spec.num_key_value_heads, num_sms=num_sms)
            self.g_slot_ids_2b_i32 = torch.full((b2,), pool.dummy_slot, dtype=torch.int32, device=dev)
            self.g_slot_ids_2b_i64 = torch.full((b2,), pool.dummy_slot, dtype=torch.long, device=dev)
            self.g_write_pos_2b_i32 = torch.zeros((b2,), dtype=torch.int32, device=dev)
            self.g_accept_lens_2b_i32 = torch.full((b2,), k_steps, dtype=torch.int32, device=dev)
            self.mid_o_2b, self.mid_lse_2b = pool.get_verify_flash_workspace(b2, k_steps, self.num_splits_2b)
            self._h_slots_2b = torch.full((b2,), pool.dummy_slot, dtype=torch.int32, pin_memory=pin)
            self._h_wpos_2b = torch.zeros((b2,), dtype=torch.int32, pin_memory=pin)
            self._h_acc_2b = torch.full((b2,), k_steps, dtype=torch.int32, pin_memory=pin)
            self.verify_cache_2b = PagedHybridVerifyCache(
                pool=pool,
                b_pad=b2,
                k_steps=k_steps,
                slot_ids_i32=self.g_slot_ids_2b_i32,
                write_pos_i32=self.g_write_pos_2b_i32,
            )
        else:
            self.g_slot_ids_2b_i32 = None
            self.g_slot_ids_2b_i64 = None
            self.g_accept_lens_2b_i32 = None
            self.verify_cache_2b = None

        self._mask_dict = {"full_attention": None, "linear_attention": None}
        self._warmup_count = 0
        self.graph = None

    def _run_forward_once(self) -> None:
        global _ACTIVE_PAGED_CTX
        # Capture pre-verify GDN conv + FP32 recurrent snapshots inside the CUDAGraph (0 Python launch overhead)
        self.pool.snapshot_gdn_for_verify(
            self.g_slot_ids_i64,
            self.g_slot_ids_2b_i64 if self.pool.is_batched_dual_tail else None,
        )
        ctx_trunk = (
            True,
            self.g_slot_ids_i32,
            self.pool.block_table,
            self.g_write_pos_i32,  # base_seq_lens before scatter
            self.mid_o,
            self.mid_lse,
            self.num_splits,
            self.pool.page_size,
            self.pool.dummy_slot,
            self.flash_verify_fn,
        )
        try:
            if self.pool.is_batched_dual_tail and self.verify_cache_2b is not None:
                ctx_tail = (
                    True,
                    self.g_slot_ids_2b_i32,
                    self.pool.block_table,
                    self.g_write_pos_2b_i32,
                    self.mid_o_2b,
                    self.mid_lse_2b,
                    self.num_splits_2b,
                    self.pool.page_size,
                    self.pool.dummy_slot,
                    self.flash_verify_fn,
                )
                logits, h_norm_d2 = _run_batched_dual_tail_pass(
                    self.model,
                    self.pool,
                    self.g_inp,
                    self.g_pos3,
                    self.verify_cache,
                    self.verify_cache_2b,
                    ctx_trunk,
                    ctx_tail,
                    self.b_pad,
                )
                self.g_logits.copy_(logits)
                if self.g_last_hidden is not None:
                    self.g_last_hidden.copy_(h_norm_d2)
            else:
                _ACTIVE_PAGED_CTX = ctx_trunk
                if self.mtp_drafter is not None:
                    self.mtp_drafter.capture_enabled = True
                try:
                    out = self.model(
                        input_ids=self.g_inp,
                        attention_mask=self._mask_dict,
                        position_ids=self.g_pos3,
                        cache_position=self.g_cache_pos,
                        past_key_values=self.verify_cache,
                        use_cache=True,
                        logits_to_keep=self.k_steps,
                    )
                finally:
                    if self.mtp_drafter is not None:
                        self.mtp_drafter.capture_enabled = False
                self.g_logits.copy_(out.logits)
                if self.g_last_hidden is not None and self.mtp_drafter is not None:
                    h_cap = self.mtp_drafter.pop_captured_hidden()
                    if h_cap is not None:
                        self.g_last_hidden.copy_(h_cap)
        finally:
            _ACTIVE_PAGED_CTX = None

    @_no_grad()
    def step(
        self,
        token_matrix: list[list[int]],
        slot_ids: list[int],
        base_positions: list[int],
    ) -> Any:
        """Snapshot GDN states, run K-token verify forward, return `[B_active, K, V]` logits."""
        n_act = len(token_matrix)
        assert 1 <= n_act <= self.b_pad
        dummy = self.pool.dummy_slot

        inp_t = torch.tensor(token_matrix, dtype=torch.long)  # [n_act, K]
        pos_base_t = torch.tensor(base_positions, dtype=torch.long).unsqueeze(1)  # [n_act, 1]
        pos_mat = (pos_base_t + self._k_offsets.unsqueeze(0)).clamp(
            max=self.pool.spec.max_position_embeddings - 1
        )  # [n_act, K]
        slots_t = torch.tensor(slot_ids, dtype=torch.int32)
        wpos_t = torch.tensor(base_positions, dtype=torch.int32)

        self._h_inp[:n_act].copy_(inp_t)
        self._h_pos3[:, :n_act, :].copy_(pos_mat.unsqueeze(0).expand(3, -1, -1))
        self._h_slots[:n_act] = slots_t
        self._h_wpos[:n_act] = wpos_t
        if n_act < self.b_pad:
            self._h_inp[n_act:].zero_()
            self._h_pos3[:, n_act:, :].zero_()
            self._h_slots[n_act:] = dummy
            self._h_wpos[n_act:] = 0

        nb = self.pool.device.type == "cuda"
        self.g_inp.copy_(self._h_inp, non_blocking=nb)
        self.g_pos3.copy_(self._h_pos3, non_blocking=nb)
        self.g_slot_ids_i32.copy_(self._h_slots, non_blocking=nb)
        self.g_slot_ids_i64.copy_(self.g_slot_ids_i32)
        self.g_write_pos_i32.copy_(self._h_wpos, non_blocking=nb)

        if self.pool.is_batched_dual_tail and self.verify_cache_2b is not None:
            bp = self.b_pad
            off = int(self.pool.tail2_offset)
            self._h_slots_2b[:n_act] = slots_t
            self._h_slots_2b[bp : bp + n_act] = slots_t + off
            self._h_wpos_2b[:n_act] = wpos_t
            self._h_wpos_2b[bp : bp + n_act] = wpos_t
            if n_act < bp:
                self._h_slots_2b[n_act:bp] = dummy
                self._h_slots_2b[bp + n_act :] = dummy
                self._h_wpos_2b[n_act:bp] = 0
                self._h_wpos_2b[bp + n_act :] = 0
            self.g_slot_ids_2b_i32.copy_(self._h_slots_2b, non_blocking=nb)
            self.g_slot_ids_2b_i64.copy_(self.g_slot_ids_2b_i32)
            self.g_write_pos_2b_i32.copy_(self._h_wpos_2b, non_blocking=nb)

        # GDN snapshot runs inside _run_forward_once() so it is captured in the CUDAGraph
        if not self.use_cudagraph:
            self._run_forward_once()
        elif self.graph is not None:
            self.graph.replay()
        elif self._warmup_count < 2:
            self._run_forward_once()
            self._warmup_count += 1
        else:
            torch.cuda.synchronize(self.pool.device)
            g = torch.cuda.CUDAGraph()
            if self.graph_pool_handle is not None:
                with torch.cuda.graph(g, pool=self.graph_pool_handle):
                    self._run_forward_once()
            else:
                with torch.cuda.graph(g):
                    self._run_forward_once()
            self.graph = g
            self.graph.replay()
            self._warmup_count += 1

        return self.g_logits[:n_act]

    def rollback(self, accept_lens: list[int]) -> None:
        """Roll back GDN states for any active row with `accept_len < k_steps`."""
        n_act = len(accept_lens)
        if not any(a < self.k_steps for a in accept_lens):
            return
        acc_t = torch.tensor(accept_lens, dtype=torch.int32)
        self._h_acc[:n_act] = acc_t
        if n_act < self.b_pad:
            self._h_acc[n_act:] = self.k_steps
        nb = self.pool.device.type == "cuda"
        self.g_accept_lens_i32.copy_(self._h_acc, non_blocking=nb)
        if self.pool.is_batched_dual_tail and self.g_accept_lens_2b_i32 is not None:
            bp = self.b_pad
            self._h_acc_2b[:n_act] = acc_t
            self._h_acc_2b[bp : bp + n_act] = acc_t
            if n_act < bp:
                self._h_acc_2b[n_act:bp] = self.k_steps
                self._h_acc_2b[bp + n_act :] = self.k_steps
            self.g_accept_lens_2b_i32.copy_(self._h_acc_2b, non_blocking=nb)
        self.pool.rollback_gdn_after_verify(
            self.g_slot_ids_i32,
            self.g_accept_lens_i32,
            self.k_steps,
            self.g_slot_ids_2b_i32 if self.pool.is_batched_dual_tail else None,
            self.g_accept_lens_2b_i32 if self.pool.is_batched_dual_tail else None,
        )

    def close(self) -> None:
        self.graph = None


# ---------------------------------------------------------------------------
# Main Continuous-Batching Serving Engine
# ---------------------------------------------------------------------------

class ContinuousBatchEngine:
    """High-throughput continuous-batching Paged-KV + Hybrid-GDN CUDAGraph engine for Qwen3.5 (9B & 27B)."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        max_slots: int | None = None,
        kv_mem_fraction: float = 0.72,
        page_size: int = DEFAULT_PAGE_SIZE,
        use_cudagraph: bool = True,
        use_fused_gdn: bool = True,
        swap_on_preempt: bool = True,
        max_pages: int | None = None,
        override_num_pages: int | None = None,
        max_prefill_tokens: int = 16384,
        prefill_chunk_size: int = 4096,
        safety_headroom_pages: int | None = None,
        buckets: list[int] | None = None,
        allocate_inactive_passes: bool = False,
        spec_mode: str = "off",
        spec_max_k: int = 16,
        spec_loop_max_k: int = 64,
        mtp_k: int | None = None,
        mtp_window_size: int = 512,
        batched_dual_tail: bool = True,
        max_swap_host_bytes: int | None = None,
        verbose: bool = True,
    ):
        assert torch is not None, "ContinuousBatchEngine requires PyTorch"
        sm = str(spec_mode).strip().lower()
        if sm not in ("off", "ngram", "mtp", "ngram+mtp", "auto"):
            raise ValueError(f"Unsupported spec_mode={spec_mode!r}; expected 'off', 'ngram', 'mtp', 'ngram+mtp', 'auto'")

        self.model = model
        self.model.requires_grad_(False)
        self.tok = tok
        self.device = next(model.parameters()).device
        self.model_dtype = next(model.parameters()).dtype
        self.page_size = int(page_size)
        self.use_cudagraph = bool(use_cudagraph and self.device.type == "cuda")
        self.swap_on_preempt = bool(swap_on_preempt)
        self.max_prefill_tokens = int(max_prefill_tokens)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.safety_headroom_pages = safety_headroom_pages
        self.spec_mode_requested = sm
        self.spec_max_k = max(2, int(spec_max_k))
        self.spec_loop_max_k = max(self.spec_max_k, int(spec_loop_max_k))
        self._mtp_k_override = None if mtp_k is None else max(1, int(mtp_k))
        self.mtp_k = 4 if mtp_k is None else max(1, int(mtp_k))
        self.verbose = bool(verbose)

        if self.device.type == "cuda":
            torch.backends.cuda.enable_cudnn_sdp(False)
            _try_patch_fla_conv(device=str(self.device))
            try:
                self._num_sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
            except Exception:
                self._num_sms = 132
        else:
            self._num_sms = 132

        _ensure_paged_sdpa_patched()
        fused_ok = ensure_fused_gdn_patched() if (use_fused_gdn or sm != "off") else False
        self.use_fused_gdn = bool(use_fused_gdn and fused_ok and _HAS_TRITON_GDN)

        # Dynamically discover all active FullAttn + GDN cache slots (9B, 27B, looped, multi-depth)
        self.spec = ModelCacheSpec.from_model(model, allocate_inactive_passes=allocate_inactive_passes)
        self.stops = set(stop_ids_for_tok(tok))
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(self.stops)

        # Select Triton int64 paged kernels on CUDA, clean PyTorch fallback otherwise
        use_tri = bool(_HAS_TRITON_KERNELS and self.device.type == "cuda")
        self._kv_scatter_decode = _triton_paged_kv_scatter_decode if use_tri else fallback_paged_kv_scatter_decode
        self._kv_scatter_prefill = _triton_paged_kv_scatter_prefill if use_tri else fallback_paged_kv_scatter_prefill
        self._kv_scatter_verify = (
            _triton_paged_kv_scatter_verify
            if (use_tri and _triton_paged_kv_scatter_verify is not None)
            else fallback_paged_kv_scatter_verify
        )
        self._flash_decode = _triton_paged_flash_decode if use_tri else fallback_paged_flash_decode
        self._flash_verify = (
            _triton_paged_flash_verify
            if (use_tri and _triton_paged_flash_verify is not None)
            else fallback_paged_flash_verify
        )
        self._conv_rollback = (
            _slot_indexed_conv1d_rollback
            if (self.device.type == "cuda" and _slot_indexed_conv1d_rollback is not None)
            else fallback_slot_indexed_causal_conv1d_rollback
        )
        self._gdn_rollback = (
            _slot_indexed_gdn_rollback_replay
            if (self.device.type == "cuda" and _slot_indexed_gdn_rollback_replay is not None)
            else fallback_slot_indexed_gdn_rollback_replay
        )
        self._using_triton_kernels = use_tri

        eff_override_pages = max_pages if max_pages is not None else override_num_pages
        # Reserve explicit VRAM headroom for verify scratch, MTP drafter, and verify CUDAGraph pools when spec_mode != "off"
        # (prevents OOM on all_layer LoRALinear & 39-GDN-layer loop arm during prefill + verify CUDAGraph capture)
        gb_bytes = 1024 ** 3
        if sm != "off" and self.device.type == "cuda":
            reserve_spec_bytes = int((7.5 if self.spec.dual_tail is not None else 5.5) * gb_bytes)
        else:
            reserve_spec_bytes = 0
        self.pool = HybridCachePool(
            spec=self.spec,
            device=self.device,
            kv_dtype=self.model_dtype,
            page_size=self.page_size,
            max_slots=max_slots,
            kv_mem_fraction=kv_mem_fraction,
            override_num_pages=eff_override_pages,
            kv_scatter_decode_fn=self._kv_scatter_decode,
            kv_scatter_prefill_fn=self._kv_scatter_prefill,
            kv_scatter_verify_fn=self._kv_scatter_verify,
            use_fused_gdn=self.use_fused_gdn,
            batched_dual_tail=batched_dual_tail,
            max_swap_host_bytes=max_swap_host_bytes,
            reserve_extra_bytes=reserve_spec_bytes,
        )
        self.buckets = buckets or build_bucket_list(self.pool.max_slots, DEFAULT_BUCKETS)
        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cudagraph else None
        self._bucket_runners: dict[int, _BucketRunner] = {}
        self._verify_runners: dict[tuple[int, int], _VerifyBucketRunner] = {}

        # Optional lossless speculative drafting (zero scratch/overhead when spec_mode == "off")
        self._ngram_enabled = sm in ("ngram", "ngram+mtp", "auto")
        self._ngram = AdaptiveNgramDrafter() if self._ngram_enabled else None
        self._mtp: MTPDrafter | None = None
        if sm in ("mtp", "ngram+mtp", "auto"):
            scale_k = getattr(model, "_scale_key", None)
            repo_hint = REPO_27B if scale_k == "27b" else (REPO_9B if scale_k == "9b" else None)
            rev_hint = REV_27B if scale_k == "27b" else (REV_9B if scale_k == "9b" else None)
            self._mtp = MTPDrafter.try_load_from_model(
                model,
                repo=repo_hint,
                rev=rev_hint,
                device=self.device,
                max_slots=self.pool.max_slots,
                window_size=int(mtp_window_size),
                use_cudagraph=self.use_cudagraph,
                graph_pool_handle=self._graph_pool,
                buckets=self.buckets,
            )
        self._mtp_enabled = self._mtp is not None
        self._spec_enabled = bool(self._ngram_enabled or self._mtp_enabled)
        if self._ngram_enabled and self._mtp_enabled:
            self.spec_mode = "ngram+mtp"
        elif self._ngram_enabled:
            self.spec_mode = "ngram"
        elif self._mtp_enabled:
            self.spec_mode = "mtp"
        else:
            self.spec_mode = "off"

        if self._spec_enabled:
            self.pool.ensure_verify_scratch(
                conv_rollback_fn=self._conv_rollback,
                gdn_rollback_fn=self._gdn_rollback,
            )
        if self._mtp_enabled:
            self._mtp_slot_hidden = torch.zeros(
                (self.pool.max_slots, self.spec.hidden_size), dtype=self.model_dtype, device=self.device
            )
            self._mtp_slot_valid = [False] * self.pool.max_slots
        else:
            self._mtp_slot_hidden = None
            self._mtp_slot_valid = []

        self._last_stats: dict[str, Any] = self._empty_stats()

        if self.verbose:
            print(
                f"[ContinuousBatchEngine] layers={self.spec.num_total_layers} "
                f"(attn_slots={self.spec.num_attn_slots}, gdn_slots={self.spec.num_gdn_slots}, "
                f"skipped={len(self.spec.skipped_layer_ids)}) | "
                f"H_q={self.spec.num_attention_heads} H_kv={self.spec.num_key_value_heads} "
                f"D={self.spec.head_dim} max_ctx={self.spec.max_position_embeddings:,} | "
                f"max_slots={self.pool.max_slots} num_pages={self.pool.num_pages:,} "
                f"({self.pool.num_pages * self.page_size:,} tok, KV={self.pool.kv_mem_gb:.1f}GB, "
                f"GDN={self.pool.gdn_mem_gb:.1f}GB, swap_cap={self.pool.max_swap_host_bytes / (1024**3):.1f}GB) | "
                f"triton={use_tri} fused_gdn={self.use_fused_gdn} cg={self.use_cudagraph} "
                f"dual_2b={self.pool.is_batched_dual_tail} spec={self.spec_mode}",
                flush=True,
            )

    def _empty_stats(self) -> dict[str, Any]:
        return {
            "total_gen_tokens": 0,
            "wall_s": 0.0,
            "prefill_wall_s": 0.0,
            "decode_wall_s": 0.0,
            "agg_tok_s": 0.0,
            "peak_active_slots": 0,
            "mean_active_slots": 0.0,
            "n_preemptions": 0,
            "n_swaps_out": 0,
            "n_swaps_in": 0,
            "swap_cap_fallbacks": 0,
            "swap_host_bytes_used": int(self.pool.swap_host_bytes_used),
            "swap_host_bytes_peak": int(self.pool.swap_host_bytes_peak),
            "max_swap_host_bytes": int(self.pool.max_swap_host_bytes),
            "num_pages": self.pool.num_pages,
            "peak_pages_used": 0,
            "kv_mem_gb": round(self.pool.kv_mem_gb, 3),
            "gdn_mem_gb": round(self.pool.gdn_mem_gb, 3),
            "max_slots": self.pool.max_slots,
            "page_size": self.page_size,
            "num_attn_slots": self.spec.num_attn_slots,
            "num_gdn_slots": self.spec.num_gdn_slots,
            "decode_steps": 0,
            "prefill_batches": 0,
            "prefill_tokens": 0,
            "captured_buckets": [],
            "captured_verify_buckets": [],
            "model_max_ctx": self.spec.max_position_embeddings,
            "use_fused_gdn": self.use_fused_gdn,
            "batched_dual_tail": self.pool.is_batched_dual_tail,
            "spec_mode": self.spec_mode,
            "spec_mtp_loaded": self._mtp_enabled,
            "spec_verify_steps": 0,
            "spec_total_drafted": 0,
            "spec_total_accepted": 0,
            "spec_mean_accept_len": 1.0,
            "spec_ngram_hits": 0,
            "spec_mtp_steps": 0,
            "spec_k32_steps": 0,
            "spec_k64_steps": 0,
            "spec_rollback_rows": 0,
        }

    def get_stats(self) -> dict[str, Any]:
        return dict(self._last_stats)

    def _get_bucket_runner(self, b_pad: int) -> _BucketRunner:
        runner = self._bucket_runners.get(b_pad)
        if runner is None:
            runner = _BucketRunner(
                b_pad=b_pad,
                pool=self.pool,
                model=self.model,
                flash_decode_fn=self._flash_decode,
                use_cudagraph=self.use_cudagraph,
                graph_pool_handle=self._graph_pool,
                num_sms=self._num_sms,
                mtp_drafter=self._mtp,
            )
            self._bucket_runners[b_pad] = runner
        return runner

    def _get_verify_runner(self, b_pad: int, k_steps: int) -> _VerifyBucketRunner:
        key = (int(b_pad), int(k_steps))
        runner = self._verify_runners.get(key)
        if runner is None:
            runner = _VerifyBucketRunner(
                b_pad=b_pad,
                k_steps=k_steps,
                pool=self.pool,
                model=self.model,
                flash_verify_fn=self._flash_verify,
                use_cudagraph=self.use_cudagraph,
                graph_pool_handle=self._graph_pool,
                num_sms=self._num_sms,
                mtp_drafter=self._mtp,
            )
            self._verify_runners[key] = runner
        return runner

    def _clear_holders(self) -> None:
        try:
            from .loops import clear_loop_holders
        except ImportError:
            from loops import clear_loop_holders
        clear_loop_holders(self.model)

    def _build_chunked_causal_mask(self, chunk_start: int, chunk_len: int) -> Any:
        """Build bf16 additive causal mask [1, 1, chunk_len, chunk_start + chunk_len] for chunk > 0."""
        total_len = chunk_start + chunk_len
        q_pos = torch.arange(chunk_start, total_len, device=self.device).unsqueeze(1)
        k_pos = torch.arange(total_len, device=self.device).unsqueeze(0)
        allowed = k_pos <= q_pos
        min_val = torch.finfo(self.model_dtype).min
        mask = torch.zeros((1, 1, chunk_len, total_len), dtype=self.model_dtype, device=self.device)
        mask.masked_fill_(~allowed.unsqueeze(0).unsqueeze(0), min_val)
        return mask

    @_no_grad()
    def _prefill_batch(self, admitted: list[RequestState]) -> Any:
        """Prefill admitted request(s) directly into HybridCachePool; returns `[B_pre, vocab]` last-token logits."""
        dev = self.device
        B = len(admitted)
        seqs = [r.prompt_ids + r.generated_ids for r in admitted]

        # Sync newly allocated block_table rows to GPU
        for r in admitted:
            assert r.slot_id is not None
            self.pool.sync_slot_block_table(r.slot_id, self.pool.allocator.slot_pages[r.slot_id])

        # Case 1: Single long prompt/resume -> chunked prefill directly into pages (low activation VRAM)
        if B == 1 and len(seqs[0]) > self.prefill_chunk_size:
            req = admitted[0]
            assert req.slot_id is not None
            full_ids = seqs[0]
            total_len = len(full_ids)
            slot_t = torch.tensor([req.slot_id], dtype=torch.int32, device=dev)
            lp_t = torch.zeros((1,), dtype=torch.int32, device=dev)

            start = 0
            last_logits = None
            while start < total_len:
                # Cap mask memory <= 256MB even at 262,144 context, and align chunks to multiples of 64
                if start == 0:
                    c_lim = self.prefill_chunk_size
                else:
                    # 4D bf16 mask bytes = 2 * C * (start + C) <= 256MB -> C <= 134e6 / max(1, start)
                    max_c_mask = max(256, (134_217_728 // max(1, start + 1024)) // 64 * 64)
                    c_lim = min(self.prefill_chunk_size, max_c_mask)
                end = min(total_len, start + c_lim)
                # Avoid leaving a 1-token final chunk if easy to prevent
                if total_len - end == 1 and (end - start) > 64:
                    end -= 64
                c_len = end - start

                inp = torch.tensor([full_ids[start:end]], dtype=torch.long, device=dev)
                pos_2d = torch.arange(start, end, dtype=torch.long, device=dev).unsqueeze(0)
                pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
                cache_pos = torch.arange(start, end, dtype=torch.long, device=dev)

                start_t = torch.tensor([start], dtype=torch.int32, device=dev)
                wlen_t = torch.tensor([c_len], dtype=torch.int32, device=dev)
                pcache = PagedHybridPrefillCache(
                    pool=self.pool,
                    slot_ids_i32=slot_t,
                    start_pos_i32=start_t,
                    write_lens_i32=wlen_t,
                    left_pads_i32=lp_t,
                    chunk_start=start,
                    has_prev_gdn=(start > 0),
                )
                if start == 0:
                    am = None
                else:
                    am = {"full_attention": self._build_chunked_causal_mask(start, c_len), "linear_attention": None}

                if self._mtp_enabled and end == total_len:
                    self._mtp.capture_enabled = True
                try:
                    out = self.model(
                        input_ids=inp,
                        attention_mask=am,
                        position_ids=pos_3d,
                        cache_position=cache_pos,
                        past_key_values=pcache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                finally:
                    if self._mtp_enabled:
                        self._mtp.capture_enabled = False
                if self._mtp_enabled and end == total_len:
                    h_cap = self._mtp.pop_captured_hidden()
                    if h_cap is not None and self._mtp_slot_hidden is not None:
                        self._mtp_slot_hidden[req.slot_id].copy_(h_cap[0, -1, :])
                        self._mtp_slot_valid[req.slot_id] = True
                last_logits = out.logits[:, -1, :].clone()
                del out, pcache, am, inp
                self._clear_holders()
                start = end

            assert last_logits is not None
            return last_logits

        # Case 2: Standard single or left-padded batched prefill (single pass directly into KV & GDN pools)
        max_l = max(len(s) for s in seqs)
        input_ids = torch.full((B, max_l), self.pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=dev)
        left_pads_list: list[int] = []
        lens_list: list[int] = []
        for bi, s in enumerate(seqs):
            l_i = len(s)
            lp = max_l - l_i
            left_pads_list.append(lp)
            lens_list.append(l_i)
            input_ids[bi, lp:] = torch.tensor(s, dtype=torch.long, device=dev)
            attn_mask[bi, lp:] = 1

        pos_2d = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)
        pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
        cache_pos = torch.arange(max_l, dtype=torch.long, device=dev)
        has_pad = any(lp > 0 for lp in left_pads_list)

        slot_t = torch.tensor([r.slot_id for r in admitted], dtype=torch.int32, device=dev)
        start_t = torch.zeros((B,), dtype=torch.int32, device=dev)
        wlen_t = torch.tensor(lens_list, dtype=torch.int32, device=dev)
        lp_t = torch.tensor(left_pads_list, dtype=torch.int32, device=dev)

        pcache = PagedHybridPrefillCache(
            pool=self.pool,
            slot_ids_i32=slot_t,
            start_pos_i32=start_t,
            write_lens_i32=wlen_t,
            left_pads_i32=lp_t,
            chunk_start=0,
            has_prev_gdn=False,
        )
        if self._mtp_enabled:
            self._mtp.capture_enabled = True
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask if has_pad else None,
                position_ids=pos_3d,
                cache_position=cache_pos,
                past_key_values=pcache,
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            if self._mtp_enabled:
                self._mtp.capture_enabled = False
        if self._mtp_enabled:
            h_cap = self._mtp.pop_captured_hidden()
            if h_cap is not None and self._mtp_slot_hidden is not None:
                for bi, r in enumerate(admitted):
                    assert r.slot_id is not None
                    self._mtp_slot_hidden[r.slot_id].copy_(h_cap[bi, -1, :])
                    self._mtp_slot_valid[r.slot_id] = True
        last_logits = out.logits[:, -1, :].clone()
        del out, pcache, input_ids, attn_mask
        self._clear_holders()
        return last_logits

    def _prefill_with_oom_fallback(self, admitted: list[RequestState]) -> Any:
        """Run prefill with automatic batch-halving recovery on OOM or non-finite batched prefill logits."""
        try:
            logits = self._prefill_batch(admitted)
            if len(admitted) > 1 and not torch.isfinite(logits).all():
                raise RuntimeError("nonfinite_batched_prefill")
            return logits
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            is_oom = ("out of memory" in str(e).lower()) or isinstance(e, torch.cuda.OutOfMemoryError)
            if len(admitted) == 1:
                if is_oom:
                    if self.prefill_chunk_size > 512:
                        old_cs = self.prefill_chunk_size
                        self.prefill_chunk_size = max(512, old_cs // 2)
                        if self.verbose:
                            print(
                                f"  [ContinuousBatchEngine] Single-req prefill OOM -> halving prefill_chunk_size {old_cs} -> {self.prefill_chunk_size}",
                                flush=True,
                            )
                        gc.collect()
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        return self._prefill_with_oom_fallback(admitted)
                    raise
                # Single-item non-finite logits handled cleanly by caller
                return torch.full((1, self.spec.vocab_size), float("nan"), dtype=self.model_dtype, device=self.device)
            if self.verbose:
                print(
                    f"  [ContinuousBatchEngine] Splitting prefill batch {len(admitted)} -> halves ({type(e).__name__}: {e})",
                    flush=True,
                )
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            mid = len(admitted) // 2
            l1 = self._prefill_with_oom_fallback(admitted[:mid])
            l2 = self._prefill_with_oom_fallback(admitted[mid:])
            return torch.cat([l1, l2], dim=0)

    def _format_result(self, req: RequestState) -> dict[str, Any]:
        text = self.tok.decode(req.generated_ids, skip_special_tokens=True)
        _, ans = split_think_final(text)
        return {
            "key": req.key,
            "text": text,
            "ans": ans,
            "n_tok": len(req.generated_ids),
            "truncated": int(req.truncated),
            "stop_reason": req.stop_reason,
            "has_think_end": int("</think>" in text),
            "token_ids": list(req.generated_ids),
        }

    def _select_verify_plan(
        self,
        scheduler: SlotScheduler,
        active_reqs: list[RequestState],
        req_seeds: dict[int, int],
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> dict[str, Any] | None:
        """Select the verify width K and build the draft batch. Returns None for a normal K=1 decode step, else a plan
        for a K>1 verify step."""
        if not self._spec_enabled or not active_reqs:
            return None

        B = len(active_reqs)
        b_pad = choose_bucket(B, self.buckets)
        if b_pad > self.pool.verify_max_snap_batch:
            return None

        # Per-request remaining budget so we never speculate past max_total_gen or real_max_ctx
        rem_allowed: list[int] = []
        min_ctx_headroom = self.spec.max_position_embeddings
        for r in active_reqs:
            rem_gen = r.max_total_gen - len(r.generated_ids)
            rem_ctx = r.real_max_ctx - (len(r.prompt_ids) + len(r.generated_ids))
            rem_allowed.append(max(0, min(rem_gen, rem_ctx)))
            min_ctx_headroom = min(min_ctx_headroom, max(0, r.real_max_ctx - r.cur_kv_len))
        if max(rem_allowed) <= 1 or min_ctx_headroom < 2:
            return None

        # 1. Query AdaptiveNgramDrafter (O(1) per request)
        copy_drafts: list[list[int]] = [[] for _ in range(B)]
        n_copy = 0
        n_streak2 = 0
        n_streak3 = 0
        if self._ngram is not None:
            for bi, r in enumerate(active_reqs):
                max_d_req = max(0, rem_allowed[bi] - 1)
                if max_d_req <= 0:
                    continue
                d_toks, m_len = self._ngram.propose(
                    r.req_id,
                    max_draft=self.spec_max_k - 1,
                    loop_max_draft=self.spec_loop_max_k - 1,
                )
                if m_len >= 4 and d_toks:
                    d_clamped = d_toks[:max_d_req]
                    copy_drafts[bi] = d_clamped
                    if len(d_clamped) >= 4:
                        n_copy += 1
                        st_k = self._ngram.get_streak(r.req_id)
                        if st_k >= 2 or len(d_clamped) >= 31:
                            n_streak2 += 1
                        if st_k >= 3 or len(d_clamped) >= 63:
                            n_streak3 += 1

        mtp_ready = bool(
            self._mtp_enabled
            and self._mtp is not None
            and self._mtp_slot_hidden is not None
            and all(r.slot_id is not None and self._mtp_slot_valid[r.slot_id] for r in active_reqs)
        )

        # 2. Break-even guard and the K=4..64 ladder
        verify_ladder = tuple(k for k in (4, 8, 16, 32, 64) if k <= self.spec_loop_max_k)
        hard_cap = min(
            self.spec_loop_max_k,
            min_ctx_headroom,
            self.pool.verify_max_token_rows // max(1, b_pad),
        )
        if hard_cap < 2:
            return None

        mean_kv_len = sum(r.cur_kv_len for r in active_reqs) / float(max(1, B))
        is_short_high_b = (B >= 24) and (mean_kv_len < 16384.0)
        # Break-even: at short context (L<4k) and large batch (B>=24),
        # K=1 decoding is faster than MTP drafting here. At L>=4k or B<24, MTP is 1.7-2.5x faster
        mtp_ok = mtp_ready and not (B >= 24 and mean_kv_len < 4096.0)

        # Adaptive MTP depth:
        # - KV-bound long tail (L>=16k): dyn_mtp_k=7 (K=8 is ~same ms as K=4 while giving higher G)
        # - Mid context (4k..16k) or small-B short: dyn_mtp_k=3 (K=4 stays below H100 compute knee)
        if self._mtp_k_override is not None:
            if mean_kv_len >= 16384.0:
                dyn_mtp_k = max(self._mtp_k_override, 7) if self._mtp_k_override >= 4 else self._mtp_k_override
            else:
                dyn_mtp_k = min(self._mtp_k_override, 3)
        else:
            dyn_mtp_k = 7 if mean_kv_len >= 16384.0 else 3

        if is_short_high_b:
            # At short context & high B (e.g. B=48, L=1k), require majority copying & cap B*K <= 256
            copy_triggered = (n_copy > 0) and (n_copy * 2 >= B)
        else:
            copy_triggered = (n_copy > 0) and (n_copy * 4 >= B or B <= 16)

        k_chosen = 1
        used_mtp = False

        if copy_triggered:
            if is_short_high_b:
                base_row_budget = 256
                eff_cap = min(self.spec_max_k, 8)
            else:
                # Keep more sequences per verify step in the long tail to amortize the 18GB weight read
                # On H100 at B>=12, K=32 (one attention tile, M<=512) is faster than K=64 (two tiles, M=1024)
                # unless B<=8 (L=131k..200k) or ultra-high streak
                base_row_budget = (
                    self.pool.verify_max_token_rows
                    if (n_copy * 2 >= B or mean_kv_len >= 16384.0)
                    else min(768, self.pool.verify_max_token_rows)
                )
                if n_streak3 > 0 and B <= 8:
                    eff_cap = min(self.spec_loop_max_k, 64)
                elif (n_streak2 > 0 or n_streak3 > 0) and B <= 32:
                    eff_cap = min(self.spec_loop_max_k, 32)
                else:
                    eff_cap = min(self.spec_max_k, 16)
            budget_cap = min(eff_cap, hard_cap, max(4, base_row_budget // max(1, B)))
            desired_k = max(len(d) for d in copy_drafts) + 1
            valid_ladder = [v for v in verify_ladder if v <= budget_cap]
            if valid_ladder:
                target_k = min(desired_k, budget_cap)
                k_chosen = next((v for v in valid_ladder if v >= target_k), valid_ladder[-1])
        elif mtp_ok:
            k_mtp = min(self.spec_max_k, 1 + dyn_mtp_k, hard_cap)
            if k_mtp >= 2:
                k_chosen = k_mtp
                used_mtp = True

        if k_chosen <= 1:
            return None

        # 3. Ensure KV pool has free pages for K tokens without triggering preemption just to speculate
        if not scheduler.can_fit_verify_pages(k_chosen):
            shrunk = 1
            cands = sorted(
                {v for v in verify_ladder if v < k_chosen}
                | ({1 + dyn_mtp_k} if (mtp_ready and 1 + dyn_mtp_k < k_chosen) else set()),
                reverse=True,
            )
            for cand_k in cands:
                if cand_k >= 2 and cand_k <= hard_cap and scheduler.can_fit_verify_pages(cand_k):
                    shrunk = cand_k
                    break
            if shrunk <= 1:
                return None
            k_chosen = shrunk

        # 4. Run CUDAGraph MTP drafting if active (skip wasting MTP steps when majority of batch is in fast K>=16 copy-loop)
        mtp_toks_list: list[list[int]] | None = None
        mtp_top_idx = None
        mtp_top_probs = None
        pre_mtp_ptrs_t = None
        mtp_slot_t = None
        need_mtp = mtp_ok and (
            used_mtp
            or (n_copy * 2 < B and any(len(copy_drafts[bi]) == 0 for bi in range(B)))
        )
        if need_mtp and self._mtp is not None and self._mtp_slot_hidden is not None:
            n_mtp = min(dyn_mtp_k, k_chosen - 1)
            if n_mtp >= 1:
                slot_ids_list = [int(r.slot_id) for r in active_reqs]
                pos_list_mtp = [int(r.cur_kv_len) for r in active_reqs]
                mtp_slot_t = torch.tensor(slot_ids_list, dtype=torch.long, device=self.device)
                h_last = self._mtp_slot_hidden.index_select(0, mtp_slot_t)
                tok_t = torch.tensor([int(r.pending_token) for r in active_reqs], dtype=torch.long, device=self.device)
                pos_t = torch.tensor(pos_list_mtp, dtype=torch.long, device=self.device)
                pre_mtp_ptrs_t = self._mtp.ring_ptrs.index_select(0, mtp_slot_t).clone()
                m_toks, mtp_top_idx, mtp_top_probs = self._mtp.draft_batch(
                    h_last,
                    tok_t,
                    mtp_slot_t,
                    pos_t,
                    n_draft=n_mtp,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    req_seeds=[req_seeds[r.req_id] for r in active_reqs],
                    positions_list=pos_list_mtp,
                )
                mtp_toks_list = m_toks.detach().cpu().tolist()
                used_mtp = True

        # 5. Assemble [B, K] token matrix, active_draft_lens, and per-row draft provenance
        max_d_k = k_chosen - 1
        token_matrix: list[list[int]] = []
        draft_tokens_rows: list[list[int]] = []
        active_draft_lens: list[int] = []
        row_is_delta_q: list[bool] = []
        copy_used_lens: list[int] = []
        n_ngram_hits_step = 0

        for bi, r in enumerate(active_reqs):
            cap_b = min(max_d_k, max(0, rem_allowed[bi] - 1))
            c_d = copy_drafts[bi][:cap_b]
            if c_d:
                drafts_b = c_d
                row_is_delta_q.append(True)
                copy_used_lens.append(len(drafts_b))
                n_ngram_hits_step += 1
            elif mtp_toks_list is not None and cap_b > 0:
                drafts_b = mtp_toks_list[bi][:cap_b]
                row_is_delta_q.append(False)
                copy_used_lens.append(0)
            else:
                drafts_b = []
                row_is_delta_q.append(True)
                copy_used_lens.append(0)

            active_draft_lens.append(len(drafts_b))
            draft_tokens_rows.append(drafts_b)
            row_in = [int(r.pending_token)] + drafts_b
            if len(row_in) < k_chosen:
                row_in = row_in + [0] * (k_chosen - len(row_in))
            token_matrix.append(row_in)

        if sum(active_draft_lens) == 0:
            if pre_mtp_ptrs_t is not None and mtp_slot_t is not None and self._mtp is not None:
                ones = torch.ones_like(pre_mtp_ptrs_t)
                self._mtp.rollback_slots_gpu(mtp_slot_t, pre_mtp_ptrs_t, ones)
            return None

        return {
            "k_width": k_chosen,
            "b_pad": b_pad,
            "token_matrix": token_matrix,
            "draft_tokens": draft_tokens_rows,
            "active_draft_lens": active_draft_lens,
            "row_is_delta_q": row_is_delta_q,
            "copy_used_lens": copy_used_lens,
            "n_ngram_hits": n_ngram_hits_step,
            "used_mtp": used_mtp,
            "mtp_top_idx": mtp_top_idx,
            "mtp_top_probs": mtp_top_probs,
            "pre_mtp_ptrs_t": pre_mtp_ptrs_t,
            "mtp_slot_t": mtp_slot_t,
        }

    @_no_grad()
    def generate(
        self,
        requests: list[dict[str, Any]] | list[str],
        max_new_tokens: int = 0,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        eval_seed: int = 2026,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
        on_checkpoint: Callable[[dict[Any, list[int]]], None] | None = None,
        checkpoint_every_s: float = 60.0,
        sort_by_length: bool = True,
    ) -> list[dict[str, Any]]:
        """Generate every request to EOS or to `max_position_embeddings`, with continuous batching. max_new_tokens=0
        runs to the model's full context (262,144 - prefill_len). on_complete is called with each finished result.
        on_checkpoint is called periodically, and on SIGTERM, with {key: generated_token_ids} of unfinished
        requests."""
        if not requests:
            self._last_stats = self._empty_stats()
            return []

        real_max_ctx = self.spec.max_position_embeddings
        req_states: list[RequestState] = []
        req_seeds: dict[int, int] = {}

        for i, item in enumerate(requests):
            if isinstance(item, str):
                key: Any = i
                prompt_str = item
                pref_ids: list[int] = []
                r_seed = int(eval_seed) + i * 1_000_003
            else:
                key = item.get("key", i)
                prompt_str = str(item["prompt"])
                raw_pref = item.get("prefix_token_ids")
                pref_ids = [int(t) for t in raw_pref] if raw_pref else []
                r_seed = int(item["seed"]) if item.get("seed") is not None else (int(eval_seed) + i * 1_000_003)

            p_ids = list(self.tok(prompt_str, add_special_tokens=False).input_ids)
            init_len = len(p_ids) + len(pref_ids)
            if init_len >= real_max_ctx:
                st = RequestState(
                    req_id=i,
                    prompt_ids=p_ids,
                    max_total_gen=len(pref_ids),
                    max_new_override=False,
                    real_max_ctx=real_max_ctx,
                    key=key,
                    generated_ids=list(pref_ids),
                    done=True,
                    truncated=True,
                    stop_reason="max_context",
                )
                req_states.append(st)
                req_seeds[i] = r_seed
                continue
            ctx_rem = max(1, real_max_ctx - init_len)
            if max_new_tokens > 0:
                eff_new = min(int(max_new_tokens), ctx_rem)
                is_override = True
            else:
                eff_new = ctx_rem
                is_override = False

            st = RequestState(
                req_id=i,
                prompt_ids=p_ids,
                max_total_gen=len(pref_ids) + eff_new,
                max_new_override=is_override,
                real_max_ctx=real_max_ctx,
                key=key,
                generated_ids=list(pref_ids),
            )
            req_states.append(st)
            req_seeds[i] = r_seed

        # Reset allocator & drafters cleanly before run
        assert self.pool.allocator.num_active_slots == 0, "Engine pool has leaked active slots before generate()"
        if self._ngram is not None:
            self._ngram = AdaptiveNgramDrafter()
        if self._mtp_enabled and self._mtp is not None:
            for s_i in range(self.pool.max_slots):
                self._mtp.reset_slot(s_i)
                self._mtp_slot_valid[s_i] = False
        self.pool.swap_host_bytes_peak = self.pool.swap_host_bytes_used

        scheduler = SlotScheduler(
            allocator=self.pool.allocator,
            max_prefill_tokens=self.max_prefill_tokens,
            prefill_chunk_size=self.prefill_chunk_size,
            safety_headroom_pages=self.safety_headroom_pages,
            buckets=self.buckets,
        )
        pending_reqs = [st for st in req_states if not st.done]
        # Longest-first ordering by default, so no request is left running alone at the end
        scheduler.enqueue_requests(pending_reqs, sort_by_length=sort_by_length, sort_descending=True)

        # Optional SIGTERM/SIGINT graceful checkpoint flag (only installed on main thread)
        term_requested = {"flag": False}
        prev_sigterm = None
        if on_checkpoint is not None:
            try:
                def _handle_sigterm(signum, frame):
                    term_requested["flag"] = True

                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sigterm)
            except Exception:
                prev_sigterm = None

        t0 = time.time()
        last_ckpt_ts = t0
        last_log_ts = t0
        prefill_wall_s = 0.0
        decode_wall_s = 0.0
        active_slot_sum = 0
        results_by_id: dict[int, dict[str, Any]] = {}

        # Detailed speculative metrics
        spec_verify_steps = 0
        spec_total_drafted = 0
        spec_total_accepted = 0
        spec_verify_rows = 0
        spec_verify_emitted_sum = 0
        spec_ngram_hits = 0
        spec_mtp_steps = 0
        spec_k32_steps = 0
        spec_k64_steps = 0
        spec_rollback_rows = 0

        def _emit_completed(done_reqs: list[RequestState]) -> None:
            for r in done_reqs:
                if self._ngram is not None:
                    self._ngram.remove(r.req_id)
                res = self._format_result(r)
                results_by_id[r.req_id] = res
                if on_complete is not None:
                    on_complete(res)

        # Immediately emit any requests already at >= max_position_embeddings
        pre_done = [st for st in req_states if st.done]
        if pre_done:
            _emit_completed(pre_done)

        def _emit_checkpoint(force: bool = False) -> None:
            nonlocal last_ckpt_ts
            if on_checkpoint is None:
                return
            now = time.time()
            if not force and (now - last_ckpt_ts) < checkpoint_every_s:
                return
            partials: dict[Any, list[int]] = {}
            for r in list(scheduler.active) + list(scheduler.waiting):
                if r.generated_ids:
                    partials[r.key] = list(r.generated_ids)
            on_checkpoint(partials)
            last_ckpt_ts = now

        def _swap_out_cb(victim: RequestState, slot_id: int, valid_page_ids: list[int]):
            if self._mtp_enabled and self._mtp is not None:
                self._mtp.reset_slot(slot_id)
                self._mtp_slot_valid[slot_id] = False
            if not self.pool.can_swap_out(slot_id, num_pages=len(valid_page_ids)):
                est_gb = self.pool.estimate_slot_swap_bytes(len(valid_page_ids)) / (1024 ** 3)
                used_gb = self.pool.swap_host_bytes_used / (1024 ** 3)
                cap_gb = self.pool.max_swap_host_bytes / (1024 ** 3)
                if self.verbose:
                    print(
                        f"  [ContinuousBatchEngine] WARNING: Host swap RAM cap reached "
                        f"(used={used_gb:.2f}GB + slot={est_gb:.2f}GB > cap={cap_gb:.2f}GB); "
                        f"falling back to recompute-eviction for req {victim.req_id}",
                        flush=True,
                    )
                return None
            return self.pool.swap_out_slot(
                slot_id,
                valid_page_ids,
                cur_kv_len=victim.cur_kv_len,
                pending_token=victim.pending_token,
            )

        swap_cb = _swap_out_cb if self.swap_on_preempt else None

        try:
            while scheduler.has_work():
                # 1a. Swap back in high-priority host-RAM swapped sequences before admitting fresh prompts
                if self.swap_on_preempt:
                    swapped_in = scheduler.select_swap_ins(on_drop_swap=self.pool.release_swapped_state)
                    for req in swapped_in:
                        assert req.slot_id is not None and req.swapped_state is not None
                        new_pages = self.pool.allocator.slot_pages[req.slot_id]
                        self.pool.swap_in_slot(req.slot_id, new_pages, req.swapped_state)
                        req.swapped_state = None
                        req.saved_kv_len = 0
                        req.saved_pending_token = None
                        if self._mtp_enabled and self._mtp is not None:
                            self._mtp.reset_slot(req.slot_id)
                            self._mtp_slot_valid[req.slot_id] = False

                # 1b. Admit & prefill waiting fresh/disk-resumed prompt(s) whenever slots + pages are available
                t_pref0 = time.perf_counter()
                did_prefill = False
                while True:
                    admitted = scheduler.select_admissions()
                    if not admitted:
                        break
                    did_prefill = True
                    pref_logits = self._prefill_with_oom_fallback(admitted)
                    seeds_p = [req_seeds[r.req_id] for r in admitted]
                    pos_p = [len(r.generated_ids) for r in admitted]
                    toks_p, bad_p = sample_next_tokens(
                        pref_logits, do_sample, temperature, top_p, top_k, seeds_p, pos_p
                    )
                    done_p = scheduler.finalize_prefill_tokens(admitted, toks_p, self.stops, bad_p)
                    done_ids = {r.req_id for r in done_p}
                    if self._ngram is not None:
                        for r in admitted:
                            if r.req_id not in done_ids:
                                self._ngram.register(r.req_id, r.prompt_ids + r.generated_ids)
                    _emit_completed(done_p)
                    if self.pool.allocator.num_free_slots == 0 or not scheduler.waiting:
                        break
                if did_prefill:
                    prefill_wall_s += time.perf_counter() - t_pref0

                if not scheduler.active:
                    continue

                # 2. Check if speculative multi-token verify step should run this iteration
                t_dec0 = time.perf_counter()
                verify_plan = self._select_verify_plan(
                    scheduler=scheduler,
                    active_reqs=scheduler.active,
                    req_seeds=req_seeds,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )

                if verify_plan is not None:
                    k_width = int(verify_plan["k_width"])
                    b_pad = int(verify_plan["b_pad"])
                    step_reqs, page_writes = scheduler.prepare_verify_step(k_width)
                    if page_writes:
                        self.pool.sync_page_writes(page_writes)

                    n_act = len(step_reqs)
                    slot_ids_in = [int(r.slot_id) for r in step_reqs]
                    base_pos_in = [int(r.cur_kv_len) for r in step_reqs]
                    v_runner = self._get_verify_runner(b_pad, k_width)
                    verify_logits = v_runner.step(verify_plan["token_matrix"], slot_ids_in, base_pos_in)
                    active_slot_sum += n_act

                    # Lightweight finiteness check without scanning full [B, K, 151936] HBM buffer separately:
                    # (topk on CUDA places NaN/+inf first, and greedy argmax/max catches NaN/+inf/-inf)
                    if not do_sample or temperature <= 0.0:
                        max_v = verify_logits.max(dim=-1).values
                        bad_v = (~torch.isfinite(max_v).all(dim=-1)).tolist()
                    else:
                        bad_v = [False] * n_act

                    seeds_v = [req_seeds[r.req_id] for r in step_reqs]
                    pos_v = [len(r.generated_ids) for r in step_reqs]
                    emitted_v, accept_lens = speculative_verify_and_sample(
                        target_logits=verify_logits,
                        draft_tokens=verify_plan["draft_tokens"],
                        draft_top_idx=verify_plan["mtp_top_idx"],
                        draft_top_probs=verify_plan["mtp_top_probs"],
                        active_draft_lens=verify_plan["active_draft_lens"],
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        req_seeds=seeds_v,
                        base_positions=pos_v,
                        stop_ids=self.stops,
                        row_is_delta_q=verify_plan["row_is_delta_q"],
                        check_finite=False,
                    )

                    # O(1) conv1d + register-replay GDN rollback for rows with accept_len < k_width
                    v_runner.rollback(accept_lens)
                    n_rb = sum(1 for a in accept_lens if a < k_width)

                    # Vectorized GPU MTP hidden state & ring pointer update (0 Python `.item()` syncs)
                    if self._mtp_enabled and self._mtp is not None and self._mtp_slot_hidden is not None:
                        if v_runner.g_last_hidden is not None:
                            slot_l_v = torch.tensor(slot_ids_in, dtype=torch.long, device=self.device)
                            acc_idx_t = torch.tensor([int(a) - 1 for a in accept_lens], dtype=torch.long, device=self.device)
                            b_idx_v = torch.arange(n_act, dtype=torch.long, device=self.device)
                            sel_h = v_runner.g_last_hidden[b_idx_v, acc_idx_t, :]
                            self._mtp_slot_hidden.index_copy_(0, slot_l_v, sel_h)
                            for sid in slot_ids_in:
                                self._mtp_slot_valid[sid] = True
                        pre_ptrs = verify_plan.get("pre_mtp_ptrs_t")
                        mtp_slot_t = verify_plan.get("mtp_slot_t")
                        if pre_ptrs is not None and mtp_slot_t is not None:
                            acc_l_t = torch.tensor(accept_lens, dtype=torch.long, device=self.device)
                            self._mtp.rollback_slots_gpu(mtp_slot_t, pre_ptrs, acc_l_t)

                    # Update speculative telemetry
                    spec_verify_steps += 1
                    spec_verify_rows += n_act
                    spec_verify_emitted_sum += sum(accept_lens)
                    spec_total_drafted += sum(verify_plan["active_draft_lens"])
                    spec_total_accepted += sum(
                        min(int(a) - 1 if (not e or e[-1] not in self.stops) else int(a), int(d))
                        for a, e, d in zip(accept_lens, emitted_v, verify_plan["active_draft_lens"])
                    )
                    spec_ngram_hits += int(verify_plan["n_ngram_hits"])
                    if verify_plan["used_mtp"]:
                        spec_mtp_steps += 1
                    if k_width == 32:
                        spec_k32_steps += 1
                    elif k_width == 64:
                        spec_k64_steps += 1
                    spec_rollback_rows += n_rb

                    # Commit accepted tokens & trim unused speculative KV pages
                    done_v = scheduler.commit_verify_step(step_reqs, emitted_v, accept_lens, self.stops, bad_v)
                    done_ids_v = {r.req_id for r in done_v}
                    if self._ngram is not None:
                        copy_used = verify_plan["copy_used_lens"]
                        for bi, r in enumerate(step_reqs):
                            if r.req_id not in done_ids_v:
                                self._ngram.append_tokens(r.req_id, emitted_v[bi])
                                if copy_used[bi] > 0:
                                    acc_d = max(0, int(accept_lens[bi]) - 1)
                                    self._ngram.record_outcome(r.req_id, copy_used[bi], acc_d)
                    if self._mtp_enabled and self._mtp is not None:
                        for bi, r in enumerate(step_reqs):
                            if r.req_id in done_ids_v:
                                self._mtp.reset_slot(slot_ids_in[bi])
                                self._mtp_slot_valid[slot_ids_in[bi]] = False
                    _emit_completed(done_v)
                else:
                    # Standard K=1 decode step
                    step_reqs, preempted, exhausted, page_writes = scheduler.prepare_decode_step(on_swap_out=swap_cb)
                    if exhausted:
                        _emit_completed(exhausted)
                    if preempted:
                        if self.verbose:
                            mode_s = "swapped->CPU" if self.swap_on_preempt else "recompute"
                            print(
                                f"  [ContinuousBatchEngine] Preempted {len(preempted)} req(s) [{mode_s}] "
                                f"(total_preemptions={scheduler.stats.preemptions}, "
                                f"swaps_out={scheduler.stats.swaps_out}, swaps_in={scheduler.stats.swaps_in}, "
                                f"swap_ram={self.pool.swap_host_bytes_used / (1024**3):.2f}GB, "
                                f"active={len(step_reqs)}, waiting={len(scheduler.waiting)}, "
                                f"free_pages={self.pool.allocator.num_free_pages})",
                                flush=True,
                            )
                        _emit_checkpoint(force=True)
                    if not step_reqs:
                        continue

                    if page_writes:
                        self.pool.sync_page_writes(page_writes)

                    n_act = len(step_reqs)
                    b_pad = choose_bucket(n_act, self.buckets)
                    runner = self._get_bucket_runner(b_pad)
                    tokens_in = [int(r.pending_token) for r in step_reqs]
                    slot_ids_in = [int(r.slot_id) for r in step_reqs]
                    write_pos_in = [int(r.cur_kv_len) for r in step_reqs]

                    step_logits = runner.step(tokens_in, slot_ids_in, write_pos_in)
                    active_slot_sum += n_act

                    if self._mtp_enabled and self._mtp_slot_hidden is not None and runner.g_last_hidden is not None:
                        for bi, sid in enumerate(slot_ids_in):
                            self._mtp_slot_hidden[sid].copy_(runner.g_last_hidden[bi])
                            self._mtp_slot_valid[sid] = True

                    seeds_d = [req_seeds[r.req_id] for r in step_reqs]
                    pos_d = [len(r.generated_ids) for r in step_reqs]
                    toks_d, bad_d = sample_next_tokens(
                        step_logits, do_sample, temperature, top_p, top_k, seeds_d, pos_d
                    )
                    done_d = scheduler.commit_decode_step(step_reqs, toks_d, self.stops, bad_d)
                    done_ids_d = {r.req_id for r in done_d}
                    if self._ngram is not None:
                        for bi, r in enumerate(step_reqs):
                            if r.req_id not in done_ids_d:
                                self._ngram.append_tokens(r.req_id, [int(toks_d[bi])])
                    if self._mtp_enabled and self._mtp is not None:
                        for bi, r in enumerate(step_reqs):
                            if r.req_id in done_ids_d:
                                self._mtp.reset_slot(slot_ids_in[bi])
                                self._mtp_slot_valid[slot_ids_in[bi]] = False
                    _emit_completed(done_d)
                decode_wall_s += time.perf_counter() - t_dec0

                # Periodic progress logging & persistent partial checkpointing
                now = time.time()
                if self.verbose and (now - last_log_ts >= 30.0 or scheduler.stats.decode_steps % 1024 == 0):
                    dt = max(1e-3, now - t0)
                    tot_tok = scheduler.stats.decode_tokens + scheduler.stats.admitted
                    mem_gb = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
                    mean_g = (spec_verify_emitted_sum / spec_verify_rows) if spec_verify_rows > 0 else 1.0
                    spec_s = f" verify={spec_verify_steps}(G={mean_g:.2f})" if self._spec_enabled else ""
                    print(
                        f"  [serving step {scheduler.stats.decode_steps}] "
                        f"done={len(results_by_id)}/{len(req_states)} "
                        f"active={len(scheduler.active)}/{self.pool.max_slots} (b_pad={b_pad}) "
                        f"waiting={len(scheduler.waiting)} "
                        f"pages={self.pool.allocator.num_used_pages}/{self.pool.num_pages} "
                        f"preempt={scheduler.stats.preemptions}{spec_s} "
                        f"tok/s={tot_tok/dt:.0f} elapsed={dt:.1f}s peak_mem={mem_gb:.1f}GB",
                        flush=True,
                    )
                    last_log_ts = now

                if term_requested["flag"]:
                    _emit_checkpoint(force=True)
                    if callable(prev_sigterm):
                        prev_sigterm(signal.SIGTERM, None)
                    raise SystemExit(143)
                _emit_checkpoint(force=False)
        finally:
            if prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except Exception:
                    pass
            # Ensure no leaked slots or CPU swapped tensors remain if interrupted early
            for r in list(scheduler.active):
                if r.slot_id is not None:
                    self.pool.allocator.free_slot(r.slot_id)
                    r.slot_id = None
            for r in list(scheduler.waiting):
                if r.swapped_state is not None:
                    self.pool.release_swapped_state(r.swapped_state)
                    r.swapped_state = None

        # Catch any requests marked finished directly during admission (e.g., kv_pool_too_small)
        for req_id, req in scheduler.finished.items():
            if req_id not in results_by_id:
                res = self._format_result(req)
                results_by_id[req_id] = res
                if on_complete is not None:
                    on_complete(res)

        wall_s = max(1e-6, time.time() - t0)
        ordered = [results_by_id[i] for i in range(len(req_states))]
        init_pref_lens = [
            len(item.get("prefix_token_ids") or []) if isinstance(item, dict) else 0
            for item in requests
        ]
        total_new_tok = sum(max(0, r["n_tok"] - p_l) for r, p_l in zip(ordered, init_pref_lens))
        steps = max(1, scheduler.stats.decode_steps)
        mean_accept_g = round(spec_verify_emitted_sum / spec_verify_rows, 3) if spec_verify_rows > 0 else 1.0

        self._last_stats = {
            "total_gen_tokens": int(total_new_tok),
            "wall_s": round(wall_s, 3),
            "prefill_wall_s": round(prefill_wall_s, 3),
            "decode_wall_s": round(decode_wall_s, 3),
            "agg_tok_s": round(total_new_tok / wall_s, 2),
            "peak_active_slots": int(scheduler.stats.peak_active_slots),
            "mean_active_slots": round(active_slot_sum / steps, 2) if scheduler.stats.decode_steps > 0 else 0.0,
            "n_preemptions": int(scheduler.stats.preemptions),
            "n_swaps_out": int(scheduler.stats.swaps_out),
            "n_swaps_in": int(scheduler.stats.swaps_in),
            "swap_cap_fallbacks": int(scheduler.stats.swap_cap_fallbacks),
            "swap_host_bytes_used": int(self.pool.swap_host_bytes_used),
            "swap_host_bytes_peak": int(self.pool.swap_host_bytes_peak),
            "max_swap_host_bytes": int(self.pool.max_swap_host_bytes),
            "num_pages": int(self.pool.num_pages),
            "peak_pages_used": int(scheduler.stats.peak_used_pages),
            "kv_mem_gb": round(self.pool.kv_mem_gb, 3),
            "gdn_mem_gb": round(self.pool.gdn_mem_gb, 3),
            "max_slots": int(self.pool.max_slots),
            "page_size": int(self.page_size),
            "num_attn_slots": int(self.spec.num_attn_slots),
            "num_gdn_slots": int(self.spec.num_gdn_slots),
            "decode_steps": int(scheduler.stats.decode_steps),
            "prefill_batches": int(scheduler.stats.prefill_batches),
            "prefill_tokens": int(scheduler.stats.prefill_tokens),
            "captured_buckets": sorted(b for b, rn in self._bucket_runners.items() if rn.graph is not None),
            "captured_verify_buckets": sorted(k for k, rn in self._verify_runners.items() if rn.graph is not None),
            "model_max_ctx": int(real_max_ctx),
            "use_fused_gdn": self.use_fused_gdn,
            "batched_dual_tail": self.pool.is_batched_dual_tail,
            "spec_mode": self.spec_mode,
            "spec_mtp_loaded": self._mtp_enabled,
            "spec_verify_steps": int(spec_verify_steps),
            "spec_total_drafted": int(spec_total_drafted),
            "spec_total_accepted": int(spec_total_accepted),
            "spec_mean_accept_len": float(mean_accept_g),
            "spec_ngram_hits": int(spec_ngram_hits),
            "spec_mtp_steps": int(spec_mtp_steps),
            "spec_k32_steps": int(spec_k32_steps),
            "spec_k64_steps": int(spec_k64_steps),
            "spec_rollback_rows": int(spec_rollback_rows),
        }
        return ordered

    def close(self) -> None:
        """Release all CUDAGraphs, KV pools, GDN state pools, and MTP drafter cleanly."""
        for runner in self._bucket_runners.values():
            runner.close()
        self._bucket_runners.clear()
        for v_runner in self._verify_runners.values():
            v_runner.close()
        self._verify_runners.clear()
        if self._mtp is not None:
            self._mtp.close()
            self._mtp = None
            self._mtp_enabled = False
        self._mtp_slot_hidden = None
        self.pool.close()
        gc.collect()
        if torch is not None and self.device.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Convenience Drop-In Wrapper (mirrors engine_9b.generate_batch_compact)
# ---------------------------------------------------------------------------

def generate_continuous(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 0,
    max_slots: int | None = None,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
    prefix_token_ids: list[list[int]] | None = None,
    use_cudagraph: bool = True,
    use_fused_gdn: bool = True,
    swap_on_preempt: bool = True,
    kv_mem_fraction: float = 0.72,
    override_num_pages: int | None = None,
    spec_mode: str = "off",
    spec_max_k: int = 16,
    spec_loop_max_k: int = 64,
    batched_dual_tail: bool = True,
    return_stop_reasons: bool = False,
    return_token_ids: bool = False,
    engine: ContinuousBatchEngine | None = None,
):
    """Drop-in convenience wrapper around ContinuousBatchEngine matching engine_9b return conventions."""
    own_engine = engine is None
    if own_engine:
        engine = ContinuousBatchEngine(
            model,
            tok,
            max_slots=max_slots,
            kv_mem_fraction=kv_mem_fraction,
            use_cudagraph=use_cudagraph,
            use_fused_gdn=use_fused_gdn,
            swap_on_preempt=swap_on_preempt,
            override_num_pages=override_num_pages,
            spec_mode=spec_mode,
            spec_max_k=spec_max_k,
            spec_loop_max_k=spec_loop_max_k,
            batched_dual_tail=batched_dual_tail,
        )
    reqs = [
        {
            "key": i,
            "prompt": p,
            "prefix_token_ids": prefix_token_ids[i] if prefix_token_ids is not None else None,
        }
        for i, p in enumerate(prompts)
    ]
    try:
        res = engine.generate(
            reqs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eval_seed=seed,
        )
    finally:
        if own_engine:
            engine.close()

    texts = [r["text"] for r in res]
    truncs = [bool(r["truncated"]) for r in res]
    ntoks = [int(r["n_tok"]) for r in res]
    reasons = [str(r["stop_reason"]) for r in res]
    tok_ids = [r["token_ids"] for r in res]
    if return_token_ids:
        return texts, truncs, ntoks, reasons, tok_ids
    if return_stop_reasons:
        return texts, truncs, ntoks, reasons
    return texts, truncs, ntoks
