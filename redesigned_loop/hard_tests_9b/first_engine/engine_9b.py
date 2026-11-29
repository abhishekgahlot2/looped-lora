"""Decoder and loader for Qwen3.5-9B. It runs the untouched model, the all-layer adapter, a single-depth loop or the
multi-depth readout on the model's own forward pass. It samples in thinking mode or decodes greedily, with
CUDA-graph single-token decoding and the fla causal_conv1d_update kernel. Finished sequences leave the batch, and
the batch halves after an out-of-memory error. Long replies continue in a second stage, up to the full 262,144-token
context."""
import gc
import time

import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as q35
from transformers import AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

REPO_9B = "Qwen/Qwen3.5-9B"
REV_9B = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TURN_END = "<|im_end|>"
_FLA_CONV_PATCHED = False
_TRITON_FD_PATCHED = False
_ORIG_SDPA_FN = None
_ACTIVE_FD_CTX = None  # (left_pad, write_pos, mid_o, mid_lse, num_splits) during CUDAGraph decode


if _HAS_TRITON:
    @triton.jit
    def _flash_decode_s1(
        Q, K, V,
        Mid_O, Mid_LSE,
        LeftPad, WritePos,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kl, stride_kd,
        stride_vb, stride_vh, stride_vl, stride_vd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh, stride_ls,
        scale,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        cur_len = tl.load(WritePos) + 1
        lpad = tl.load(LeftPad + b)
        valid_len = tl.maximum(cur_len - lpad, 0)

        n_blocks = (valid_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (n_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        blk_start = pid_s * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks)

        offs_g = tl.arange(0, G_PAD)
        mask_g = offs_g < G
        offs_d = tl.arange(0, D)

        if blk_start >= blk_end:
            lse_ptrs = Mid_LSE + b * stride_lb + (h_kv * G + offs_g) * stride_lh + pid_s * stride_ls
            tl.store(lse_ptrs, tl.full((G_PAD,), float("-inf"), dtype=tl.float32), mask=mask_g)
            o_ptrs = (
                Mid_O
                + b * stride_ob
                + (h_kv * G + offs_g[:, None]) * stride_oh
                + pid_s * stride_os
                + offs_d[None, :] * stride_od
            )
            tl.store(o_ptrs, tl.zeros((G_PAD, D), dtype=tl.float32), mask=mask_g[:, None])
            return

        q_ptrs = Q + b * stride_qb + (h_kv * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0)

        m_i = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc = tl.zeros((G_PAD, D), dtype=tl.float32)

        k_base = K + b * stride_kb + h_kv * stride_kh
        v_base = V + b * stride_vb + h_kv * stride_vh

        for blk in range(blk_start, blk_end):
            n_start = lpad + blk * BLOCK_N
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < cur_len

            k_ptrs = k_base + offs_n[:, None] * stride_kl + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_new = l_i * alpha + tl.sum(p, axis=1)

            v_ptrs = v_base + offs_n[:, None] * stride_vl + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new
            l_i = l_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

        lse_ptrs = Mid_LSE + b * stride_lb + (h_kv * G + offs_g) * stride_lh + pid_s * stride_ls
        tl.store(lse_ptrs, lse, mask=mask_g)
        o_ptrs = (
            Mid_O
            + b * stride_ob
            + (h_kv * G + offs_g[:, None]) * stride_oh
            + pid_s * stride_os
            + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, acc, mask=mask_g[:, None])

    @triton.jit
    def _flash_decode_s2(
        Mid_O, Mid_LSE, Out,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh, stride_ls,
        stride_yb, stride_yh, stride_yd,
        H_Q: tl.constexpr,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_Q
        h = pid % H_Q

        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, D)

        lse = tl.load(Mid_LSE + b * stride_lb + h * stride_lh + offs_s * stride_ls)
        m_max = tl.max(lse, axis=0)
        w = tl.exp(lse - m_max)
        w = tl.where(lse > float("-inf"), w, 0.0)
        w_sum = tl.sum(w, axis=0)
        w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

        o_ptrs = Mid_O + b * stride_ob + h * stride_oh + offs_s[:, None] * stride_os + offs_d[None, :] * stride_od
        mid_o = tl.load(o_ptrs)
        out = tl.sum(mid_o * w_norm[:, None], axis=0)

        y_ptrs = Out + b * stride_yb + h * stride_yh + offs_d * stride_yd
        tl.store(y_ptrs, out.to(Out.dtype.element_ty))


def _triton_flash_decode(q, k, v, left_pad, write_pos, scale, mid_o, mid_lse, num_splits: int):
    B, H_q, _, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    G_PAD = max(16, triton.next_power_of_2(G))
    q2 = q.squeeze(2)
    out = torch.empty_like(q2)
    _flash_decode_s1[(B * H_kv, num_splits)](
        q2, k, v, mid_o, mid_lse, left_pad, write_pos,
        q2.stride(0), q2.stride(1), q2.stride(2),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        scale,
        H_KV=H_kv, G=G, G_PAD=G_PAD, D=D, BLOCK_N=64, NUM_SPLITS=num_splits,
        num_warps=4, num_stages=2,
    )
    _flash_decode_s2[(B * H_q,)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        H_Q=H_q, D=D, NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out.unsqueeze(1)  # [B, 1, H_q, D] contiguous


def _try_patch_triton_flash_decode() -> bool:
    """Wrap ALL_ATTENTION_FUNCTIONS['sdpa'] with CUDA-Graph-safe Triton Split-KV GQA FlashDecoding."""
    global _TRITON_FD_PATCHED, _ORIG_SDPA_FN
    if _TRITON_FD_PATCHED:
        return True
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    orig_sdpa = ALL_ATTENTION_FUNCTIONS.get("sdpa")
    if orig_sdpa is None:
        return False
    _ORIG_SDPA_FN = orig_sdpa

    def _loop_sdpa_wrapper(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
        ctx = _ACTIVE_FD_CTX
        if ctx is not None and attention_mask is None and query.shape[2] == 1 and not module.training:
            left_pad, write_pos, mid_o, mid_lse, num_splits = ctx
            sc = scaling if scaling is not None else (1.0 / (query.shape[-1] ** 0.5))
            out = _triton_flash_decode(query, key, value, left_pad, write_pos, sc, mid_o, mid_lse, num_splits)
            return out, None
        return _ORIG_SDPA_FN(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS["sdpa"] = _loop_sdpa_wrapper
    _TRITON_FD_PATCHED = True
    print("[engine_9b] Patched ALL_ATTENTION_FUNCTIONS['sdpa'] -> Triton Split-KV GQA FlashDecode (active on CUDAGraph decode)", flush=True)
    return True


def _try_patch_fla_conv(device: str = "cuda:0") -> bool:
    """Patch q35.causal_conv1d_update to already-installed fla Triton kernel after live numerical check."""
    global _FLA_CONV_PATCHED
    if _FLA_CONV_PATCHED:
        return True
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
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
            print("[engine_9b] Patched q35.causal_conv1d_update -> fla Triton kernel (verified)", flush=True)
            return True
    except Exception as e:
        print(f"[engine_9b] fla conv1d patch skipped: {e}", flush=True)
    return False


def load_base_9b(device: str = "cuda:0"):
    torch.backends.cuda.enable_cudnn_sdp(False)
    _try_patch_fla_conv(device=device)
    _try_patch_triton_flash_decode()
    tok = AutoTokenizer.from_pretrained(REPO_9B, revision=REV_9B)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        REPO_9B, revision=REV_9B, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa"
    ).eval()
    assert getattr(model.config, "_commit_hash", None) == REV_9B, "9B base revision mismatch"
    lm = model.model.language_model
    types0 = list(lm.config.layer_types)
    cfgs = list({id(c): c for c in (lm.config, model.config.get_text_config())}.values())
    model._parent = (list(lm.layers), types0, cfgs)
    return tok, model


def stop_ids_9b(tok) -> list[int]:
    eos = tok.eos_token_id
    tid = tok.convert_tokens_to_ids(TURN_END)
    vals = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
    if isinstance(tid, int) and tid >= 0:
        vals.add(tid)
    return sorted(vals)


def render_9b(tok, user_content: str, enable_thinking: bool = True, system_content: str | None = None) -> str:
    msgs = []
    if system_content:
        msgs.append({"role": "system", "content": system_content})
    msgs.append({"role": "user", "content": user_content})
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def split_think_final(text: str) -> tuple[str, str]:
    """Extract (thinking, final_response) from Qwen3.5-9B thinking generation."""
    if "</think>" in text:
        th, ans = text.split("</think>", 1)
        if th.lstrip().startswith("<think>"):
            th = th.lstrip()[len("<think>"):]
        return th.strip(), ans.strip()
    return text.strip(), ""


class _StaticLayerProxy:
    """In-place static KV + in-place GDN state proxy for a single transformers 5.17.0 cache layer."""
    def __init__(self, orig_layer, capacity: int, write_pos: torch.Tensor, device: torch.device):
        self._orig = orig_layer
        self.capacity = capacity
        self._write_pos = write_pos
        self.device = device
        self.is_initialized = True
        self.record_past = False
        self.keys = None
        self.values = None
        if getattr(orig_layer, "keys", None) is not None and orig_layer.keys.numel() > 0:
            k, v = orig_layer.keys, orig_layer.values
            B, H, L, D = k.shape
            self.keys = torch.zeros((B, H, capacity, D), dtype=k.dtype, device=device)
            self.values = torch.zeros((B, H, capacity, D), dtype=v.dtype, device=device)
            self.keys[:, :, :L, :] = k
            self.values[:, :, :L, :] = v
        self.conv_states = {}
        self.recurrent_states = {}
        if hasattr(orig_layer, "conv_states"):
            cs = orig_layer.conv_states
            self.conv_states = (
                {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in cs.items()}
                if isinstance(cs, dict)
                else [t.clone() if isinstance(t, torch.Tensor) else t for t in cs]
            )
        if hasattr(orig_layer, "recurrent_states"):
            rs = orig_layer.recurrent_states
            self.recurrent_states = (
                {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in rs.items()}
                if isinstance(rs, dict)
                else [t.clone() if isinstance(t, torch.Tensor) else t for t in rs]
            )

    def update(self, key_states, value_states, cache_kwargs=None):
        self.keys.index_copy_(2, self._write_pos, key_states)
        self.values.index_copy_(2, self._write_pos, value_states)
        return self.keys, self.values

    def update_recurrent_state(self, recurrent_states, state_idx=0, **kwargs):
        self.recurrent_states[state_idx].copy_(recurrent_states)
        return self.recurrent_states[state_idx]

    def update_conv_state(self, conv_states, state_idx=0, **kwargs):
        self.conv_states[state_idx].copy_(conv_states)
        return self.conv_states[state_idx]

    def grow(self, new_cap: int, cur_len: int):
        self.capacity = new_cap
        if self.keys is not None:
            B, H, _, D = self.keys.shape
            nk = torch.zeros((B, H, new_cap, D), dtype=self.keys.dtype, device=self.device)
            nv = torch.zeros((B, H, new_cap, D), dtype=self.values.dtype, device=self.device)
            nk[:, :, :cur_len, :] = self.keys[:, :, :cur_len, :]
            nv[:, :, :cur_len, :] = self.values[:, :, :cur_len, :]
            self.keys = nk
            self.values = nv

    def compact(self, keep_t: torch.Tensor):
        if self.keys is not None:
            self.keys = self.keys.index_select(0, keep_t).contiguous()
            self.values = self.values.index_select(0, keep_t).contiguous()
        if isinstance(self.conv_states, dict):
            self.conv_states = {
                k: (v.index_select(0, keep_t).contiguous() if isinstance(v, torch.Tensor) else v)
                for k, v in self.conv_states.items()
            }
        elif isinstance(self.conv_states, list):
            self.conv_states = [
                t.index_select(0, keep_t).contiguous() if isinstance(t, torch.Tensor) else t
                for t in self.conv_states
            ]
        if isinstance(self.recurrent_states, dict):
            self.recurrent_states = {
                k: (v.index_select(0, keep_t).contiguous() if isinstance(v, torch.Tensor) else v)
                for k, v in self.recurrent_states.items()
            }
        elif isinstance(self.recurrent_states, list):
            self.recurrent_states = [
                t.index_select(0, keep_t).contiguous() if isinstance(t, torch.Tensor) else t
                for t in self.recurrent_states
            ]

    def sync_back_to_orig(self, cur_len: int):
        if self.keys is not None:
            self._orig.keys = self.keys[:, :, :cur_len, :].contiguous()
            self._orig.values = self.values[:, :, :cur_len, :].contiguous()
        if hasattr(self._orig, "conv_states") and self.conv_states:
            self._orig.conv_states = self.conv_states
        if hasattr(self._orig, "recurrent_states") and self.recurrent_states:
            self._orig.recurrent_states = self.recurrent_states

    def __getattr__(self, name):
        return getattr(self._orig, name)


class BucketStaticHybridCache:
    """CUDA-Graph-safe bucketed static-KV + in-place-GDN cache wrapper for transformers 5.17.0 Qwen3.5."""
    def __init__(self, dyn_cache, capacity: int, device: torch.device):
        self._dyn = dyn_cache
        self.capacity = capacity
        self.device = device
        self._write_pos = torch.zeros((1,), dtype=torch.long, device=device)
        self._seen = dyn_cache.get_seq_length()
        self.is_compileable = True
        self.layers = [_StaticLayerProxy(lyr, capacity, self._write_pos, device) for lyr in dyn_cache.layers]
        # Free original dynamic prefill tensors immediately so we don't double-hold KV memory
        for lyr in dyn_cache.layers:
            if getattr(lyr, "keys", None) is not None:
                lyr.keys = None
                lyr.values = None

    @staticmethod
    def estimate_kv_bytes(dyn_cache, cur_bs: int, capacity: int) -> int:
        tot = 0
        for lyr in getattr(dyn_cache, "layers", []):
            k = getattr(lyr, "keys", None)
            if k is not None and k.numel() > 0:
                _, H, _, D = k.shape
                tot += cur_bs * H * capacity * D * k.element_size() * 2
        return tot + cur_bs * capacity * 2

    def estimate_self_kv_bytes(self, cur_bs: int, capacity: int) -> int:
        tot = 0
        for lyr in self.layers:
            if lyr.keys is not None:
                _, H, _, D = lyr.keys.shape
                tot += cur_bs * H * capacity * D * lyr.keys.element_size() * 2
        return tot + cur_bs * capacity * 2

    def has_previous_state(self, layer_idx: int, state_idx: int = 0) -> bool:
        lyr = self.layers[layer_idx]
        if isinstance(lyr.conv_states, dict):
            return state_idx in lyr.conv_states and lyr.conv_states[state_idx] is not None
        return bool(lyr.conv_states) and lyr.conv_states[state_idx] is not None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.capacity

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs=cache_kwargs)

    def update_conv_state(self, conv_states, layer_idx, state_idx=0, **kwargs):
        return self.layers[layer_idx].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def update_recurrent_state(self, recurrent_states, layer_idx, state_idx=0, **kwargs):
        return self.layers[layer_idx].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)

    def grow(self, new_cap: int, cur_len: int):
        self.capacity = new_cap
        for lyr in self.layers:
            lyr.grow(new_cap, cur_len)

    def compact(self, keep_t: torch.Tensor):
        for lyr in self.layers:
            lyr.compact(keep_t)

    def to_dynamic(self, cur_len: int):
        for lyr in self.layers:
            lyr.sync_back_to_orig(cur_len)
        return self._dyn

    def __getattr__(self, name):
        return getattr(self._dyn, name)


def _slice_cache(cache, keep_idx: torch.Tensor, old_bs: int) -> bool:
    """Recursively slice all tensors with shape[0] == old_bs in Qwen3_5DynamicCache (KV + GDN conv/recurrent)."""
    sliced = 0
    seen = set()

    def _walk(obj, depth: int = 0):
        nonlocal sliced
        if obj is None or id(obj) in seen or depth > 4:
            return
        seen.add(id(obj))
        if isinstance(obj, list):
            for i, x in enumerate(obj):
                if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == old_bs:
                    obj[i] = x.index_select(0, keep_idx.to(x.device))
                    sliced += 1
                else:
                    _walk(x, depth + 1)
        elif isinstance(obj, dict):
            for k, x in list(obj.items()):
                if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == old_bs:
                    obj[k] = x.index_select(0, keep_idx.to(x.device))
                    sliced += 1
                else:
                    _walk(x, depth + 1)
        elif hasattr(obj, "__dict__"):
            for k, x in list(vars(obj).items()):
                if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == old_bs:
                    setattr(obj, k, x.index_select(0, keep_idx.to(x.device)))
                    sliced += 1
                else:
                    _walk(x, depth + 1)

    try:
        _walk(cache)
        return sliced >= 32
    except Exception:
        return False


def _sample_next(logits: torch.Tensor, do_sample: bool, temperature: float, top_p: float, top_k: int,
                 gen: torch.Generator | None) -> torch.Tensor:
    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1)
    x = logits.float() / temperature
    if top_k > 0 and top_k < x.shape[-1]:
        kth = torch.topk(x, top_k, dim=-1).values[:, -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_x, sorted_idx = torch.sort(x, descending=True, dim=-1)
        probs = torch.softmax(sorted_x, dim=-1)
        cum = probs.cumsum(dim=-1)
        drop = (cum - probs) >= top_p
        drop[:, 0] = False
        sorted_x = sorted_x.masked_fill(drop, float("-inf"))
        x = torch.empty_like(x).scatter_(-1, sorted_idx, sorted_x)
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)


def get_real_max_ctx_9b(model) -> int:
    """Read the model's real maximum context length directly from its config (no arbitrary cap)."""
    tc = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    return int(getattr(tc, "max_position_embeddings", 262144))


def _has_period_loop(tokens: list[int], min_tok: int = 160, max_p: int = 256) -> bool:
    """Explicit infrastructure safety guard: 3x verbatim repetition of >=160 tokens (recorded as stop_reason='repetition_loop')."""
    n = len(tokens)
    if n < 3 * min_tok:
        return False
    tail = tokens[-min(n, 3 * max_p):]
    m = len(tail)
    for p in range(8, min(max_p, m // 3) + 1):
        span = max(3 * p, min_tok)
        if span <= m and tail[m - span:m - p] == tail[m - span + p:]:
            return True
    return False


def _next_cap(need: int, real_max_ctx: int) -> int:
    cap = 2048
    while cap < need and cap < real_max_ctx:
        cap *= 2
    return min(cap, real_max_ctx)


@torch.no_grad()
def generate_batch_compact(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int = 0,
    bs: int = 32,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
    compact_every: int = 32,
    return_stop_reasons: bool = False,
    handoff_tokens: int = 0,
    prefix_token_ids: list[list[int]] | None = None,
    return_token_ids: bool = False,
    max_prefill_tokens: int = 65536,
    use_cudagraph: bool = True,
):
    """Fast left-padded batched generation with bucketed static-KV CUDAGraph + active-set compaction."""
    tok.padding_side = "left"
    stops = set(stop_ids_9b(tok))
    dev = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    real_max_ctx = get_real_max_ctx_9b(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stops)

    class _NonFiniteBatchError(RuntimeError):
        pass

    def run_chunk(ps: list[str], pref_ids: list[list[int]] | None, chunk_seed: int):
        B = len(ps)
        if pref_ids is None:
            enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            input_ids = enc.input_ids
            attn_mask = enc.attention_mask
            out_tokens: list[list[int]] = [[] for _ in range(B)]
            del enc
        else:
            seqs = [tok(p, add_special_tokens=False).input_ids + list(pr) for p, pr in zip(ps, pref_ids)]
            max_l = max(len(s) for s in seqs)
            input_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                input_ids[bi, max_l - len(s):] = torch.tensor(s, dtype=torch.long, device=dev)
                attn_mask[bi, max_l - len(s):] = 1
            out_tokens = [list(pr) for pr in pref_ids]

        prefill_len = input_ids.shape[1]
        ctx_rem = max(1, real_max_ctx - prefill_len)
        if max_new_tokens > 0:
            eff_max_new = min(max_new_tokens, ctx_rem)
        else:
            eff_max_new = ctx_rem
        if handoff_tokens > 0:
            eff_max_new = min(eff_max_new, handoff_tokens)

        gen = torch.Generator(device=dev)
        gen.manual_seed(chunk_seed)

        active_orig = list(range(B))
        done = [False] * B
        trunc = [False] * B
        reasons = ["eos"] * B

        t_chunk0 = time.time()
        cg_graph = None
        scache = None
        cache = None
        try:
            pos_2d = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)
            pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
            cache_pos = torch.arange(prefill_len, device=dev, dtype=torch.long)
            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_3d,
                cache_position=cache_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            last_logits = out.logits[:, -1, :]
            vocab_size = last_logits.shape[-1]
            if not torch.isfinite(last_logits).all():
                del out, cache, input_ids
                if B > 1:
                    raise _NonFiniteBatchError(f"nonfinite_prefill_bs={B}_len={prefill_len}")
                print(f"    [WARN] nonfinite prefill logits at bs=1 len={prefill_len}", flush=True)
                return [""], [True], [len(out_tokens[0])], ["nonfinite_logits"], out_tokens
            next_tok = _sample_next(last_logits, do_sample, temperature, top_p, top_k, gen)
            last_pos = pos_2d[:, -1:].clone()
            has_pad = bool((attn_mask[:, 0] == 0).any().item())
            del out, input_ids

            # Attempt to promote to BucketStaticHybridCache + CUDAGraph (+ Triton FlashDecode) when CUDA & VRAM permit
            global _ACTIVE_FD_CTX
            use_cg = bool(use_cudagraph and dev.type == "cuda" and eff_max_new > 6 and hasattr(cache, "layers"))
            use_fd = bool(use_cg and _TRITON_FD_PATCHED)
            tc_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
            n_q_heads = int(getattr(tc_cfg, "num_attention_heads", 16))
            head_dim = int(getattr(tc_cfg, "head_dim", 256))
            smask = None
            left_pad = None
            mid_o = mid_lse = None
            mask_dict = None
            g_inp = g_pos3 = g_logits = None
            cg_warmup = 0
            min_val = torch.finfo(model_dtype).min

            def _pick_splits(cur_b: int) -> int:
                if cur_b <= 2:
                    return 128
                if cur_b <= 16:
                    return 64
                if cur_b <= 64:
                    return 32
                return 16

            def _reset_cg_buffers(cur_b: int):
                nonlocal cg_graph, cg_warmup, g_inp, g_pos3, g_logits, mid_o, mid_lse
                global _ACTIVE_FD_CTX
                if cg_graph is not None:
                    del cg_graph
                    cg_graph = None
                cg_warmup = 0
                g_inp = torch.zeros((cur_b, 1), dtype=torch.long, device=dev)
                g_pos3 = torch.zeros((3, cur_b, 1), dtype=torch.long, device=dev)
                g_logits = torch.zeros((cur_b, vocab_size), dtype=model_dtype, device=dev)
                if use_fd and scache is not None and left_pad is not None:
                    ns = _pick_splits(cur_b)
                    mid_o = torch.empty((cur_b, n_q_heads, ns, head_dim), dtype=torch.float32, device=dev)
                    mid_lse = torch.empty((cur_b, n_q_heads, ns), dtype=torch.float32, device=dev)
                    _ACTIVE_FD_CTX = (left_pad, scache._write_pos, mid_o, mid_lse, ns)
                else:
                    mid_o = mid_lse = None
                    _ACTIVE_FD_CTX = None

            if use_cg:
                init_cap = _next_cap(prefill_len + min(eff_max_new + 16, 2048), real_max_ctx)
                est_b = BucketStaticHybridCache.estimate_kv_bytes(cache, B, init_cap)
                free_b = torch.cuda.mem_get_info(dev)[0]
                if est_b < free_b * 0.65:
                    scache = BucketStaticHybridCache(cache, capacity=init_cap, device=dev)
                    if use_fd:
                        left_pad = (attn_mask == 0).long().sum(dim=1).contiguous()
                        mask_dict = {"full_attention": None, "linear_attention": None}
                    else:
                        smask = torch.full((B, 1, 1, init_cap), min_val, dtype=model_dtype, device=dev)
                        valid = attn_mask.bool().unsqueeze(1).unsqueeze(2)
                        smask[:, :, :, :prefill_len] = torch.where(
                            valid, torch.zeros((1, 1, 1, 1), dtype=model_dtype, device=dev), smask[:, :, :, :prefill_len]
                        )
                        mask_dict = {"full_attention": smask, "linear_attention": None}
                    _reset_cg_buffers(B)
                    cache = None
                    torch.cuda.empty_cache()
                else:
                    use_cg = False
                    use_fd = False
                    _ACTIVE_FD_CTX = None

            def _cg_decode_once():
                o = model(
                    input_ids=g_inp,
                    attention_mask=mask_dict,
                    position_ids=g_pos3,
                    cache_position=scache._write_pos,
                    past_key_values=scache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                g_logits.copy_(o.logits[:, -1, :])

            for step in range(eff_max_new):
                nxt_list = next_tok.tolist()
                for loc_i, tid in enumerate(nxt_list):
                    oi = active_orig[loc_i]
                    if done[oi]:
                        continue
                    if tid in stops:
                        done[oi] = True
                        reasons[oi] = "eos"
                    else:
                        out_tokens[oi].append(tid)

                if all(done):
                    break

                keep_loc = [i for i, oi in enumerate(active_orig) if not done[oi]]
                should_compact = len(keep_loc) < len(active_orig) and (
                    (len(keep_loc) * 4 <= len(active_orig) * 3)
                    or (use_cg and len(keep_loc) <= 16 and (step + 1) % 64 == 0)
                    or (not use_cg and (step + 1) % compact_every == 0)
                )
                if should_compact:
                    keep_t = torch.tensor(keep_loc, device=dev, dtype=torch.long)
                    if use_cg:
                        if cg_graph is not None:
                            del cg_graph
                            cg_graph = None
                        scache.compact(keep_t)
                        if use_fd:
                            left_pad = left_pad.index_select(0, keep_t).contiguous()
                            mask_dict = {"full_attention": None, "linear_attention": None}
                        else:
                            smask = smask.index_select(0, keep_t).contiguous()
                            mask_dict = {"full_attention": smask, "linear_attention": None}
                        active_orig = [active_orig[i] for i in keep_loc]
                        next_tok = next_tok.index_select(0, keep_t)
                        attn_mask = attn_mask.index_select(0, keep_t)
                        last_pos = last_pos.index_select(0, keep_t)
                        has_pad = bool((attn_mask[:, 0] == 0).any().item())
                        _reset_cg_buffers(len(active_orig))
                        torch.cuda.empty_cache()
                    else:
                        if _slice_cache(cache, keep_t, old_bs=len(active_orig)):
                            active_orig = [active_orig[i] for i in keep_loc]
                            next_tok = next_tok.index_select(0, keep_t)
                            attn_mask = attn_mask.index_select(0, keep_t)
                            last_pos = last_pos.index_select(0, keep_t)
                            has_pad = bool((attn_mask[:, 0] == 0).any().item())

                if (step + 1) % 1024 == 0:
                    dt_c = max(1e-3, time.time() - t_chunk0)
                    tot_t = sum(len(x) for x in out_tokens)
                    tag_cg = ("CG+FD" if use_fd else "CG") if (use_cg and cg_graph is not None) else "EG"
                    print(
                        f"    [chunk step {step+1}/{eff_max_new} {tag_cg}] active={len(active_orig)}/{B} "
                        f"tok/s={tot_t/dt_c:.0f} elapsed={dt_c:.1f}s mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                        flush=True,
                    )

                if step + 1 >= eff_max_new:
                    is_handoff = (handoff_tokens > 0 and eff_max_new == handoff_tokens and handoff_tokens < ctx_rem)
                    for oi in active_orig:
                        if not done[oi]:
                            if is_handoff:
                                trunc[oi] = False
                                reasons[oi] = "handoff"
                            else:
                                trunc[oi] = True
                                reasons[oi] = "max_context" if max_new_tokens <= 0 else "max_new_override"
                    break

                pos_idx = prefill_len + step
                last_pos = last_pos + 1

                if use_cg:
                    # Grow static KV bucket cleanly if pos_idx reaches current capacity
                    if pos_idx >= scache.capacity:
                        if cg_graph is not None:
                            del cg_graph
                            cg_graph = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        cand_cap = min(real_max_ctx, scache.capacity * 2)
                        free_b = torch.cuda.mem_get_info(dev)[0]
                        need_b = scache.estimate_self_kv_bytes(len(active_orig), cand_cap)
                        if need_b >= free_b * 0.70:
                            cand_cap = min(real_max_ctx, scache.capacity + 4096)
                            need_b = scache.estimate_self_kv_bytes(len(active_orig), cand_cap)
                        if need_b < free_b * 0.75 and cand_cap > pos_idx:
                            scache.grow(cand_cap, pos_idx)
                            if not use_fd:
                                new_sm = torch.full((len(active_orig), 1, 1, cand_cap), min_val, dtype=model_dtype, device=dev)
                                new_sm[:, :, :, :pos_idx] = smask[:, :, :, :pos_idx]
                                smask = new_sm
                                mask_dict = {"full_attention": smask, "linear_attention": None}
                            _reset_cg_buffers(len(active_orig))
                            torch.cuda.empty_cache()
                        else:
                            # Graceful VRAM fallback to eager DynamicCache (zero OOM crash)
                            _ACTIVE_FD_CTX = None
                            cache = scache.to_dynamic(pos_idx)
                            del scache, smask, mask_dict
                            scache = smask = mask_dict = left_pad = mid_o = mid_lse = None
                            use_cg = False
                            use_fd = False
                            # Rebuild 2D attn_mask up to pos_idx
                            pad_ext = torch.ones((len(active_orig), pos_idx - attn_mask.shape[1]), device=dev, dtype=attn_mask.dtype)
                            if pad_ext.shape[1] > 0:
                                attn_mask = torch.cat([attn_mask, pad_ext], dim=1)
                            torch.cuda.empty_cache()

                if use_cg:
                    if not use_fd:
                        smask[:, :, :, pos_idx] = 0.0
                    g_inp.copy_(next_tok.unsqueeze(1))
                    g_pos3.copy_(last_pos.unsqueeze(0).expand(3, -1, -1))
                    scache._write_pos.fill_(pos_idx)
                    if cg_warmup < 2:
                        _cg_decode_once()
                        cg_warmup += 1
                    elif cg_graph is None:
                        torch.cuda.synchronize()
                        cg_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg_graph):
                            _cg_decode_once()
                        cg_graph.replay()
                        cg_warmup += 1
                    else:
                        cg_graph.replay()
                    step_logits = g_logits
                else:
                    attn_mask = torch.cat([attn_mask, torch.ones((len(active_orig), 1), device=dev, dtype=attn_mask.dtype)], dim=1)
                    step_pos_3d = last_pos.unsqueeze(0).expand(3, -1, -1).contiguous()
                    step_cache_pos = torch.tensor([pos_idx], device=dev, dtype=torch.long)
                    use_mask = attn_mask if has_pad else None
                    out = model(
                        input_ids=next_tok.unsqueeze(1),
                        attention_mask=use_mask,
                        position_ids=step_pos_3d,
                        cache_position=step_cache_pos,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    cache = out.past_key_values
                    step_logits = out.logits[:, -1, :]
                    del out

                if not torch.isfinite(step_logits).all():
                    bad_mask = ~torch.isfinite(step_logits).all(dim=-1)
                    for loc_i in torch.nonzero(bad_mask, as_tuple=False).flatten().tolist():
                        oi = active_orig[loc_i]
                        done[oi] = True
                        trunc[oi] = True
                        reasons[oi] = "nonfinite_logits"
                    step_logits = torch.nan_to_num(step_logits, nan=0.0, posinf=0.0, neginf=0.0)
                next_tok = _sample_next(step_logits, do_sample, temperature, top_p, top_k, gen)

            _ACTIVE_FD_CTX = None
            if cg_graph is not None:
                del cg_graph
            if scache is not None:
                del scache
            if cache is not None:
                del cache
            torch.cuda.empty_cache()
        except (torch.cuda.OutOfMemoryError, _NonFiniteBatchError) as e:
            _ACTIVE_FD_CTX = None
            print(f"    [{type(e).__name__}] halving chunk bs={len(ps)} -> {len(ps)//2} ({e})", flush=True)
            if cg_graph is not None:
                del cg_graph
            if scache is not None:
                del scache
            if cache is not None:
                del cache
            gc.collect()
            torch.cuda.empty_cache()
            if len(ps) == 1:
                raise
            mid = len(ps) // 2
            p1 = pref_ids[:mid] if pref_ids is not None else None
            p2 = pref_ids[mid:] if pref_ids is not None else None
            t1, tr1, n1, r1, ids1 = run_chunk(ps[:mid], p1, chunk_seed)
            t2, tr2, n2, r2, ids2 = run_chunk(ps[mid:], p2, chunk_seed + 100003)
            return t1 + t2, tr1 + tr2, n1 + n2, r1 + r2, ids1 + ids2

        texts = [tok.decode(toks, skip_special_tokens=True) for toks in out_tokens]
        ntoks = [len(toks) for toks in out_tokens]
        return texts, trunc, ntoks, reasons, out_tokens

    # Sort by exact token length before token-budgeted chunking
    if prefix_token_ids is not None:
        gpu_vram = torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else 0
        eff_prefill_budget = 280000 if gpu_vram >= 120 * (1024 ** 3) else 150000
    else:
        eff_prefill_budget = max_prefill_tokens
    raw_lens = [
        len(tok(p, add_special_tokens=False).input_ids) + (len(prefix_token_ids[i]) if prefix_token_ids is not None else 0)
        for i, p in enumerate(prompts)
    ]
    perm = sorted(range(len(prompts)), key=lambda i: raw_lens[i])
    s_prompts = [prompts[i] for i in perm]
    s_pref = [prefix_token_ids[i] for i in perm] if prefix_token_ids is not None else None
    seq_lens = [raw_lens[i] for i in perm]

    chunks: list[tuple[int, int]] = []
    i0 = 0
    while i0 < len(s_prompts):
        i1 = i0 + 1
        lo_l = hi_l = seq_lens[i0]
        while i1 < len(s_prompts) and (i1 - i0) < bs:
            nl = seq_lens[i1]
            new_hi = max(hi_l, nl)
            new_lo = min(lo_l, nl)
            if (i1 - i0 + 1) * new_hi > eff_prefill_budget:
                break
            if prefix_token_ids is None and (new_hi - new_lo) > 1024 and new_hi > 1024:
                break
            hi_l, lo_l = new_hi, new_lo
            i1 += 1
        chunks.append((i0, i1))
        i0 = i1
    print(f"  [chunk plan] {len(s_prompts)} prompts -> {len(chunks)} token-sorted chunks (budget={eff_prefill_budget}): "
          f"{[(b-a, max(seq_lens[a:b])) for a, b in chunks]}", flush=True)

    s_t, s_tr, s_n, s_r, s_ids = [], [], [], [], []
    t_gen0 = time.time()
    for ci, (i0, i1) in enumerate(chunks):
        p_sl = s_pref[i0:i1] if s_pref is not None else None
        t, tr, n, r, oids = run_chunk(s_prompts[i0:i1], p_sl, seed + i0 * 997)
        s_t.extend(t)
        s_tr.extend(tr)
        s_n.extend(n)
        s_r.extend(r)
        s_ids.extend(oids)
        n_ho = sum(1 for x in s_r if x == "handoff")
        print(f"  [gen progress] chunk {ci+1}/{len(chunks)} -> {len(s_t)}/{len(s_prompts)} done in {time.time()-t_gen0:.1f}s (mean_tok={sum(s_n)/len(s_n):.0f}, trunc={sum(s_tr)}, handoff={n_ho})", flush=True)

    # Restore exact caller order
    n_tot = len(prompts)
    all_t, all_tr, all_n, all_r, all_ids = [""] * n_tot, [False] * n_tot, [0] * n_tot, ["eos"] * n_tot, [[]] * n_tot
    for pos, orig_i in enumerate(perm):
        all_t[orig_i], all_tr[orig_i], all_n[orig_i], all_r[orig_i], all_ids[orig_i] = s_t[pos], s_tr[pos], s_n[pos], s_r[pos], s_ids[pos]
    if return_token_ids:
        return all_t, all_tr, all_n, all_r, all_ids
    if return_stop_reasons:
        return all_t, all_tr, all_n, all_r
    return all_t, all_tr, all_n


@torch.no_grad()
def verify_loop_off_parity(model, tok, prompts: list[str], max_new: int = 32) -> dict:
    """Verify exact token-for-token parity between our CUDAGraph compact decoder and standard HF model.generate (greedy)."""
    tok.padding_side = "left"
    stops = stop_ids_9b(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stops)
    dev = next(model.parameters()).device

    t_fast, _, _ = generate_batch_compact(model, tok, prompts, max_new_tokens=max_new, bs=len(prompts), do_sample=False)
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops, pad_token_id=pad_id)
    t_hf = []
    for row in o[:, enc.input_ids.shape[1]:].tolist():
        cut = next((j for j, x in enumerate(row) if x in stops), len(row))
        t_hf.append(tok.decode(row[:cut], skip_special_tokens=True))
    exact = sum(a == b for a, b in zip(t_fast, t_hf))
    return {"prompts": len(prompts), "exact_matches": exact, "parity": exact == len(prompts)}
