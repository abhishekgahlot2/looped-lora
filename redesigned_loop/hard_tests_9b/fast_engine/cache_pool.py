"""Paged KV pool and per-slot GDN state pool for Qwen3.5-9B and Qwen3.8-27B, including the loop and multi-depth readout
layouts. The sizing and allocation helpers are pure Python and NumPy."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    F = None      # type: ignore

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None      # type: ignore
    _HAS_TRITON = False

try:
    from .scheduler import (
        DEFAULT_BUCKETS,
        DEFAULT_PAGE_SIZE,
        DualTailLayout,
        ModelCacheSpec,
        PageAllocator,
        build_bucket_list,
        choose_bucket,
        compute_pool_sizing,
    )
except ImportError:
    from scheduler import (
        DEFAULT_BUCKETS,
        DEFAULT_PAGE_SIZE,
        DualTailLayout,
        ModelCacheSpec,
        PageAllocator,
        build_bucket_list,
        choose_bucket,
        compute_pool_sizing,
    )


def _detect_available_host_ram_bytes() -> int:
    """Detect available host RAM, respecting Linux cgroup v2/v1 container limits."""
    avail = None
    # 1. Linux /proc/meminfo MemAvailable
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass

    # 2. Linux cgroup v2 / v1 container memory cap (prevents mistaking 2TB host for 100GB container)
    for lim_path, cur_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            raw_max = open(lim_path, "r", encoding="utf-8").read().strip()
            if raw_max.isdigit():
                c_max = int(raw_max)
                if 0 < c_max < (1 << 50):  # ignore sentinel "unlimited" ~2^63
                    c_cur = int(open(cur_path, "r", encoding="utf-8").read().strip())
                    c_avail = max(0, c_max - c_cur)
                    avail = c_avail if avail is None else min(avail, c_avail)
                    break
        except (OSError, ValueError):
            pass

    if avail is not None and avail > 0:
        return int(avail)

    # 3. POSIX sysconf fallback (macOS / generic Unix)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages * psize)
    except (OSError, ValueError, AttributeError):
        pass

    return 64 * (1024 ** 3)


# ---------------------------------------------------------------------------
# CUDA-Graph-safe Triton int64 GDN state gather/scatter (with PyTorch fallback)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _pool_gather_2d_kernel(
        Pool,
        Out,
        SlotIds,
        stride_p_s,
        stride_o_b,
        row_elems,
        POOL_ROWS: tl.constexpr,
        DUMMY_SLOT: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        b = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < (ZERO64 + row_elems)

        s = tl.load(SlotIds + b).to(tl.int64)
        out_ptrs = Out + b * (ZERO64 + stride_o_b) + offs
        if s < 0 or s >= POOL_ROWS or s == DUMMY_SLOT:
            tl.store(out_ptrs, tl.zeros((BLOCK_E,), dtype=Out.dtype.element_ty), mask=mask)
            return
        pool_ptrs = Pool + s * (ZERO64 + stride_p_s) + offs
        vals = tl.load(pool_ptrs, mask=mask, other=0.0)
        tl.store(out_ptrs, vals, mask=mask)

    @triton.jit
    def _pool_scatter_2d_kernel(
        Src,
        Pool,
        SlotIds,
        stride_src_b,
        stride_p_s,
        row_elems,
        POOL_ROWS: tl.constexpr,
        DUMMY_SLOT: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        b = tl.program_id(0).to(tl.int64)
        s = tl.load(SlotIds + b).to(tl.int64)
        if s < 0 or s >= POOL_ROWS or s == DUMMY_SLOT:
            # Dummy/padding slot: pure no-op -> zero HBM traffic & zero write races
            return
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < (ZERO64 + row_elems)
        src_ptrs = Src + b * (ZERO64 + stride_src_b) + offs
        pool_ptrs = Pool + s * (ZERO64 + stride_p_s) + offs
        vals = tl.load(src_ptrs, mask=mask)
        tl.store(pool_ptrs, vals, mask=mask)


def pool_gather_rows(
    pool: Any,
    slot_ids_i32: Any,
    slot_ids_i64: Any,
    out_buf: Any,
    max_slots: int,
    dummy_slot: int | None = None,
) -> Any:
    """Gather rows `pool[slot_ids]` into pre-allocated contiguous `out_buf` (zeroing dummy slots)."""
    B = out_buf.shape[0]
    row_elems = out_buf.numel() // B
    d_slot = int(max_slots if dummy_slot is None else dummy_slot)
    pool_rows = int(pool.shape[0])
    if _HAS_TRITON and pool.is_cuda:
        p2 = pool.view(pool_rows, row_elems)
        o2 = out_buf.view(B, row_elems)
        BLOCK_E = 1024
        grid = (B, (row_elems + BLOCK_E - 1) // BLOCK_E)
        _pool_gather_2d_kernel[grid](
            p2, o2, slot_ids_i32,
            p2.stride(0), o2.stride(0), row_elems,
            POOL_ROWS=pool_rows, DUMMY_SLOT=d_slot, BLOCK_E=BLOCK_E,
            num_warps=4,
        )
        return out_buf
    torch.index_select(pool, 0, slot_ids_i64, out=out_buf)
    return out_buf


def pool_scatter_rows(
    src: Any,
    pool: Any,
    slot_ids_i32: Any,
    slot_ids_i64: Any,
    active_mask_b: Any,
    max_slots: int,
    dummy_slot: int | None = None,
) -> None:
    """Scatter `src` rows back into `pool[slot_ids]`, strictly ignoring dummy slots."""
    B = src.shape[0]
    row_elems = src.numel() // B
    d_slot = int(max_slots if dummy_slot is None else dummy_slot)
    pool_rows = int(pool.shape[0])
    if _HAS_TRITON and pool.is_cuda:
        s2 = src.contiguous().view(B, row_elems)
        p2 = pool.view(pool_rows, row_elems)
        BLOCK_E = 1024
        grid = (B, (row_elems + BLOCK_E - 1) // BLOCK_E)
        _pool_scatter_2d_kernel[grid](
            s2, p2, slot_ids_i32,
            s2.stride(0), p2.stride(0), row_elems,
            POOL_ROWS=pool_rows, DUMMY_SLOT=d_slot, BLOCK_E=BLOCK_E,
            num_warps=4,
        )
        return
    # Pure PyTorch fallback: zero out dummy rows so dummy_slot stays 0.0 forever
    m_shape = (B,) + (1,) * (src.ndim - 1)
    masked_src = src * active_mask_b.view(m_shape).to(src.dtype)
    pool.index_copy_(0, slot_ids_i64, masked_src)


# ---------------------------------------------------------------------------
# Pure PyTorch fallback paged KV ops (used only if Triton or CUDA unavailable)
# ---------------------------------------------------------------------------

def fallback_paged_kv_scatter_decode(
    k_new: Any,
    v_new: Any,
    k_pool: Any,
    v_pool: Any,
    slot_ids: Any,
    block_table: Any,
    write_pos: Any,
    page_size: int = DEFAULT_PAGE_SIZE,
    dummy_slot: int = -1,
) -> None:
    k_in = k_new.squeeze(2) if k_new.ndim == 4 else k_new
    v_in = v_new.squeeze(2) if v_new.ndim == 4 else v_new
    B = k_in.shape[0]
    s_list = slot_ids.tolist()
    p_list = write_pos.tolist()
    for b in range(B):
        s = int(s_list[b])
        pos = int(p_list[b])
        if s == dummy_slot or s < 0 or pos < 0:
            continue
        pg_idx = pos // page_size
        pg_off = pos % page_size
        phys = int(block_table[s, pg_idx].item())
        if phys < 0:
            continue
        k_pool[phys, :, pg_off, :].copy_(k_in[b])
        v_pool[phys, :, pg_off, :].copy_(v_in[b])


def fallback_paged_kv_scatter_prefill(
    k_pref: Any,
    v_pref: Any,
    k_pool: Any,
    v_pool: Any,
    slot_ids: Any,
    block_table: Any,
    start_pos: Any,
    seq_lens: Any,
    left_pads: Any,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> None:
    B = k_pref.shape[0]
    for b in range(B):
        s = int(slot_ids[b].item())
        st = int(start_pos[b].item())
        n_tok = int(seq_lens[b].item())
        lp = int(left_pads[b].item())
        if s < 0 or n_tok <= 0:
            continue
        written = 0
        while written < n_tok:
            logical = st + written
            pg_idx = logical // page_size
            pg_off = logical % page_size
            chunk = min(page_size - pg_off, n_tok - written)
            phys = int(block_table[s, pg_idx].item())
            k_pool[phys, :, pg_off : pg_off + chunk, :].copy_(k_pref[b, :, lp + written : lp + written + chunk, :])
            v_pool[phys, :, pg_off : pg_off + chunk, :].copy_(v_pref[b, :, lp + written : lp + written + chunk, :])
            written += chunk


def fallback_paged_flash_decode(
    q: Any,
    k_pool: Any,
    v_pool: Any,
    slot_ids: Any,
    block_table: Any,
    seq_lens: Any,
    scale: float,
    mid_o: Any,
    mid_lse: Any,
    num_splits: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    dummy_slot: int = -1,
) -> Any:
    """Exact reference PyTorch GQA paged decode attention returning [B_pad, 1, H_q, D]."""
    B, H_q, _, D = q.shape
    H_kv = k_pool.shape[1]
    out = torch.zeros((B, 1, H_q, D), dtype=q.dtype, device=q.device)
    s_list = slot_ids.tolist()
    l_list = seq_lens.tolist()
    for b in range(B):
        s = int(s_list[b])
        seq_len = int(l_list[b])
        if s == dummy_slot or s < 0 or seq_len <= 0:
            continue
        n_pages = (seq_len + page_size - 1) // page_size
        pages = block_table[s, :n_pages].long()
        k_seq = k_pool.index_select(0, pages).permute(1, 0, 2, 3).reshape(1, H_kv, n_pages * page_size, D)[:, :, :seq_len, :]
        v_seq = v_pool.index_select(0, pages).permute(1, 0, 2, 3).reshape(1, H_kv, n_pages * page_size, D)[:, :, :seq_len, :]
        y = F.scaled_dot_product_attention(q[b : b + 1], k_seq, v_seq, attn_mask=None, scale=scale, enable_gqa=True)
        out[b : b + 1] = y.transpose(1, 2)
    return out


def fallback_paged_kv_scatter_verify(
    k_new: Any,
    v_new: Any,
    k_pool: Any,
    v_pool: Any,
    slot_ids: Any,
    block_table: Any,
    write_pos: Any,
    page_size: int = DEFAULT_PAGE_SIZE,
    dummy_slot: int = -1,
) -> None:
    """Pure PyTorch fallback scattering K verified KV tokens [B, H_kv, K, D] into paged pool."""
    k4 = k_new.unsqueeze(2) if k_new.ndim == 3 else k_new
    v4 = v_new.unsqueeze(2) if v_new.ndim == 3 else v_new
    B, _H_kv, K, _D = k4.shape
    max_rows, max_pages = block_table.shape
    num_pages = k_pool.shape[0]
    s_list = slot_ids.tolist()
    p_list = write_pos.tolist()
    for b in range(B):
        s = int(s_list[b])
        pos0 = int(p_list[b])
        if s == dummy_slot or s < 0 or s >= max_rows or pos0 < 0:
            continue
        for j in range(K):
            pos = pos0 + j
            pg_idx = pos // page_size
            pg_off = pos % page_size
            if pg_idx >= max_pages:
                continue
            phys = int(block_table[s, pg_idx].item())
            if phys < 0 or phys >= num_pages:
                continue
            k_pool[phys, :, pg_off, :].copy_(k4[b, :, j, :])
            v_pool[phys, :, pg_off, :].copy_(v4[b, :, j, :])


def fallback_paged_flash_verify(
    q: Any,
    k_pool: Any,
    v_pool: Any,
    slot_ids: Any,
    block_table: Any,
    base_seq_lens: Any,
    scale: float,
    mid_o: Any,
    mid_lse: Any,
    num_splits: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    dummy_slot: int = -1,
) -> Any:
    """Pure PyTorch causal multi-query paged GQA verify attention returning [B, K, H_q, D]."""
    B, H_q, K, D = q.shape
    H_kv = k_pool.shape[1]
    out = torch.zeros((B, K, H_q, D), dtype=q.dtype, device=q.device)
    max_rows, max_pages = block_table.shape
    num_pages = k_pool.shape[0]
    s_list = slot_ids.tolist()
    b_list = base_seq_lens.tolist()
    dev = q.device
    for b in range(B):
        s = int(s_list[b])
        base_len = int(b_list[b])
        if s == dummy_slot or s < 0 or s >= max_rows or base_len < 0:
            continue
        tot_len = min(base_len + K, max_pages * page_size)
        if tot_len <= 0:
            continue
        n_pages = (tot_len + page_size - 1) // page_size
        pages = block_table[s, :n_pages].long()
        if bool((pages < 0).any()) or bool((pages >= num_pages).any()):
            continue
        k_seq = k_pool.index_select(0, pages).permute(1, 0, 2, 3).reshape(1, H_kv, n_pages * page_size, D)[:, :, :tot_len, :]
        v_seq = v_pool.index_select(0, pages).permute(1, 0, 2, 3).reshape(1, H_kv, n_pages * page_size, D)[:, :, :tot_len, :]
        q_pos = torch.arange(base_len, base_len + K, device=dev).unsqueeze(1)
        k_pos = torch.arange(tot_len, device=dev).unsqueeze(0)
        causal = k_pos <= q_pos  # [K, tot_len]
        y = F.scaled_dot_product_attention(
            q[b : b + 1], k_seq, v_seq, attn_mask=causal.unsqueeze(0).unsqueeze(0), scale=scale, enable_gqa=True
        )
        out[b : b + 1] = y.transpose(1, 2)
    return out


def fallback_slot_indexed_causal_conv1d_verify(
    x: Any,
    conv_pool: Any,
    slot_ids: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = "silu",
    dummy_slot: int = -1,
) -> Any:
    """Pure PyTorch fallback for K-step in-place slot-indexed causal conv1d verify -> [B, C, K]."""
    w2 = weight.squeeze(1) if (weight.ndim == 3 and weight.shape[1] == 1) else weight
    B, C, K_steps = x.shape
    max_rows, _C_pool, d_conv = conv_pool.shape
    y = torch.zeros((B, C, K_steps), dtype=x.dtype, device=x.device)
    if B == 0 or K_steps == 0:
        return y
    slot_l = slot_ids.to(torch.long)
    valid = (slot_l != dummy_slot) & (slot_l >= 0) & (slot_l < max_rows)
    if not bool(valid.any()):
        return y
    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]
    prev = conv_pool[s_act]  # [N, C, d_conv]
    x_act = x[b_idx].to(conv_pool.dtype)  # [N, C, K_steps]
    full = torch.cat([prev[:, :, 1:], x_act], dim=-1)  # [N, C, d_conv - 1 + K_steps]
    conv_pool[s_act] = full[:, :, -d_conv:]
    w_f = w2.float().unsqueeze(0).unsqueeze(2)  # [1, C, 1, d_conv]
    # Unfold sliding windows of width d_conv along dim=-1 -> [N, C, K_steps, d_conv]
    win = full.float().unfold(dimension=-1, size=d_conv, step=1)
    acc = (win * w_f).sum(dim=-1)
    if bias is not None:
        acc = acc + bias.float().view(1, C, 1)
    if activation in ("silu", "swish"):
        acc = F.silu(acc)
    y[b_idx] = acc.to(x.dtype)
    return y


def fallback_slot_indexed_causal_conv1d_rollback(
    x_saved: Any,
    conv_pool: Any,
    conv_snap: Any,
    slot_ids: Any,
    accept_lens: Any,
    K_total: int,
    dummy_slot: int = -1,
) -> None:
    """Pure PyTorch fallback for O(1) bit-exact conv1d rollback from pre-verify snapshot."""
    B, _C, _K_buf = x_saved.shape
    max_rows, _Cp, d_conv = conv_pool.shape
    s_list = slot_ids.tolist()
    a_list = accept_lens.tolist()
    for b in range(B):
        s = int(s_list[b])
        acc = int(a_list[b])
        if s == dummy_slot or s < 0 or s >= max_rows or acc >= K_total:
            continue
        if acc <= 0:
            conv_pool[s].copy_(conv_snap[b])
        elif acc >= d_conv:
            conv_pool[s].copy_(x_saved[b, :, acc - d_conv : acc].to(conv_pool.dtype))
        else:
            comb = torch.cat([conv_snap[b, :, acc:], x_saved[b, :, :acc].to(conv_pool.dtype)], dim=-1)
            conv_pool[s].copy_(comb)


def fallback_slot_indexed_gdn_verify(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    rec_pool: Any,
    slot_ids: Any,
    use_qk_l2norm_in_kernel: bool = True,
    dummy_slot: int = -1,
    scale: float | None = None,
    l2norm_eps: float = 1e-6,
) -> Any:
    """Pure PyTorch fallback for K-step in-place slot-indexed FP32 GDN verify -> [B, K, H_v, D_v]."""
    B, K_steps, H_k, D_k = q.shape
    H_v, D_v = v.shape[2], v.shape[3]
    max_rows = rec_pool.shape[0]
    sc = (1.0 / math.sqrt(D_k)) if scale is None else float(scale)
    out = torch.zeros((B, K_steps, H_v, D_v), dtype=q.dtype, device=q.device)
    if B == 0 or K_steps == 0:
        return out
    slot_l = slot_ids.to(torch.long)
    valid = (slot_l != dummy_slot) & (slot_l >= 0) & (slot_l < max_rows)
    if not bool(valid.any()):
        return out
    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]

    q_a = q[b_idx].float()
    k_a = k[b_idx].float()
    G_qk = H_v // H_k
    if G_qk > 1:
        q_a = q_a.repeat_interleave(G_qk, dim=2)
        k_a = k_a.repeat_interleave(G_qk, dim=2)
    if use_qk_l2norm_in_kernel:
        q_a = q_a * torch.rsqrt((q_a * q_a).sum(dim=-1, keepdim=True) + l2norm_eps)
        k_a = k_a * torch.rsqrt((k_a * k_a).sum(dim=-1, keepdim=True) + l2norm_eps)
    v_a = v[b_idx].float()
    g_a = g[b_idx].float()
    beta_a = beta[b_idx].float()

    S = rec_pool[s_act].float()
    outs = []
    for t in range(K_steps):
        S = S * torch.exp(g_a[:, t]).unsqueeze(-1).unsqueeze(-1)
        kt = k_a[:, t]
        v_pred = (S * kt.unsqueeze(-1)).sum(dim=-2)
        delta = (v_a[:, t] - v_pred) * beta_a[:, t].unsqueeze(-1)
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        o_t = (S * (q_a[:, t] * sc).unsqueeze(-1)).sum(dim=-2)
        outs.append(o_t)
    rec_pool[s_act] = S.to(rec_pool.dtype)
    out[b_idx] = torch.stack(outs, dim=1).to(q.dtype)
    return out


def fallback_slot_indexed_gdn_rollback_replay(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    rec_pool: Any,
    rec_snap: Any,
    slot_ids: Any,
    accept_lens: Any,
    K_total: int,
    use_qk_l2norm_in_kernel: bool = True,
    dummy_slot: int = -1,
    scale: float | None = None,
    l2norm_eps: float = 1e-6,
) -> None:
    """Pure PyTorch fallback for bit-exact FP32 GDN rollback replay from pre-verify snapshot."""
    B, _K_buf, H_k, _D_k = k.shape
    H_v = v.shape[2]
    G_qk = H_v // H_k
    max_rows = rec_pool.shape[0]
    s_list = slot_ids.tolist()
    a_list = accept_lens.tolist()
    for b in range(B):
        s = int(s_list[b])
        acc = int(a_list[b])
        if s == dummy_slot or s < 0 or s >= max_rows or acc >= K_total:
            continue
        S = rec_snap[b].float().clone()
        for t in range(max(0, acc)):
            kt = k[b, t].float()
            if G_qk > 1:
                kt = kt.repeat_interleave(G_qk, dim=0)
            if use_qk_l2norm_in_kernel:
                kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + l2norm_eps)
            vt = v[b, t].float()
            gt = g[b, t].float()
            bt = beta[b, t].float()
            S = S * torch.exp(gt).unsqueeze(-1).unsqueeze(-1)
            v_pred = (S * kt.unsqueeze(-1)).sum(dim=-2)
            delta = (vt - v_pred) * bt.unsqueeze(-1)
            S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        rec_pool[s].copy_(S.to(rec_pool.dtype))


# ---------------------------------------------------------------------------
# Host-RAM Swap-Out / Swap-In State Container (Zero Recomputation Preemption)
# ---------------------------------------------------------------------------

@dataclass
class SwappedSlotState:
    """Host CPU snapshot of one preempted sequence's exact KV pages + GDN conv/FP32 recurrent states."""

    k_pages: list[Any] = field(default_factory=list)
    v_pages: list[Any] = field(default_factory=list)
    conv_states: list[Any] = field(default_factory=list)
    rec_states: list[Any] = field(default_factory=list)
    cur_kv_len: int = 0
    pending_token: int | None = None
    num_pages: int = 0
    host_bytes: int = 0

    def clear(self) -> None:
        self.k_pages.clear()
        self.v_pages.clear()
        self.conv_states.clear()
        self.rec_states.clear()
        self.cur_kv_len = 0
        self.pending_token = None
        self.num_pages = 0
        self.host_bytes = 0


# ---------------------------------------------------------------------------
# GPU Hybrid Cache Pool (Paged KV + Per-Slot GDN State Pool)
# ---------------------------------------------------------------------------

class HybridCachePool:
    """Pre-allocated GPU Paged-KV pool + Per-Slot Hybrid GDN state pool for any Qwen3.5 model."""

    def __init__(
        self,
        spec: ModelCacheSpec,
        device: Any,
        kv_dtype: Any = None,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_slots: int | None = None,
        kv_mem_fraction: float = 0.78,
        override_num_pages: int | None = None,
        kv_scatter_decode_fn: Callable | None = None,
        kv_scatter_prefill_fn: Callable | None = None,
        kv_scatter_verify_fn: Callable | None = None,
        use_fused_gdn: bool = True,
        batched_dual_tail: bool = True,
        max_swap_host_bytes: int | None = None,
        reserve_extra_bytes: int = 0,
    ):
        assert torch is not None, "HybridCachePool requires PyTorch"
        self.spec = spec
        self.device = torch.device(device)
        self.kv_dtype = kv_dtype if kv_dtype is not None else torch.bfloat16
        self.rec_dtype = torch.float32 if spec.recurrent_dtype_bytes == 4 else self.kv_dtype
        self.page_size = int(page_size)
        self.max_pages_per_seq = spec.max_pages_per_seq(self.page_size)
        self.use_fused_gdn = bool(use_fused_gdn)
        self.dual_tail: DualTailLayout | None = spec.dual_tail
        self.is_batched_dual_tail = bool(batched_dual_tail and self.dual_tail is not None)

        self.kv_scatter_decode_fn = kv_scatter_decode_fn or fallback_paged_kv_scatter_decode
        self.kv_scatter_prefill_fn = kv_scatter_prefill_fn or fallback_paged_kv_scatter_prefill
        self.kv_scatter_verify_fn = kv_scatter_verify_fn or fallback_paged_kv_scatter_verify

        # Host-RAM swap cap (at most 40 GB of pageable CPU RAM, for 100 GB containers)
        avail_host_ram = _detect_available_host_ram_bytes()
        if max_swap_host_bytes is None:
            self.max_swap_host_bytes = min(int(0.45 * avail_host_ram), 40 * (1024 ** 3))
        else:
            self.max_swap_host_bytes = max(0, int(max_swap_host_bytes))
        self.swap_host_bytes_used: int = 0
        self.swap_host_bytes_peak: int = 0

        if self.device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            eff_free_bytes = max(int(0.25 * free_bytes), int(free_bytes) - max(0, int(reserve_extra_bytes)))
        else:
            # Sensible default for CPU tests
            free_bytes, total_bytes = 4 * (1024 ** 3), 8 * (1024 ** 3)
            eff_free_bytes = free_bytes
            if max_slots is None:
                max_slots = 8
            if override_num_pages is None:
                override_num_pages = 64

        self.sizing = compute_pool_sizing(
            spec=spec,
            free_vram_bytes=eff_free_bytes,
            page_size=self.page_size,
            kv_vram_fraction=kv_mem_fraction,
            max_slots=max_slots,
            override_num_pages=override_num_pages,
            use_fused_gdn=self.use_fused_gdn,
        )
        self.max_slots = int(self.sizing["max_slots"])
        # Universal dummy slot for both trunk (`[max_slots + 1]`) and collapsed 2B tail (`[2*max_slots + 1]`)
        # Companion d2 slot for logical slot `s` is `s + tail2_offset` (`max_slots + 1 .. 2*max_slots`).
        self.dummy_slot = self.max_slots
        self.tail2_offset = self.max_slots + 1
        self.num_pages = int(self.sizing["num_pages"])
        self.total_vram_bytes = int(total_bytes)
        self.free_vram_at_init = int(free_bytes)

        self.allocator = PageAllocator(
            num_pages=self.num_pages,
            max_slots=self.max_slots,
            max_pages_per_seq=self.max_pages_per_seq,
            page_size=self.page_size,
        )

        # Build FullAttn & GDN pool mappings (collapsing paired dual-tail layers when is_batched_dual_tail=True)
        self.attn_layer_to_slot: dict[int, int] = {}
        self.attn_slot_is_paired: list[bool] = []
        self.attn_layer_is_tail2: set[int] = set()
        self.gdn_layer_to_slot: dict[int, int] = {}
        self.gdn_slot_is_paired: list[bool] = []
        self.gdn_layer_is_tail2: set[int] = set()

        if self.is_batched_dual_tail and self.dual_tail is not None:
            attn_pair_map = {l1: l2 for l1, l2 in self.dual_tail.attn_pairs}
            attn_l2_set = {l2 for _, l2 in self.dual_tail.attn_pairs}
            for lid in spec.attn_layer_ids:
                if lid in attn_l2_set:
                    continue
                idx = len(self.attn_slot_is_paired)
                self.attn_layer_to_slot[lid] = idx
                if lid in attn_pair_map:
                    lid2 = attn_pair_map[lid]
                    self.attn_layer_to_slot[lid2] = idx
                    self.attn_layer_is_tail2.add(lid2)
                    self.attn_slot_is_paired.append(True)
                else:
                    self.attn_slot_is_paired.append(False)

            gdn_pair_map = {g1: g2 for g1, g2 in self.dual_tail.gdn_pairs}
            gdn_g2_set = {g2 for _, g2 in self.dual_tail.gdn_pairs}
            for gid in spec.gdn_layer_ids:
                if gid in gdn_g2_set:
                    continue
                idx = len(self.gdn_slot_is_paired)
                self.gdn_layer_to_slot[gid] = idx
                if gid in gdn_pair_map:
                    gid2 = gdn_pair_map[gid]
                    self.gdn_layer_to_slot[gid2] = idx
                    self.gdn_layer_is_tail2.add(gid2)
                    self.gdn_slot_is_paired.append(True)
                else:
                    self.gdn_slot_is_paired.append(False)
        else:
            for idx, lid in enumerate(spec.attn_layer_ids):
                self.attn_layer_to_slot[lid] = idx
                self.attn_slot_is_paired.append(False)
            for idx, gid in enumerate(spec.gdn_layer_ids):
                self.gdn_layer_to_slot[gid] = idx
                self.gdn_slot_is_paired.append(False)

        # Global Paged KV Pool (paired dual-tail slots collapse 2x[num_pages] -> 1x[2*num_pages], exact same bytes)
        H_kv = spec.num_key_value_heads
        D = spec.head_dim
        self.k_pools: list[Any] = [
            torch.empty(
                (self.num_pages * (2 if paired else 1), H_kv, self.page_size, D),
                dtype=self.kv_dtype,
                device=self.device,
            )
            for paired in self.attn_slot_is_paired
        ]
        self.v_pools: list[Any] = [
            torch.empty(
                (self.num_pages * (2 if paired else 1), H_kv, self.page_size, D),
                dtype=self.kv_dtype,
                device=self.device,
            )
            for paired in self.attn_slot_is_paired
        ]

        # Global Per-Slot GDN State Pool: [max_slots + 1] trunk, [2 * max_slots + 1] paired tail
        # Slot `dummy_slot = max_slots` is permanently zero-initialized and never mutated in both
        self.conv_pools: list[Any] = [
            torch.zeros(
                ((2 * self.max_slots + 1) if paired else (self.max_slots + 1), spec.gdn_conv_dim, spec.gdn_conv_kernel_size),
                dtype=self.kv_dtype,
                device=self.device,
            )
            for paired in self.gdn_slot_is_paired
        ]
        self.recurrent_pools: list[Any] = [
            torch.zeros(
                ((2 * self.max_slots + 1) if paired else (self.max_slots + 1), spec.gdn_num_v_heads, spec.gdn_head_k_dim, spec.gdn_head_v_dim),
                dtype=self.rec_dtype,
                device=self.device,
            )
            for paired in self.gdn_slot_is_paired
        ]

        # Shared GDN decode workspace is only allocated for non-fused fallback (`use_fused_gdn=False`)
        if self.use_fused_gdn:
            self.work_conv_full = None
            self.work_rec_full = None
        else:
            w_rows = (2 * self.max_slots) if self.is_batched_dual_tail else self.max_slots
            self.work_conv_full = torch.zeros(
                (w_rows, spec.gdn_conv_dim, spec.gdn_conv_kernel_size),
                dtype=self.kv_dtype,
                device=self.device,
            )
            self.work_rec_full = torch.zeros(
                (w_rows, spec.gdn_num_v_heads, spec.gdn_head_k_dim, spec.gdn_head_v_dim),
                dtype=self.rec_dtype,
                device=self.device,
            )

        # GPU-side authoritative block_table & seq_lens
        # When is_batched_dual_tail: [2*max_slots + 1, max_pages], row max_slots stays -1 forever
        bt_rows = (2 * self.max_slots + 1) if self.is_batched_dual_tail else (self.max_slots + 1)
        self.block_table = torch.full((bt_rows, self.max_pages_per_seq), -1, dtype=torch.int32, device=self.device)
        self.seq_lens = torch.zeros((bt_rows,), dtype=torch.int32, device=self.device)

        # Lazy verify rollback / snapshot scratch (zero VRAM allocated unless spec_mode != "off")
        self._verify_scratch_ready = False
        self.verify_max_snap_batch: int = self.max_slots
        self.verify_max_token_rows: int = 512
        self._conv_snaps: list[Any] = []
        self._rec_snaps: list[Any] = []
        self._verify_x_flat: list[Any] = []
        self._verify_k_flat: list[Any] = []
        self._verify_v_flat: list[Any] = []
        self._verify_g_flat: list[Any] = []
        self._verify_beta_flat: list[Any] = []
        self._verify_mid_o_flat: Any = None
        self._verify_mid_lse_flat: Any = None
        self._conv_rollback_fn: Callable = fallback_slot_indexed_causal_conv1d_rollback
        self._gdn_rollback_fn: Callable = fallback_slot_indexed_gdn_rollback_replay

    @property
    def kv_mem_gb(self) -> float:
        return self.sizing["kv_pool_bytes"] / (1024 ** 3)

    @property
    def gdn_mem_gb(self) -> float:
        return (self.sizing["gdn_pool_bytes"] + self.sizing["work_gdn_bytes"]) / (1024 ** 3)

    @property
    def gdn_num_k_heads(self) -> int:
        rem = self.spec.gdn_conv_dim - self.spec.gdn_num_v_heads * self.spec.gdn_head_v_dim
        if rem > 0 and rem % (2 * self.spec.gdn_head_k_dim) == 0:
            return rem // (2 * self.spec.gdn_head_k_dim)
        return self.spec.gdn_num_v_heads

    def ensure_verify_scratch(
        self,
        conv_rollback_fn: Callable | None = None,
        gdn_rollback_fn: Callable | None = None,
        max_token_rows: int | None = None,
    ) -> None:
        """Lazily allocate reusable verify GDN snapshot & flat input-ring buffers (0 bytes when spec_mode=='off')."""
        if conv_rollback_fn is not None:
            self._conv_rollback_fn = conv_rollback_fn
        if gdn_rollback_fn is not None:
            self._gdn_rollback_fn = gdn_rollback_fn
        if self._verify_scratch_ready:
            return

        gb = 1024 ** 3
        spec = self.spec
        if self.device.type == "cuda":
            bytes_per_gdn = max(1, spec.bytes_per_gdn_slot())
            snap_cap_gb = 10.0 if self.free_vram_at_init >= 100 * gb else 4.2
            snap_budget = min(int(snap_cap_gb * gb), int(0.08 * self.free_vram_at_init))
            raw_max_snap = min(self.max_slots, max(8, snap_budget // bytes_per_gdn))
            # Snap verify_max_snap_batch cleanly to an exact CUDAGraph bucket so b_pad never rounds up past sb
            valid_bs = [b for b in build_bucket_list(self.max_slots, DEFAULT_BUCKETS) if b <= raw_max_snap]
            self.verify_max_snap_batch = valid_bs[-1] if valid_bs else max(1, raw_max_snap)
            if max_token_rows is not None:
                self.verify_max_token_rows = int(max_token_rows)
            elif self.free_vram_at_init >= 100 * gb:
                self.verify_max_token_rows = 1024
            elif self.free_vram_at_init >= 35 * gb:
                # Allow B=16 x K=64 = 1024 on standard 9B (amortizes 18GB weight read in tails);
                # keep 768 on batched-2B loop where paired tail doubles verify rows
                self.verify_max_token_rows = 768 if self.is_batched_dual_tail else 1024
            else:
                self.verify_max_token_rows = 512
        else:
            self.verify_max_snap_batch = self.max_slots
            self.verify_max_token_rows = max(512, self.max_slots * 64) if max_token_rows is None else int(max_token_rows)

        H_k = self.gdn_num_k_heads
        H_v = spec.gdn_num_v_heads
        D_k = spec.gdn_head_k_dim
        D_v = spec.gdn_head_v_dim
        C = spec.gdn_conv_dim
        d_conv = spec.gdn_conv_kernel_size

        self._conv_snaps = []
        self._rec_snaps = []
        self._verify_x_flat = []
        self._verify_k_flat = []
        self._verify_v_flat = []
        self._verify_g_flat = []
        self._verify_beta_flat = []

        for paired in self.gdn_slot_is_paired:
            mult = 2 if paired else 1
            sb = self.verify_max_snap_batch * mult
            rr = self.verify_max_token_rows * mult
            self._conv_snaps.append(torch.empty((sb, C, d_conv), dtype=self.kv_dtype, device=self.device))
            self._rec_snaps.append(torch.empty((sb, H_v, D_k, D_v), dtype=self.rec_dtype, device=self.device))
            self._verify_x_flat.append(torch.empty((rr, C), dtype=self.kv_dtype, device=self.device))
            self._verify_k_flat.append(torch.empty((rr, H_k, D_k), dtype=self.kv_dtype, device=self.device))
            self._verify_v_flat.append(torch.empty((rr, H_v, D_v), dtype=self.kv_dtype, device=self.device))
            self._verify_g_flat.append(torch.empty((rr, H_v), dtype=torch.float32, device=self.device))
            self._verify_beta_flat.append(torch.empty((rr, H_v), dtype=self.kv_dtype, device=self.device))

        self._verify_scratch_ready = True

    def get_verify_flash_workspace(self, b_rows: int, k_steps: int, num_splits: int) -> tuple[Any, Any]:
        """Return shared static `(mid_o, mid_lse)` views of shape `[b_rows, H_q, k_steps, num_splits, (D)]`."""
        H_q = self.spec.num_attention_heads
        D = self.spec.head_dim
        need_lse = int(b_rows) * H_q * int(k_steps) * int(num_splits)
        need_o = need_lse * D
        if self._verify_mid_o_flat is None or self._verify_mid_o_flat.numel() < need_o:
            alloc_lse = max(need_lse, 4096 * H_q * (2 if self.is_batched_dual_tail else 1))
            self._verify_mid_o_flat = torch.empty((alloc_lse * D,), dtype=torch.float32, device=self.device)
            self._verify_mid_lse_flat = torch.empty((alloc_lse,), dtype=torch.float32, device=self.device)
        mid_o = self._verify_mid_o_flat[:need_o].view(b_rows, H_q, k_steps, num_splits, D)
        mid_lse = self._verify_mid_lse_flat[:need_lse].view(b_rows, H_q, k_steps, num_splits)
        return mid_o, mid_lse

    def snapshot_gdn_for_verify(
        self,
        slot_ids_trunk_i64: Any,
        slot_ids_2b_i64: Any | None = None,
    ) -> None:
        """Snapshot pre-verify GDN conv & FP32 recurrent states for active slots (CUDAGraph-safe, 0 alloc/resize)."""
        assert self._verify_scratch_ready, "Call ensure_verify_scratch() before snapshot_gdn_for_verify()"
        b_tr = int(slot_ids_trunk_i64.shape[0])
        b_2b = int(slot_ids_2b_i64.shape[0]) if slot_ids_2b_i64 is not None else 0
        for g, paired in enumerate(self.gdn_slot_is_paired):
            if paired and slot_ids_2b_i64 is not None:
                assert b_2b <= self._conv_snaps[g].shape[0], (
                    f"GDN snap overflow on paired layer {g}: b_2b={b_2b} > cap={self._conv_snaps[g].shape[0]}"
                )
                torch.index_select(self.conv_pools[g], 0, slot_ids_2b_i64, out=self._conv_snaps[g][:b_2b])
                torch.index_select(self.recurrent_pools[g], 0, slot_ids_2b_i64, out=self._rec_snaps[g][:b_2b])
            else:
                assert b_tr <= self._conv_snaps[g].shape[0], (
                    f"GDN snap overflow on trunk layer {g}: b_tr={b_tr} > cap={self._conv_snaps[g].shape[0]}"
                )
                torch.index_select(self.conv_pools[g], 0, slot_ids_trunk_i64, out=self._conv_snaps[g][:b_tr])
                torch.index_select(self.recurrent_pools[g], 0, slot_ids_trunk_i64, out=self._rec_snaps[g][:b_tr])

    def rollback_gdn_after_verify(
        self,
        slot_ids_trunk_i32: Any,
        accept_lens_trunk_i32: Any,
        k_total: int,
        slot_ids_2b_i32: Any | None = None,
        accept_lens_2b_i32: Any | None = None,
    ) -> None:
        """Bit-exact O(1) conv1d + register-replay FP32 GDN rollback for rows with accept_len < k_total."""
        assert self._verify_scratch_ready
        b_tr = int(slot_ids_trunk_i32.shape[0])
        b_2b = int(slot_ids_2b_i32.shape[0]) if slot_ids_2b_i32 is not None else 0
        C = self.spec.gdn_conv_dim
        H_k = self.gdn_num_k_heads
        H_v = self.spec.gdn_num_v_heads
        D_k = self.spec.gdn_head_k_dim
        D_v = self.spec.gdn_head_v_dim
        for g, paired in enumerate(self.gdn_slot_is_paired):
            if paired and slot_ids_2b_i32 is not None and accept_lens_2b_i32 is not None:
                b_use = b_2b
                s_use = slot_ids_2b_i32
                a_use = accept_lens_2b_i32
            else:
                b_use = b_tr
                s_use = slot_ids_trunk_i32
                a_use = accept_lens_trunk_i32

            x_view = self._verify_x_flat[g][: b_use * k_total].view(b_use, k_total, C).transpose(1, 2)
            k_view = self._verify_k_flat[g][: b_use * k_total].view(b_use, k_total, H_k, D_k)
            v_view = self._verify_v_flat[g][: b_use * k_total].view(b_use, k_total, H_v, D_v)
            g_view = self._verify_g_flat[g][: b_use * k_total].view(b_use, k_total, H_v)
            beta_view = self._verify_beta_flat[g][: b_use * k_total].view(b_use, k_total, H_v)

            self._conv_rollback_fn(
                x_view,
                self.conv_pools[g],
                self._conv_snaps[g][:b_use],
                s_use,
                a_use,
                k_total,
                dummy_slot=self.dummy_slot,
            )
            self._gdn_rollback_fn(
                k_view,  # q unused by state replay; matches k_view shape [b_use, k_total, H_k, D_k]
                k_view,
                v_view,
                g_view,
                beta_view,
                self.recurrent_pools[g],
                self._rec_snaps[g][:b_use],
                s_use,
                a_use,
                k_total,
                use_qk_l2norm_in_kernel=True,
                dummy_slot=self.dummy_slot,
            )

    def sync_slot_block_table(self, slot_id: int, pages: list[int]) -> None:
        if pages:
            pg_t = torch.tensor(pages, dtype=torch.int32, device=self.device)
            self.block_table[slot_id, : len(pages)].copy_(pg_t)
            if self.is_batched_dual_tail:
                self.block_table[slot_id + self.tail2_offset, : len(pages)].copy_(pg_t + self.num_pages)

    def sync_single_page(self, slot_id: int, page_idx: int, phys_page_id: int) -> None:
        pp = int(phys_page_id)
        self.block_table[slot_id, page_idx] = pp
        if self.is_batched_dual_tail:
            self.block_table[slot_id + self.tail2_offset, page_idx] = (pp + self.num_pages) if pp >= 0 else -1

    def sync_page_writes(self, writes: list[tuple[int, int, int]]) -> None:
        if not writes:
            return
        if len(writes) == 1:
            s, pi, pp = writes[0]
            self.sync_single_page(s, pi, pp)
            return
        s_t = torch.tensor([w[0] for w in writes], dtype=torch.long, device=self.device)
        pi_t = torch.tensor([w[1] for w in writes], dtype=torch.long, device=self.device)
        pp_t = torch.tensor([w[2] for w in writes], dtype=torch.int32, device=self.device)
        self.block_table[s_t, pi_t] = pp_t
        if self.is_batched_dual_tail:
            pp2 = torch.where(pp_t >= 0, pp_t + self.num_pages, pp_t)
            self.block_table[s_t + self.tail2_offset, pi_t] = pp2

    def sync_seq_lens_from_host(self) -> None:
        host_t = torch.from_numpy(self.allocator.seq_lens).to(self.device, non_blocking=True)
        self.seq_lens[: self.max_slots + 1].copy_(host_t)
        if self.is_batched_dual_tail:
            self.seq_lens[self.tail2_offset : self.tail2_offset + self.max_slots].copy_(host_t[: self.max_slots])

    def clear_slot_gpu_meta(self, slot_id: int) -> None:
        self.seq_lens[slot_id] = 0
        if self.is_batched_dual_tail:
            self.seq_lens[slot_id + self.tail2_offset] = 0

    def gather_slot_kv(self, attn_slot: int, slot_id: int, total_len: int) -> tuple[Any, Any]:
        """Gather a single slot's KV cache into contiguous [1, H_kv, total_len, D] for chunked prefill > chunk 0."""
        n_pages = (total_len + self.page_size - 1) // self.page_size
        pages = self.block_table[slot_id, :n_pages].long()
        H_kv = self.spec.num_key_value_heads
        D = self.spec.head_dim
        k = (
            self.k_pools[attn_slot]
            .index_select(0, pages)
            .permute(1, 0, 2, 3)
            .reshape(1, H_kv, n_pages * self.page_size, D)[:, :, :total_len, :]
        )
        v = (
            self.v_pools[attn_slot]
            .index_select(0, pages)
            .permute(1, 0, 2, 3)
            .reshape(1, H_kv, n_pages * self.page_size, D)[:, :, :total_len, :]
        )
        return k, v

    def estimate_slot_swap_bytes(self, num_pages: int) -> int:
        """Exact host RAM bytes required to swap out 1 slot with `num_pages` KV pages + all GDN states."""
        return int(num_pages) * self.spec.bytes_per_kv_page(self.page_size) + self.spec.bytes_per_gdn_slot()

    def can_swap_out(self, slot_id: int, num_pages: int | None = None) -> bool:
        """Return True iff swapping out `slot_id` stays within the container's `max_swap_host_bytes` cap."""
        if self.max_swap_host_bytes <= 0:
            return False
        n_pg = len(self.allocator.slot_pages.get(slot_id, [])) if num_pages is None else int(num_pages)
        est = self.estimate_slot_swap_bytes(n_pg)
        return (self.swap_host_bytes_used + est) <= self.max_swap_host_bytes

    def release_swapped_state(self, state: SwappedSlotState | dict[str, Any] | None) -> None:
        """Decrement host swap accounting and release CPU tensor references cleanly."""
        if state is None:
            return
        if isinstance(state, SwappedSlotState):
            self.swap_host_bytes_used = max(0, self.swap_host_bytes_used - int(state.host_bytes))
            state.clear()
        elif isinstance(state, dict):
            self.swap_host_bytes_used = max(0, self.swap_host_bytes_used - int(state.get("host_bytes", 0)))
            state.clear()

    def swap_out_slot(
        self,
        slot_id: int,
        page_ids: list[int],
        cur_kv_len: int = 0,
        pending_token: int | None = None,
    ) -> SwappedSlotState:
        """Copy a slot's exact KV pages + GDN states to plain pageable host CPU RAM (never pinned)."""
        idx = torch.tensor(page_ids, dtype=torch.long, device=self.device) if page_ids else None
        idx_both = (
            torch.tensor(page_ids + [p + self.num_pages for p in page_ids], dtype=torch.long, device=self.device)
            if (page_ids and self.is_batched_dual_tail)
            else None
        )
        k_cpu: list[Any] = []
        v_cpu: list[Any] = []
        total_bytes = 0
        for a, paired in enumerate(self.attn_slot_is_paired):
            use_idx = idx_both if paired else idx
            if use_idx is not None:
                kt = self.k_pools[a].index_select(0, use_idx).to("cpu", non_blocking=False, copy=True)
                vt = self.v_pools[a].index_select(0, use_idx).to("cpu", non_blocking=False, copy=True)
            else:
                kt = self.k_pools[a][:0].to("cpu", copy=True)
                vt = self.v_pools[a][:0].to("cpu", copy=True)
            total_bytes += kt.numel() * kt.element_size() + vt.numel() * vt.element_size()
            k_cpu.append(kt)
            v_cpu.append(vt)

        conv_cpu: list[Any] = []
        rec_cpu: list[Any] = []
        pair_idx = (
            torch.tensor([slot_id, slot_id + self.tail2_offset], dtype=torch.long, device=self.device)
            if self.is_batched_dual_tail
            else None
        )
        for g, paired in enumerate(self.gdn_slot_is_paired):
            if paired and pair_idx is not None:
                ct = self.conv_pools[g].index_select(0, pair_idx).to("cpu", non_blocking=False, copy=True)
                rt = self.recurrent_pools[g].index_select(0, pair_idx).to("cpu", non_blocking=False, copy=True)
            else:
                ct = self.conv_pools[g][slot_id].to("cpu", non_blocking=False, copy=True)
                rt = self.recurrent_pools[g][slot_id].to("cpu", non_blocking=False, copy=True)
            total_bytes += ct.numel() * ct.element_size() + rt.numel() * rt.element_size()
            conv_cpu.append(ct)
            rec_cpu.append(rt)

        self.swap_host_bytes_used += total_bytes
        if self.swap_host_bytes_used > self.swap_host_bytes_peak:
            self.swap_host_bytes_peak = self.swap_host_bytes_used

        return SwappedSlotState(
            k_pages=k_cpu,
            v_pages=v_cpu,
            conv_states=conv_cpu,
            rec_states=rec_cpu,
            cur_kv_len=int(cur_kv_len),
            pending_token=pending_token,
            num_pages=len(page_ids),
            host_bytes=total_bytes,
        )

    def swap_in_slot(
        self,
        slot_id: int,
        new_page_ids: list[int],
        state: SwappedSlotState | dict[str, Any],
    ) -> None:
        """Restore a swapped-out slot's exact KV pages + GDN states from host CPU RAM into new GPU pages."""
        if isinstance(state, dict):
            k_pages = state["k_pages"]
            v_pages = state["v_pages"]
            conv_states = state.get("conv_states", state.get("conv", []))
            rec_states = state.get("rec_states", state.get("rec", []))
        else:
            k_pages = state.k_pages
            v_pages = state.v_pages
            conv_states = state.conv_states
            rec_states = state.rec_states

        if new_page_ids:
            idx = torch.tensor(new_page_ids, dtype=torch.long, device=self.device)
            idx_both = (
                torch.tensor(
                    new_page_ids + [p + self.num_pages for p in new_page_ids],
                    dtype=torch.long,
                    device=self.device,
                )
                if self.is_batched_dual_tail
                else None
            )
            for a, paired in enumerate(self.attn_slot_is_paired):
                use_idx = idx_both if paired else idx
                exp_n = len(new_page_ids) * (2 if paired else 1)
                assert k_pages[a].shape[0] == exp_n, (
                    f"Swap-in page count mismatch: state has {k_pages[a].shape[0]} vs allocated {exp_n}"
                )
                self.k_pools[a].index_copy_(0, use_idx, k_pages[a].to(self.device, non_blocking=False))
                self.v_pools[a].index_copy_(0, use_idx, v_pages[a].to(self.device, non_blocking=False))

        pair_idx = (
            torch.tensor([slot_id, slot_id + self.tail2_offset], dtype=torch.long, device=self.device)
            if self.is_batched_dual_tail
            else None
        )
        for g, paired in enumerate(self.gdn_slot_is_paired):
            if paired and pair_idx is not None:
                self.conv_pools[g].index_copy_(0, pair_idx, conv_states[g].to(self.device, non_blocking=False))
                self.recurrent_pools[g].index_copy_(0, pair_idx, rec_states[g].to(self.device, non_blocking=False))
            else:
                self.conv_pools[g][slot_id].copy_(conv_states[g].to(self.device, non_blocking=False))
                self.recurrent_pools[g][slot_id].copy_(rec_states[g].to(self.device, non_blocking=False))

        self.sync_slot_block_table(slot_id, new_page_ids)
        self.release_swapped_state(state)

    def close(self) -> None:
        self.k_pools.clear()
        self.v_pools.clear()
        self.conv_pools.clear()
        self.recurrent_pools.clear()
        self._conv_snaps.clear()
        self._rec_snaps.clear()
        self._verify_x_flat.clear()
        self._verify_k_flat.clear()
        self._verify_v_flat.clear()
        self._verify_g_flat.clear()
        self._verify_beta_flat.clear()
        self._verify_mid_o_flat = None
        self._verify_mid_lse_flat = None
        self._verify_scratch_ready = False
        self.work_conv_full = None
        self.work_rec_full = None
        self.block_table = None
        self.seq_lens = None
        self.swap_host_bytes_used = 0


# ---------------------------------------------------------------------------
# Transformers 5.17.0 Cache Adapters (Decode CUDAGraph & Prefill Direct-to-Pool)
# ---------------------------------------------------------------------------

class _ConvStateGetter:
    """Intercepts `cache_params.layers[layer_idx].conv_states[0]` during CUDAGraph decode."""

    def __init__(self, layer_proxy: "_PagedDecodeLayerProxy"):
        self._lp = layer_proxy

    def __getitem__(self, state_idx: int):
        lp = self._lp
        pool = lp._pool
        return pool_gather_rows(
            pool.conv_pools[lp.gdn_slot],
            lp._slot_ids_i32,
            lp._slot_ids_i64,
            lp._work_conv,
            pool.max_slots,
            dummy_slot=pool.dummy_slot,
        )

    def __bool__(self) -> bool:
        return True


class _RecurrentStateGetter:
    """Intercepts `cache_params.layers[layer_idx].recurrent_states[0]`. It scatters the updated `work_conv` back into
    `conv_pools[gdn_slot]` (dummy slots masked) and gathers `recurrent_pools[gdn_slot]` into `work_rec`."""

    def __init__(self, layer_proxy: "_PagedDecodeLayerProxy"):
        self._lp = layer_proxy

    def __getitem__(self, state_idx: int):
        lp = self._lp
        pool = lp._pool
        pool_scatter_rows(
            lp._work_conv,
            pool.conv_pools[lp.gdn_slot],
            lp._slot_ids_i32,
            lp._slot_ids_i64,
            lp._active_mask_b,
            pool.max_slots,
            dummy_slot=pool.dummy_slot,
        )
        return pool_gather_rows(
            pool.recurrent_pools[lp.gdn_slot],
            lp._slot_ids_i32,
            lp._slot_ids_i64,
            lp._work_rec,
            pool.max_slots,
            dummy_slot=pool.dummy_slot,
        )

    def __bool__(self) -> bool:
        return True


class _PagedDecodeLayerProxy:
    def __init__(
        self,
        pool: HybridCachePool,
        layer_idx: int,
        slot_ids_i32: Any,
        slot_ids_i64: Any,
        write_pos_i32: Any,
        active_mask_b: Any,
        work_conv: Any,
        work_rec: Any,
    ):
        self._pool = pool
        self.layer_idx = layer_idx
        self.attn_slot = pool.attn_layer_to_slot.get(layer_idx, -1)
        self.gdn_slot = pool.gdn_layer_to_slot.get(layer_idx, -1)
        self._slot_ids_i32 = slot_ids_i32
        self._slot_ids_i64 = slot_ids_i64
        self._write_pos_i32 = write_pos_i32
        self._active_mask_b = active_mask_b
        self._work_conv = work_conv
        self._work_rec = work_rec
        self.is_initialized = True
        self.record_past = False
        self.conv_states = _ConvStateGetter(self) if self.gdn_slot >= 0 else {}
        self.recurrent_states = _RecurrentStateGetter(self) if self.gdn_slot >= 0 else {}

    def update(self, key_states: Any, value_states: Any, cache_kwargs: Any = None):
        pool = self._pool
        a = self.attn_slot
        assert a >= 0, f"FullAttn layer_idx={self.layer_idx} missing from active attn slots"
        k_pool = pool.k_pools[a]
        v_pool = pool.v_pools[a]
        pool.kv_scatter_decode_fn(
            key_states,
            value_states,
            k_pool,
            v_pool,
            self._slot_ids_i32,
            pool.block_table,
            self._write_pos_i32,
            page_size=pool.page_size,
            dummy_slot=pool.dummy_slot,
        )
        return k_pool, v_pool

    def update_recurrent_state(self, recurrent_states: Any, state_idx: int = 0, **kwargs):
        pool = self._pool
        g = self.gdn_slot
        assert g >= 0, f"GDN layer_idx={self.layer_idx} missing from active GDN slots"
        pool_scatter_rows(
            recurrent_states,
            pool.recurrent_pools[g],
            self._slot_ids_i32,
            self._slot_ids_i64,
            self._active_mask_b,
            pool.max_slots,
            dummy_slot=pool.dummy_slot,
        )
        return recurrent_states

    def update_conv_state(self, conv_states: Any, state_idx: int = 0, **kwargs):
        pool = self._pool
        g = self.gdn_slot
        assert g >= 0, f"GDN layer_idx={self.layer_idx} missing from active GDN slots"
        pool_scatter_rows(
            conv_states,
            pool.conv_pools[g],
            self._slot_ids_i32,
            self._slot_ids_i64,
            self._active_mask_b,
            pool.max_slots,
            dummy_slot=pool.dummy_slot,
        )
        return conv_states


class PagedHybridDecodeCache:
    """CUDA-Graph-safe `past_key_values` wrapper for a single fixed bucket `B_pad`."""

    def __init__(
        self,
        pool: HybridCachePool,
        b_pad: int,
        slot_ids_i32: Any,
        slot_ids_i64: Any,
        write_pos_i32: Any,
        active_mask_b: Any,
        use_fused_gdn: bool | None = None,
    ):
        self.pool = pool
        self.b_pad = int(b_pad)
        self.slot_ids_i32 = slot_ids_i32
        self.dummy_slot = pool.dummy_slot
        self.use_fused_gdn = bool(pool.use_fused_gdn if use_fused_gdn is None else use_fused_gdn)
        self.is_compileable = True
        if not self.use_fused_gdn:
            assert pool.work_conv_full is not None and pool.work_rec_full is not None, (
                "HybridCachePool was initialized with use_fused_gdn=True; cannot disable fused GDN without workspace"
            )
            work_conv = pool.work_conv_full[:b_pad]
            work_rec = pool.work_rec_full[:b_pad]
        else:
            work_conv = None
            work_rec = None
        self.layers = [
            _PagedDecodeLayerProxy(
                pool=pool,
                layer_idx=i,
                slot_ids_i32=slot_ids_i32,
                slot_ids_i64=slot_ids_i64,
                write_pos_i32=write_pos_i32,
                active_mask_b=active_mask_b,
                work_conv=work_conv,
                work_rec=work_rec,
            )
            for i in range(pool.spec.num_total_layers)
        ]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def is_initialized(self) -> bool:
        return True

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self.layers)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if layer_idx is None:
            return self.pool.spec.num_gdn_slots > 0
        return 0 <= layer_idx < len(self.layers) and self.layers[layer_idx].gdn_slot >= 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # Unused when attention_mask dict & position_ids are explicitly supplied; return non-zero sentinel
        return 1

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx=layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.get_seq_length(layer_idx=layer_idx) + int(query_length), 0

    def get_max_length(self, layer_idx: int = 0) -> int:
        return self.pool.spec.max_position_embeddings

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.pool.spec.max_position_embeddings

    def update(self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: Any = None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs=cache_kwargs)

    def update_conv_state(self, conv_states: Any, layer_idx: int, state_idx: int = 0, **kwargs):
        return self.layers[layer_idx].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def update_recurrent_state(self, recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs):
        return self.layers[layer_idx].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)


class _PrefillConvGetter:
    """Supports edge case where a continuation chunk in chunked prefill has seq_len == 1."""

    def __init__(self, layer_proxy: "_PagedPrefillLayerProxy"):
        self._lp = layer_proxy

    def __getitem__(self, state_idx: int):
        lp = self._lp
        pool = lp._pool
        buf = pool.conv_pools[lp.gdn_slot].index_select(0, lp._slot_ids_i64).contiguous()
        lp._single_step_conv_buf = buf
        return buf


class _PrefillRecGetter:
    def __init__(self, layer_proxy: "_PagedPrefillLayerProxy"):
        self._lp = layer_proxy

    def __getitem__(self, state_idx: int):
        lp = self._lp
        pool = lp._pool
        if lp._single_step_conv_buf is not None:
            pool.conv_pools[lp.gdn_slot].index_copy_(0, lp._slot_ids_i64, lp._single_step_conv_buf)
            lp._single_step_conv_buf = None
        return pool.recurrent_pools[lp.gdn_slot].index_select(0, lp._slot_ids_i64).contiguous()


class _PagedPrefillLayerProxy:
    def __init__(
        self,
        pool: HybridCachePool,
        layer_idx: int,
        slot_ids_i32: Any,
        slot_ids_i64: Any,
        start_pos_i32: Any,
        write_lens_i32: Any,
        left_pads_i32: Any,
        chunk_start: int,
        has_prev_gdn: bool,
    ):
        self._pool = pool
        self.layer_idx = layer_idx
        self.attn_slot = pool.attn_layer_to_slot.get(layer_idx, -1)
        self.gdn_slot = pool.gdn_layer_to_slot.get(layer_idx, -1)
        self._slot_ids_i32 = slot_ids_i32
        self._slot_ids_i64 = slot_ids_i64
        self._start_pos_i32 = start_pos_i32
        self._write_lens_i32 = write_lens_i32
        self._left_pads_i32 = left_pads_i32
        self._chunk_start = int(chunk_start)
        self._has_prev_gdn = bool(has_prev_gdn)
        self._single_step_conv_buf = None
        self.is_initialized = True
        self.record_past = False
        self.conv_states = _PrefillConvGetter(self) if self.gdn_slot >= 0 else {}
        self.recurrent_states = _PrefillRecGetter(self) if self.gdn_slot >= 0 else {}

    def update(self, key_states: Any, value_states: Any, cache_kwargs: Any = None):
        pool = self._pool
        a = self.attn_slot
        assert a >= 0, f"FullAttn layer_idx={self.layer_idx} missing from active attn slots"
        pool.kv_scatter_prefill_fn(
            key_states,
            value_states,
            pool.k_pools[a],
            pool.v_pools[a],
            self._slot_ids_i32,
            pool.block_table,
            self._start_pos_i32,
            self._write_lens_i32,
            self._left_pads_i32,
            page_size=pool.page_size,
        )
        if self._chunk_start == 0:
            # Fresh prefill: return incoming (k, v) directly to SDPA (zero extra KV copy)
            return key_states, value_states
        # Continuation chunk (bs=1): transiently gather full prefix+chunk KV for this layer only
        assert key_states.shape[0] == 1, "Chunked continuation prefill expects bs=1"
        total_len = self._chunk_start + int(key_states.shape[2])
        slot_id = int(self._slot_ids_i32[0].item())
        return pool.gather_slot_kv(a, slot_id, total_len)

    def update_conv_state(self, conv_states: Any, state_idx: int = 0, conv_kernel_size: int | None = None, **kwargs):
        pool = self._pool
        g = self.gdn_slot
        assert g >= 0, f"GDN layer_idx={self.layer_idx} missing from active GDN slots"
        k_size = int(conv_kernel_size or pool.spec.gdn_conv_kernel_size)
        if not self._has_prev_gdn:
            full = conv_states
            if full.shape[-1] < k_size:
                full = F.pad(full, (k_size - full.shape[-1], 0), value=0)
        else:
            prev = pool.conv_pools[g].index_select(0, self._slot_ids_i64)
            full = torch.cat([prev, conv_states], dim=-1)
        tail = full[..., -k_size:].to(pool.conv_pools[g].dtype).contiguous()
        pool.conv_pools[g].index_copy_(0, self._slot_ids_i64, tail)
        return full

    def update_recurrent_state(self, recurrent_states: Any, state_idx: int = 0, **kwargs):
        pool = self._pool
        g = self.gdn_slot
        assert g >= 0, f"GDN layer_idx={self.layer_idx} missing from active GDN slots"
        pool.recurrent_pools[g].index_copy_(0, self._slot_ids_i64, recurrent_states.to(pool.recurrent_pools[g].dtype))
        return recurrent_states


class PagedHybridPrefillCache:
    """Zero-double-allocation `past_key_values` writing prefill KV + GDN states directly into `HybridCachePool`."""

    def __init__(
        self,
        pool: HybridCachePool,
        slot_ids_i32: Any,
        start_pos_i32: Any,
        write_lens_i32: Any,
        left_pads_i32: Any,
        chunk_start: int = 0,
        has_prev_gdn: bool = False,
    ):
        self.pool = pool
        self._chunk_start = int(chunk_start)
        self._has_prev_gdn = bool(has_prev_gdn)
        slot_ids_i64 = slot_ids_i32.long()
        if pool.is_batched_dual_tail:
            slot_ids_t2_i32 = slot_ids_i32 + int(pool.tail2_offset)
            slot_ids_t2_i64 = slot_ids_t2_i32.long()
        else:
            slot_ids_t2_i32 = slot_ids_i32
            slot_ids_t2_i64 = slot_ids_i64

        layers_list: list[_PagedPrefillLayerProxy] = []
        for i in range(pool.spec.num_total_layers):
            use_t2 = pool.is_batched_dual_tail and (
                (i in pool.attn_layer_is_tail2) or (i in pool.gdn_layer_is_tail2)
            )
            layers_list.append(
                _PagedPrefillLayerProxy(
                    pool=pool,
                    layer_idx=i,
                    slot_ids_i32=slot_ids_t2_i32 if use_t2 else slot_ids_i32,
                    slot_ids_i64=slot_ids_t2_i64 if use_t2 else slot_ids_i64,
                    start_pos_i32=start_pos_i32,
                    write_lens_i32=write_lens_i32,
                    left_pads_i32=left_pads_i32,
                    chunk_start=chunk_start,
                    has_prev_gdn=has_prev_gdn,
                )
            )
        self.layers = layers_list

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def is_initialized(self) -> bool:
        return self._chunk_start > 0 or self._has_prev_gdn

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self.layers)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if not self._has_prev_gdn:
            return False
        if layer_idx is None:
            return self.pool.spec.num_gdn_slots > 0
        return 0 <= layer_idx < len(self.layers) and self.layers[layer_idx].gdn_slot >= 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._chunk_start

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self._chunk_start

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self._chunk_start + int(query_length), 0

    def get_max_length(self, layer_idx: int = 0) -> int:
        return self.pool.spec.max_position_embeddings

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.pool.spec.max_position_embeddings

    def update(self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: Any = None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs=cache_kwargs)

    def update_conv_state(self, conv_states: Any, layer_idx: int, state_idx: int = 0, **kwargs):
        return self.layers[layer_idx].update_conv_state(conv_states, state_idx=state_idx, **kwargs)

    def update_recurrent_state(self, recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs):
        return self.layers[layer_idx].update_recurrent_state(recurrent_states, state_idx=state_idx, **kwargs)


class _PagedVerifyLayerProxy:
    """Static-pointer layer proxy for K-token speculative verify steps (CUDA-Graph safe)."""

    def __init__(
        self,
        pool: HybridCachePool,
        layer_idx: int,
        b_pad: int,
        k_steps: int,
        slot_ids_i32: Any,
        write_pos_i32: Any,
    ):
        self._pool = pool
        self.layer_idx = layer_idx
        self.b_pad = int(b_pad)
        self.k_steps = int(k_steps)
        self.attn_slot = pool.attn_layer_to_slot.get(layer_idx, -1)
        self.gdn_slot = pool.gdn_layer_to_slot.get(layer_idx, -1)
        self._slot_ids_i32 = slot_ids_i32
        self._write_pos_i32 = write_pos_i32
        self.is_initialized = True
        self.record_past = False

        # Pre-slice static GPU views onto pool's flat verify input-ring scratch (zero alloc in CUDAGraph)
        self.verify_x_buf = None
        self.verify_k_buf = None
        self.verify_v_buf = None
        self.verify_g_buf = None
        self.verify_beta_buf = None
        if self.gdn_slot >= 0 and pool._verify_scratch_ready:
            g = self.gdn_slot
            tot = self.b_pad * self.k_steps
            if tot <= pool._verify_x_flat[g].shape[0]:
                spec = pool.spec
                C = spec.gdn_conv_dim
                H_k = pool.gdn_num_k_heads
                H_v = spec.gdn_num_v_heads
                D_k = spec.gdn_head_k_dim
                D_v = spec.gdn_head_v_dim
                self.verify_x_buf = pool._verify_x_flat[g][:tot].view(self.b_pad, self.k_steps, C).transpose(1, 2)
                self.verify_k_buf = pool._verify_k_flat[g][:tot].view(self.b_pad, self.k_steps, H_k, D_k)
                self.verify_v_buf = pool._verify_v_flat[g][:tot].view(self.b_pad, self.k_steps, H_v, D_v)
                self.verify_g_buf = pool._verify_g_flat[g][:tot].view(self.b_pad, self.k_steps, H_v)
                self.verify_beta_buf = pool._verify_beta_flat[g][:tot].view(self.b_pad, self.k_steps, H_v)

    def update(self, key_states: Any, value_states: Any, cache_kwargs: Any = None):
        pool = self._pool
        a = self.attn_slot
        assert a >= 0, f"FullAttn layer_idx={self.layer_idx} missing from active attn slots"
        k_pool = pool.k_pools[a]
        v_pool = pool.v_pools[a]
        pool.kv_scatter_verify_fn(
            key_states,
            value_states,
            k_pool,
            v_pool,
            self._slot_ids_i32,
            pool.block_table,
            self._write_pos_i32,
            page_size=pool.page_size,
            dummy_slot=pool.dummy_slot,
        )
        return k_pool, v_pool


class PagedHybridVerifyCache:
    """CUDA-Graph-safe `past_key_values` wrapper for K-token speculative verify (`b_pad`, `k_steps`)."""

    def __init__(
        self,
        pool: HybridCachePool,
        b_pad: int,
        k_steps: int,
        slot_ids_i32: Any,
        write_pos_i32: Any,
    ):
        self.pool = pool
        self.b_pad = int(b_pad)
        self.k_steps = int(k_steps)
        self.slot_ids_i32 = slot_ids_i32
        self.write_pos_i32 = write_pos_i32
        self.dummy_slot = pool.dummy_slot
        self.use_fused_gdn = True
        self.is_compileable = True
        self.layers = [
            _PagedVerifyLayerProxy(
                pool=pool,
                layer_idx=i,
                b_pad=b_pad,
                k_steps=k_steps,
                slot_ids_i32=slot_ids_i32,
                write_pos_i32=write_pos_i32,
            )
            for i in range(pool.spec.num_total_layers)
        ]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def is_initialized(self) -> bool:
        return True

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self.layers)

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int | None = None) -> bool:
        if layer_idx is None:
            return self.pool.spec.num_gdn_slots > 0
        return 0 <= layer_idx < len(self.layers) and self.layers[layer_idx].gdn_slot >= 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 1

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return 1

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return 1 + int(query_length), 0

    def get_max_length(self, layer_idx: int = 0) -> int:
        return self.pool.spec.max_position_embeddings

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.pool.spec.max_position_embeddings

    def update(self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: Any = None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs=cache_kwargs)
