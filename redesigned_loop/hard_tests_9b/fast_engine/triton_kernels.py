"""Triton kernels for the paged KV cache and split-KV GQA attention, with PyTorch fallbacks. They scatter keys and
values for decode, prefill and verify, and compute decode and verify attention. Pointer offsets are computed in
int64, so no pool size or sequence length can overflow."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

__all__ = [
    "HAS_TRITON",
    "pick_num_splits",
    "paged_kv_scatter_decode",
    "paged_kv_scatter_prefill",
    "paged_kv_scatter_verify",
    "paged_flash_decode",
    "paged_flash_decode_ref",
    "paged_flash_verify",
    "paged_flash_verify_ref",
]


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _choose_block_n(page_size: int) -> int:
    """Choose largest BLOCK_N in {64, 32, 16} that divides page_size."""
    for candidate in (64, 32, 16):
        if page_size >= candidate and (page_size % candidate == 0):
            return candidate
    return 0


def _can_use_triton(*tensors: torch.Tensor) -> bool:
    return HAS_TRITON and all(t.is_cuda for t in tensors)


def pick_num_splits(batch_size: int, h_kv: int = 4, num_sms: int = 132) -> int:
    """Select Split-KV split count for 3-4 CTAs/SM saturation & L2-resident splits."""
    bs = max(1, int(batch_size))
    hkv = max(1, int(h_kv))
    sms = max(1, int(num_sms))

    if hkv == 4 and sms >= 100:
        if bs <= 2:
            return 128
        if bs <= 8:
            return 64
        if bs <= 16:
            return 32
        if bs <= 32:
            return 16
        if bs <= 64:
            return 8
        return 4

    target_ctas = min(1024, max(1, 8 * sms))
    best = 1
    for s in (1, 2, 4, 8, 16, 32, 64, 128):
        if bs * hkv * s <= target_ctas:
            best = s
    if sms >= 100:
        floor_s = 16 if bs <= 16 else (8 if bs <= 32 else 4)
    else:
        floor_s = 4 if bs <= 32 else 2
    return max(best, floor_s)


# Cached (BLOCK_QM, BLOCK_N, num_warps, num_stages) per (dev_idx, D, M_total, page_size, elem_bytes)
# Populated during eager warmup before CUDAGraph capture so capture never sees OutOfResources.
_VERIFY_CFG_CACHE: dict[tuple[int, int, int, int, int], tuple[int, int, int, int]] = {}


def _build_verify_s1_candidates(
    D: int, M_total: int, page_size: int
) -> list[tuple[int, int, int, int]]:
    """Ordered (BLOCK_QM, BLOCK_N, num_warps, num_stages) candidates from fastest to safest."""
    max_bn = _choose_block_n(page_size)
    if max_bn == 0:
        return []
    base_qm = min(128, max(16, _next_power_of_2(M_total)))
    bn64 = min(64, max_bn)
    bn32 = min(32, max_bn)

    raw: list[tuple[int, int, int, int]] = []
    if D >= 256:
        if base_qm >= 128:
            # Flat blk_iter loop (no 4x static_range unroll) -> (128, 32, 8, 3) is 160 KB SMEM (<232 KB H100)
            raw.append((128, bn32, 8, 3))
            raw.append((128, bn32, 8, 2))
            raw.append((128, bn32, 8, 1))
            raw.append((64, bn32, 8, 3))
            raw.append((64, bn32, 8, 2))
            raw.append((64, bn64, 8, 1))
            raw.append((32, bn32, 8, 1))
        elif base_qm >= 64:
            raw.append((64, bn32, 8, 3))
            raw.append((64, bn32, 8, 2))
            raw.append((64, bn64, 8, 1))
            raw.append((32, bn32, 8, 1))
        elif base_qm >= 32:
            raw.append((32, bn64, 8, 2))
            raw.append((32, bn32, 4, 3))
            raw.append((32, bn64, 8, 1))
            raw.append((32, bn32, 8, 1))
        else:
            raw.append((base_qm, bn64, 4, 2))
            raw.append((base_qm, bn64, 4, 1))
            raw.append((base_qm, bn32, 4, 1))
    else:
        nw = 8 if base_qm >= 64 else 4
        raw.append((min(64, base_qm), bn64, nw, 2))
        raw.append((min(64, base_qm), bn64, nw, 1))
        raw.append((min(32, base_qm), bn32, 4, 1))

    dedup: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for cfg in raw:
        _qm, bn, _nw, _ns = cfg
        if bn >= 16 and (page_size % bn == 0) and cfg not in seen:
            seen.add(cfg)
            dedup.append(cfg)
    return dedup


def _is_triton_out_of_resources(exc: BaseException) -> bool:
    if HAS_TRITON:
        try:
            from triton.runtime.errors import OutOfResources

            if isinstance(exc, OutOfResources):
                return True
        except Exception:
            pass
    name = type(exc).__name__
    msg = str(exc).lower()
    return name == "OutOfResources" or "out of resource" in msg or "shared memory" in msg


if HAS_TRITON:

    @triton.jit
    def _paged_kv_scatter_decode_kernel(
        K_new,
        V_new,
        K_pool,
        V_pool,
        SlotIds,
        BlockTable,
        WritePos,
        stride_kn_b,
        stride_kn_h,
        stride_kn_d,
        stride_vn_b,
        stride_vn_h,
        stride_vn_d,
        stride_kp,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vp,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_sid,
        stride_wp,
        stride_bt_s,
        stride_bt_p,
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b = pid // H_KV
        h_kv = pid % H_KV

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        pos = tl.load(WritePos + b.to(tl.int64) * stride_wp).to(tl.int64)

        row_active = (
            (slot_id != dummy_slot)
            & (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (pos >= 0)
        )
        safe_pos = tl.where(row_active, pos, 0)
        page_idx = safe_pos // PAGE_SIZE
        page_off = safe_pos % PAGE_SIZE
        bt_valid = row_active & (page_idx < max_pages)

        bt_ptr = (
            BlockTable
            + slot_id.to(tl.int64) * stride_bt_s
            + page_idx.to(tl.int64) * stride_bt_p
        )
        phys_page = tl.load(bt_ptr, mask=bt_valid, other=-1).to(tl.int64)
        write_valid = bt_valid & (phys_page >= 0) & (phys_page < num_pages)

        if write_valid:
            offs_d = tl.arange(0, D_PAD)
            mask_d = offs_d < D

            k_src = (
                K_new
                + b.to(tl.int64) * stride_kn_b
                + h_kv.to(tl.int64) * stride_kn_h
                + offs_d.to(tl.int64) * stride_kn_d
            )
            v_src = (
                V_new
                + b.to(tl.int64) * stride_vn_b
                + h_kv.to(tl.int64) * stride_vn_h
                + offs_d.to(tl.int64) * stride_vn_d
            )
            k_val = tl.load(k_src, mask=mask_d, other=0.0)
            v_val = tl.load(v_src, mask=mask_d, other=0.0)

            k_dst = (
                K_pool
                + phys_page.to(tl.int64) * stride_kp
                + h_kv.to(tl.int64) * stride_kh
                + page_off.to(tl.int64) * stride_kl
                + offs_d.to(tl.int64) * stride_kd
            )
            v_dst = (
                V_pool
                + phys_page.to(tl.int64) * stride_vp
                + h_kv.to(tl.int64) * stride_vh
                + page_off.to(tl.int64) * stride_vl
                + offs_d.to(tl.int64) * stride_vd
            )
            tl.store(k_dst, k_val.to(K_pool.dtype.element_ty), mask=mask_d)
            tl.store(v_dst, v_val.to(V_pool.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _paged_kv_scatter_verify_kernel(
        K_new,
        V_new,
        K_pool,
        V_pool,
        SlotIds,
        BlockTable,
        WritePos,
        stride_kn_b,
        stride_kn_h,
        stride_kn_k,
        stride_kn_d,
        stride_vn_b,
        stride_vn_h,
        stride_vn_k,
        stride_vn_d,
        stride_kp,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vp,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_sid,
        stride_wp,
        stride_bt_s,
        stride_bt_p,
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1).to(tl.int64)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        base_pos = tl.load(WritePos + b.to(tl.int64) * stride_wp).to(tl.int64)

        row_active = (
            (slot_id != dummy_slot)
            & (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (base_pos >= 0)
        )
        pos = tl.where(row_active, base_pos + j, 0)
        page_idx = pos // PAGE_SIZE
        page_off = pos % PAGE_SIZE
        bt_valid = row_active & (page_idx < max_pages)

        bt_ptr = (
            BlockTable
            + slot_id.to(tl.int64) * stride_bt_s
            + page_idx.to(tl.int64) * stride_bt_p
        )
        phys_page = tl.load(bt_ptr, mask=bt_valid, other=-1).to(tl.int64)
        write_valid = bt_valid & (phys_page >= 0) & (phys_page < num_pages)

        if write_valid:
            offs_d = tl.arange(0, D_PAD)
            mask_d = offs_d < D

            k_src = (
                K_new
                + b.to(tl.int64) * stride_kn_b
                + h_kv.to(tl.int64) * stride_kn_h
                + j.to(tl.int64) * stride_kn_k
                + offs_d.to(tl.int64) * stride_kn_d
            )
            v_src = (
                V_new
                + b.to(tl.int64) * stride_vn_b
                + h_kv.to(tl.int64) * stride_vn_h
                + j.to(tl.int64) * stride_vn_k
                + offs_d.to(tl.int64) * stride_vn_d
            )
            k_val = tl.load(k_src, mask=mask_d, other=0.0)
            v_val = tl.load(v_src, mask=mask_d, other=0.0)

            k_dst = (
                K_pool
                + phys_page.to(tl.int64) * stride_kp
                + h_kv.to(tl.int64) * stride_kh
                + page_off.to(tl.int64) * stride_kl
                + offs_d.to(tl.int64) * stride_kd
            )
            v_dst = (
                V_pool
                + phys_page.to(tl.int64) * stride_vp
                + h_kv.to(tl.int64) * stride_vh
                + page_off.to(tl.int64) * stride_vl
                + offs_d.to(tl.int64) * stride_vd
            )
            tl.store(k_dst, k_val.to(K_pool.dtype.element_ty), mask=mask_d)
            tl.store(v_dst, v_val.to(V_pool.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _paged_kv_scatter_prefill_kernel(
        K_pref,
        V_pref,
        K_pool,
        V_pool,
        SlotIds,
        BlockTable,
        StartPos,
        SeqLens,
        LeftPads,
        stride_kpr_b,
        stride_kpr_h,
        stride_kpr_l,
        stride_kpr_d,
        stride_vpr_b,
        stride_vpr_h,
        stride_vpr_l,
        stride_vpr_d,
        stride_kp,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vp,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_sid,
        stride_sp,
        stride_sl,
        stride_lp,
        stride_bt_s,
        stride_bt_p,
        L,
        max_slots_rows,
        max_pages,
        num_pages,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        s_pos = tl.load(StartPos + b.to(tl.int64) * stride_sp).to(tl.int64)
        seq_len = tl.load(SeqLens + b.to(tl.int64) * stride_sl).to(tl.int64)
        l_pad = tl.load(LeftPads + b.to(tl.int64) * stride_lp).to(tl.int64)

        t_start = pid_t * BLOCK_T
        block_active = (
            (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (seq_len > 0)
            & (s_pos >= 0)
            & (t_start < seq_len)
        )
        if block_active:
            offs_t = t_start + tl.arange(0, BLOCK_T).to(tl.int64)
            src_pos = l_pad + offs_t
            dst_pos = s_pos + offs_t
            mask_t = (offs_t < seq_len) & (src_pos >= 0) & (src_pos < L) & (dst_pos >= 0)

            page_idx = dst_pos // PAGE_SIZE
            page_off = dst_pos % PAGE_SIZE
            mask_page = mask_t & (page_idx >= 0) & (page_idx < max_pages)

            bt_ptrs = (
                BlockTable
                + slot_id.to(tl.int64) * stride_bt_s
                + page_idx.to(tl.int64) * stride_bt_p
            )
            phys_page = tl.load(bt_ptrs, mask=mask_page, other=-1).to(tl.int64)
            valid = mask_page & (phys_page >= 0) & (phys_page < num_pages)

            offs_d = tl.arange(0, D_PAD)
            mask_d = offs_d < D
            mask_2d = valid[:, None] & mask_d[None, :]

            k_src = (
                K_pref
                + b.to(tl.int64) * stride_kpr_b
                + h_kv.to(tl.int64) * stride_kpr_h
                + src_pos[:, None].to(tl.int64) * stride_kpr_l
                + offs_d[None, :].to(tl.int64) * stride_kpr_d
            )
            v_src = (
                V_pref
                + b.to(tl.int64) * stride_vpr_b
                + h_kv.to(tl.int64) * stride_vpr_h
                + src_pos[:, None].to(tl.int64) * stride_vpr_l
                + offs_d[None, :].to(tl.int64) * stride_vpr_d
            )
            k_val = tl.load(k_src, mask=mask_2d, other=0.0)
            v_val = tl.load(v_src, mask=mask_2d, other=0.0)

            k_dst = (
                K_pool
                + phys_page[:, None].to(tl.int64) * stride_kp
                + h_kv.to(tl.int64) * stride_kh
                + page_off[:, None].to(tl.int64) * stride_kl
                + offs_d[None, :].to(tl.int64) * stride_kd
            )
            v_dst = (
                V_pool
                + phys_page[:, None].to(tl.int64) * stride_vp
                + h_kv.to(tl.int64) * stride_vh
                + page_off[:, None].to(tl.int64) * stride_vl
                + offs_d[None, :].to(tl.int64) * stride_vd
            )
            tl.store(k_dst, k_val.to(K_pool.dtype.element_ty), mask=mask_2d)
            tl.store(v_dst, v_val.to(V_pool.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _paged_flash_decode_s1_kernel(
        Q,
        K_pool,
        V_pool,
        Mid_O,
        Mid_LSE,
        SlotIds,
        BlockTable,
        SeqLens,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kp,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vp,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_sid,
        stride_sl,
        stride_bt_s,
        stride_bt_p,
        scale,
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCKS_PER_PAGE: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        raw_seq_len = tl.load(SeqLens + b.to(tl.int64) * stride_sl).to(tl.int32)

        row_valid = (
            (slot_id != dummy_slot)
            & (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (raw_seq_len > 0)
        )
        seq_len = tl.where(row_valid, raw_seq_len, 0)
        n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE

        offs_g = tl.arange(0, G_PAD)
        mask_g = offs_g < G
        offs_d = tl.arange(0, D_PAD)
        mask_d = offs_d < D
        h_q_offs = h_kv.to(tl.int64) * G + offs_g.to(tl.int64)

        # Boundary-invariant cyclic page striping: split pid_s processes pages
        # pid_s, pid_s + NUM_SPLITS, pid_s + 2*NUM_SPLITS, ... < n_pages.
        if pid_s >= n_pages:
            lse_ptrs = (
                Mid_LSE
                + b.to(tl.int64) * stride_lb
                + h_q_offs.to(tl.int64) * stride_lh
                + pid_s.to(tl.int64) * stride_ls
            )
            tl.store(
                lse_ptrs,
                tl.full((G_PAD,), float("-inf"), dtype=tl.float32),
                mask=mask_g,
            )
            o_ptrs = (
                Mid_O
                + b.to(tl.int64) * stride_ob
                + h_q_offs[:, None].to(tl.int64) * stride_oh
                + pid_s.to(tl.int64) * stride_os
                + offs_d[None, :].to(tl.int64) * stride_od
            )
            tl.store(
                o_ptrs,
                tl.zeros((G_PAD, D_PAD), dtype=tl.float32),
                mask=mask_g[:, None] & mask_d[None, :],
            )
            return

        n_my_pages = (n_pages - 1 - pid_s) // NUM_SPLITS + 1

        q_ptrs = (
            Q
            + b.to(tl.int64) * stride_qb
            + h_q_offs[:, None].to(tl.int64) * stride_qh
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)

        m_i = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc = tl.zeros((G_PAD, D_PAD), dtype=tl.float32)

        for p_iter in range(0, n_my_pages):
            page_idx = pid_s + p_iter * NUM_SPLITS
            page_in_bounds = page_idx < max_pages
            bt_ptr = (
                BlockTable
                + slot_id.to(tl.int64) * stride_bt_s
                + page_idx.to(tl.int64) * stride_bt_p
            )
            phys_page = tl.load(bt_ptr, mask=page_in_bounds, other=-1)
            page_valid = page_in_bounds & (phys_page >= 0) & (phys_page < num_pages)

            for sub in tl.static_range(0, BLOCKS_PER_PAGE):
                in_page_start = sub * BLOCK_N
                n_start = page_idx * PAGE_SIZE + in_page_start
                offs_n = n_start + tl.arange(0, BLOCK_N)
                offs_in_page = in_page_start + tl.arange(0, BLOCK_N)

                mask_n = (offs_n < seq_len) & page_valid
                mask_kv = mask_n[:, None] & mask_d[None, :]

                k_ptrs = (
                    K_pool
                    + phys_page.to(tl.int64) * stride_kp
                    + h_kv.to(tl.int64) * stride_kh
                    + offs_in_page[:, None].to(tl.int64) * stride_kl
                    + offs_d[None, :].to(tl.int64) * stride_kd
                )
                k = tl.load(k_ptrs, mask=mask_kv, other=0.0)

                qk = (tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale).to(tl.float32)
                qk = tl.where(mask_n[None, :], qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
                alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new_safe), 0.0)
                p = tl.where(mask_n[None, :], tl.exp(qk - m_new_safe[:, None]), 0.0)
                l_new = l_i * alpha + tl.sum(p, axis=1)

                v_ptrs = (
                    V_pool
                    + phys_page.to(tl.int64) * stride_vp
                    + h_kv.to(tl.int64) * stride_vh
                    + offs_in_page[:, None].to(tl.int64) * stride_vl
                    + offs_d[None, :].to(tl.int64) * stride_vd
                )
                v = tl.load(v_ptrs, mask=mask_kv, other=0.0)

                acc = acc * alpha[:, None] + tl.dot(
                    p.to(v.dtype), v, out_dtype=tl.float32
                )
                m_i = m_new
                l_i = l_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_safe), float("-inf"))

        lse_ptrs = (
            Mid_LSE
            + b.to(tl.int64) * stride_lb
            + h_q_offs.to(tl.int64) * stride_lh
            + pid_s.to(tl.int64) * stride_ls
        )
        tl.store(lse_ptrs, lse, mask=mask_g)
        o_ptrs = (
            Mid_O
            + b.to(tl.int64) * stride_ob
            + h_q_offs[:, None].to(tl.int64) * stride_oh
            + pid_s.to(tl.int64) * stride_os
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, acc, mask=mask_g[:, None] & mask_d[None, :])

    @triton.jit
    def _paged_flash_decode_s2_kernel(
        Mid_O,
        Mid_LSE,
        Out,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_yb,
        stride_yh,
        stride_yd,
        H_Q: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        b = pid_bh // H_Q
        h = pid_bh % H_Q

        offs_s = tl.arange(0, NUM_SPLITS_PAD)
        mask_s = offs_s < NUM_SPLITS
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D

        lse_ptrs = (
            Mid_LSE
            + b.to(tl.int64) * stride_lb
            + h.to(tl.int64) * stride_lh
            + offs_s.to(tl.int64) * stride_ls
        )
        lse = tl.load(lse_ptrs, mask=mask_s, other=float("-inf"))
        m_max = tl.max(lse, axis=0)
        m_safe = tl.where(m_max > float("-inf"), m_max, 0.0)
        valid_s = mask_s & (lse > float("-inf"))
        w = tl.where(valid_s, tl.exp(lse - m_safe), 0.0)
        w_sum = tl.sum(w, axis=0)
        w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

        o_ptrs = (
            Mid_O
            + b.to(tl.int64) * stride_ob
            + h.to(tl.int64) * stride_oh
            + offs_s[:, None].to(tl.int64) * stride_os
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        mid_o = tl.load(o_ptrs, mask=mask_s[:, None] & mask_d[None, :], other=0.0)
        out = tl.sum(mid_o * w_norm[:, None], axis=0)

        y_ptrs = (
            Out
            + b.to(tl.int64) * stride_yb
            + h.to(tl.int64) * stride_yh
            + offs_d.to(tl.int64) * stride_yd
        )
        tl.store(y_ptrs, out.to(Out.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _paged_flash_verify_s1_kernel(
        Q,
        K_pool,
        V_pool,
        Mid_O,
        Mid_LSE,
        SlotIds,
        BlockTable,
        BaseSeqLens,
        stride_qb,
        stride_qh,
        stride_qk,
        stride_qd,
        stride_kp,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vp,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_ok,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lk,
        stride_ls,
        stride_sid,
        stride_bl,
        stride_bt_s,
        stride_bt_p,
        scale,
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        K_Q: tl.constexpr,
        BLOCK_QM: tl.constexpr,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCKS_PER_PAGE: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        # critical L2-SHARED GRID ORDER: pid_qm on axis 0 (innermost) so all
        # num_qm_tiles CTAs for the exact same (bh, split) launch simultaneously
        # on adjacent SMs and hit H100's 50 MB L2 cache at 12 TB/s (1.0x HBM read).
        pid_qm = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_bh = tl.program_id(2).to(tl.int64)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        raw_base_len = tl.load(BaseSeqLens + b.to(tl.int64) * stride_bl).to(tl.int32)

        row_valid = (
            (slot_id != dummy_slot)
            & (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (raw_base_len >= 0)
        )
        base_len = tl.where(row_valid, raw_base_len, 0)
        total_len = tl.where(row_valid, raw_base_len + K_Q, 0)
        n_pages = (total_len + PAGE_SIZE - 1) // PAGE_SIZE

        offs_m = pid_qm * BLOCK_QM + tl.arange(0, BLOCK_QM)
        mask_m = offs_m < (K_Q * G)
        q_k_idx = offs_m // G
        q_g_idx = offs_m % G
        h_q_offs = h_kv.to(tl.int64) * G + q_g_idx.to(tl.int64)

        offs_d = tl.arange(0, D_PAD)
        mask_d = offs_d < D

        if pid_s >= n_pages:
            lse_ptrs = (
                Mid_LSE
                + b.to(tl.int64) * stride_lb
                + h_q_offs.to(tl.int64) * stride_lh
                + q_k_idx.to(tl.int64) * stride_lk
                + pid_s.to(tl.int64) * stride_ls
            )
            tl.store(
                lse_ptrs,
                tl.full((BLOCK_QM,), float("-inf"), dtype=tl.float32),
                mask=mask_m,
            )
            o_ptrs = (
                Mid_O
                + b.to(tl.int64) * stride_ob
                + h_q_offs[:, None].to(tl.int64) * stride_oh
                + q_k_idx[:, None].to(tl.int64) * stride_ok
                + pid_s.to(tl.int64) * stride_os
                + offs_d[None, :].to(tl.int64) * stride_od
            )
            tl.store(
                o_ptrs,
                tl.zeros((BLOCK_QM, D_PAD), dtype=tl.float32),
                mask=mask_m[:, None] & mask_d[None, :],
            )
            return

        n_my_pages = (n_pages - 1 - pid_s) // NUM_SPLITS + 1

        q_ptrs = (
            Q
            + b.to(tl.int64) * stride_qb
            + h_q_offs[:, None].to(tl.int64) * stride_qh
            + q_k_idx[:, None].to(tl.int64) * stride_qk
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        causal_limit = base_len + q_k_idx
        RCP_LN2: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        scale_log2 = scale * RCP_LN2

        m_i = tl.full((BLOCK_QM,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_QM,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_QM, D_PAD), dtype=tl.float32)

        # Flat single-level block loop (no static_range unrolling of 4 sub-blocks):
        # keeps SMEM staging to 1x K/V buffer so BLOCK_QM=128 + num_stages=2/3 fits in <=160 KB on H100
        n_my_blocks = n_my_pages * BLOCKS_PER_PAGE
        for blk_iter in range(0, n_my_blocks):
            p_iter = blk_iter // BLOCKS_PER_PAGE
            sub = blk_iter % BLOCKS_PER_PAGE
            page_idx = pid_s + p_iter * NUM_SPLITS
            page_in_bounds = page_idx < max_pages
            bt_ptr = (
                BlockTable
                + slot_id.to(tl.int64) * stride_bt_s
                + page_idx.to(tl.int64) * stride_bt_p
            )
            phys_page = tl.load(bt_ptr, mask=page_in_bounds, other=-1)
            page_valid = page_in_bounds & (phys_page >= 0) & (phys_page < num_pages)
            phys_safe = tl.where(page_valid, phys_page, 0)

            in_page_start = sub * BLOCK_N
            n_start = page_idx * PAGE_SIZE + in_page_start
            offs_n = n_start + tl.arange(0, BLOCK_N)
            offs_in_page = in_page_start + tl.arange(0, BLOCK_N)

            mask_n = (offs_n < total_len) & page_valid
            mask_kv = mask_n[:, None] & mask_d[None, :]

            k_ptrs = (
                K_pool
                + phys_safe.to(tl.int64) * stride_kp
                + h_kv.to(tl.int64) * stride_kh
                + offs_in_page[:, None].to(tl.int64) * stride_kl
                + offs_d[None, :].to(tl.int64) * stride_kd
            )
            k = tl.load(k_ptrs, mask=mask_kv, other=0.0)

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            mask_mn = mask_n[None, :] & (offs_n[None, :] <= causal_limit[:, None])
            qk = tl.where(mask_mn, qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_new_safe), 0.0)
            p = tl.where(mask_mn, tl.math.exp2(qk - m_new_safe[:, None]), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=1)

            v_ptrs = (
                V_pool
                + phys_safe.to(tl.int64) * stride_vp
                + h_kv.to(tl.int64) * stride_vh
                + offs_in_page[:, None].to(tl.int64) * stride_vl
                + offs_d[None, :].to(tl.int64) * stride_vd
            )
            v = tl.load(v_ptrs, mask=mask_kv, other=0.0)

            acc = acc * alpha[:, None] + tl.dot(
                p.to(v.dtype), v, out_dtype=tl.float32
            )
            m_i = m_new
            l_i = l_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse = tl.where(l_i > 0.0, (m_i + tl.math.log2(l_safe)) * LN2, float("-inf"))

        lse_ptrs = (
            Mid_LSE
            + b.to(tl.int64) * stride_lb
            + h_q_offs.to(tl.int64) * stride_lh
            + q_k_idx.to(tl.int64) * stride_lk
            + pid_s.to(tl.int64) * stride_ls
        )
        tl.store(lse_ptrs, lse, mask=mask_m)
        o_ptrs = (
            Mid_O
            + b.to(tl.int64) * stride_ob
            + h_q_offs[:, None].to(tl.int64) * stride_oh
            + q_k_idx[:, None].to(tl.int64) * stride_ok
            + pid_s.to(tl.int64) * stride_os
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, acc, mask=mask_m[:, None] & mask_d[None, :])

    @triton.jit
    def _paged_flash_verify_s2_kernel(
        Mid_O,
        Mid_LSE,
        Out,
        stride_ob,
        stride_oh,
        stride_ok,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lk,
        stride_ls,
        stride_yb,
        stride_yk,
        stride_yh,
        stride_yd,
        H_Q: tl.constexpr,
        K_Q: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        k_idx = pid_bhk % K_Q
        bh = pid_bhk // K_Q
        h = bh % H_Q
        b = bh // H_Q

        offs_s = tl.arange(0, NUM_SPLITS_PAD)
        mask_s = offs_s < NUM_SPLITS
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D

        lse_ptrs = (
            Mid_LSE
            + b.to(tl.int64) * stride_lb
            + h.to(tl.int64) * stride_lh
            + k_idx.to(tl.int64) * stride_lk
            + offs_s.to(tl.int64) * stride_ls
        )
        lse = tl.load(lse_ptrs, mask=mask_s, other=float("-inf"))
        m_max = tl.max(lse, axis=0)
        m_safe = tl.where(m_max > float("-inf"), m_max, 0.0)
        valid_s = mask_s & (lse > float("-inf"))
        w = tl.where(valid_s, tl.exp(lse - m_safe), 0.0)
        w_sum = tl.sum(w, axis=0)
        w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

        o_ptrs = (
            Mid_O
            + b.to(tl.int64) * stride_ob
            + h.to(tl.int64) * stride_oh
            + k_idx.to(tl.int64) * stride_ok
            + offs_s[:, None].to(tl.int64) * stride_os
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        mid_o = tl.load(o_ptrs, mask=mask_s[:, None] & mask_d[None, :], other=0.0)
        out = tl.sum(mid_o * w_norm[:, None], axis=0)

        y_ptrs = (
            Out
            + b.to(tl.int64) * stride_yb
            + k_idx.to(tl.int64) * stride_yk
            + h.to(tl.int64) * stride_yh
            + offs_d.to(tl.int64) * stride_yd
        )
        tl.store(y_ptrs, out.to(Out.dtype.element_ty), mask=mask_d)


# ---------------------------------------------------------------------------
# PyTorch Fallbacks & Reference Implementations
# ---------------------------------------------------------------------------


def _paged_kv_scatter_decode_torch(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    write_pos: torch.Tensor,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> None:
    k_in = k_new.squeeze(2) if k_new.ndim == 4 else k_new
    v_in = v_new.squeeze(2) if v_new.ndim == 4 else v_new
    if k_in.shape[0] == 0:
        return

    max_slots_rows, max_pages = block_table.shape
    num_pages = k_pool.shape[0]

    slot_l = slot_ids.to(torch.long)
    pos_l = write_pos.to(torch.long)
    valid = (
        (slot_l != dummy_slot)
        & (slot_l >= 0)
        & (slot_l < max_slots_rows)
        & (pos_l >= 0)
    )
    page_idx = torch.div(pos_l, page_size, rounding_mode="floor")
    page_off = pos_l - page_idx * page_size
    valid = valid & (page_idx < max_pages)

    if not bool(valid.any()):
        return

    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]
    pidx_act = page_idx[b_idx]
    poff_act = page_off[b_idx]

    phys = block_table[s_act, pidx_act].to(torch.long)
    phys_valid = (phys >= 0) & (phys < num_pages)
    if not bool(phys_valid.any()):
        return

    b_idx = b_idx[phys_valid]
    phys = phys[phys_valid]
    poff_act = poff_act[phys_valid]

    k_pool[phys, :, poff_act, :] = k_in[b_idx].to(k_pool.dtype)
    v_pool[phys, :, poff_act, :] = v_in[b_idx].to(v_pool.dtype)


def _paged_kv_scatter_verify_torch(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    write_pos: torch.Tensor,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> None:
    B, _H_kv, K, _D = k_new.shape
    if B == 0 or K == 0:
        return

    max_slots_rows, max_pages = block_table.shape
    num_pages = k_pool.shape[0]
    device = k_new.device
    j_offs = torch.arange(K, device=device, dtype=torch.long)

    for b in range(B):
        sid = int(slot_ids[b].item())
        base = int(write_pos[b].item())
        if sid == dummy_slot or sid < 0 or sid >= max_slots_rows or base < 0:
            continue

        pos = base + j_offs
        pidx = torch.div(pos, page_size, rounding_mode="floor")
        poff = pos - pidx * page_size
        in_bt = pidx < max_pages
        if not bool(in_bt.any()):
            continue

        j_v = j_offs[in_bt]
        pidx_v = pidx[in_bt]
        poff_v = poff[in_bt]
        phys = block_table[sid, pidx_v].to(torch.long)
        phys_ok = (phys >= 0) & (phys < num_pages)
        if not bool(phys_ok.any()):
            continue

        j_v = j_v[phys_ok]
        phys = phys[phys_ok]
        poff_v = poff_v[phys_ok]
        k_pool[phys, :, poff_v, :] = (
            k_new[b].index_select(1, j_v).permute(1, 0, 2).to(k_pool.dtype)
        )
        v_pool[phys, :, poff_v, :] = (
            v_new[b].index_select(1, j_v).permute(1, 0, 2).to(v_pool.dtype)
        )


def _paged_kv_scatter_prefill_torch(
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    start_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    left_pads: torch.Tensor,
    page_size: int = 128,
) -> None:
    B, _H_kv, L, _D = k_pref.shape
    if B == 0 or L == 0:
        return

    max_slots_rows, max_pages = block_table.shape
    num_pages = k_pool.shape[0]
    device = k_pref.device

    for b in range(B):
        sid = int(slot_ids[b].item())
        slen = int(seq_lens[b].item())
        spos = int(start_pos[b].item())
        lpad = int(left_pads[b].item())
        if sid < 0 or sid >= max_slots_rows or slen <= 0 or spos < 0:
            continue

        t = torch.arange(slen, device=device, dtype=torch.long)
        src_pos = lpad + t
        dst_pos = spos + t
        pidx = torch.div(dst_pos, page_size, rounding_mode="floor")
        poff = dst_pos - pidx * page_size
        valid = (src_pos >= 0) & (src_pos < L) & (pidx >= 0) & (pidx < max_pages)
        if not bool(valid.any()):
            continue

        src_pos = src_pos[valid]
        pidx = pidx[valid]
        poff = poff[valid]
        phys = block_table[sid, pidx].to(torch.long)
        phys_ok = (phys >= 0) & (phys < num_pages)
        if not bool(phys_ok.any()):
            continue

        src_pos = src_pos[phys_ok]
        phys = phys[phys_ok]
        poff = poff[phys_ok]

        k_src = k_pref[b].index_select(1, src_pos).permute(1, 0, 2).to(k_pool.dtype)
        v_src = v_pref[b].index_select(1, src_pos).permute(1, 0, 2).to(v_pool.dtype)
        k_pool[phys, :, poff, :] = k_src
        v_pool[phys, :, poff, :] = v_src


def paged_flash_decode_ref(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Pure PyTorch eager reference for paged GQA decode attention."""
    q2 = q.squeeze(2) if q.ndim == 4 else q
    B_pad, H_q, D = q2.shape
    num_pages, H_kv, pool_page_size, D_kv = k_pool.shape
    if D_kv != D:
        raise ValueError(f"Head dim mismatch: q D={D} vs k_pool D={D_kv}")
    if pool_page_size != page_size:
        raise ValueError(
            f"page_size mismatch: arg={page_size} vs k_pool.shape[2]={pool_page_size}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    G = H_q // H_kv
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)

    out = torch.zeros((B_pad, 1, H_q, D), dtype=q.dtype, device=q.device)
    if B_pad == 0:
        return out

    max_slots_rows, max_pages = block_table.shape
    device = q.device

    for b in range(B_pad):
        sid = int(slot_ids[b].item())
        slen = int(seq_lens[b].item())
        if sid == dummy_slot or sid < 0 or sid >= max_slots_rows or slen <= 0:
            continue

        pos = torch.arange(slen, device=device, dtype=torch.long)
        pidx = torch.div(pos, page_size, rounding_mode="floor")
        poff = pos - pidx * page_size
        in_bt = pidx < max_pages
        safe_pidx = torch.where(in_bt, pidx, torch.zeros_like(pidx))
        phys = block_table[sid, safe_pidx].to(torch.long)
        tok_valid = in_bt & (phys >= 0) & (phys < num_pages)
        if not bool(tok_valid.any()):
            continue

        valid_phys = phys[tok_valid]
        valid_poff = poff[tok_valid]
        k_b = k_pool[valid_phys, :, valid_poff, :].permute(1, 0, 2).float()
        v_b = v_pool[valid_phys, :, valid_poff, :].permute(1, 0, 2).float()
        if G > 1:
            k_b = k_b.repeat_interleave(G, dim=0)
            v_b = v_b.repeat_interleave(G, dim=0)

        q_b = q2[b].float()
        scores = torch.einsum("hd,hnd->hn", q_b, k_b) * sc
        probs = torch.softmax(scores, dim=-1)
        o_b = torch.einsum("hn,hnd->hd", probs, v_b)
        out[b, 0] = o_b.to(q.dtype)

    return out


def paged_flash_verify_ref(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    base_seq_lens: torch.Tensor,
    scale: float | None = None,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Pure PyTorch eager causal reference for multi-query paged GQA FlashVerify."""
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q [B, H_q, K, D], got {q.shape}")
    B, H_q, K, D = q.shape
    num_pages, H_kv, pool_page_size, D_kv = k_pool.shape
    if D_kv != D or pool_page_size != page_size:
        raise ValueError(
            f"Pool shape {tuple(k_pool.shape)} incompatible with q {tuple(q.shape)} and page_size={page_size}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    G = H_q // H_kv
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)

    out = torch.zeros((B, K, H_q, D), dtype=q.dtype, device=q.device)
    if B == 0 or K == 0:
        return out

    max_slots_rows, max_pages = block_table.shape
    device = q.device

    for b in range(B):
        sid = int(slot_ids[b].item())
        base = int(base_seq_lens[b].item())
        if sid == dummy_slot or sid < 0 or sid >= max_slots_rows or base < 0:
            continue

        total_len = base + K
        pos = torch.arange(total_len, device=device, dtype=torch.long)
        pidx = torch.div(pos, page_size, rounding_mode="floor")
        poff = pos - pidx * page_size
        in_bt = pidx < max_pages
        safe_pidx = torch.where(in_bt, pidx, torch.zeros_like(pidx))
        phys = block_table[sid, safe_pidx].to(torch.long)
        tok_valid = in_bt & (phys >= 0) & (phys < num_pages)
        if not bool(tok_valid.any()):
            continue

        valid_pos = pos[tok_valid]
        valid_phys = phys[tok_valid]
        valid_poff = poff[tok_valid]
        k_b = k_pool[valid_phys, :, valid_poff, :].permute(1, 0, 2).float()
        v_b = v_pool[valid_phys, :, valid_poff, :].permute(1, 0, 2).float()
        if G > 1:
            k_b = k_b.repeat_interleave(G, dim=0)
            v_b = v_b.repeat_interleave(G, dim=0)

        q_b = q[b].float()  # [H_q, K, D]
        scores = torch.einsum("hkd,hnd->hkn", q_b, k_b) * sc
        j_idx = torch.arange(K, device=device, dtype=torch.long)
        causal_mask = valid_pos[None, :] <= (base + j_idx[:, None])  # [K, N_valid]
        scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        has_any = causal_mask.any(dim=-1)  # [K]
        safe_scores = torch.where(has_any[None, :, None], scores, torch.zeros_like(scores))
        probs = torch.softmax(safe_scores, dim=-1) * has_any[None, :, None].float()
        o_b = torch.einsum("hkn,hnd->khd", probs, v_b)
        out[b] = o_b.to(q.dtype)

    return out


def _paged_flash_decode_torch(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    num_splits: int,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Two-stage cyclic-page-striped Split-KV GQA FlashDecode PyTorch fallback."""
    q2 = q.squeeze(2) if q.ndim == 4 else q
    B_pad, H_q, D = q2.shape
    num_pages, H_kv, _pool_ps, _D_kv = k_pool.shape
    G = H_q // H_kv
    block_n = _choose_block_n(page_size)
    if block_n == 0:
        return paged_flash_decode_ref(
            q,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            seq_lens,
            scale=scale,
            page_size=page_size,
            dummy_slot=dummy_slot,
        )

    if B_pad == 0:
        return torch.empty((0, 1, H_q, D), dtype=q.dtype, device=q.device)

    blocks_per_page = page_size // block_n
    max_slots_rows, max_pages = block_table.shape
    mid_lse[:B_pad, :, :num_splits].fill_(float("-inf"))
    mid_o[:B_pad, :, :num_splits, :].zero_()

    # Stage 1: Cyclic page striping (page_idx = pid_s, pid_s + num_splits, ...)
    for b in range(B_pad):
        sid = int(slot_ids[b].item())
        slen = int(seq_lens[b].item())
        if sid == dummy_slot or sid < 0 or sid >= max_slots_rows or slen <= 0:
            continue

        n_pages = (slen + page_size - 1) // page_size
        q_b = q2[b].float().view(H_kv, G, D)

        for pid_s in range(min(num_splits, n_pages)):
            m_i = torch.full((H_kv, G), float("-inf"), dtype=torch.float32, device=q.device)
            l_i = torch.zeros((H_kv, G), dtype=torch.float32, device=q.device)
            acc = torch.zeros((H_kv, G, D), dtype=torch.float32, device=q.device)

            for page_idx in range(pid_s, n_pages, num_splits):
                if page_idx >= max_pages:
                    continue
                phys_page = int(block_table[sid, page_idx].item())
                if phys_page < 0 or phys_page >= num_pages:
                    continue

                for sub in range(blocks_per_page):
                    in_page_start = sub * block_n
                    n_start = page_idx * page_size + in_page_start
                    if n_start >= slen:
                        continue
                    valid_n = min(block_n, slen - n_start)
                    k_blk = k_pool[
                        phys_page, :, in_page_start : in_page_start + valid_n, :
                    ].float()
                    v_blk = v_pool[
                        phys_page, :, in_page_start : in_page_start + valid_n, :
                    ].float()

                    qk = torch.einsum("hgd,hnd->hgn", q_b, k_blk) * scale
                    m_ij = qk.max(dim=-1).values
                    m_new = torch.maximum(m_i, m_ij)
                    m_new_safe = torch.where(
                        m_new > float("-inf"), m_new, torch.zeros_like(m_new)
                    )
                    alpha = torch.where(
                        m_i > float("-inf"),
                        torch.exp(m_i - m_new_safe),
                        torch.zeros_like(m_i),
                    )
                    p = torch.exp(qk - m_new_safe.unsqueeze(-1))
                    l_new = l_i * alpha + p.sum(dim=-1)
                    acc = acc * alpha.unsqueeze(-1) + torch.einsum("hgn,hnd->hgd", p, v_blk)
                    m_i = m_new
                    l_i = l_new

            inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))
            acc = acc * inv_l.unsqueeze(-1)
            l_safe = torch.where(l_i > 0.0, l_i, torch.ones_like(l_i))
            lse = torch.where(
                l_i > 0.0,
                m_i + torch.log(l_safe),
                torch.full_like(m_i, float("-inf")),
            )
            mid_o[b, :, pid_s, :] = acc.reshape(H_q, D)
            mid_lse[b, :, pid_s] = lse.reshape(H_q)

    # Stage 2: Combine splits via log-sum-exp weights
    lse_s = mid_lse[:B_pad, :, :num_splits].float()
    m_max = lse_s.max(dim=-1, keepdim=True).values
    m_safe = torch.where(m_max > float("-inf"), m_max, torch.zeros_like(m_max))
    w = torch.where(
        lse_s > float("-inf"),
        torch.exp(lse_s - m_safe),
        torch.zeros_like(lse_s),
    )
    w_sum = w.sum(dim=-1, keepdim=True)
    w_norm = torch.where(w_sum > 0.0, w / w_sum, torch.zeros_like(w))

    out = (mid_o[:B_pad, :, :num_splits, :].float() * w_norm.unsqueeze(-1)).sum(dim=2)
    return out.to(q.dtype).unsqueeze(1)


def _paged_flash_verify_torch(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    base_seq_lens: torch.Tensor,
    scale: float,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    num_splits: int,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Two-stage cyclic-page-striped multi-query causal FlashVerify PyTorch fallback."""
    B, H_q, K, D = q.shape
    num_pages, H_kv, _pool_ps, _D_kv = k_pool.shape
    G = H_q // H_kv
    block_n = _choose_block_n(page_size)
    if block_n == 0:
        return paged_flash_verify_ref(
            q,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            base_seq_lens,
            scale=scale,
            page_size=page_size,
            dummy_slot=dummy_slot,
        )

    if B == 0 or K == 0:
        return torch.empty((B, K, H_q, D), dtype=q.dtype, device=q.device)

    blocks_per_page = page_size // block_n
    max_slots_rows, max_pages = block_table.shape
    device = q.device
    mid_lse[:B, :, :K, :num_splits].fill_(float("-inf"))
    mid_o[:B, :, :K, :num_splits, :].zero_()

    j_idx = torch.arange(K, device=device, dtype=torch.long)

    # Stage 1: Cyclic page striping with shared K/V block dotted against all (K, G) queries
    for b in range(B):
        sid = int(slot_ids[b].item())
        base = int(base_seq_lens[b].item())
        if sid == dummy_slot or sid < 0 or sid >= max_slots_rows or base < 0:
            continue

        total_len = base + K
        n_pages = (total_len + page_size - 1) // page_size
        q_b = q[b].float().view(H_kv, G, K, D)
        causal_limit = base + j_idx  # [K]

        for pid_s in range(min(num_splits, n_pages)):
            m_i = torch.full((H_kv, G, K), float("-inf"), dtype=torch.float32, device=device)
            l_i = torch.zeros((H_kv, G, K), dtype=torch.float32, device=device)
            acc = torch.zeros((H_kv, G, K, D), dtype=torch.float32, device=device)

            for page_idx in range(pid_s, n_pages, num_splits):
                if page_idx >= max_pages:
                    continue
                phys_page = int(block_table[sid, page_idx].item())
                if phys_page < 0 or phys_page >= num_pages:
                    continue

                for sub in range(blocks_per_page):
                    in_page_start = sub * block_n
                    n_start = page_idx * page_size + in_page_start
                    if n_start >= total_len:
                        continue
                    valid_n = min(block_n, total_len - n_start)
                    k_blk = k_pool[
                        phys_page, :, in_page_start : in_page_start + valid_n, :
                    ].float()
                    v_blk = v_pool[
                        phys_page, :, in_page_start : in_page_start + valid_n, :
                    ].float()

                    offs_n = n_start + torch.arange(valid_n, device=device, dtype=torch.long)
                    mask_kn = offs_n[None, :] <= causal_limit[:, None]  # [K, valid_n]

                    qk = torch.einsum("hgkd,hnd->hgkn", q_b, k_blk) * scale
                    qk = qk.masked_fill(~mask_kn[None, None, :, :], float("-inf"))

                    m_ij = qk.max(dim=-1).values
                    m_new = torch.maximum(m_i, m_ij)
                    m_new_safe = torch.where(
                        m_new > float("-inf"), m_new, torch.zeros_like(m_new)
                    )
                    alpha = torch.where(
                        m_i > float("-inf"),
                        torch.exp(m_i - m_new_safe),
                        torch.zeros_like(m_i),
                    )
                    p = torch.where(
                        mask_kn[None, None, :, :],
                        torch.exp(qk - m_new_safe.unsqueeze(-1)),
                        torch.zeros_like(qk),
                    )
                    l_new = l_i * alpha + p.sum(dim=-1)
                    acc = acc * alpha.unsqueeze(-1) + torch.einsum(
                        "hgkn,hnd->hgkd", p, v_blk
                    )
                    m_i = m_new
                    l_i = l_new

            inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))
            acc = acc * inv_l.unsqueeze(-1)
            l_safe = torch.where(l_i > 0.0, l_i, torch.ones_like(l_i))
            lse = torch.where(
                l_i > 0.0,
                m_i + torch.log(l_safe),
                torch.full_like(m_i, float("-inf")),
            )
            mid_o[b, :, :K, pid_s, :] = acc.reshape(H_q, K, D)
            mid_lse[b, :, :K, pid_s] = lse.reshape(H_q, K)

    # Stage 2: Combine splits -> [B, K, H_q, D]
    lse_s = mid_lse[:B, :, :K, :num_splits].float()
    m_max = lse_s.max(dim=-1, keepdim=True).values
    m_safe = torch.where(m_max > float("-inf"), m_max, torch.zeros_like(m_max))
    w = torch.where(
        lse_s > float("-inf"),
        torch.exp(lse_s - m_safe),
        torch.zeros_like(lse_s),
    )
    w_sum = w.sum(dim=-1, keepdim=True)
    w_norm = torch.where(w_sum > 0.0, w / w_sum, torch.zeros_like(w))

    out_bhkd = (mid_o[:B, :, :K, :num_splits, :].float() * w_norm.unsqueeze(-1)).sum(dim=3)
    return out_bhkd.permute(0, 2, 1, 3).contiguous().to(q.dtype)


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------


def paged_kv_scatter_decode(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    write_pos: torch.Tensor,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> None:
    """Scatter 1 decoded KV token per active batch row into the paged KV pool."""
    if k_new.ndim == 4:
        if k_new.shape[2] != 1 or v_new.shape[2] != 1:
            raise ValueError(
                f"Expected seq dim == 1 for 4D decode KV, got {k_new.shape} and {v_new.shape}"
            )
        k3 = k_new.squeeze(2)
        v3 = v_new.squeeze(2)
    elif k_new.ndim == 3 and v_new.ndim == 3:
        k3 = k_new
        v3 = v_new
    else:
        raise ValueError(
            f"k_new/v_new must be 3D or 4D, got {k_new.shape} and {v_new.shape}"
        )

    B_pad, H_kv, D = k3.shape
    if B_pad == 0:
        return
    num_pages, pool_h, pool_ps, pool_d = k_pool.shape
    if pool_h != H_kv or pool_ps != page_size or pool_d != D:
        raise ValueError(
            f"Pool shape {tuple(k_pool.shape)} incompatible with k_new {tuple(k3.shape)} and page_size={page_size}"
        )

    if not _can_use_triton(k3, v3, k_pool, v_pool, slot_ids, block_table, write_pos):
        _paged_kv_scatter_decode_torch(
            k3,
            v3,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            write_pos,
            page_size=page_size,
            dummy_slot=dummy_slot,
        )
        return

    D_PAD = max(16, _next_power_of_2(D))
    max_slots_rows, max_pages = block_table.shape
    _paged_kv_scatter_decode_kernel[(B_pad * H_kv,)](
        k3,
        v3,
        k_pool,
        v_pool,
        slot_ids,
        block_table,
        write_pos,
        k3.stride(0),
        k3.stride(1),
        k3.stride(2),
        v3.stride(0),
        v3.stride(1),
        v3.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        v_pool.stride(3),
        slot_ids.stride(0),
        write_pos.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV=H_kv,
        D=D,
        D_PAD=D_PAD,
        PAGE_SIZE=page_size,
        num_warps=4,
    )


def paged_kv_scatter_verify(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    write_pos: torch.Tensor,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> None:
    """Scatter K verified/draft KV tokens per active row into the paged KV pool."""
    if k_new.ndim == 3 and v_new.ndim == 3:
        k4 = k_new.unsqueeze(2)
        v4 = v_new.unsqueeze(2)
    elif k_new.ndim == 4 and v_new.ndim == 4:
        k4 = k_new
        v4 = v_new
    else:
        raise ValueError(
            f"k_new/v_new must be 4D [B, H_kv, K, D] (or 3D for K=1), got {k_new.shape} and {v_new.shape}"
        )

    B, H_kv, K, D = k4.shape
    if B == 0 or K == 0:
        return
    num_pages, pool_h, pool_ps, pool_d = k_pool.shape
    if pool_h != H_kv or pool_ps != page_size or pool_d != D:
        raise ValueError(
            f"Pool shape {tuple(k_pool.shape)} incompatible with k_new {tuple(k4.shape)} and page_size={page_size}"
        )

    if not _can_use_triton(k4, v4, k_pool, v_pool, slot_ids, block_table, write_pos):
        _paged_kv_scatter_verify_torch(
            k4,
            v4,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            write_pos,
            page_size=page_size,
            dummy_slot=dummy_slot,
        )
        return

    D_PAD = max(16, _next_power_of_2(D))
    max_slots_rows, max_pages = block_table.shape
    _paged_kv_scatter_verify_kernel[(B * H_kv, K)](
        k4,
        v4,
        k_pool,
        v_pool,
        slot_ids,
        block_table,
        write_pos,
        k4.stride(0),
        k4.stride(1),
        k4.stride(2),
        k4.stride(3),
        v4.stride(0),
        v4.stride(1),
        v4.stride(2),
        v4.stride(3),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        v_pool.stride(3),
        slot_ids.stride(0),
        write_pos.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV=H_kv,
        D=D,
        D_PAD=D_PAD,
        PAGE_SIZE=page_size,
        num_warps=4,
    )


def paged_kv_scatter_prefill(
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    start_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    left_pads: torch.Tensor,
    page_size: int = 128,
) -> None:
    """Scatter left-padded prefill KV tensors into the paged KV pool."""
    if k_pref.ndim != 4 or v_pref.ndim != 4:
        raise ValueError(
            f"k_pref/v_pref must be 4D [B, H_kv, L, D], got {k_pref.shape} and {v_pref.shape}"
        )
    B, H_kv, L, D = k_pref.shape
    if B == 0 or L == 0:
        return
    num_pages, pool_h, pool_ps, pool_d = k_pool.shape
    if pool_h != H_kv or pool_ps != page_size or pool_d != D:
        raise ValueError(
            f"Pool shape {tuple(k_pool.shape)} incompatible with k_pref {tuple(k_pref.shape)} and page_size={page_size}"
        )

    if not _can_use_triton(
        k_pref,
        v_pref,
        k_pool,
        v_pool,
        slot_ids,
        block_table,
        start_pos,
        seq_lens,
        left_pads,
    ):
        _paged_kv_scatter_prefill_torch(
            k_pref,
            v_pref,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            start_pos,
            seq_lens,
            left_pads,
            page_size=page_size,
        )
        return

    D_PAD = max(16, _next_power_of_2(D))
    BLOCK_T = 16
    max_slots_rows, max_pages = block_table.shape
    grid = (triton.cdiv(L, BLOCK_T), B * H_kv)
    _paged_kv_scatter_prefill_kernel[grid](
        k_pref,
        v_pref,
        k_pool,
        v_pool,
        slot_ids,
        block_table,
        start_pos,
        seq_lens,
        left_pads,
        k_pref.stride(0),
        k_pref.stride(1),
        k_pref.stride(2),
        k_pref.stride(3),
        v_pref.stride(0),
        v_pref.stride(1),
        v_pref.stride(2),
        v_pref.stride(3),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        v_pool.stride(3),
        slot_ids.stride(0),
        start_pos.stride(0),
        seq_lens.stride(0),
        left_pads.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        L,
        max_slots_rows,
        max_pages,
        num_pages,
        H_KV=H_kv,
        D=D,
        D_PAD=D_PAD,
        PAGE_SIZE=page_size,
        BLOCK_T=BLOCK_T,
        num_warps=4,
    )


def paged_flash_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    num_splits: int,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Boundary-invariant cyclic-page-striped Split-KV GQA FlashDecode (CUDA-Graph safe)."""
    if q.ndim == 4:
        if q.shape[2] != 1:
            raise ValueError(f"Expected q.shape[2] == 1 for decode, got {q.shape}")
        q2 = q.squeeze(2)
    elif q.ndim == 3:
        q2 = q
    else:
        raise ValueError(f"Expected 3D or 4D q, got {q.shape}")

    B_pad, H_q, D = q2.shape
    num_pages, H_kv, pool_ps, pool_d = k_pool.shape
    if pool_ps != page_size or pool_d != D:
        raise ValueError(
            f"Pool shape {tuple(k_pool.shape)} incompatible with q {tuple(q.shape)} and page_size={page_size}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    if (
        mid_o.shape[0] < B_pad
        or mid_o.shape[1] != H_q
        or mid_o.shape[2] < num_splits
        or mid_o.shape[3] != D
    ):
        raise ValueError(
            f"mid_o shape {tuple(mid_o.shape)} too small for (B={B_pad}, H_q={H_q}, S={num_splits}, D={D})"
        )
    if (
        mid_lse.shape[0] < B_pad
        or mid_lse.shape[1] != H_q
        or mid_lse.shape[2] < num_splits
    ):
        raise ValueError(
            f"mid_lse shape {tuple(mid_lse.shape)} too small for (B={B_pad}, H_q={H_q}, S={num_splits})"
        )

    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    if B_pad == 0:
        return torch.empty((0, 1, H_q, D), dtype=q.dtype, device=q.device)

    block_n = _choose_block_n(page_size)
    if block_n == 0 or not _can_use_triton(
        q2, k_pool, v_pool, slot_ids, block_table, seq_lens, mid_o, mid_lse
    ):
        return _paged_flash_decode_torch(
            q2,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            seq_lens,
            sc,
            mid_o,
            mid_lse,
            num_splits,
            page_size=page_size,
            dummy_slot=dummy_slot,
        )

    G = H_q // H_kv
    G_PAD = max(16, _next_power_of_2(G))
    D_PAD = max(16, _next_power_of_2(D))
    NUM_SPLITS_PAD = max(2, _next_power_of_2(num_splits))
    blocks_per_page = page_size // block_n
    max_slots_rows, max_pages = block_table.shape

    q_in = q2 if q2.dtype == k_pool.dtype else q2.to(k_pool.dtype)
    out = torch.empty((B_pad, H_q, D), dtype=q.dtype, device=q.device)

    _paged_flash_decode_s1_kernel[(B_pad * H_kv, num_splits)](
        q_in,
        k_pool,
        v_pool,
        mid_o,
        mid_lse,
        slot_ids,
        block_table,
        seq_lens,
        q_in.stride(0),
        q_in.stride(1),
        q_in.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        v_pool.stride(3),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        slot_ids.stride(0),
        seq_lens.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        sc,
        max_slots_rows,
        max_pages,
        num_pages,
        dummy_slot,
        H_KV=H_kv,
        G=G,
        G_PAD=G_PAD,
        D=D,
        D_PAD=D_PAD,
        PAGE_SIZE=page_size,
        BLOCK_N=block_n,
        BLOCKS_PER_PAGE=blocks_per_page,
        NUM_SPLITS=num_splits,
        num_warps=4,
        num_stages=2,
    )
    BLOCK_D = min(64, D_PAD)
    _paged_flash_decode_s2_kernel[(B_pad * H_q, triton.cdiv(D, BLOCK_D))](
        mid_o,
        mid_lse,
        out,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H_Q=H_q,
        D=D,
        BLOCK_D=BLOCK_D,
        NUM_SPLITS=num_splits,
        NUM_SPLITS_PAD=NUM_SPLITS_PAD,
        num_warps=4,
    )
    return out.unsqueeze(1)


def paged_flash_verify(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    block_table: torch.Tensor,
    base_seq_lens: torch.Tensor,
    scale: float,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    num_splits: int,
    page_size: int = 128,
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Tiled multi-query causal Split-KV GQA FlashVerify over a paged KV pool."""
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q [B, H_q, K, D], got {q.shape}")
    B, H_q, K, D = q.shape
    num_pages, H_kv, pool_ps, pool_d = k_pool.shape
    if pool_ps != page_size or pool_d != D:
        raise ValueError(
            f"Pool shape {tuple(k_pool.shape)} incompatible with q {tuple(q.shape)} and page_size={page_size}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    if (
        mid_o.shape[0] < B
        or mid_o.shape[1] != H_q
        or mid_o.shape[2] < K
        or mid_o.shape[3] < num_splits
        or mid_o.shape[4] != D
    ):
        raise ValueError(
            f"mid_o shape {tuple(mid_o.shape)} too small for (B={B}, H_q={H_q}, K={K}, S={num_splits}, D={D})"
        )
    if (
        mid_lse.shape[0] < B
        or mid_lse.shape[1] != H_q
        or mid_lse.shape[2] < K
        or mid_lse.shape[3] < num_splits
    ):
        raise ValueError(
            f"mid_lse shape {tuple(mid_lse.shape)} too small for (B={B}, H_q={H_q}, K={K}, S={num_splits})"
        )

    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    if B == 0 or K == 0:
        return torch.empty((B, K, H_q, D), dtype=q.dtype, device=q.device)

    G = H_q // H_kv
    M_total = K * G
    candidates = _build_verify_s1_candidates(D, M_total, page_size)
    if not candidates or not _can_use_triton(
        q, k_pool, v_pool, slot_ids, block_table, base_seq_lens, mid_o, mid_lse
    ):
        return _paged_flash_verify_torch(
            q,
            k_pool,
            v_pool,
            slot_ids,
            block_table,
            base_seq_lens,
            sc,
            mid_o,
            mid_lse,
            num_splits,
            page_size=page_size,
            dummy_slot=dummy_slot,
        )

    D_PAD = max(16, _next_power_of_2(D))
    NUM_SPLITS_PAD = max(2, _next_power_of_2(num_splits))
    max_slots_rows, max_pages = block_table.shape

    q_in = q if q.dtype == k_pool.dtype else q.to(k_pool.dtype)
    out = torch.empty((B, K, H_q, D), dtype=q.dtype, device=q.device)

    dev_idx = q.device.index if q.device.index is not None else 0
    cache_key = (dev_idx, D, M_total, page_size, k_pool.element_size())

    def _run_s1(cfg: tuple[int, int, int, int]) -> None:
        block_qm, block_n, n_warps, n_stages = cfg
        num_qm_tiles = triton.cdiv(M_total, block_qm)
        blocks_per_page = page_size // block_n
        # Grid order (num_qm_tiles, num_splits, B * H_kv): pid_qm innermost for L2 reuse
        _paged_flash_verify_s1_kernel[(num_qm_tiles, num_splits, B * H_kv)](
            q_in,
            k_pool,
            v_pool,
            mid_o,
            mid_lse,
            slot_ids,
            block_table,
            base_seq_lens,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            q_in.stride(3),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            k_pool.stride(3),
            v_pool.stride(0),
            v_pool.stride(1),
            v_pool.stride(2),
            v_pool.stride(3),
            mid_o.stride(0),
            mid_o.stride(1),
            mid_o.stride(2),
            mid_o.stride(3),
            mid_o.stride(4),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            mid_lse.stride(3),
            slot_ids.stride(0),
            base_seq_lens.stride(0),
            block_table.stride(0),
            block_table.stride(1),
            sc,
            max_slots_rows,
            max_pages,
            num_pages,
            dummy_slot,
            H_KV=H_kv,
            G=G,
            K_Q=K,
            BLOCK_QM=block_qm,
            D=D,
            D_PAD=D_PAD,
            PAGE_SIZE=page_size,
            BLOCK_N=block_n,
            BLOCKS_PER_PAGE=blocks_per_page,
            NUM_SPLITS=num_splits,
            num_warps=n_warps,
            num_stages=n_stages,
        )

    cached_cfg = _VERIFY_CFG_CACHE.get(cache_key)
    if cached_cfg is not None:
        _run_s1(cached_cfg)
    else:
        last_exc: BaseException | None = None
        for cfg in candidates:
            try:
                _run_s1(cfg)
                _VERIFY_CFG_CACHE[cache_key] = cfg
                last_exc = None
                break
            except Exception as exc:
                if _is_triton_out_of_resources(exc):
                    last_exc = exc
                    continue
                raise
        if last_exc is not None:
            raise last_exc

    BLOCK_D = min(64, D_PAD)
    _paged_flash_verify_s2_kernel[(B * H_q * K, triton.cdiv(D, BLOCK_D))](
        mid_o,
        mid_lse,
        out,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_o.stride(4),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        mid_lse.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        H_Q=H_q,
        K_Q=K,
        D=D,
        BLOCK_D=BLOCK_D,
        NUM_SPLITS=num_splits,
        NUM_SPLITS_PAD=NUM_SPLITS_PAD,
        num_warps=4,
    )
    return out
