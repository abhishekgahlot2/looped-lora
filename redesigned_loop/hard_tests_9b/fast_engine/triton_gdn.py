"""Triton kernels that update the GDN convolution and recurrent state in place, per slot. They cover single-token
decode, multi-token verify and rollback after rejected drafts. Pointer offsets are computed in int64."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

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
    "slot_indexed_causal_conv1d_update",
    "slot_indexed_causal_conv1d_update_ref",
    "slot_indexed_causal_conv1d_verify",
    "slot_indexed_causal_conv1d_verify_ref",
    "slot_indexed_causal_conv1d_rollback",
    "slot_indexed_causal_conv1d_rollback_ref",
    "slot_indexed_gdn_decode",
    "slot_indexed_gdn_decode_ref",
    "slot_indexed_gdn_verify",
    "slot_indexed_gdn_verify_ref",
    "slot_indexed_gdn_rollback_replay",
    "slot_indexed_gdn_rollback_replay_ref",
]


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _can_use_triton(*tensors: torch.Tensor | None) -> bool:
    return HAS_TRITON and all(t.is_cuda for t in tensors if t is not None)


if HAS_TRITON:

    @triton.jit
    def _slot_indexed_causal_conv1d_update_kernel(
        X,
        ConvPool,
        SlotIds,
        Weight,
        Bias,
        Y,
        stride_xb,
        stride_xc,
        stride_cp_s,
        stride_cp_c,
        stride_cp_k,
        stride_sid,
        stride_wc,
        stride_wk,
        stride_bias,
        stride_yb,
        stride_yc,
        C,
        max_slots_rows,
        dummy_slot,
        K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_SILU: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        is_active = (
            (slot_id != dummy_slot) & (slot_id >= 0) & (slot_id < max_slots_rows)
        )

        y_ptrs = Y + b.to(tl.int64) * stride_yb + offs_c.to(tl.int64) * stride_yc

        if is_active:
            x_ptrs = X + b.to(tl.int64) * stride_xb + offs_c.to(tl.int64) * stride_xc
            x_val = tl.load(x_ptrs, mask=mask_c, other=0.0).to(ConvPool.dtype.element_ty)

            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

            if K == 4:
                k0 = ZERO64 + 0
                k1 = ZERO64 + 1
                k2 = ZERO64 + 2
                k3 = ZERO64 + 3

                p0 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k0.to(tl.int64) * stride_cp_k
                )
                p1 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k1.to(tl.int64) * stride_cp_k
                )
                p2 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k2.to(tl.int64) * stride_cp_k
                )
                p3 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k3.to(tl.int64) * stride_cp_k
                )

                s1 = tl.load(p1, mask=mask_c, other=0.0)
                s2 = tl.load(p2, mask=mask_c, other=0.0)
                s3 = tl.load(p3, mask=mask_c, other=0.0)

                w0 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k0.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                w1 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k1.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                w2 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k2.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                w3 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k3.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)

                tl.store(p0, s1, mask=mask_c)
                tl.store(p1, s2, mask=mask_c)
                tl.store(p2, s3, mask=mask_c)
                tl.store(p3, x_val, mask=mask_c)

                acc = (
                    s1.to(tl.float32) * w0
                    + s2.to(tl.float32) * w1
                    + s3.to(tl.float32) * w2
                    + x_val.to(tl.float32) * w3
                )
            else:
                for k in tl.static_range(0, K - 1):
                    k_dst = ZERO64 + k
                    k_src = ZERO64 + (k + 1)
                    s_ptr_src = (
                        ConvPool
                        + slot_id.to(tl.int64) * stride_cp_s
                        + offs_c.to(tl.int64) * stride_cp_c
                        + k_src.to(tl.int64) * stride_cp_k
                    )
                    s_ptr_dst = (
                        ConvPool
                        + slot_id.to(tl.int64) * stride_cp_s
                        + offs_c.to(tl.int64) * stride_cp_c
                        + k_dst.to(tl.int64) * stride_cp_k
                    )
                    w_ptr = (
                        Weight
                        + offs_c.to(tl.int64) * stride_wc
                        + k_dst.to(tl.int64) * stride_wk
                    )
                    s_val = tl.load(s_ptr_src, mask=mask_c, other=0.0)
                    tl.store(s_ptr_dst, s_val, mask=mask_c)
                    w_val = tl.load(w_ptr, mask=mask_c, other=0.0).to(tl.float32)
                    acc += s_val.to(tl.float32) * w_val

                k_last = ZERO64 + (K - 1)
                p_last = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k_last.to(tl.int64) * stride_cp_k
                )
                w_last_ptr = (
                    Weight
                    + offs_c.to(tl.int64) * stride_wc
                    + k_last.to(tl.int64) * stride_wk
                )
                tl.store(p_last, x_val, mask=mask_c)
                w_last = tl.load(w_last_ptr, mask=mask_c, other=0.0).to(tl.float32)
                acc += x_val.to(tl.float32) * w_last

            if HAS_BIAS:
                b_val = tl.load(
                    Bias + offs_c.to(tl.int64) * stride_bias, mask=mask_c, other=0.0
                ).to(tl.float32)
                acc += b_val

            if USE_SILU:
                acc = acc * tl.sigmoid(acc)

            tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_c)
        else:
            tl.store(
                y_ptrs,
                tl.zeros((BLOCK_C,), dtype=Y.dtype.element_ty),
                mask=mask_c,
            )

    @triton.jit
    def _slot_indexed_causal_conv1d_verify_kernel(
        X,
        ConvPool,
        SlotIds,
        Weight,
        Bias,
        Y,
        stride_xb,
        stride_xc,
        stride_xk,
        stride_cp_s,
        stride_cp_c,
        stride_cp_k,
        stride_sid,
        stride_wc,
        stride_wk,
        stride_bias,
        stride_yb,
        stride_yc,
        stride_yk,
        C,
        K_steps,
        max_slots_rows,
        dummy_slot,
        D_CONV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_SILU: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        is_active = (
            (slot_id != dummy_slot) & (slot_id >= 0) & (slot_id < max_slots_rows)
        )

        if is_active:
            b_val = tl.zeros((BLOCK_C,), dtype=tl.float32)
            if HAS_BIAS:
                b_val = tl.load(
                    Bias + offs_c.to(tl.int64) * stride_bias, mask=mask_c, other=0.0
                ).to(tl.float32)

            if D_CONV == 4:
                # Register-resident fast path: load conv state once, run K steps, store once
                k0 = ZERO64 + 0
                k1 = ZERO64 + 1
                k2 = ZERO64 + 2
                k3 = ZERO64 + 3

                p0 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k0.to(tl.int64) * stride_cp_k
                )
                p1 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k1.to(tl.int64) * stride_cp_k
                )
                p2 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k2.to(tl.int64) * stride_cp_k
                )
                p3 = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + k3.to(tl.int64) * stride_cp_k
                )

                s0 = tl.load(p0, mask=mask_c, other=0.0)
                s1 = tl.load(p1, mask=mask_c, other=0.0)
                s2 = tl.load(p2, mask=mask_c, other=0.0)
                s3 = tl.load(p3, mask=mask_c, other=0.0)

                w0 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k0.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                w1 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k1.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                w2 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k2.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                w3 = tl.load(
                    Weight + offs_c.to(tl.int64) * stride_wc + k3.to(tl.int64) * stride_wk,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)

                for t in range(0, K_steps):
                    t64 = ZERO64 + t
                    x_ptrs = (
                        X
                        + b.to(tl.int64) * stride_xb
                        + offs_c.to(tl.int64) * stride_xc
                        + t64.to(tl.int64) * stride_xk
                    )
                    x_t = tl.load(x_ptrs, mask=mask_c, other=0.0).to(
                        ConvPool.dtype.element_ty
                    )
                    acc = (
                        s1.to(tl.float32) * w0
                        + s2.to(tl.float32) * w1
                        + s3.to(tl.float32) * w2
                        + x_t.to(tl.float32) * w3
                    )
                    if HAS_BIAS:
                        acc += b_val
                    if USE_SILU:
                        acc = acc * tl.sigmoid(acc)
                    y_ptrs = (
                        Y
                        + b.to(tl.int64) * stride_yb
                        + offs_c.to(tl.int64) * stride_yc
                        + t64.to(tl.int64) * stride_yk
                    )
                    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_c)
                    s0 = s1
                    s1 = s2
                    s2 = s3
                    s3 = x_t

                tl.store(p0, s0, mask=mask_c)
                tl.store(p1, s1, mask=mask_c)
                tl.store(p2, s2, mask=mask_c)
                tl.store(p3, s3, mask=mask_c)
            else:
                for t in range(0, K_steps):
                    t64 = ZERO64 + t
                    x_ptrs = (
                        X
                        + b.to(tl.int64) * stride_xb
                        + offs_c.to(tl.int64) * stride_xc
                        + t64.to(tl.int64) * stride_xk
                    )
                    x_t = tl.load(x_ptrs, mask=mask_c, other=0.0).to(
                        ConvPool.dtype.element_ty
                    )
                    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
                    for k in tl.static_range(0, D_CONV - 1):
                        k_dst = ZERO64 + k
                        k_src = ZERO64 + (k + 1)
                        s_val = tl.load(
                            ConvPool
                            + slot_id.to(tl.int64) * stride_cp_s
                            + offs_c.to(tl.int64) * stride_cp_c
                            + k_src.to(tl.int64) * stride_cp_k,
                            mask=mask_c,
                            other=0.0,
                        )
                        tl.store(
                            ConvPool
                            + slot_id.to(tl.int64) * stride_cp_s
                            + offs_c.to(tl.int64) * stride_cp_c
                            + k_dst.to(tl.int64) * stride_cp_k,
                            s_val,
                            mask=mask_c,
                        )
                        w_val = tl.load(
                            Weight
                            + offs_c.to(tl.int64) * stride_wc
                            + k_dst.to(tl.int64) * stride_wk,
                            mask=mask_c,
                            other=0.0,
                        ).to(tl.float32)
                        acc += s_val.to(tl.float32) * w_val

                    k_last = ZERO64 + (D_CONV - 1)
                    tl.store(
                        ConvPool
                        + slot_id.to(tl.int64) * stride_cp_s
                        + offs_c.to(tl.int64) * stride_cp_c
                        + k_last.to(tl.int64) * stride_cp_k,
                        x_t,
                        mask=mask_c,
                    )
                    w_last = tl.load(
                        Weight
                        + offs_c.to(tl.int64) * stride_wc
                        + k_last.to(tl.int64) * stride_wk,
                        mask=mask_c,
                        other=0.0,
                    ).to(tl.float32)
                    acc += x_t.to(tl.float32) * w_last
                    if HAS_BIAS:
                        acc += b_val
                    if USE_SILU:
                        acc = acc * tl.sigmoid(acc)
                    y_ptrs = (
                        Y
                        + b.to(tl.int64) * stride_yb
                        + offs_c.to(tl.int64) * stride_yc
                        + t64.to(tl.int64) * stride_yk
                    )
                    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_c)
        else:
            zeros = tl.zeros((BLOCK_C,), dtype=Y.dtype.element_ty)
            for t in range(0, K_steps):
                t64 = ZERO64 + t
                y_ptrs = (
                    Y
                    + b.to(tl.int64) * stride_yb
                    + offs_c.to(tl.int64) * stride_yc
                    + t64.to(tl.int64) * stride_yk
                )
                tl.store(y_ptrs, zeros, mask=mask_c)

    @triton.jit
    def _slot_indexed_causal_conv1d_rollback_kernel(
        XSaved,
        ConvPool,
        ConvSnap,
        SlotIds,
        AcceptLens,
        stride_xs_b,
        stride_xs_c,
        stride_xs_k,
        stride_cp_s,
        stride_cp_c,
        stride_cp_k,
        stride_cs_b,
        stride_cs_c,
        stride_cs_k,
        stride_sid,
        stride_al,
        C,
        K_total,
        max_slots_rows,
        dummy_slot,
        D_CONV: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        acc_len = tl.load(AcceptLens + b.to(tl.int64) * stride_al).to(tl.int64)

        need_rollback = (
            (slot_id != dummy_slot)
            & (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (acc_len >= 0)
            & (acc_len < K_total)
        )
        if need_rollback:
            offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
            mask_c = offs_c < C

            # O(1) tail reconstruction of cat([conv_snap[b], x_saved[b, :, :acc_len]])[:, -D_CONV:]
            for m in tl.static_range(0, D_CONV):
                m64 = ZERO64 + m
                idx = acc_len + m64
                from_snap = idx < D_CONV
                snap_idx = tl.where(from_snap, idx, ZERO64)
                x_idx = tl.where(from_snap, ZERO64, idx - D_CONV)

                snap_ptrs = (
                    ConvSnap
                    + b.to(tl.int64) * stride_cs_b
                    + offs_c.to(tl.int64) * stride_cs_c
                    + snap_idx.to(tl.int64) * stride_cs_k
                )
                x_ptrs = (
                    XSaved
                    + b.to(tl.int64) * stride_xs_b
                    + offs_c.to(tl.int64) * stride_xs_c
                    + x_idx.to(tl.int64) * stride_xs_k
                )
                snap_val = tl.load(snap_ptrs, mask=mask_c & from_snap, other=0.0).to(
                    ConvPool.dtype.element_ty
                )
                x_val = tl.load(x_ptrs, mask=mask_c & (~from_snap), other=0.0).to(
                    ConvPool.dtype.element_ty
                )
                val = tl.where(from_snap, snap_val, x_val)

                dst_ptrs = (
                    ConvPool
                    + slot_id.to(tl.int64) * stride_cp_s
                    + offs_c.to(tl.int64) * stride_cp_c
                    + m64.to(tl.int64) * stride_cp_k
                )
                tl.store(dst_ptrs, val, mask=mask_c)

    @triton.jit
    def _slot_indexed_gdn_decode_kernel(
        Q,
        K,
        V,
        G_log,
        Beta,
        RecPool,
        SlotIds,
        Out,
        stride_qb,
        stride_qh,
        stride_qk,
        stride_kb,
        stride_kh,
        stride_kk,
        stride_vb,
        stride_vh,
        stride_vv,
        stride_gb,
        stride_gh,
        stride_bb,
        stride_bh,
        stride_rs,
        stride_rh,
        stride_rk,
        stride_rv,
        stride_sid,
        stride_ob,
        stride_oh,
        stride_ov,
        scale,
        max_slots_rows,
        dummy_slot,
        H_V: tl.constexpr,
        G_QK: tl.constexpr,
        K_D: tl.constexpr,
        K_PAD: tl.constexpr,
        V_D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        L2NORM_EPS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        b = pid_bh // H_V
        h_v = pid_bh % H_V
        h_k = h_v // G_QK

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask_v = offs_v < V_D

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        is_active = (
            (slot_id != dummy_slot) & (slot_id >= 0) & (slot_id < max_slots_rows)
        )

        out_ptrs = (
            Out
            + b.to(tl.int64) * stride_ob
            + h_v.to(tl.int64) * stride_oh
            + offs_v.to(tl.int64) * stride_ov
        )

        if is_active:
            offs_k = tl.arange(0, K_PAD).to(tl.int64)
            mask_k = offs_k < K_D
            mask_kv = mask_k[:, None] & mask_v[None, :]

            q_ptrs = (
                Q
                + b.to(tl.int64) * stride_qb
                + h_k.to(tl.int64) * stride_qh
                + offs_k.to(tl.int64) * stride_qk
            )
            k_ptrs = (
                K
                + b.to(tl.int64) * stride_kb
                + h_k.to(tl.int64) * stride_kh
                + offs_k.to(tl.int64) * stride_kk
            )
            v_ptrs = (
                V
                + b.to(tl.int64) * stride_vb
                + h_v.to(tl.int64) * stride_vh
                + offs_v.to(tl.int64) * stride_vv
            )
            g_ptr = (
                G_log + b.to(tl.int64) * stride_gb + h_v.to(tl.int64) * stride_gh
            )
            beta_ptr = (
                Beta + b.to(tl.int64) * stride_bb + h_v.to(tl.int64) * stride_bh
            )

            q_vec = tl.load(q_ptrs, mask=mask_k, other=0.0).to(tl.float32)
            k_vec = tl.load(k_ptrs, mask=mask_k, other=0.0).to(tl.float32)
            v_vec = tl.load(v_ptrs, mask=mask_v, other=0.0).to(tl.float32)
            g_val = tl.load(g_ptr).to(tl.float32)
            beta_val = tl.load(beta_ptr).to(tl.float32)

            if USE_QK_L2NORM:
                q_inv = 1.0 / tl.sqrt(tl.sum(q_vec * q_vec, axis=0) + L2NORM_EPS)
                k_inv = 1.0 / tl.sqrt(tl.sum(k_vec * k_vec, axis=0) + L2NORM_EPS)
                q_vec = q_vec * q_inv
                k_vec = k_vec * k_inv

            s_ptrs = (
                RecPool
                + slot_id.to(tl.int64) * stride_rs
                + h_v.to(tl.int64) * stride_rh
                + offs_k[:, None].to(tl.int64) * stride_rk
                + offs_v[None, :].to(tl.int64) * stride_rv
            )
            S = tl.load(s_ptrs, mask=mask_kv, other=0.0).to(tl.float32)

            S = S * tl.exp(g_val)
            v_pred = tl.sum(S * k_vec[:, None], axis=0)
            delta = (v_vec - v_pred) * beta_val
            S = S + k_vec[:, None] * delta[None, :]
            tl.store(s_ptrs, S.to(RecPool.dtype.element_ty), mask=mask_kv)

            q_scaled = (q_vec * scale).to(tl.float32)
            o_vec = tl.sum(S * q_scaled[:, None], axis=0)
            tl.store(out_ptrs, o_vec.to(Out.dtype.element_ty), mask=mask_v)
        else:
            tl.store(
                out_ptrs,
                tl.zeros((BLOCK_V,), dtype=Out.dtype.element_ty),
                mask=mask_v,
            )

    @triton.jit
    def _slot_indexed_gdn_verify_kernel(
        Q,
        K,
        V,
        G_log,
        Beta,
        RecPool,
        SlotIds,
        Out,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qk,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vv,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_bb,
        stride_bt,
        stride_bh,
        stride_rs,
        stride_rh,
        stride_rk,
        stride_rv,
        stride_sid,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_ov,
        scale,
        K_steps,
        max_slots_rows,
        dummy_slot,
        H_V: tl.constexpr,
        G_QK: tl.constexpr,
        K_D: tl.constexpr,
        K_PAD: tl.constexpr,
        V_D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        L2NORM_EPS: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        b = pid_bh // H_V
        h_v = pid_bh % H_V
        h_k = h_v // G_QK

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask_v = offs_v < V_D

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        is_active = (
            (slot_id != dummy_slot) & (slot_id >= 0) & (slot_id < max_slots_rows)
        )

        if is_active:
            offs_k = tl.arange(0, K_PAD).to(tl.int64)
            mask_k = offs_k < K_D
            mask_kv = mask_k[:, None] & mask_v[None, :]

            # Load the FP32 state S once from HBM, run K steps in registers, store it once
            s_ptrs = (
                RecPool
                + slot_id.to(tl.int64) * stride_rs
                + h_v.to(tl.int64) * stride_rh
                + offs_k[:, None].to(tl.int64) * stride_rk
                + offs_v[None, :].to(tl.int64) * stride_rv
            )
            S = tl.load(s_ptrs, mask=mask_kv, other=0.0).to(tl.float32)

            for t in range(0, K_steps):
                t64 = ZERO64 + t
                q_ptrs = (
                    Q
                    + b.to(tl.int64) * stride_qb
                    + t64.to(tl.int64) * stride_qt
                    + h_k.to(tl.int64) * stride_qh
                    + offs_k.to(tl.int64) * stride_qk
                )
                k_ptrs = (
                    K
                    + b.to(tl.int64) * stride_kb
                    + t64.to(tl.int64) * stride_kt
                    + h_k.to(tl.int64) * stride_kh
                    + offs_k.to(tl.int64) * stride_kk
                )
                v_ptrs = (
                    V
                    + b.to(tl.int64) * stride_vb
                    + t64.to(tl.int64) * stride_vt
                    + h_v.to(tl.int64) * stride_vh
                    + offs_v.to(tl.int64) * stride_vv
                )
                g_ptr = (
                    G_log
                    + b.to(tl.int64) * stride_gb
                    + t64.to(tl.int64) * stride_gt
                    + h_v.to(tl.int64) * stride_gh
                )
                beta_ptr = (
                    Beta
                    + b.to(tl.int64) * stride_bb
                    + t64.to(tl.int64) * stride_bt
                    + h_v.to(tl.int64) * stride_bh
                )

                q_vec = tl.load(q_ptrs, mask=mask_k, other=0.0).to(tl.float32)
                k_vec = tl.load(k_ptrs, mask=mask_k, other=0.0).to(tl.float32)
                v_vec = tl.load(v_ptrs, mask=mask_v, other=0.0).to(tl.float32)
                g_val = tl.load(g_ptr).to(tl.float32)
                beta_val = tl.load(beta_ptr).to(tl.float32)

                if USE_QK_L2NORM:
                    q_inv = 1.0 / tl.sqrt(tl.sum(q_vec * q_vec, axis=0) + L2NORM_EPS)
                    k_inv = 1.0 / tl.sqrt(tl.sum(k_vec * k_vec, axis=0) + L2NORM_EPS)
                    q_vec = q_vec * q_inv
                    k_vec = k_vec * k_inv

                S = S * tl.exp(g_val)
                v_pred = tl.sum(S * k_vec[:, None], axis=0)
                delta = (v_vec - v_pred) * beta_val
                S = S + k_vec[:, None] * delta[None, :]

                q_scaled = (q_vec * scale).to(tl.float32)
                o_vec = tl.sum(S * q_scaled[:, None], axis=0)
                out_ptrs = (
                    Out
                    + b.to(tl.int64) * stride_ob
                    + t64.to(tl.int64) * stride_ot
                    + h_v.to(tl.int64) * stride_oh
                    + offs_v.to(tl.int64) * stride_ov
                )
                tl.store(out_ptrs, o_vec.to(Out.dtype.element_ty), mask=mask_v)

            tl.store(s_ptrs, S.to(RecPool.dtype.element_ty), mask=mask_kv)
        else:
            zeros = tl.zeros((BLOCK_V,), dtype=Out.dtype.element_ty)
            for t in range(0, K_steps):
                t64 = ZERO64 + t
                out_ptrs = (
                    Out
                    + b.to(tl.int64) * stride_ob
                    + t64.to(tl.int64) * stride_ot
                    + h_v.to(tl.int64) * stride_oh
                    + offs_v.to(tl.int64) * stride_ov
                )
                tl.store(out_ptrs, zeros, mask=mask_v)

    @triton.jit
    def _slot_indexed_gdn_rollback_replay_kernel(
        K,
        V,
        G_log,
        Beta,
        RecPool,
        RecSnap,
        SlotIds,
        AcceptLens,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vv,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_bb,
        stride_bt,
        stride_bh,
        stride_rs,
        stride_rh,
        stride_rk,
        stride_rv,
        stride_sn_b,
        stride_sn_h,
        stride_sn_k,
        stride_sn_v,
        stride_sid,
        stride_al,
        K_total,
        max_slots_rows,
        dummy_slot,
        H_V: tl.constexpr,
        G_QK: tl.constexpr,
        K_D: tl.constexpr,
        K_PAD: tl.constexpr,
        V_D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_QK_L2NORM: tl.constexpr,
        L2NORM_EPS: tl.constexpr,
    ):
        ZERO64 = tl.zeros((), dtype=tl.int64)
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        b = pid_bh // H_V
        h_v = pid_bh % H_V
        h_k = h_v // G_QK

        slot_id = tl.load(SlotIds + b.to(tl.int64) * stride_sid).to(tl.int64)
        acc_len = tl.load(AcceptLens + b.to(tl.int64) * stride_al).to(tl.int32)

        need_replay = (
            (slot_id != dummy_slot)
            & (slot_id >= 0)
            & (slot_id < max_slots_rows)
            & (acc_len >= 0)
            & (acc_len < K_total)
        )
        if need_replay:
            offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
            mask_v = offs_v < V_D
            offs_k = tl.arange(0, K_PAD).to(tl.int64)
            mask_k = offs_k < K_D
            mask_kv = mask_k[:, None] & mask_v[None, :]

            snap_ptrs = (
                RecSnap
                + b.to(tl.int64) * stride_sn_b
                + h_v.to(tl.int64) * stride_sn_h
                + offs_k[:, None].to(tl.int64) * stride_sn_k
                + offs_v[None, :].to(tl.int64) * stride_sn_v
            )
            S = tl.load(snap_ptrs, mask=mask_kv, other=0.0).to(tl.float32)

            for t in range(0, acc_len):
                t64 = ZERO64 + t
                k_ptrs = (
                    K
                    + b.to(tl.int64) * stride_kb
                    + t64.to(tl.int64) * stride_kt
                    + h_k.to(tl.int64) * stride_kh
                    + offs_k.to(tl.int64) * stride_kk
                )
                v_ptrs = (
                    V
                    + b.to(tl.int64) * stride_vb
                    + t64.to(tl.int64) * stride_vt
                    + h_v.to(tl.int64) * stride_vh
                    + offs_v.to(tl.int64) * stride_vv
                )
                g_ptr = (
                    G_log
                    + b.to(tl.int64) * stride_gb
                    + t64.to(tl.int64) * stride_gt
                    + h_v.to(tl.int64) * stride_gh
                )
                beta_ptr = (
                    Beta
                    + b.to(tl.int64) * stride_bb
                    + t64.to(tl.int64) * stride_bt
                    + h_v.to(tl.int64) * stride_bh
                )

                k_vec = tl.load(k_ptrs, mask=mask_k, other=0.0).to(tl.float32)
                v_vec = tl.load(v_ptrs, mask=mask_v, other=0.0).to(tl.float32)
                g_val = tl.load(g_ptr).to(tl.float32)
                beta_val = tl.load(beta_ptr).to(tl.float32)

                if USE_QK_L2NORM:
                    k_inv = 1.0 / tl.sqrt(tl.sum(k_vec * k_vec, axis=0) + L2NORM_EPS)
                    k_vec = k_vec * k_inv

                S = S * tl.exp(g_val)
                v_pred = tl.sum(S * k_vec[:, None], axis=0)
                delta = (v_vec - v_pred) * beta_val
                S = S + k_vec[:, None] * delta[None, :]

            dst_ptrs = (
                RecPool
                + slot_id.to(tl.int64) * stride_rs
                + h_v.to(tl.int64) * stride_rh
                + offs_k[:, None].to(tl.int64) * stride_rk
                + offs_v[None, :].to(tl.int64) * stride_rv
            )
            tl.store(dst_ptrs, S.to(RecPool.dtype.element_ty), mask=mask_kv)


# ---------------------------------------------------------------------------
# Pure PyTorch Reference & Fallback Implementations
# ---------------------------------------------------------------------------


def slot_indexed_causal_conv1d_update_ref(
    x: torch.Tensor,
    conv_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Exact PyTorch reference for in-place slot-indexed causal conv1d decode update."""
    if x.ndim == 3:
        if x.shape[2] != 1:
            raise ValueError(f"Expected x.shape[2] == 1 for decode, got {x.shape}")
        x2 = x.squeeze(2)
    elif x.ndim == 2:
        x2 = x
    else:
        raise ValueError(f"Expected 2D or 3D x, got {x.shape}")

    w2 = weight.squeeze(1) if (weight.ndim == 3 and weight.shape[1] == 1) else weight
    if w2.ndim != 2:
        raise ValueError(f"Expected weight [C, K] or [C, 1, K], got {weight.shape}")

    B_pad, C = x2.shape
    max_slots_rows, C_pool, K = conv_pool.shape
    if C_pool != C or w2.shape != (C, K):
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, conv_pool={tuple(conv_pool.shape)}, weight={tuple(weight.shape)}"
        )

    y = torch.zeros((B_pad, C, 1), dtype=x.dtype, device=x.device)
    if B_pad == 0:
        return y

    slot_l = slot_ids.to(torch.long)
    valid = (slot_l != dummy_slot) & (slot_l >= 0) & (slot_l < max_slots_rows)
    if not bool(valid.any()):
        return y

    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]
    x_act = x2[b_idx].to(conv_pool.dtype)

    if K > 1:
        old_tail = conv_pool[s_act, :, 1:].clone()
        new_state = torch.cat([old_tail, x_act.unsqueeze(-1)], dim=-1)
    else:
        new_state = x_act.unsqueeze(-1)

    conv_pool[s_act] = new_state

    acc = (new_state.float() * w2.float().unsqueeze(0)).sum(dim=-1)
    if bias is not None:
        acc = acc + bias.float().unsqueeze(0)
    if activation in ("silu", "swish"):
        acc = F.silu(acc)
    elif activation is not None:
        raise ValueError(
            f"Unsupported activation={activation!r}; expected 'silu', 'swish', or None"
        )

    y[b_idx, :, 0] = acc.to(x.dtype)
    return y


def slot_indexed_causal_conv1d_verify_ref(
    x: torch.Tensor,
    conv_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dummy_slot: int = -1,
) -> torch.Tensor:
    """Exact PyTorch reference for K-step in-place slot-indexed causal conv1d verify."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D x [B, C, K], got {x.shape}")
    w2 = weight.squeeze(1) if (weight.ndim == 3 and weight.shape[1] == 1) else weight
    if w2.ndim != 2:
        raise ValueError(f"Expected weight [C, d_conv] or [C, 1, d_conv], got {weight.shape}")

    B, C, K = x.shape
    max_slots_rows, C_pool, d_conv = conv_pool.shape
    if C_pool != C or w2.shape != (C, d_conv):
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, conv_pool={tuple(conv_pool.shape)}, weight={tuple(weight.shape)}"
        )
    if activation not in ("silu", "swish", None):
        raise ValueError(
            f"Unsupported activation={activation!r}; expected 'silu', 'swish', or None"
        )

    y = torch.zeros((B, C, K), dtype=x.dtype, device=x.device)
    if B == 0 or K == 0:
        return y

    slot_l = slot_ids.to(torch.long)
    valid = (slot_l != dummy_slot) & (slot_l >= 0) & (slot_l < max_slots_rows)
    if not bool(valid.any()):
        return y

    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]
    state = conv_pool[s_act].clone()  # [N, C, d_conv]
    w_f32 = w2.float().unsqueeze(0)
    b_f32 = bias.float().unsqueeze(0) if bias is not None else None

    for t in range(K):
        x_t = x[b_idx, :, t].to(conv_pool.dtype)
        if d_conv > 1:
            state = torch.cat([state[:, :, 1:], x_t.unsqueeze(-1)], dim=-1)
        else:
            state = x_t.unsqueeze(-1)
        acc = (state.float() * w_f32).sum(dim=-1)
        if b_f32 is not None:
            acc = acc + b_f32
        if activation in ("silu", "swish"):
            acc = F.silu(acc)
        y[b_idx, :, t] = acc.to(x.dtype)

    conv_pool[s_act] = state
    return y


def slot_indexed_causal_conv1d_rollback_ref(
    x_saved: torch.Tensor,
    conv_pool: torch.Tensor,
    conv_snap: torch.Tensor,
    slot_ids: torch.Tensor,
    accept_lens: torch.Tensor,
    K_total: int,
    dummy_slot: int = -1,
) -> None:
    """Exact O(1) PyTorch reference for causal conv1d rollback from pre-verify snapshot."""
    if x_saved.ndim != 3 or conv_snap.ndim != 3:
        raise ValueError(
            f"Expected 3D x_saved [B, C, K_total] and conv_snap [B, C, d_conv], "
            f"got {x_saved.shape} and {conv_snap.shape}"
        )
    B, C, K_buf = x_saved.shape
    max_slots_rows, C_pool, d_conv = conv_pool.shape
    if C_pool != C or conv_snap.shape != (B, C, d_conv) or K_total > K_buf:
        raise ValueError(
            f"Incompatible rollback shapes: x_saved={tuple(x_saved.shape)}, "
            f"conv_pool={tuple(conv_pool.shape)}, conv_snap={tuple(conv_snap.shape)}, K_total={K_total}"
        )
    if B == 0:
        return

    for b in range(B):
        sid = int(slot_ids[b].item())
        acc = int(accept_lens[b].item())
        if (
            sid == dummy_slot
            or sid < 0
            or sid >= max_slots_rows
            or acc < 0
            or acc >= K_total
        ):
            continue
        if acc == 0:
            conv_pool[sid].copy_(conv_snap[b].to(conv_pool.dtype))
        else:
            cat = torch.cat(
                [conv_snap[b].to(conv_pool.dtype), x_saved[b, :, :acc].to(conv_pool.dtype)],
                dim=-1,
            )
            conv_pool[sid].copy_(cat[:, -d_conv:])


def _normalize_gdn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.ndim == 4:
        if q.shape[1] != 1:
            raise ValueError(f"Expected q.shape[1] == 1 for T=1 decode, got {q.shape}")
        q3 = q.squeeze(1)
    elif q.ndim == 3:
        q3 = q
    else:
        raise ValueError(f"Expected 3D or 4D q, got {q.shape}")

    if k.ndim == 4:
        if k.shape[1] != 1:
            raise ValueError(f"Expected k.shape[1] == 1 for T=1 decode, got {k.shape}")
        k3 = k.squeeze(1)
    elif k.ndim == 3:
        k3 = k
    else:
        raise ValueError(f"Expected 3D or 4D k, got {k.shape}")

    if v.ndim == 4:
        if v.shape[1] != 1:
            raise ValueError(f"Expected v.shape[1] == 1 for T=1 decode, got {v.shape}")
        v3 = v.squeeze(1)
    elif v.ndim == 3:
        v3 = v
    else:
        raise ValueError(f"Expected 3D or 4D v, got {v.shape}")

    if g.ndim == 3:
        if g.shape[1] != 1:
            raise ValueError(f"Expected g.shape[1] == 1 for T=1 decode, got {g.shape}")
        g2 = g.squeeze(1)
    elif g.ndim == 2:
        g2 = g
    else:
        raise ValueError(f"Expected 2D or 3D g, got {g.shape}")

    if beta.ndim == 3:
        if beta.shape[1] != 1:
            raise ValueError(
                f"Expected beta.shape[1] == 1 for T=1 decode, got {beta.shape}"
            )
        beta2 = beta.squeeze(1)
    elif beta.ndim == 2:
        beta2 = beta
    else:
        raise ValueError(f"Expected 2D or 3D beta, got {beta.shape}")

    return q3, k3, v3, g2, beta2


def slot_indexed_gdn_decode_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    rec_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    scale: float | None = None,
    dummy_slot: int = -1,
    use_qk_l2norm_in_kernel: bool = False,
    l2norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for single-token (T=1) slot-indexed Gated Delta Rule decode."""
    q3, k3, v3, g2, beta2 = _normalize_gdn_inputs(q, k, v, g, beta)
    B_pad, H_k, K_d = q3.shape
    B_v, H_v, V_d = v3.shape
    max_slots_rows, H_pool, K_pool, V_pool = rec_pool.shape

    if (
        k3.shape != (B_pad, H_k, K_d)
        or B_v != B_pad
        or g2.shape != (B_pad, H_v)
        or beta2.shape != (B_pad, H_v)
    ):
        raise ValueError(
            f"Incompatible GDN shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, "
            f"v={tuple(v.shape)}, g={tuple(g.shape)}, beta={tuple(beta.shape)}"
        )
    if H_pool != H_v or K_pool != K_d or V_pool != V_d:
        raise ValueError(
            f"rec_pool shape {tuple(rec_pool.shape)} incompatible with (H_v={H_v}, K_d={K_d}, V_d={V_d})"
        )
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be divisible by H_k={H_k}")

    sc = (1.0 / math.sqrt(K_d)) if scale is None else float(scale)
    out = torch.zeros((B_pad, 1, H_v, V_d), dtype=q.dtype, device=q.device)
    if B_pad == 0:
        return out

    slot_l = slot_ids.to(torch.long)
    valid = (slot_l != dummy_slot) & (slot_l >= 0) & (slot_l < max_slots_rows)
    if not bool(valid.any()):
        return out

    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]

    q_act = q3[b_idx].float()
    k_act = k3[b_idx].float()
    G_qk = H_v // H_k
    if G_qk > 1:
        q_act = q_act.repeat_interleave(G_qk, dim=1)
        k_act = k_act.repeat_interleave(G_qk, dim=1)

    if use_qk_l2norm_in_kernel:
        q_act = q_act * torch.rsqrt((q_act * q_act).sum(dim=-1, keepdim=True) + l2norm_eps)
        k_act = k_act * torch.rsqrt((k_act * k_act).sum(dim=-1, keepdim=True) + l2norm_eps)

    v_act = v3[b_idx].float()
    g_act = g2[b_idx].float()
    beta_act = beta2[b_idx].float()

    S = rec_pool[s_act].float()
    S = S * torch.exp(g_act).unsqueeze(-1).unsqueeze(-1)
    v_pred = (S * k_act.unsqueeze(-1)).sum(dim=-2)
    delta = (v_act - v_pred) * beta_act.unsqueeze(-1)
    S = S + k_act.unsqueeze(-1) * delta.unsqueeze(-2)

    rec_pool[s_act] = S.to(rec_pool.dtype)

    o_act = (S * (q_act * sc).unsqueeze(-1)).sum(dim=-2)
    out[b_idx, 0] = o_act.to(q.dtype)
    return out


def slot_indexed_gdn_verify_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    rec_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
    dummy_slot: int = -1,
    scale: float | None = None,
    l2norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for K-step in-place slot-indexed GDN verify."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
        raise ValueError(
            f"Expected q,k [B,K,H_k,D_k], v [B,K,H_v,D_v], g,beta [B,K,H_v]; got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}, g={tuple(g.shape)}, beta={tuple(beta.shape)}"
        )
    B, K_steps, H_k, D_k = q.shape
    B_v, K_v, H_v, D_v = v.shape
    max_slots_rows, H_pool, K_pool, V_pool = rec_pool.shape
    if (
        k.shape != (B, K_steps, H_k, D_k)
        or (B_v, K_v) != (B, K_steps)
        or g.shape != (B, K_steps, H_v)
        or beta.shape != (B, K_steps, H_v)
    ):
        raise ValueError("Incompatible GDN verify tensor shapes")
    if H_pool != H_v or K_pool != D_k or V_pool != D_v:
        raise ValueError(
            f"rec_pool shape {tuple(rec_pool.shape)} incompatible with (H_v={H_v}, D_k={D_k}, D_v={D_v})"
        )
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be divisible by H_k={H_k}")

    sc = (1.0 / math.sqrt(D_k)) if scale is None else float(scale)
    out = torch.zeros((B, K_steps, H_v, D_v), dtype=q.dtype, device=q.device)
    if B == 0 or K_steps == 0:
        return out

    slot_l = slot_ids.to(torch.long)
    valid = (slot_l != dummy_slot) & (slot_l >= 0) & (slot_l < max_slots_rows)
    if not bool(valid.any()):
        return out

    b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    s_act = slot_l[b_idx]
    G_qk = H_v // H_k
    S = rec_pool[s_act].float()  # [N, H_v, D_k, D_v]

    for t in range(K_steps):
        q_t = q[b_idx, t].float()
        k_t = k[b_idx, t].float()
        if G_qk > 1:
            q_t = q_t.repeat_interleave(G_qk, dim=1)
            k_t = k_t.repeat_interleave(G_qk, dim=1)
        if use_qk_l2norm_in_kernel:
            q_t = q_t * torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + l2norm_eps)
            k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=-1, keepdim=True) + l2norm_eps)
        v_t = v[b_idx, t].float()
        g_t = g[b_idx, t].float()
        beta_t = beta[b_idx, t].float()

        S = S * torch.exp(g_t).unsqueeze(-1).unsqueeze(-1)
        v_pred = (S * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - v_pred) * beta_t.unsqueeze(-1)
        S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        o_t = (S * (q_t * sc).unsqueeze(-1)).sum(dim=-2)
        out[b_idx, t] = o_t.to(q.dtype)

    rec_pool[s_act] = S.to(rec_pool.dtype)
    return out


def slot_indexed_gdn_rollback_replay_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    rec_pool: torch.Tensor,
    rec_snap: torch.Tensor,
    slot_ids: torch.Tensor,
    accept_lens: torch.Tensor,
    K_total: int,
    use_qk_l2norm_in_kernel: bool = True,
    dummy_slot: int = -1,
    scale: float | None = None,
    l2norm_eps: float = 1e-6,
) -> None:
    """Exact PyTorch reference for GDN rollback replay from pre-verify snapshot."""
    del q, scale  # State recurrence depends only on (k, v, g, beta)
    if k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3 or rec_snap.ndim != 4:
        raise ValueError("Invalid tensor rank in slot_indexed_gdn_rollback_replay")
    B, K_buf, H_k, D_k = k.shape
    B_v, K_v, H_v, D_v = v.shape
    max_slots_rows, H_pool, K_pool, V_pool = rec_pool.shape
    if (
        (B_v, K_v) != (B, K_buf)
        or K_total > K_buf
        or g.shape != (B, K_buf, H_v)
        or beta.shape != (B, K_buf, H_v)
        or rec_snap.shape != (B, H_v, D_k, D_v)
        or (H_pool, K_pool, V_pool) != (H_v, D_k, D_v)
        or H_v % H_k != 0
    ):
        raise ValueError("Incompatible shapes in slot_indexed_gdn_rollback_replay")
    if B == 0:
        return

    G_qk = H_v // H_k
    for b in range(B):
        sid = int(slot_ids[b].item())
        acc = int(accept_lens[b].item())
        if (
            sid == dummy_slot
            or sid < 0
            or sid >= max_slots_rows
            or acc < 0
            or acc >= K_total
        ):
            continue

        S = rec_snap[b].float().clone()  # [H_v, D_k, D_v]
        for t in range(acc):
            k_t = k[b, t].float()
            if G_qk > 1:
                k_t = k_t.repeat_interleave(G_qk, dim=0)
            if use_qk_l2norm_in_kernel:
                k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=-1, keepdim=True) + l2norm_eps)
            v_t = v[b, t].float()
            g_t = g[b, t].float()
            beta_t = beta[b, t].float()

            S = S * torch.exp(g_t).unsqueeze(-1).unsqueeze(-1)
            v_pred = (S * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - v_pred) * beta_t.unsqueeze(-1)
            S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)

        rec_pool[sid].copy_(S.to(rec_pool.dtype))


# ---------------------------------------------------------------------------
# Public APIs (Triton CUDA fast paths + exact PyTorch fallbacks)
# ---------------------------------------------------------------------------


def slot_indexed_causal_conv1d_update(
    x: torch.Tensor,
    conv_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dummy_slot: int = -1,
) -> torch.Tensor:
    """In-place slot-indexed causal conv1d decode update (CUDA-Graph safe)."""
    if x.ndim == 3:
        if x.shape[2] != 1:
            raise ValueError(f"Expected x.shape[2] == 1 for decode, got {x.shape}")
        x2 = x.squeeze(2)
    elif x.ndim == 2:
        x2 = x
    else:
        raise ValueError(f"Expected 2D or 3D x, got {x.shape}")

    w2 = weight.squeeze(1) if (weight.ndim == 3 and weight.shape[1] == 1) else weight
    if w2.ndim != 2:
        raise ValueError(f"Expected weight [C, K] or [C, 1, K], got {weight.shape}")

    B_pad, C = x2.shape
    max_slots_rows, C_pool, K = conv_pool.shape
    if C_pool != C or w2.shape != (C, K):
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, conv_pool={tuple(conv_pool.shape)}, weight={tuple(weight.shape)}"
        )
    if activation not in ("silu", "swish", None):
        raise ValueError(
            f"Unsupported activation={activation!r}; expected 'silu', 'swish', or None"
        )
    if B_pad == 0:
        return torch.empty((0, C, 1), dtype=x.dtype, device=x.device)

    if not _can_use_triton(x2, conv_pool, slot_ids, w2, bias):
        return slot_indexed_causal_conv1d_update_ref(
            x2,
            conv_pool,
            slot_ids,
            w2,
            bias=bias,
            activation=activation,
            dummy_slot=dummy_slot,
        )

    y2 = torch.empty((B_pad, C), dtype=x.dtype, device=x.device)
    has_bias = bias is not None
    bias_ptr = bias if has_bias else w2
    stride_bias = bias.stride(0) if has_bias else 0
    use_silu = activation in ("silu", "swish")

    BLOCK_C = 128
    grid = (B_pad, triton.cdiv(C, BLOCK_C))
    _slot_indexed_causal_conv1d_update_kernel[grid](
        x2,
        conv_pool,
        slot_ids,
        w2,
        bias_ptr,
        y2,
        x2.stride(0),
        x2.stride(1),
        conv_pool.stride(0),
        conv_pool.stride(1),
        conv_pool.stride(2),
        slot_ids.stride(0),
        w2.stride(0),
        w2.stride(1),
        stride_bias,
        y2.stride(0),
        y2.stride(1),
        C,
        max_slots_rows,
        dummy_slot,
        K=K,
        BLOCK_C=BLOCK_C,
        HAS_BIAS=has_bias,
        USE_SILU=use_silu,
        num_warps=4,
    )
    return y2.unsqueeze(2)


def slot_indexed_causal_conv1d_verify(
    x: torch.Tensor,
    conv_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dummy_slot: int = -1,
) -> torch.Tensor:
    """In-place K-step causal conv1d verify (1 state read + 1 state write, CUDA-Graph safe)."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D x [B, C, K], got {x.shape}")
    w2 = weight.squeeze(1) if (weight.ndim == 3 and weight.shape[1] == 1) else weight
    if w2.ndim != 2:
        raise ValueError(f"Expected weight [C, d_conv] or [C, 1, d_conv], got {weight.shape}")

    B, C, K_steps = x.shape
    max_slots_rows, C_pool, d_conv = conv_pool.shape
    if C_pool != C or w2.shape != (C, d_conv):
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, conv_pool={tuple(conv_pool.shape)}, weight={tuple(weight.shape)}"
        )
    if activation not in ("silu", "swish", None):
        raise ValueError(
            f"Unsupported activation={activation!r}; expected 'silu', 'swish', or None"
        )
    if B == 0 or K_steps == 0:
        return torch.empty((B, C, K_steps), dtype=x.dtype, device=x.device)

    if not _can_use_triton(x, conv_pool, slot_ids, w2, bias):
        return slot_indexed_causal_conv1d_verify_ref(
            x,
            conv_pool,
            slot_ids,
            w2,
            bias=bias,
            activation=activation,
            dummy_slot=dummy_slot,
        )

    y = torch.empty((B, C, K_steps), dtype=x.dtype, device=x.device)
    has_bias = bias is not None
    bias_ptr = bias if has_bias else w2
    stride_bias = bias.stride(0) if has_bias else 0
    use_silu = activation in ("silu", "swish")

    BLOCK_C = 128
    grid = (B, triton.cdiv(C, BLOCK_C))
    _slot_indexed_causal_conv1d_verify_kernel[grid](
        x,
        conv_pool,
        slot_ids,
        w2,
        bias_ptr,
        y,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        conv_pool.stride(0),
        conv_pool.stride(1),
        conv_pool.stride(2),
        slot_ids.stride(0),
        w2.stride(0),
        w2.stride(1),
        stride_bias,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        C,
        K_steps,
        max_slots_rows,
        dummy_slot,
        D_CONV=d_conv,
        BLOCK_C=BLOCK_C,
        HAS_BIAS=has_bias,
        USE_SILU=use_silu,
        num_warps=4,
    )
    return y


def slot_indexed_causal_conv1d_rollback(
    x_saved: torch.Tensor,
    conv_pool: torch.Tensor,
    conv_snap: torch.Tensor,
    slot_ids: torch.Tensor,
    accept_lens: torch.Tensor,
    K_total: int,
    dummy_slot: int = -1,
) -> None:
    """O(1) bit-exact conv1d rollback from pre-verify snapshot (CUDA-Graph safe)."""
    if x_saved.ndim != 3 or conv_snap.ndim != 3:
        raise ValueError(
            f"Expected 3D x_saved [B, C, K_total] and conv_snap [B, C, d_conv], "
            f"got {x_saved.shape} and {conv_snap.shape}"
        )
    B, C, K_buf = x_saved.shape
    max_slots_rows, C_pool, d_conv = conv_pool.shape
    if C_pool != C or conv_snap.shape != (B, C, d_conv) or K_total > K_buf:
        raise ValueError(
            f"Incompatible rollback shapes: x_saved={tuple(x_saved.shape)}, "
            f"conv_pool={tuple(conv_pool.shape)}, conv_snap={tuple(conv_snap.shape)}, K_total={K_total}"
        )
    if B == 0:
        return

    if not _can_use_triton(x_saved, conv_pool, conv_snap, slot_ids, accept_lens):
        slot_indexed_causal_conv1d_rollback_ref(
            x_saved,
            conv_pool,
            conv_snap,
            slot_ids,
            accept_lens,
            K_total,
            dummy_slot=dummy_slot,
        )
        return

    BLOCK_C = 128
    grid = (B, triton.cdiv(C, BLOCK_C))
    _slot_indexed_causal_conv1d_rollback_kernel[grid](
        x_saved,
        conv_pool,
        conv_snap,
        slot_ids,
        accept_lens,
        x_saved.stride(0),
        x_saved.stride(1),
        x_saved.stride(2),
        conv_pool.stride(0),
        conv_pool.stride(1),
        conv_pool.stride(2),
        conv_snap.stride(0),
        conv_snap.stride(1),
        conv_snap.stride(2),
        slot_ids.stride(0),
        accept_lens.stride(0),
        C,
        K_total,
        max_slots_rows,
        dummy_slot,
        D_CONV=d_conv,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )


def slot_indexed_gdn_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    rec_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    scale: float | None = None,
    dummy_slot: int = -1,
    use_qk_l2norm_in_kernel: bool = False,
    l2norm_eps: float = 1e-6,
) -> torch.Tensor:
    """In-place slot-indexed single-token (T=1) Gated Delta Rule decode (CUDA-Graph safe)."""
    q3, k3, v3, g2, beta2 = _normalize_gdn_inputs(q, k, v, g, beta)
    B_pad, H_k, K_d = q3.shape
    B_v, H_v, V_d = v3.shape
    max_slots_rows, H_pool, K_pool, V_pool = rec_pool.shape

    if (
        k3.shape != (B_pad, H_k, K_d)
        or B_v != B_pad
        or g2.shape != (B_pad, H_v)
        or beta2.shape != (B_pad, H_v)
    ):
        raise ValueError(
            f"Incompatible GDN shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, "
            f"v={tuple(v.shape)}, g={tuple(g.shape)}, beta={tuple(beta.shape)}"
        )
    if H_pool != H_v or K_pool != K_d or V_pool != V_d:
        raise ValueError(
            f"rec_pool shape {tuple(rec_pool.shape)} incompatible with (H_v={H_v}, K_d={K_d}, V_d={V_d})"
        )
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be divisible by H_k={H_k}")

    sc = (1.0 / math.sqrt(K_d)) if scale is None else float(scale)
    if B_pad == 0:
        return torch.empty((0, 1, H_v, V_d), dtype=q.dtype, device=q.device)

    if not _can_use_triton(q3, k3, v3, g2, beta2, rec_pool, slot_ids):
        return slot_indexed_gdn_decode_ref(
            q3,
            k3,
            v3,
            g2,
            beta2,
            rec_pool,
            slot_ids,
            scale=sc,
            dummy_slot=dummy_slot,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            l2norm_eps=l2norm_eps,
        )

    G_QK = H_v // H_k
    K_PAD = max(16, _next_power_of_2(K_d))
    BLOCK_V = 32 if K_PAD <= 128 else 16
    if V_d <= 16:
        BLOCK_V = 16

    out3 = torch.empty((B_pad, H_v, V_d), dtype=q.dtype, device=q.device)
    grid = (B_pad * H_v, triton.cdiv(V_d, BLOCK_V))
    _slot_indexed_gdn_decode_kernel[grid](
        q3,
        k3,
        v3,
        g2,
        beta2,
        rec_pool,
        slot_ids,
        out3,
        q3.stride(0),
        q3.stride(1),
        q3.stride(2),
        k3.stride(0),
        k3.stride(1),
        k3.stride(2),
        v3.stride(0),
        v3.stride(1),
        v3.stride(2),
        g2.stride(0),
        g2.stride(1),
        beta2.stride(0),
        beta2.stride(1),
        rec_pool.stride(0),
        rec_pool.stride(1),
        rec_pool.stride(2),
        rec_pool.stride(3),
        slot_ids.stride(0),
        out3.stride(0),
        out3.stride(1),
        out3.stride(2),
        sc,
        max_slots_rows,
        dummy_slot,
        H_V=H_v,
        G_QK=G_QK,
        K_D=K_d,
        K_PAD=K_PAD,
        V_D=V_d,
        BLOCK_V=BLOCK_V,
        USE_QK_L2NORM=bool(use_qk_l2norm_in_kernel),
        L2NORM_EPS=float(l2norm_eps),
        num_warps=4,
    )
    return out3.unsqueeze(1)


def slot_indexed_gdn_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    rec_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
    dummy_slot: int = -1,
    scale: float | None = None,
    l2norm_eps: float = 1e-6,
) -> torch.Tensor:
    """K-step register-resident in-place GDN verify (1 read + 1 write of FP32 S, CUDA-Graph safe)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
        raise ValueError(
            f"Expected q,k [B,K,H_k,D_k], v [B,K,H_v,D_v], g,beta [B,K,H_v]; got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}, g={tuple(g.shape)}, beta={tuple(beta.shape)}"
        )
    B, K_steps, H_k, D_k = q.shape
    B_v, K_v, H_v, D_v = v.shape
    max_slots_rows, H_pool, K_pool, V_pool = rec_pool.shape
    if (
        k.shape != (B, K_steps, H_k, D_k)
        or (B_v, K_v) != (B, K_steps)
        or g.shape != (B, K_steps, H_v)
        or beta.shape != (B, K_steps, H_v)
    ):
        raise ValueError("Incompatible GDN verify tensor shapes")
    if H_pool != H_v or K_pool != D_k or V_pool != D_v:
        raise ValueError(
            f"rec_pool shape {tuple(rec_pool.shape)} incompatible with (H_v={H_v}, D_k={D_k}, D_v={D_v})"
        )
    if H_v % H_k != 0:
        raise ValueError(f"H_v={H_v} must be divisible by H_k={H_k}")

    sc = (1.0 / math.sqrt(D_k)) if scale is None else float(scale)
    if B == 0 or K_steps == 0:
        return torch.empty((B, K_steps, H_v, D_v), dtype=q.dtype, device=q.device)

    if not _can_use_triton(q, k, v, g, beta, rec_pool, slot_ids):
        return slot_indexed_gdn_verify_ref(
            q,
            k,
            v,
            g,
            beta,
            rec_pool,
            slot_ids,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            dummy_slot=dummy_slot,
            scale=sc,
            l2norm_eps=l2norm_eps,
        )

    G_QK = H_v // H_k
    K_PAD = max(16, _next_power_of_2(D_k))
    BLOCK_V = 32 if K_PAD <= 128 else 16
    if D_v <= 16:
        BLOCK_V = 16

    out = torch.empty((B, K_steps, H_v, D_v), dtype=q.dtype, device=q.device)
    grid = (B * H_v, triton.cdiv(D_v, BLOCK_V))
    _slot_indexed_gdn_verify_kernel[grid](
        q,
        k,
        v,
        g,
        beta,
        rec_pool,
        slot_ids,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        g.stride(0),
        g.stride(1),
        g.stride(2),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        rec_pool.stride(0),
        rec_pool.stride(1),
        rec_pool.stride(2),
        rec_pool.stride(3),
        slot_ids.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        sc,
        K_steps,
        max_slots_rows,
        dummy_slot,
        H_V=H_v,
        G_QK=G_QK,
        K_D=D_k,
        K_PAD=K_PAD,
        V_D=D_v,
        BLOCK_V=BLOCK_V,
        USE_QK_L2NORM=bool(use_qk_l2norm_in_kernel),
        L2NORM_EPS=float(l2norm_eps),
        num_warps=4,
    )
    return out


def slot_indexed_gdn_rollback_replay(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    rec_pool: torch.Tensor,
    rec_snap: torch.Tensor,
    slot_ids: torch.Tensor,
    accept_lens: torch.Tensor,
    K_total: int,
    use_qk_l2norm_in_kernel: bool = True,
    dummy_slot: int = -1,
    scale: float | None = None,
    l2norm_eps: float = 1e-6,
) -> None:
    """Bit-exact GDN rollback replay from pre-verify snapshot (CUDA-Graph safe)."""
    if k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3 or rec_snap.ndim != 4:
        raise ValueError("Invalid tensor rank in slot_indexed_gdn_rollback_replay")
    B, K_buf, H_k, D_k = k.shape
    B_v, K_v, H_v, D_v = v.shape
    max_slots_rows, H_pool, K_pool, V_pool = rec_pool.shape
    if (
        (B_v, K_v) != (B, K_buf)
        or K_total > K_buf
        or g.shape != (B, K_buf, H_v)
        or beta.shape != (B, K_buf, H_v)
        or rec_snap.shape != (B, H_v, D_k, D_v)
        or (H_pool, K_pool, V_pool) != (H_v, D_k, D_v)
        or H_v % H_k != 0
    ):
        raise ValueError("Incompatible shapes in slot_indexed_gdn_rollback_replay")
    if B == 0:
        return

    if not _can_use_triton(k, v, g, beta, rec_pool, rec_snap, slot_ids, accept_lens):
        slot_indexed_gdn_rollback_replay_ref(
            q,
            k,
            v,
            g,
            beta,
            rec_pool,
            rec_snap,
            slot_ids,
            accept_lens,
            K_total,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            dummy_slot=dummy_slot,
            scale=scale,
            l2norm_eps=l2norm_eps,
        )
        return

    G_QK = H_v // H_k
    K_PAD = max(16, _next_power_of_2(D_k))
    BLOCK_V = 32 if K_PAD <= 128 else 16
    if D_v <= 16:
        BLOCK_V = 16

    grid = (B * H_v, triton.cdiv(D_v, BLOCK_V))
    _slot_indexed_gdn_rollback_replay_kernel[grid](
        k,
        v,
        g,
        beta,
        rec_pool,
        rec_snap,
        slot_ids,
        accept_lens,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        g.stride(0),
        g.stride(1),
        g.stride(2),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        rec_pool.stride(0),
        rec_pool.stride(1),
        rec_pool.stride(2),
        rec_pool.stride(3),
        rec_snap.stride(0),
        rec_snap.stride(1),
        rec_snap.stride(2),
        rec_snap.stride(3),
        slot_ids.stride(0),
        accept_lens.stride(0),
        K_total,
        max_slots_rows,
        dummy_slot,
        H_V=H_v,
        G_QK=G_QK,
        K_D=D_k,
        K_PAD=K_PAD,
        V_D=D_v,
        BLOCK_V=BLOCK_V,
        USE_QK_L2NORM=bool(use_qk_l2norm_in_kernel),
        L2NORM_EPS=float(l2norm_eps),
        num_warps=4,
    )
