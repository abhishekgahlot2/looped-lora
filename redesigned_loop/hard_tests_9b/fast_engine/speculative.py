"""Speculative verification that keeps the output distribution. Greedy decoding gets an exact match. Sampling at
temperature 1.0, top-p 0.95, top-k 20 uses rejection sampling (Leviathan et al.). Drafts come from n-gram copies or
the MTP head. Uniforms are keyed on the request seed and position."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore


# ---------------------------------------------------------------------------
# Deterministic SplitMix64 Uniform RNG (Stateless, Permutation-Invariant)
# ---------------------------------------------------------------------------

def stateless_uniform_u01_salted(
    seeds: np.ndarray,
    positions: np.ndarray,
    salt: int = 0,
) -> np.ndarray:
    """Stateless SplitMix64 hash -> float32 uniform strictly in (0, 1)."""
    with np.errstate(over="ignore"):
        s_u = seeds.astype(np.uint64)
        p_u = positions.astype(np.uint64) + np.uint64(1)
        x = (s_u * np.uint64(0x9E3779B97F4A7C15)) ^ (p_u * np.uint64(0xBF58476D1CE4E5B9))
        if salt != 0:
            x = x ^ (np.uint64(salt) * np.uint64(0x94D049BB133111EB))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    u = ((x >> np.uint64(40)).astype(np.float64) + 0.5) / float(1 << 24)
    return u.astype(np.float32)


def _scalar_uniform_u01(seed: int, pos: int, salt: int = 0) -> float:
    arr = stateless_uniform_u01_salted(
        np.array([seed], dtype=np.int64),
        np.array([pos], dtype=np.int64),
        salt=salt,
    )
    return float(arr[0])


# ---------------------------------------------------------------------------
# Exact Target Logit Filtering (matches engine.sample_next_tokens identically)
# ---------------------------------------------------------------------------

def _filter_logits_sparse(
    logits: Any,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
) -> tuple[Any, Any]:
    """Return `(cand_idx, cand_probs)` in fp32 over the exact active support (size `top_k` or `V`)."""
    assert torch is not None
    orig_shape = logits.shape[:-1]
    V = logits.shape[-1]
    flat = logits.reshape(-1, V)

    if temperature <= 0.0:
        idx = flat.argmax(dim=-1, keepdim=True)
        probs = torch.ones_like(idx, dtype=torch.float32)
        return idx.reshape(*orig_shape, 1), probs.reshape(*orig_shape, 1)

    if 0 < top_k < V:
        # Run topk directly on bf16/fp16 logits (strictly monotonic for T>0; avoids 467MB fp32 cast)
        vals_raw, idx = torch.topk(flat, top_k, dim=-1)
        vals = vals_raw.float() / float(temperature)
        if 0.0 < top_p < 1.0:
            probs = torch.softmax(vals, dim=-1)
            cum = probs.cumsum(dim=-1)
            drop = (cum - probs) >= top_p
            drop[:, 0] = False
            vals = vals.masked_fill(drop, float("-inf"))
        probs = torch.softmax(vals, dim=-1)
        return idx.reshape(*orig_shape, top_k), probs.reshape(*orig_shape, top_k)

    x = flat.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        vals, idx = torch.sort(x, descending=True, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        cum = probs.cumsum(dim=-1)
        drop = (cum - probs) >= top_p
        drop[:, 0] = False
        vals = vals.masked_fill(drop, float("-inf"))
        probs = torch.softmax(vals, dim=-1)
        return idx.reshape(*orig_shape, V), probs.reshape(*orig_shape, V)

    probs = torch.softmax(x, dim=-1)
    idx = torch.arange(V, device=logits.device, dtype=torch.long).unsqueeze(0).expand(flat.shape[0], V)
    return idx.reshape(*orig_shape, V), probs.reshape(*orig_shape, V)


def filter_logits_to_probs(
    logits: Any,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
) -> Any:
    """Filter `[..., V]` logits with exact (temperature, top_k, top_p) into dense fp32 probabilities."""
    assert torch is not None
    V = logits.shape[-1]
    idx, probs = _filter_logits_sparse(logits, temperature=temperature, top_p=top_p, top_k=top_k)
    if probs.shape[-1] == V and torch.equal(
        idx.reshape(-1, V)[0], torch.arange(V, device=logits.device, dtype=idx.dtype)
    ):
        return probs
    dense = torch.zeros(logits.shape, dtype=torch.float32, device=logits.device)
    dense.scatter_(-1, idx, probs)
    return dense


def _sample_from_sparse(idx_1d: np.ndarray, probs_1d: np.ndarray, u: float) -> int:
    total = float(probs_1d.sum())
    if total <= 1e-12:
        return int(idx_1d[0])
    cdf = np.cumsum(probs_1d / total, dtype=np.float64)
    cdf[-1] = 1.0
    pos = int(np.searchsorted(cdf, u, side="right"))
    if pos >= len(idx_1d):
        pos = len(idx_1d) - 1
    return int(idx_1d[pos])


# ---------------------------------------------------------------------------
# Lossless Leviathan Rejection Sampling Verification
# ---------------------------------------------------------------------------

def speculative_verify_and_sample(
    target_logits: Any,
    draft_tokens: Any,
    draft_probs: Any | None = None,
    draft_top_idx: Any | None = None,
    draft_top_probs: Any | None = None,
    active_draft_lens: list[int] | None = None,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    req_seeds: list[int] | None = None,
    base_positions: list[int] | None = None,
    stop_ids: set[int] | None = None,
    row_is_delta_q: list[bool] | None = None,
    check_finite: bool = True,
) -> tuple[list[list[int]], list[int]]:
    """Verify `K-1` drafted tokens against `[B, K, V]` target logits and emit exact lossless tokens."""
    assert torch is not None
    B, K, V = target_logits.shape
    stops = stop_ids or set()

    if isinstance(draft_tokens, torch.Tensor):
        drafts_list = draft_tokens.detach().cpu().tolist()
    else:
        drafts_list = [list(row) for row in draft_tokens]

    if active_draft_lens is None:
        eff_lens = [min(K - 1, len(drafts_list[b])) if b < len(drafts_list) else 0 for b in range(B)]
    else:
        eff_lens = [max(0, min(K - 1, int(l))) for l in active_draft_lens]

    seeds = req_seeds if req_seeds is not None else [2026 + b * 1_000_003 for b in range(B)]
    base_pos = base_positions if base_positions is not None else [0] * B

    # Avoid extra full-vocab GPU->CPU sync when caller already checked finiteness
    if check_finite and not torch.isfinite(target_logits).all():
        target_logits = torch.nan_to_num(target_logits, nan=0.0, posinf=0.0, neginf=0.0)

    # Fast exact greedy path (bit-exact)
    if not do_sample or temperature <= 0.0:
        argmax_ids = target_logits.argmax(dim=-1).detach().cpu().tolist()  # [B, K]
        emitted_all: list[list[int]] = []
        accept_lens: list[int] = []
        for b in range(B):
            L_b = eff_lens[b]
            d_row = drafts_list[b] if b < len(drafts_list) else []
            emitted: list[int] = []
            rejected = False
            for j in range(L_b):
                tgt_tok = int(argmax_ids[b][j])
                d_tok = int(d_row[j])
                if d_tok == tgt_tok:
                    emitted.append(d_tok)
                    if d_tok in stops:
                        rejected = True
                        break
                else:
                    emitted.append(tgt_tok)
                    rejected = True
                    break
            if not rejected:
                bonus = int(argmax_ids[b][L_b])
                emitted.append(bonus)
            emitted_all.append(emitted)
            accept_lens.append(len(emitted))
        return emitted_all, accept_lens

    # Lossless stochastic Leviathan rejection sampling over sparse active support (`top_k` or `V`)
    cand_idx_t, cand_probs_t = _filter_logits_sparse(
        target_logits, temperature=temperature, top_p=top_p, top_k=top_k
    )
    cand_idx_np = cand_idx_t.detach().cpu().numpy()      # [B, K, M]
    cand_probs_np = cand_probs_t.detach().cpu().numpy()  # [B, K, M]

    has_sparse_q = (draft_top_idx is not None) and (draft_top_probs is not None)
    has_dense_q = (draft_probs is not None) and not has_sparse_q
    q_idx_np = draft_top_idx.detach().cpu().numpy() if has_sparse_q else None
    q_probs_np = draft_top_probs.detach().cpu().numpy() if has_sparse_q else None
    q_dense_t = draft_probs if has_dense_q else None
    q_sparse_k = q_idx_np.shape[1] if has_sparse_q else 0
    q_dense_k = q_dense_t.shape[1] if has_dense_q else 0

    # Precompute all [B, K] SplitMix64 uniforms in 3 vectorized numpy calls (0 per-token Python allocs)
    seeds_mat = np.broadcast_to(np.asarray(seeds, dtype=np.int64)[:, None], (B, K))
    pos_mat = np.asarray(base_pos, dtype=np.int64)[:, None] + np.arange(K, dtype=np.int64)[None, :]
    u_acc_mat = stateless_uniform_u01_salted(seeds_mat, pos_mat, salt=1)    # [B, K]
    u_res_mat = stateless_uniform_u01_salted(seeds_mat, pos_mat, salt=2)    # [B, K]
    u_bonus_mat = stateless_uniform_u01_salted(seeds_mat, pos_mat, salt=0)  # [B, K]

    emitted_all = []
    accept_lens = []

    for b in range(B):
        L_b = eff_lens[b]
        d_row = drafts_list[b] if b < len(drafts_list) else []
        emitted = []
        rejected = False

        row_delta = bool(row_is_delta_q[b]) if row_is_delta_q is not None else False
        for j in range(L_b):
            d_tok = int(d_row[j])
            p_idx = cand_idx_np[b, j]
            p_val = cand_probs_np[b, j]

            # Look up p_j(d_tok) in sparse target distribution
            matches = np.nonzero(p_idx == d_tok)[0]
            p_d = float(p_val[matches[0]]) if matches.size > 0 else 0.0

            use_delta = (
                row_delta
                or (not has_sparse_q and not has_dense_q)
                or (has_sparse_q and j >= q_sparse_k)
                or (has_dense_q and j >= q_dense_k)
            )
            if use_delta:
                # Delta-q draft (e.g. N-gram copy): q(d_tok) = 1.0, q(other) = 0.0
                if p_d > 0.0 and float(u_acc_mat[b, j]) < p_d:
                    emitted.append(d_tok)
                    if d_tok in stops:
                        rejected = True
                        break
                    continue

                # Rejected delta-q: residual r(v) = max(p(v) - 1[v==d], 0) = p(v) with p[d] zeroed
                res_p = p_val.copy()
                if matches.size > 0:
                    res_p[matches[0]] = 0.0
                if float(res_p.sum()) <= 1e-12:
                    res_p = p_val
                tok_new = _sample_from_sparse(p_idx, res_p, float(u_res_mat[b, j]))
                emitted.append(tok_new)
                rejected = True
                break

            # Probabilistic draft (MTP sparse top-k or dense q_j): vectorized small-array lookup (no dict)
            if has_sparse_q:
                qi = q_idx_np[b, j]
                qp = q_probs_np[b, j]
                qm = np.nonzero(qi == d_tok)[0]
                q_d = float(qp[qm[0]]) if qm.size > 0 else 0.0
            else:
                q_d = float(q_dense_t[b, j, d_tok].item())

            acc_prob = min(1.0, p_d / max(q_d, 1e-12)) if p_d > 0.0 else 0.0
            if acc_prob > 0.0 and float(u_acc_mat[b, j]) < acc_prob:
                emitted.append(d_tok)
                if d_tok in stops:
                    rejected = True
                    break
                continue

            # Exact residual r(v) = clamp(p_j(v) - q_j(v), min=0.0) over active target support p_idx
            if has_sparse_q:
                if p_idx.size <= 64 and qi.size <= 64:
                    q_on_p = ((p_idx[:, None] == qi[None, :]) * qp[None, :]).sum(axis=1, dtype=np.float32)
                else:
                    q_map = {int(tok_k): float(pr_k) for tok_k, pr_k in zip(qi, qp)}
                    q_on_p = np.fromiter((q_map.get(int(t), 0.0) for t in p_idx), dtype=np.float32, count=p_idx.size)
            else:
                idx_t = torch.from_numpy(p_idx).to(device=q_dense_t.device, dtype=torch.long)
                q_on_p = q_dense_t[b, j].index_select(0, idx_t).float().detach().cpu().numpy()

            res_p = np.maximum(p_val - q_on_p, 0.0)
            if float(res_p.sum()) <= 1e-12:
                res_p = p_val
            tok_new = _sample_from_sparse(p_idx, res_p, float(u_res_mat[b, j]))
            emitted.append(tok_new)
            rejected = True
            break

        if not rejected:
            # All L_b drafts accepted -> sample bonus token from p_{L_b} (with salt=0 matching K=1)
            bonus_tok = _sample_from_sparse(cand_idx_np[b, L_b], cand_probs_np[b, L_b], float(u_bonus_mat[b, L_b]))
            emitted.append(bonus_tok)

        emitted_all.append(emitted)
        accept_lens.append(len(emitted))

    return emitted_all, accept_lens


# ---------------------------------------------------------------------------
# Adaptive N-gram Copy Drafter (O(1) 4-gram index + cyclic period-P wrap)
# ---------------------------------------------------------------------------

@dataclass
class _NgramSeqState:
    history: list[int] = field(default_factory=list)
    # 4-gram -> (prev_start, last_start) so tail lookup never self-matches
    index: dict[tuple[int, int, int, int], tuple[int, int]] = field(default_factory=dict)
    full_accept_streak: int = 0


class AdaptiveNgramDrafter:
    """O(1) per-request 4-gram suffix lookup drafter with cyclic period-P wrap & K=16 -> K=32 escalation."""

    def __init__(self, ngram_n: int = 4, max_back_ext: int = 32):
        assert ngram_n == 4, "AdaptiveNgramDrafter uses fast O(1) 4-gram hashing"
        self.ngram_n = 4
        self.max_back_ext = int(max_back_ext)
        self._seqs: dict[int, _NgramSeqState] = {}

    def _index_range(self, st: _NgramSeqState, start_i: int, end_i: int) -> None:
        h = st.history
        idx = st.index
        for i in range(max(0, start_i), end_i):
            key = (h[i], h[i + 1], h[i + 2], h[i + 3])
            prev_pair = idx.get(key)
            if prev_pair is None:
                idx[key] = (-1, i)
            else:
                idx[key] = (prev_pair[1], i)

    def register(self, req_id: int, init_tokens: list[int]) -> None:
        st = _NgramSeqState(history=[int(t) for t in init_tokens])
        if len(st.history) >= 4:
            self._index_range(st, 0, len(st.history) - 3)
        self._seqs[req_id] = st

    def append_tokens(self, req_id: int, tokens: list[int]) -> None:
        if not tokens:
            return
        st = self._seqs.get(req_id)
        if st is None:
            self.register(req_id, tokens)
            return
        old_len = len(st.history)
        st.history.extend(int(t) for t in tokens)
        new_len = len(st.history)
        if new_len >= 4:
            self._index_range(st, max(0, old_len - 3), new_len - 3)

    def remove(self, req_id: int) -> None:
        self._seqs.pop(req_id, None)

    def get_streak(self, req_id: int) -> int:
        st = self._seqs.get(req_id)
        return st.full_accept_streak if st is not None else 0

    def record_outcome(self, req_id: int, proposed_len: int, accepted_drafts: int) -> None:
        st = self._seqs.get(req_id)
        if st is None:
            return
        if proposed_len > 0 and accepted_drafts >= proposed_len:
            st.full_accept_streak += 1
        elif accepted_drafts >= 16:
            # High acceptance in a repetition loop (e.g. 30/63 accepted at T=1.0): stay at K=64
            st.full_accept_streak = max(st.full_accept_streak, 3)
        elif accepted_drafts >= 8:
            # Gentle decay on moderate partial accept instead of resetting all the way to K=8
            st.full_accept_streak = max(1, st.full_accept_streak - 1)
        else:
            st.full_accept_streak = 0

    def propose(
        self,
        req_id: int,
        max_draft: int = 15,
        loop_max_draft: int = 63,
    ) -> tuple[list[int], int]:
        """Propose adaptive copy draft tokens with cyclic wrap-around & K=8->16->32->64 streak escalation."""
        st = self._seqs.get(req_id)
        if st is None or (max_draft <= 0 and loop_max_draft <= 0):
            return [], 0
        h = st.history
        n = len(h)
        if n < 5:
            return [], 0

        tail_start = n - 4
        key = (h[tail_start], h[tail_start + 1], h[tail_start + 2], h[tail_start + 3])
        pair = st.index.get(key)
        if pair is None:
            return [], 0

        prev_pos, last_pos = pair
        m = last_pos if last_pos < tail_start else prev_pos
        if m < 0:
            return [], 0

        # Extend match backwards up to max_back_ext tokens to measure match quality
        match_len = 4
        max_ext = min(self.max_back_ext - 4, m)
        for off in range(1, max_ext + 1):
            if h[m - off] == h[tail_start - off]:
                match_len += 1
            else:
                break

        # Adaptive escalation: K=8 (or 16 if match>=8) -> K=16 -> K=32 -> K=64
        cap = max(int(max_draft), int(loop_max_draft))
        if st.full_accept_streak >= 3:
            eff_n = min(cap, 63)
        elif st.full_accept_streak == 2:
            eff_n = min(cap, 31)
        elif st.full_accept_streak == 1:
            eff_n = min(cap, max(int(max_draft), min(int(loop_max_draft), 15)), 15)
        else:
            base_n = 15 if match_len >= 8 else 7
            eff_n = min(int(max_draft), base_n)

        if eff_n <= 0:
            return [], 0

        period = tail_start - m
        assert period >= 1
        drafts: list[int] = []
        base = m + 4
        for k in range(eff_n):
            src = base + k
            if src < n:
                drafts.append(h[src])
            else:
                # Live period-P repetition loop wrap-around
                drafts.append(h[base + (k % period)])
        return drafts, match_len
