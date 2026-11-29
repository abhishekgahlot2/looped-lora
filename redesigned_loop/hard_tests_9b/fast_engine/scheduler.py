"""Continuous-batching scheduler, paged-KV allocator, model spec discovery and on-disk progress checkpoints. It is pure
Python and NumPy, so the logic can be tested on CPU."""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

DEFAULT_PAGE_SIZE = 128
DEFAULT_BUCKETS = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)


@dataclass(frozen=True)
class DualTailLayout:
    """Detected 2-depth duplicated tail layout for batched 2B tail execution."""

    depths: tuple[int, int]
    trunk_end_pos: int
    tail1_positions: tuple[int, ...]
    tail2_positions: tuple[int, ...]
    # Paired layer_idx tuples (lid_d1, lid_d2) for FullAttn and GDN tail layers
    attn_pairs: tuple[tuple[int, int], ...]
    gdn_pairs: tuple[tuple[int, int], ...]


def _detect_dual_tail_layout(model: Any, lm: Any) -> DualTailLayout | None:
    """Detect exact 2-depth MultiDepthLMHead tail structure produced by `install_multidepth_tails`."""
    head = getattr(model, "lm_head", None)
    if head is None:
        return None
    depths = getattr(head, "depths", None)
    holder = getattr(head, "holder", None)
    base_head = getattr(head, "base_head", None)
    norm = getattr(head, "norm", None)
    if not (
        isinstance(depths, (list, tuple))
        and len(depths) == 2
        and isinstance(holder, dict)
        and base_head is not None
        and norm is not None
    ):
        return None

    d1, d2 = int(depths[0]), int(depths[1])
    layers = list(lm.layers)
    load1_pos = save1_pos = load2_pos = save2_pos = -1

    for idx, mod in enumerate(layers):
        if getattr(mod, "holder", None) is not holder:
            continue
        cls_name = type(mod).__name__
        k = getattr(mod, "key", None)
        if cls_name == "LoadState" and k == f"h{d1}" and load1_pos < 0:
            load1_pos = idx
        elif cls_name == "SaveState" and k == f"tail_{d1}" and save1_pos < 0:
            save1_pos = idx
        elif cls_name == "LoadState" and k == f"h{d2}" and load2_pos < 0:
            load2_pos = idx
        elif cls_name == "SaveState" and k == f"tail_{d2}" and save2_pos < 0:
            save2_pos = idx

    if not (
        0 <= load1_pos < save1_pos
        and load2_pos == save1_pos + 1
        and load2_pos < save2_pos == len(layers) - 1
    ):
        return None

    tail1_pos = tuple(range(load1_pos + 1, save1_pos))
    tail2_pos = tuple(range(load2_pos + 1, save2_pos))
    if not tail1_pos or len(tail1_pos) != len(tail2_pos):
        return None

    attn_pairs: list[tuple[int, int]] = []
    gdn_pairs: list[tuple[int, int]] = []
    for p1, p2 in zip(tail1_pos, tail2_pos):
        m1, m2 = layers[p1], layers[p2]
        # Must be direct shallow-copied decoder layers (not CondVisit or pseudo-layers)
        if hasattr(m1, "holder") or hasattr(m2, "holder"):
            return None
        if hasattr(m1, "mlp") and hasattr(m2, "mlp") and m1.mlp is not m2.mlp:
            return None
        if hasattr(m1, "self_attn") and hasattr(m2, "self_attn"):
            attn_pairs.append((int(m1.self_attn.layer_idx), int(m2.self_attn.layer_idx)))
        elif hasattr(m1, "linear_attn") and hasattr(m2, "linear_attn"):
            gdn_pairs.append((int(m1.linear_attn.layer_idx), int(m2.linear_attn.layer_idx)))
        else:
            return None

    return DualTailLayout(
        depths=(d1, d2),
        trunk_end_pos=int(load1_pos),
        tail1_positions=tail1_pos,
        tail2_positions=tail2_pos,
        attn_pairs=tuple(attn_pairs),
        gdn_pairs=tuple(gdn_pairs),
    )


@dataclass(frozen=True)
class ModelCacheSpec:
    """Dynamically discovered hybrid FullAttn + GDN cache geometry (9B, 27B, looped, multi-depth)."""

    num_total_layers: int
    max_position_embeddings: int
    vocab_size: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    # Active FullAttn layer_idx values in forward order -> dense slot index 0..num_attn_slots-1
    attn_layer_ids: tuple[int, ...]
    # Active GDN layer_idx values in forward order -> dense slot index 0..num_gdn_slots-1
    gdn_layer_ids: tuple[int, ...]
    # Skipped CondVisit layer_idx values (rep > depth)
    skipped_layer_ids: tuple[int, ...]
    # GDN per-layer state shapes (read dynamically from model/config)
    gdn_conv_dim: int
    gdn_conv_kernel_size: int
    gdn_num_v_heads: int
    gdn_head_k_dim: int
    gdn_head_v_dim: int
    kv_dtype_bytes: int = 2        # bf16
    conv_dtype_bytes: int = 2      # bf16
    recurrent_dtype_bytes: int = 4 # fp32 (mamba_ssm_dtype)
    dual_tail: DualTailLayout | None = None

    @property
    def num_attn_slots(self) -> int:
        return len(self.attn_layer_ids)

    @property
    def num_gdn_slots(self) -> int:
        return len(self.gdn_layer_ids)

    @property
    def gqa_group_size(self) -> int:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def attn_layer_to_slot(self) -> dict[int, int]:
        return {lid: i for i, lid in enumerate(self.attn_layer_ids)}

    @property
    def gdn_layer_to_slot(self) -> dict[int, int]:
        return {lid: i for i, lid in enumerate(self.gdn_layer_ids)}

    def bytes_per_kv_page(self, page_size: int = DEFAULT_PAGE_SIZE) -> int:
        """Total bytes across all active FullAttn slots for 1 physical page (K + V)."""
        per_slot = 2 * self.num_key_value_heads * page_size * self.head_dim * self.kv_dtype_bytes
        return self.num_attn_slots * per_slot

    def bytes_per_gdn_slot(self) -> int:
        """Total bytes across all active GDN slots for 1 sequence slot (conv + recurrent)."""
        conv_b = self.gdn_conv_dim * self.gdn_conv_kernel_size * self.conv_dtype_bytes
        rec_b = self.gdn_num_v_heads * self.gdn_head_k_dim * self.gdn_head_v_dim * self.recurrent_dtype_bytes
        return self.num_gdn_slots * (conv_b + rec_b)

    def max_pages_per_seq(self, page_size: int = DEFAULT_PAGE_SIZE) -> int:
        return (self.max_position_embeddings + page_size - 1) // page_size

    @classmethod
    def from_model(cls, model: Any, allocate_inactive_passes: bool = False) -> "ModelCacheSpec":
        """Inspect any loaded Qwen3.5 / Qwen3.8 model (untouched, all_layer, looped, or multi-depth)."""
        lm = getattr(model.model, "language_model", model.model)
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else lm.config

        attn_ids: list[int] = []
        gdn_ids: list[int] = []
        skipped_ids: list[int] = []
        sample_gdn = None
        sample_attn = None

        for mod in lm.layers:
            inner = mod
            if hasattr(mod, "layer") and hasattr(mod, "holder") and hasattr(mod, "rep"):
                is_active = int(mod.rep) <= int(mod.holder.get("depth", 1))
                inner = mod.layer
                if not is_active and not allocate_inactive_passes:
                    if hasattr(inner, "self_attn"):
                        skipped_ids.append(int(inner.self_attn.layer_idx))
                    elif hasattr(inner, "linear_attn"):
                        skipped_ids.append(int(inner.linear_attn.layer_idx))
                    continue
            if hasattr(inner, "self_attn"):
                attn_ids.append(int(inner.self_attn.layer_idx))
                if sample_attn is None:
                    sample_attn = inner.self_attn
            elif hasattr(inner, "linear_attn"):
                gdn_ids.append(int(inner.linear_attn.layer_idx))
                if sample_gdn is None:
                    sample_gdn = inner.linear_attn

        # Ensure unique layer_idx assignments across active slots
        assert len(attn_ids) == len(set(attn_ids)), f"Duplicate FullAttn layer_idx: {attn_ids}"
        assert len(gdn_ids) == len(set(gdn_ids)), f"Duplicate GDN layer_idx: {gdn_ids}"

        head_dim = int(
            getattr(sample_attn, "head_dim", None)
            or getattr(cfg, "head_dim", int(cfg.hidden_size) // int(cfg.num_attention_heads))
        )
        if sample_gdn is not None:
            gdn_conv_dim = int(sample_gdn.conv_dim)
            gdn_conv_k = int(sample_gdn.conv_kernel_size)
            gdn_num_v = int(sample_gdn.num_v_heads)
            gdn_hk = int(sample_gdn.head_k_dim)
            gdn_hv = int(sample_gdn.head_v_dim)
        else:
            nk = int(getattr(cfg, "linear_num_key_heads", 16))
            nv = int(getattr(cfg, "linear_num_value_heads", 32))
            hk = int(getattr(cfg, "linear_key_head_dim", 128))
            hv = int(getattr(cfg, "linear_value_head_dim", 128))
            gdn_conv_dim = 2 * nk * hk + nv * hv
            gdn_conv_k = int(getattr(cfg, "linear_conv_kernel_dim", 4))
            gdn_num_v = nv
            gdn_hk = hk
            gdn_hv = hv

        ssm_dtype = str(getattr(cfg, "mamba_ssm_dtype", "float32")).lower()
        rec_bytes = 2 if ("16" in ssm_dtype) else 4
        dual_tail = _detect_dual_tail_layout(model, lm)

        return cls(
            num_total_layers=len(lm.layers),
            max_position_embeddings=int(getattr(cfg, "max_position_embeddings", 262144)),
            vocab_size=int(getattr(cfg, "vocab_size", 248320)),
            hidden_size=int(cfg.hidden_size),
            num_attention_heads=int(cfg.num_attention_heads),
            num_key_value_heads=int(cfg.num_key_value_heads),
            head_dim=head_dim,
            attn_layer_ids=tuple(attn_ids),
            gdn_layer_ids=tuple(gdn_ids),
            skipped_layer_ids=tuple(skipped_ids),
            gdn_conv_dim=gdn_conv_dim,
            gdn_conv_kernel_size=gdn_conv_k,
            gdn_num_v_heads=gdn_num_v,
            gdn_head_k_dim=gdn_hk,
            gdn_head_v_dim=gdn_hv,
            kv_dtype_bytes=2,
            conv_dtype_bytes=2,
            recurrent_dtype_bytes=rec_bytes,
            dual_tail=dual_tail,
        )


def compute_pool_sizing(
    spec: ModelCacheSpec,
    free_vram_bytes: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    kv_vram_fraction: float = 0.78,
    max_slots: int | None = None,
    max_gdn_vram_fraction: float = 0.18,
    min_pages: int = 16,
    override_num_pages: int | None = None,
    use_fused_gdn: bool = True,
) -> dict[str, int]:
    """Compute safe, VRAM-aware (max_slots, num_pages) for any GPU (H100/H200/B200) and model (9B/27B)."""
    bytes_per_gdn = max(1, spec.bytes_per_gdn_slot())
    bytes_per_page = max(1, spec.bytes_per_kv_page(page_size))
    gb = 1024 ** 3

    # Auto-select max_slots if caller did not specify one
    if max_slots is None:
        if free_vram_bytes >= 125 * gb:
            target_slots = 192
        elif free_vram_bytes >= 75 * gb:
            target_slots = 128
        elif free_vram_bytes >= 45 * gb:
            # H100 80GB (~58GB free for 9B): 96 slots maximizes decode occupancy with >=10GB headroom
            target_slots = 96
        elif free_vram_bytes >= 20 * gb:
            target_slots = 32
        else:
            target_slots = 16
        # Cap slots so FP32 GDN pool stays cleanly within max_gdn_vram_fraction of free VRAM
        eff_gdn_frac = min(max_gdn_vram_fraction, 0.15) if free_vram_bytes < 75 * gb else max_gdn_vram_fraction
        gdn_cap = int((free_vram_bytes * eff_gdn_frac) // bytes_per_gdn) - 1
        eff_max_slots = max(4, min(target_slots, max(4, gdn_cap)))
    else:
        eff_max_slots = max(1, int(max_slots))

    gdn_pool_bytes = (eff_max_slots + 1) * bytes_per_gdn
    # Zero-copy in-place fused GDN needs zero gather/scatter workspace buffers
    if use_fused_gdn:
        work_gdn_bytes = 0
    else:
        work_gdn_bytes = eff_max_slots * (
            spec.gdn_conv_dim * spec.gdn_conv_kernel_size * spec.conv_dtype_bytes
            + spec.gdn_num_v_heads * spec.gdn_head_k_dim * spec.gdn_head_v_dim * spec.recurrent_dtype_bytes
        )
    # Block table + metadata overhead
    max_pages_seq = spec.max_pages_per_seq(page_size)
    meta_bytes = (eff_max_slots + 1) * max_pages_seq * 4 + 64 * (1024 ** 2)

    if override_num_pages is not None:
        num_pages = max(1, int(override_num_pages))
    else:
        # Reserve >= 14% free VRAM and >= 10.4GB on H100+ for CUDAGraphs + activations (always <= 86% used)
        headroom_bytes = max(int(free_vram_bytes * 0.14), min(int(10.5 * gb), int(free_vram_bytes * 0.18)))
        budget_from_frac = int(free_vram_bytes * kv_vram_fraction)
        budget_remaining = free_vram_bytes - headroom_bytes - gdn_pool_bytes - work_gdn_bytes - meta_bytes
        kv_budget = max(0, min(budget_from_frac, budget_remaining))
        num_pages = max(min_pages, kv_budget // bytes_per_page)

    kv_pool_bytes = num_pages * bytes_per_page
    return {
        "max_slots": eff_max_slots,
        "num_pages": int(num_pages),
        "total_kv_tokens": int(num_pages) * page_size,
        "bytes_per_page": bytes_per_page,
        "bytes_per_gdn_slot": bytes_per_gdn,
        "kv_pool_bytes": kv_pool_bytes,
        "gdn_pool_bytes": gdn_pool_bytes,
        "work_gdn_bytes": work_gdn_bytes,
    }


def build_bucket_list(max_slots: int, base_buckets: Iterable[int] = DEFAULT_BUCKETS) -> list[int]:
    """Return sorted CUDAGraph padded batch-size buckets capped cleanly at max_slots."""
    bs = sorted({b for b in base_buckets if 1 <= b <= max_slots})
    if not bs or bs[-1] < max_slots:
        bs.append(max_slots)
    return bs


def choose_bucket(active_count: int, buckets: list[int]) -> int:
    for b in buckets:
        if b >= active_count:
            return b
    return buckets[-1]


class PageAllocator:
    """O(1) physical KV page pool & block_table manager with dedicated dummy padding slot."""

    def __init__(
        self,
        num_pages: int,
        max_slots: int,
        max_pages_per_seq: int,
        page_size: int = DEFAULT_PAGE_SIZE,
    ):
        if num_pages < 1:
            raise ValueError(f"num_pages must be >= 1, got {num_pages}")
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        self.num_pages = int(num_pages)
        self.max_slots = int(max_slots)
        self.dummy_slot = int(max_slots)
        self.max_pages_per_seq = int(max_pages_per_seq)
        self.page_size = int(page_size)

        # Stack of free physical page IDs (pop from end -> lowest IDs used first)
        self._free_pages: list[int] = list(range(num_pages - 1, -1, -1))
        self._allocated_set: set[int] = set()
        # Stack of free logical sequence slots 0..max_slots-1
        self._free_slots: list[int] = list(range(max_slots - 1, -1, -1))
        self._active_slots: set[int] = set()

        # Host-side authoritative block_table [max_slots + 1, max_pages_per_seq] and seq_lens [max_slots + 1]
        # Dummy slot `max_slots` always stays at seq_len == 0 and -1 block entries.
        self.block_table = np.full((max_slots + 1, max_pages_per_seq), -1, dtype=np.int32)
        self.seq_lens = np.zeros((max_slots + 1,), dtype=np.int32)
        self.slot_pages: dict[int, list[int]] = {}

    @property
    def num_free_pages(self) -> int:
        return len(self._free_pages)

    @property
    def num_used_pages(self) -> int:
        return len(self._allocated_set)

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def num_active_slots(self) -> int:
        return len(self._active_slots)

    def pages_needed(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.page_size - 1) // self.page_size

    def allocate_slot(self, initial_tokens: int) -> tuple[int, list[int]]:
        """Atomically allocate 1 free slot + all physical pages required for `initial_tokens`."""
        need = self.pages_needed(initial_tokens)
        if need > self.max_pages_per_seq:
            raise ValueError(f"Sequence of {initial_tokens} tokens needs {need} pages > max {self.max_pages_per_seq}")
        if not self._free_slots:
            raise RuntimeError("No free sequence slots available")
        if len(self._free_pages) < need:
            raise RuntimeError(f"Insufficient free pages: need {need}, have {len(self._free_pages)}")

        slot_id = self._free_slots.pop()
        pages = [self._free_pages.pop() for _ in range(need)]
        self._active_slots.add(slot_id)
        for p in pages:
            self._allocated_set.add(p)
        self.slot_pages[slot_id] = pages
        if need > 0:
            self.block_table[slot_id, :need] = np.asarray(pages, dtype=np.int32)
        if need < self.max_pages_per_seq:
            self.block_table[slot_id, need:] = -1
        self.seq_lens[slot_id] = initial_tokens
        return slot_id, pages

    def append_page(self, slot_id: int) -> int:
        """Allocate 1 additional physical page for an active slot crossing a PAGE_SIZE boundary."""
        if slot_id not in self._active_slots:
            raise KeyError(f"Slot {slot_id} is not active")
        pages = self.slot_pages[slot_id]
        if len(pages) >= self.max_pages_per_seq:
            raise RuntimeError(f"Slot {slot_id} reached max_pages_per_seq={self.max_pages_per_seq}")
        if not self._free_pages:
            raise RuntimeError("No free pages available for append_page")
        page_id = self._free_pages.pop()
        self._allocated_set.add(page_id)
        page_idx = len(pages)
        pages.append(page_id)
        self.block_table[slot_id, page_idx] = page_id
        return page_id

    def trim_pages(self, slot_id: int, keep_num_pages: int) -> int:
        """Release any speculative tail pages beyond `keep_num_pages` back to the free pool."""
        if slot_id not in self._active_slots:
            return 0
        pages = self.slot_pages[slot_id]
        keep = max(0, int(keep_num_pages))
        n_drop = len(pages) - keep
        if n_drop <= 0:
            return 0
        for _ in range(n_drop):
            p = pages.pop()
            self._allocated_set.remove(p)
            self._free_pages.append(p)
        self.block_table[slot_id, keep : keep + n_drop] = -1
        return n_drop

    def free_slot(self, slot_id: int) -> list[int]:
        """Immediately release slot_id and return all its physical KV pages to the free pool."""
        if slot_id not in self._active_slots:
            raise KeyError(f"Slot {slot_id} is not active")
        self._active_slots.remove(slot_id)
        pages = self.slot_pages.pop(slot_id, [])
        for p in reversed(pages):
            self._allocated_set.remove(p)
            self._free_pages.append(p)
        self.block_table[slot_id, :] = -1
        self.seq_lens[slot_id] = 0
        self._free_slots.append(slot_id)
        return pages

    def assert_invariants(self) -> None:
        """Verify zero page leaks, zero double-allocations, and untouched dummy slot."""
        assert len(self._free_pages) + len(self._allocated_set) == self.num_pages
        assert len(set(self._free_pages)) == len(self._free_pages)
        assert not (self._allocated_set & set(self._free_pages))
        assert len(self._free_slots) + len(self._active_slots) == self.max_slots
        assert self.seq_lens[self.dummy_slot] == 0
        assert int(np.all(self.block_table[self.dummy_slot] == -1)) == 1
        seen_pages: set[int] = set()
        for sid, pgs in self.slot_pages.items():
            assert sid in self._active_slots
            for idx, p in enumerate(pgs):
                assert p not in seen_pages, f"Page {p} double-assigned!"
                assert self.block_table[sid, idx] == p
                seen_pages.add(p)
        assert seen_pages == self._allocated_set


@dataclass
class RequestState:
    """Full lifecycle state of one sequence in the continuous-batching engine."""

    req_id: int
    prompt_ids: list[int]
    max_total_gen: int
    max_new_override: bool
    real_max_ctx: int
    key: Any = None
    generated_ids: list[int] = field(default_factory=list)
    slot_id: int | None = None
    cur_kv_len: int = 0
    pending_token: int | None = None
    admit_order: int = 0
    num_preemptions: int = 0
    swapped_state: Any = None
    saved_kv_len: int = 0
    saved_pending_token: int | None = None
    done: bool = False
    truncated: bool = False
    stop_reason: str = "eos"

    @property
    def full_input_len(self) -> int:
        """Total token count (prompt + generated so far) to prefill on admission/resume."""
        return len(self.prompt_ids) + len(self.generated_ids)


@dataclass
class SchedulerStats:
    admitted: int = 0
    completed: int = 0
    preemptions: int = 0
    swaps_out: int = 0
    swaps_in: int = 0
    swap_cap_fallbacks: int = 0
    decode_steps: int = 0
    verify_steps: int = 0
    prefill_batches: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    peak_active_slots: int = 0
    peak_used_pages: int = 0


class SlotScheduler:
    """Continuous-batching scheduler with instant slot refill & zero-OOM preemption/resume."""

    def __init__(
        self,
        allocator: PageAllocator,
        max_prefill_tokens: int = 32768,
        prefill_chunk_size: int = 8192,
        max_admit_per_step: int = 32,
        safety_headroom_pages: int | None = None,
        buckets: list[int] | None = None,
    ):
        self.alloc = allocator
        self.max_prefill_tokens = int(max_prefill_tokens)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.max_admit_per_step = int(max_admit_per_step)
        if safety_headroom_pages is None:
            # 5% of pool capped at 16 pages (0 on tiny synthetic <=19-page stress pools so preemption triggers)
            self.safety_headroom_pages = min(16, int(0.05 * allocator.num_pages))
        else:
            self.safety_headroom_pages = max(0, int(safety_headroom_pages))
        self.buckets = buckets or build_bucket_list(allocator.max_slots)

        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []
        self.finished: dict[int, RequestState] = {}
        self.stats = SchedulerStats()
        self._admit_counter = 0
        self._pause_admissions_this_step = False

    def enqueue_requests(
        self,
        requests: list[RequestState],
        sort_by_length: bool = True,
        sort_descending: bool = True,
    ) -> None:
        """Enqueue requests, defaulting to longest-first (anti-straggler) so long prompts & resumed prefixes enter first."""
        items = (
            sorted(requests, key=lambda r: r.full_input_len, reverse=bool(sort_descending))
            if sort_by_length
            else list(requests)
        )
        self.waiting.extend(items)

    def has_work(self) -> bool:
        return bool(self.waiting) or bool(self.active)

    def select_swap_ins(self, on_drop_swap: Any = None) -> list[RequestState]:
        """Swap back in high-priority host-RAM swapped requests at front of waiting queue (zero recompute)."""
        if not self.waiting or self.alloc.num_free_slots == 0:
            return []
        if self._pause_admissions_this_step and len(self.active) > 0:
            return []

        swapped_in: list[RequestState] = []
        while self.waiting and self.alloc.num_free_slots > 0:
            cand = self.waiting[0]
            if cand.swapped_state is None:
                break

            kv_len = int(cand.saved_kv_len)
            # Require pages for kv_len + 1 so the resumed sequence doesn't immediately re-preempt on step 1
            need_next = self.alloc.pages_needed(kv_len + 1)
            is_sole = (len(self.active) == 0 and len(swapped_in) == 0)
            req_pages = need_next if is_sole else (need_next + self.safety_headroom_pages)

            if need_next > self.alloc.num_pages:
                self.waiting.popleft()
                if on_drop_swap is not None:
                    on_drop_swap(cand.swapped_state)
                elif hasattr(cand.swapped_state, "clear"):
                    cand.swapped_state.clear()
                cand.swapped_state = None
                cand.done = True
                cand.truncated = True
                cand.stop_reason = "kv_pool_exhausted"
                self.finished[cand.req_id] = cand
                self.stats.completed += 1
                continue

            if self.alloc.num_free_pages < req_pages:
                break

            self.waiting.popleft()
            slot_id, _ = self.alloc.allocate_slot(kv_len)
            cand.slot_id = slot_id
            cand.cur_kv_len = kv_len
            cand.pending_token = cand.saved_pending_token
            self._admit_counter += 1
            cand.admit_order = self._admit_counter
            self.active.append(cand)
            swapped_in.append(cand)
            self.stats.swaps_in += 1

        if swapped_in:
            self.stats.peak_active_slots = max(self.stats.peak_active_slots, len(self.active))
            self.stats.peak_used_pages = max(self.stats.peak_used_pages, self.alloc.num_used_pages)
        return swapped_in

    def select_admissions(self) -> list[RequestState]:
        """Select a batch of waiting requests to admit & prefill right now, allocating their slots & pages."""
        if not self.waiting or self.alloc.num_free_slots == 0:
            return []
        if self._pause_admissions_this_step and len(self.active) > 0:
            self._pause_admissions_this_step = False
            return []
        self._pause_admissions_this_step = False
        # Never let fresh prompts jump ahead of a host-swapped request waiting at front of queue
        if self.waiting[0].swapped_state is not None:
            return []

        admitted: list[RequestState] = []
        batch_min_len = 0
        batch_max_len = 0

        while self.waiting and self.alloc.num_free_slots > 0 and len(admitted) < self.max_admit_per_step:
            cand = self.waiting[0]
            if cand.swapped_state is not None:
                break
            flen = cand.full_input_len
            need_pages = self.alloc.pages_needed(flen)

            # Deadlock-freedom: if nothing is active and nothing admitted yet, ignore safety_headroom
            is_sole = (len(self.active) == 0 and len(admitted) == 0)
            req_pages = need_pages if is_sole else (need_pages + self.safety_headroom_pages)

            if need_pages > self.alloc.num_pages:
                # Impossible to ever fit in this KV pool -> terminate cleanly without crashing
                self.waiting.popleft()
                cand.done = True
                cand.truncated = True
                cand.stop_reason = "kv_pool_too_small"
                self.finished[cand.req_id] = cand
                self.stats.completed += 1
                continue

            if self.alloc.num_free_pages < req_pages:
                break

            # Long sequences (> prefill_chunk_size) always prefill solo via chunked prefill
            if flen > self.prefill_chunk_size:
                if admitted:
                    break
                self.waiting.popleft()
                slot_id, _ = self.alloc.allocate_slot(flen)
                cand.slot_id = slot_id
                cand.cur_kv_len = flen
                self._admit_counter += 1
                cand.admit_order = self._admit_counter
                admitted.append(cand)
                self.stats.admitted += 1
                break

            # Check prefill token budget & padding-spread bound for batched prefill
            if admitted:
                new_max = max(batch_max_len, flen)
                new_min = min(batch_min_len, flen)
                if (len(admitted) + 1) * new_max > self.max_prefill_tokens:
                    break
                if (new_max - new_min) > 1024 and new_max > 1024:
                    break
                batch_max_len, batch_min_len = new_max, new_min
            else:
                batch_max_len = batch_min_len = flen

            self.waiting.popleft()
            slot_id, _ = self.alloc.allocate_slot(flen)
            cand.slot_id = slot_id
            cand.cur_kv_len = flen
            self._admit_counter += 1
            cand.admit_order = self._admit_counter
            admitted.append(cand)
            self.stats.admitted += 1

        if admitted:
            self.stats.prefill_batches += 1
            self.stats.prefill_tokens += sum(r.full_input_len for r in admitted)
            self.stats.peak_used_pages = max(self.stats.peak_used_pages, self.alloc.num_used_pages)
        return admitted

    def finalize_prefill_tokens(
        self,
        admitted: list[RequestState],
        sampled_tokens: list[int],
        stop_ids: set[int],
        nonfinite_flags: list[bool] | None = None,
    ) -> list[RequestState]:
        """Process first token sampled after prefill; activate survivors and immediately free finished slots."""
        completed_now: list[RequestState] = []
        for idx, (req, tid) in enumerate(zip(admitted, sampled_tokens)):
            is_bad = bool(nonfinite_flags[idx]) if nonfinite_flags is not None else False
            if is_bad:
                self._finish_request(req, truncated=True, stop_reason="nonfinite_logits")
                completed_now.append(req)
                continue
            if tid in stop_ids:
                self._finish_request(req, truncated=False, stop_reason="eos")
                completed_now.append(req)
                continue
            req.generated_ids.append(int(tid))
            if len(req.generated_ids) >= req.max_total_gen:
                reason = "max_new_override" if req.max_new_override else "max_context"
                self._finish_request(req, truncated=True, stop_reason=reason)
                completed_now.append(req)
                continue
            if len(req.prompt_ids) + len(req.generated_ids) >= req.real_max_ctx:
                self._finish_request(req, truncated=True, stop_reason="max_context")
                completed_now.append(req)
                continue
            req.pending_token = int(tid)
            self.active.append(req)
        self.stats.peak_active_slots = max(self.stats.peak_active_slots, len(self.active))
        return completed_now

    def prepare_decode_step(
        self,
        on_swap_out: Any = None,
    ) -> tuple[list[RequestState], list[RequestState], list[RequestState], list[tuple[int, int, int]]]:
        """Ensure every active slot has a physical page for its next token, preempting newest/shortest if needed."""
        preempted: list[RequestState] = []
        exhausted: list[RequestState] = []
        new_page_writes: list[tuple[int, int, int]] = []

        # Iterate carefully since preemptions may shrink self.active
        i = 0
        while i < len(self.active):
            req = self.active[i]
            assert req.slot_id is not None
            write_pos = req.cur_kv_len
            need_new_page = (write_pos % self.alloc.page_size == 0) and (
                len(self.alloc.slot_pages[req.slot_id]) <= write_pos // self.alloc.page_size
            )
            if not need_new_page:
                i += 1
                continue

            while self.alloc.num_free_pages == 0:
                if len(self.active) <= 1:
                    # Even as the sole sequence, pool has 0 free pages -> fail gracefully without OOM
                    self.active.pop(i)
                    self._finish_request(req, truncated=True, stop_reason="kv_pool_exhausted")
                    exhausted.append(req)
                    req = None
                    break
                # Choose victim != req: prefer most-recently admitted (or shortest generated_ids)
                candidates = [(j, r) for j, r in enumerate(self.active) if r is not req]
                victim_idx, victim = max(
                    candidates,
                    key=lambda pair: (pair[1].admit_order, -len(pair[1].generated_ids)),
                )
                self.active.pop(victim_idx)
                if victim_idx < i:
                    i -= 1
                self._preempt_request(victim, on_swap_out=on_swap_out)
                preempted.append(victim)
                self._pause_admissions_this_step = True

            if req is None:
                continue

            page_id = self.alloc.append_page(req.slot_id)
            page_idx = len(self.alloc.slot_pages[req.slot_id]) - 1
            new_page_writes.append((req.slot_id, page_idx, page_id))
            i += 1

        # Advance authoritative seq_lens to include the token about to be decoded
        for req in self.active:
            assert req.slot_id is not None
            self.alloc.seq_lens[req.slot_id] = req.cur_kv_len + 1

        self.stats.peak_used_pages = max(self.stats.peak_used_pages, self.alloc.num_used_pages)
        return list(self.active), preempted, exhausted, new_page_writes

    def commit_decode_step(
        self,
        step_reqs: list[RequestState],
        sampled_tokens: list[int],
        stop_ids: set[int],
        nonfinite_flags: list[bool] | None = None,
    ) -> list[RequestState]:
        """Commit sampled tokens from the decode step; immediately release slots & KV pages on EOS/limit."""
        self.stats.decode_steps += 1
        self.stats.decode_tokens += len(step_reqs)
        completed_now: list[RequestState] = []
        survivors: list[RequestState] = []

        for idx, (req, tid) in enumerate(zip(step_reqs, sampled_tokens)):
            req.cur_kv_len += 1
            is_bad = bool(nonfinite_flags[idx]) if nonfinite_flags is not None else False
            if is_bad:
                self._finish_request(req, truncated=True, stop_reason="nonfinite_logits")
                completed_now.append(req)
                continue
            if tid in stop_ids:
                self._finish_request(req, truncated=False, stop_reason="eos")
                completed_now.append(req)
                continue
            req.generated_ids.append(int(tid))
            if len(req.generated_ids) >= req.max_total_gen:
                reason = "max_new_override" if req.max_new_override else "max_context"
                self._finish_request(req, truncated=True, stop_reason=reason)
                completed_now.append(req)
                continue
            if len(req.prompt_ids) + len(req.generated_ids) >= req.real_max_ctx:
                self._finish_request(req, truncated=True, stop_reason="max_context")
                completed_now.append(req)
                continue
            req.pending_token = int(tid)
            survivors.append(req)

        self.active = survivors
        return completed_now

    def can_fit_verify_pages(self, k_width: int) -> bool:
        """Check whether reserving up to `k_width` speculative tokens for all active slots fits without preemption."""
        if k_width <= 1 or not self.active:
            return True
        max_tok = self.alloc.max_pages_per_seq * self.alloc.page_size
        extra_needed = 0
        for req in self.active:
            assert req.slot_id is not None
            target_end = min(req.cur_kv_len + int(k_width), max_tok)
            need = self.alloc.pages_needed(target_end)
            have = len(self.alloc.slot_pages[req.slot_id])
            if need > have:
                extra_needed += need - have
        return extra_needed <= self.alloc.num_free_pages

    def prepare_verify_step(
        self,
        k_width: int,
    ) -> tuple[list[RequestState], list[tuple[int, int, int]]]:
        """Reserve physical KV pages for up to `k_width` tokens per active slot (pre-checked zero-OOM)."""
        assert self.can_fit_verify_pages(k_width), (
            f"prepare_verify_step(k_width={k_width}) called without sufficient free pages"
        )
        max_tok = self.alloc.max_pages_per_seq * self.alloc.page_size
        new_page_writes: list[tuple[int, int, int]] = []
        for req in self.active:
            assert req.slot_id is not None
            target_end = min(req.cur_kv_len + int(k_width), max_tok)
            need = self.alloc.pages_needed(target_end)
            while len(self.alloc.slot_pages[req.slot_id]) < need:
                page_id = self.alloc.append_page(req.slot_id)
                page_idx = len(self.alloc.slot_pages[req.slot_id]) - 1
                new_page_writes.append((req.slot_id, page_idx, page_id))
            self.alloc.seq_lens[req.slot_id] = target_end
        self.stats.peak_used_pages = max(self.stats.peak_used_pages, self.alloc.num_used_pages)
        return list(self.active), new_page_writes

    def commit_verify_step(
        self,
        step_reqs: list[RequestState],
        emitted_tokens: list[list[int]],
        accept_lens: list[int],
        stop_ids: set[int],
        nonfinite_flags: list[bool] | None = None,
    ) -> list[RequestState]:
        """Commit accepted speculative tokens, trim unused speculative KV pages, and free finished slots."""
        self.stats.decode_steps += 1
        self.stats.verify_steps += 1
        completed_now: list[RequestState] = []
        survivors: list[RequestState] = []

        for idx, (req, toks, acc_len) in enumerate(zip(step_reqs, emitted_tokens, accept_lens)):
            is_bad = bool(nonfinite_flags[idx]) if nonfinite_flags is not None else False
            if is_bad:
                self._finish_request(req, truncated=True, stop_reason="nonfinite_logits")
                completed_now.append(req)
                continue

            finished = False
            n_emitted = 0
            for tid in toks:
                n_emitted += 1
                if tid in stop_ids:
                    req.cur_kv_len += n_emitted
                    self._finish_request(req, truncated=False, stop_reason="eos")
                    completed_now.append(req)
                    finished = True
                    break
                req.generated_ids.append(int(tid))
                if len(req.generated_ids) >= req.max_total_gen:
                    req.cur_kv_len += n_emitted
                    reason = "max_new_override" if req.max_new_override else "max_context"
                    self._finish_request(req, truncated=True, stop_reason=reason)
                    completed_now.append(req)
                    finished = True
                    break
                if len(req.prompt_ids) + len(req.generated_ids) >= req.real_max_ctx:
                    req.cur_kv_len += n_emitted
                    self._finish_request(req, truncated=True, stop_reason="max_context")
                    completed_now.append(req)
                    finished = True
                    break

            self.stats.decode_tokens += n_emitted
            if not finished:
                req.cur_kv_len += int(acc_len)
                req.pending_token = int(toks[-1])
                assert req.slot_id is not None
                self.alloc.seq_lens[req.slot_id] = req.cur_kv_len
                self.alloc.trim_pages(req.slot_id, self.alloc.pages_needed(req.cur_kv_len))
                survivors.append(req)

        self.active = survivors
        return completed_now

    def _finish_request(self, req: RequestState, truncated: bool, stop_reason: str) -> None:
        if req.slot_id is not None:
            self.alloc.free_slot(req.slot_id)
            req.slot_id = None
        req.pending_token = None
        req.done = True
        req.truncated = truncated
        req.stop_reason = stop_reason
        self.finished[req.req_id] = req
        self.stats.completed += 1

    def _preempt_request(self, req: RequestState, on_swap_out: Any = None) -> None:
        assert req.slot_id is not None
        slot_id = req.slot_id
        # Snapshot only the exact valid materialized pages (excluding any unpopulated extra page
        # that might have been pre-allocated earlier in the same prepare_decode_step pass)
        n_valid_pages = self.alloc.pages_needed(req.cur_kv_len)
        valid_pages = list(self.alloc.slot_pages[slot_id][:n_valid_pages])
        if on_swap_out is not None:
            swapped = on_swap_out(req, slot_id, valid_pages)
            if swapped is not None:
                req.swapped_state = swapped
                req.saved_kv_len = int(req.cur_kv_len)
                req.saved_pending_token = req.pending_token
                self.stats.swaps_out += 1
            else:
                self.stats.swap_cap_fallbacks += 1
        self.alloc.free_slot(slot_id)
        req.slot_id = None
        req.cur_kv_len = 0
        req.pending_token = None
        req.num_preemptions += 1
        self.stats.preemptions += 1
        # Keep preempted requests at front of waiting queue (swapped first, longest cur_len first)
        if req.swapped_state is not None:
            # Insert into the swapped-prefix in descending saved_kv_len order
            swapped_prefix: list[RequestState] = []
            while self.waiting and self.waiting[0].swapped_state is not None:
                swapped_prefix.append(self.waiting.popleft())
            swapped_prefix.append(req)
            swapped_prefix.sort(key=lambda r: r.saved_kv_len, reverse=True)
            for item in reversed(swapped_prefix):
                self.waiting.appendleft(item)
        else:
            # Recompute-evicted: keep ahead of fresh prompts, longest full_input_len first (behind swapped)
            swapped_prefix = []
            while self.waiting and self.waiting[0].swapped_state is not None:
                swapped_prefix.append(self.waiting.popleft())
            self.waiting.appendleft(req)
            for item in reversed(swapped_prefix):
                self.waiting.appendleft(item)

    def snapshot_partials(self) -> list[dict[str, Any]]:
        """Capture exact in-progress generated token IDs for all unfinished requests (active + waiting)."""
        out: list[dict[str, Any]] = []
        for req in list(self.active) + list(self.waiting):
            if req.generated_ids:
                out.append(
                    {
                        "req_id": req.req_id,
                        "key": req.key,
                        "generated_ids": list(req.generated_ids),
                        "n_tok_so_far": len(req.generated_ids),
                    }
                )
        return out


class IncrementalCheckpointer:
    """Crash-safe persistent volume checkpointer for completed records + in-progress partial token IDs."""

    def __init__(
        self,
        persist_dir: str | Path,
        tag: str,
        flush_every_n: int = 1,
        partial_interval_s: float = 60.0,
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.completed_path = self.persist_dir / f"completed_{tag}.jsonl"
        self.partial_path = self.persist_dir / f"partial_{tag}.json"
        self.flush_every_n = max(1, int(flush_every_n))
        self.partial_interval_s = float(partial_interval_s)
        self._pending_lines: list[str] = []
        self._last_flush_ts = time.time()
        self._last_partial_ts = time.time()

    @staticmethod
    def key_to_str(key: Any) -> str:
        if isinstance(key, (tuple, list)):
            return "|".join(str(x) for x in key)
        return str(key)

    def load_completed(self) -> dict[str, dict[str, Any]]:
        """Load all valid completed records from disk, healing any crash-truncated tail line."""
        completed: dict[str, dict[str, Any]] = {}
        if not self.completed_path.exists():
            return completed
        valid_lines: list[str] = []
        had_corruption = False
        raw_bytes = self.completed_path.read_bytes()
        if raw_bytes and not raw_bytes.endswith(b"\n"):
            had_corruption = True
        for raw in raw_bytes.decode("utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Truncated trailing line after hard kill -> drop & heal file before future appends
                had_corruption = True
                continue
            if isinstance(rec, dict) and "resume_key" in rec:
                completed[str(rec["resume_key"])] = rec
                valid_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                had_corruption = True
        if had_corruption:
            tmp = self.persist_dir / f".completed_{self.tag}.{os.getpid()}.tmp"
            with tmp.open("w", encoding="utf-8") as f:
                f.writelines(valid_lines)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.completed_path)
        return completed

    def load_partials(self) -> dict[str, list[int]]:
        """Load atomically persisted in-progress partial token IDs (if any)."""
        if not self.partial_path.exists():
            return {}
        try:
            data = json.loads(self.partial_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, list[int]] = {}
        for k, v in data.items():
            if isinstance(v, list) and all(isinstance(x, int) for x in v):
                out[str(k)] = v
        return out

    def record_completed(self, key: Any, record: dict[str, Any], force_flush: bool = False) -> None:
        """Buffer and durably append one finished record to `completed_<tag>.jsonl`."""
        k_str = self.key_to_str(key)
        payload = dict(record)
        payload["resume_key"] = k_str
        self._pending_lines.append(json.dumps(payload, ensure_ascii=False) + "\n")
        now = time.time()
        if force_flush or len(self._pending_lines) >= self.flush_every_n or (now - self._last_flush_ts) >= 60.0:
            self.flush_completed()

    def flush_completed(self) -> None:
        if not self._pending_lines:
            return
        with self.completed_path.open("a", encoding="utf-8") as f:
            f.writelines(self._pending_lines)
            f.flush()
            os.fsync(f.fileno())
        self._pending_lines.clear()
        self._last_flush_ts = time.time()

    def save_partials(self, partials_by_key: dict[str, list[int]], force: bool = False) -> bool:
        """Atomically persist partial generated token IDs via temp-file + fsync + os.replace."""
        now = time.time()
        if not force and (now - self._last_partial_ts) < self.partial_interval_s:
            return False
        tmp = self.persist_dir / f".partial_{self.tag}.{os.getpid()}.tmp"
        data = json.dumps(partials_by_key)
        with tmp.open("w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.partial_path)
        self._last_partial_ts = now
        return True

    def clear_partials(self) -> None:
        """Remove partial file cleanly once every request in this shard/job has finished."""
        self.flush_completed()
        if self.partial_path.exists():
            try:
                self.partial_path.unlink()
            except OSError:
                pass
