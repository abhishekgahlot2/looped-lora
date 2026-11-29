"""Draft model for speculative decoding, built from the model's own multi-token-prediction weights (mtp.*). It shares
the embeddings and LM head with the main model and keeps a 512-token sliding-window KV cache per slot."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore
    nn = None     # type: ignore

try:
    from .scheduler import DEFAULT_BUCKETS, build_bucket_list, choose_bucket
    from .speculative import stateless_uniform_u01_salted
except ImportError:
    from scheduler import DEFAULT_BUCKETS, build_bucket_list, choose_bucket
    from speculative import stateless_uniform_u01_salted


def _resolve_snapshot_dir(model: Any, repo: str | None, rev: str | None) -> Path | None:
    """Locate local pinned HuggingFace snapshot directory without touching network."""
    name_or_path = getattr(getattr(model, "config", None), "_name_or_path", None)
    if name_or_path:
        p = Path(str(name_or_path))
        if p.is_dir():
            return p
    if repo:
        # Prefer hf_hub_download on a single cached file (snapshot_download fails if uncached README/LICENSE exist)
        try:
            from huggingface_hub import hf_hub_download

            for fname in ("model.safetensors.index.json", "model.safetensors", "config.json"):
                try:
                    fp = hf_hub_download(repo_id=repo, filename=fname, revision=rev, local_files_only=True)
                    p = Path(fp).parent
                    if p.is_dir():
                        return p
                except Exception:
                    continue
        except Exception:
            pass
        try:
            from huggingface_hub import snapshot_download

            snap = snapshot_download(
                repo_id=repo,
                revision=rev,
                local_files_only=True,
                allow_patterns=["*.index.json", "*.safetensors", "config.json"],
            )
            p = Path(snap)
            if p.is_dir():
                return p
        except Exception:
            pass
    return None


def _find_mtp_weight_files(snap_dir: Path) -> tuple[list[Path], list[str]]:
    """Return `(safetensor_files_with_mtp, mtp_keys)` or `([], [])` if checkpoint has no MTP head."""
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.exists():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map", {})
            mtp_keys = [k for k in wmap.keys() if k.startswith("mtp.")]
            if not mtp_keys:
                return [], []
            files = sorted({snap_dir / wmap[k] for k in mtp_keys if (snap_dir / wmap[k]).exists()})
            return files, mtp_keys
        except Exception:
            return [], []

    single = snap_dir / "model.safetensors"
    if single.exists():
        try:
            from safetensors import safe_open
            with safe_open(str(single), framework="pt", device="cpu") as f:
                mtp_keys = [k for k in f.keys() if k.startswith("mtp.")]
            return ([single], mtp_keys) if mtp_keys else ([], [])
        except Exception:
            return [], []
    return [], []


class _MTPSlidingWindowGraphCache:
    """CUDAGraph-safe static sliding-window KV ring cache (zero host sync, fixed shape)."""

    def __init__(
        self,
        k_ring: Any,
        v_ring: Any,
        g_slot_l: Any,
        g_ring_pos: Any,
        window_size: int,
    ):
        self.k_ring = k_ring
        self.v_ring = v_ring
        self.g_slot_l = g_slot_l
        self.g_ring_pos = g_ring_pos
        self.window_size = int(window_size)
        self.is_compileable = True

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 1

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return 1

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.window_size, 0

    def get_max_length(self, layer_idx: int = 0) -> int:
        return self.window_size

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.window_size

    def update(self, key_states: Any, value_states: Any, layer_idx: int = 0, cache_kwargs: Any = None):
        # key_states, value_states: [b_pad, H_kv, 1, D]
        # Pure GPU scatter into static ring buffer; dummy rows write harmlessly into dummy_slot
        self.k_ring[self.g_slot_l, :, self.g_ring_pos, :] = key_states.squeeze(2)
        self.v_ring[self.g_slot_l, :, self.g_ring_pos, :] = value_states.squeeze(2)
        k_out = self.k_ring.index_select(0, self.g_slot_l)  # fixed [b_pad, H_kv, window_size, D]
        v_out = self.v_ring.index_select(0, self.g_slot_l)
        return k_out, v_out


class Qwen35MTPModule(nn.Module if nn is not None else object):
    """Lightweight Qwen3.5/3.8 single-layer MTP module reusing trunk embed_tokens & lm_head."""

    def __init__(self, text_config: Any, device: Any, dtype: Any):
        super().__init__()
        import transformers.models.qwen3_5.modeling_qwen3_5 as q35

        mtp_cfg = copy.deepcopy(text_config)
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.layer_types = ["full_attention"]
        hidden = int(mtp_cfg.hidden_size)
        eps = float(getattr(mtp_cfg, "rms_norm_eps", 1e-6))

        self.pre_fc_norm_embedding = q35.Qwen3_5RMSNorm(hidden, eps=eps)
        self.pre_fc_norm_hidden = q35.Qwen3_5RMSNorm(hidden, eps=eps)
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        self.layers = nn.ModuleList([q35.Qwen3_5DecoderLayer(mtp_cfg, layer_idx=0)])
        self.norm = q35.Qwen3_5RMSNorm(hidden, eps=eps)
        self.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(config=mtp_cfg)
        self.to(device=device, dtype=dtype)
        self.eval()

    def forward_step(
        self,
        prev_hidden: Any,
        input_embeds: Any,
        position_ids_3d: Any,
        ring_cache: _MTPSlidingWindowGraphCache,
        attn_mask_4d: Any | None = None,
    ) -> Any:
        h_e = self.pre_fc_norm_embedding(input_embeds)
        h_p = self.pre_fc_norm_hidden(prev_hidden)
        x = self.fc(torch.cat([h_e, h_p], dim=-1))
        pos_emb = self.rotary_emb(x, position_ids_3d)
        x = self.layers[0](
            x,
            position_embeddings=pos_emb,
            attention_mask=attn_mask_4d,
            position_ids=None,
            past_key_values=ring_cache,
            use_cache=True,
        )
        return self.norm(x)


class _MTPGraphRunner:
    """Per-bucket CUDAGraph runner for 1-layer MTP step (forward + lm_head + bf16 topk + top_p)."""

    def __init__(
        self,
        b_pad: int,
        k_store: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        mtp: Qwen35MTPModule,
        embed_tokens: Any,
        lm_head: Any,
        k_ring: Any,
        v_ring: Any,
        window_size: int,
        hidden_size: int,
        dummy_slot: int,
        device: Any,
        dtype: Any,
        use_cudagraph: bool,
        graph_pool_handle: Any,
    ):
        self.b_pad = int(b_pad)
        self.k_store = int(k_store)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.mtp = mtp
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.window_size = int(window_size)
        self.dummy_slot = int(dummy_slot)
        self.device = device
        self.dtype = dtype
        self.use_cudagraph = bool(use_cudagraph and device.type == "cuda")
        self.graph_pool_handle = graph_pool_handle

        # Static GPU buffers (fixed pointers across all CUDAGraph replays)
        self.g_h = torch.zeros((b_pad, 1, hidden_size), dtype=dtype, device=device)
        self.g_tok = torch.zeros((b_pad, 1), dtype=torch.long, device=device)
        self.g_pos3 = torch.zeros((3, b_pad, 1), dtype=torch.long, device=device)
        self.g_slot_l = torch.full((b_pad,), dummy_slot, dtype=torch.long, device=device)
        self.g_ring_pos = torch.zeros((b_pad,), dtype=torch.long, device=device)
        self.g_mask = torch.zeros((b_pad, 1, 1, self.window_size), dtype=dtype, device=device)
        self.g_out_h = torch.zeros((b_pad, 1, hidden_size), dtype=dtype, device=device)
        self.g_top_idx = torch.zeros((b_pad, self.k_store), dtype=torch.long, device=device)
        self.g_top_probs = torch.zeros((b_pad, self.k_store), dtype=torch.float32, device=device)

        self.graph_cache = _MTPSlidingWindowGraphCache(
            k_ring=k_ring,
            v_ring=v_ring,
            g_slot_l=self.g_slot_l,
            g_ring_pos=self.g_ring_pos,
            window_size=self.window_size,
        )
        self._warmup_count = 0
        self.graph = None

    def _run_step_once(self) -> None:
        emb = self.embed_tokens(self.g_tok)  # [b_pad, 1, H]
        h_next = self.mtp.forward_step(self.g_h, emb, self.g_pos3, self.graph_cache, attn_mask_4d=self.g_mask)
        self.g_out_h.copy_(h_next)
        logits = self.lm_head(h_next)[:, 0, :]  # [b_pad, V]
        if not self.do_sample or self.temperature <= 0.0:
            nxt = logits.argmax(dim=-1, keepdim=True)
            self.g_top_idx.copy_(nxt)
            self.g_top_probs.fill_(1.0)
        else:
            # Direct bf16 topk -> fp32 softmax + top_p inside CUDAGraph (0 large fp32 alloc)
            vals_raw, idx = torch.topk(logits, self.k_store, dim=-1)
            vals = vals_raw.float() / self.temperature
            if 0.0 < self.top_p < 1.0:
                probs = torch.softmax(vals, dim=-1)
                cum = probs.cumsum(dim=-1)
                drop = (cum - probs) >= self.top_p
                drop[:, 0] = False
                vals = vals.masked_fill(drop, float("-inf"))
            probs = torch.softmax(vals, dim=-1)
            self.g_top_idx.copy_(idx)
            self.g_top_probs.copy_(probs)

    def replay_step(self) -> None:
        if not self.use_cudagraph:
            self._run_step_once()
        elif self.graph is not None:
            self.graph.replay()
        elif self._warmup_count < 2:
            self._run_step_once()
            self._warmup_count += 1
        else:
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            if self.graph_pool_handle is not None:
                with torch.cuda.graph(g, pool=self.graph_pool_handle):
                    self._run_step_once()
            else:
                with torch.cuda.graph(g):
                    self._run_step_once()
            self.graph = g
            self.graph.replay()
            self._warmup_count += 1

    def close(self) -> None:
        self.graph = None


class MTPDrafter:
    """Auto-detected native Qwen3.5/3.8 MTP speculative drafter with CUDAGraph sliding KV ring."""

    def __init__(
        self,
        mtp_module: Qwen35MTPModule,
        embed_tokens: Any,
        lm_head: Any,
        trunk_norm: Any,
        text_config: Any,
        device: Any,
        dtype: Any,
        max_slots: int,
        window_size: int = 512,
        use_cudagraph: bool = True,
        graph_pool_handle: Any = None,
        buckets: list[int] | None = None,
    ):
        self.mtp = mtp_module
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_slots = int(max_slots)
        self.dummy_slot = self.max_slots
        self.window_size = int(window_size)
        self.hidden_size = int(text_config.hidden_size)
        self.use_cudagraph = bool(use_cudagraph and self.device.type == "cuda")
        self.graph_pool_handle = graph_pool_handle
        self.buckets = buckets or build_bucket_list(self.max_slots, DEFAULT_BUCKETS)

        H_kv = int(text_config.num_key_value_heads)
        D = int(getattr(text_config, "head_dim", int(text_config.hidden_size) // int(text_config.num_attention_heads)))
        self.k_ring = torch.zeros((self.max_slots + 1, H_kv, self.window_size, D), dtype=dtype, device=self.device)
        self.v_ring = torch.zeros((self.max_slots + 1, H_kv, self.window_size, D), dtype=dtype, device=self.device)
        # ring_ptrs tracks monotonic write count (>=0) so ring slot index is ptr % window_size
        self.ring_ptrs = torch.zeros((self.max_slots + 1,), dtype=torch.long, device=self.device)
        self.ring_lens = torch.zeros((self.max_slots + 1,), dtype=torch.int32, device=self.device)
        self._win_arange = torch.arange(self.window_size, dtype=torch.long, device=self.device)
        self._b_arange_max = torch.arange(self.max_slots + 1, dtype=torch.long, device=self.device)
        self._graph_runners: dict[tuple, _MTPGraphRunner] = {}

        # Zero-overhead hidden-state tap on trunk norm (active only when capture_enabled is True)
        self.capture_enabled = False
        self._captured_hidden: Any | None = None
        self._hook_handle = None
        if trunk_norm is not None:
            def _norm_hook(_mod, _inp, output):
                if self.capture_enabled:
                    self._captured_hidden = output

            self._hook_handle = trunk_norm.register_forward_hook(_norm_hook)

    @classmethod
    def try_load_from_model(
        cls,
        model: Any,
        repo: str | None = None,
        rev: str | None = None,
        device: Any = "cuda:0",
        max_slots: int = 64,
        window_size: int = 512,
        use_cudagraph: bool = True,
        graph_pool_handle: Any = None,
        buckets: list[int] | None = None,
    ) -> "MTPDrafter | None":
        """Auto-detect and load native `mtp.*` weights from pinned local HF snapshot; return None if absent."""
        if torch is None:
            return None
        snap_dir = _resolve_snapshot_dir(model, repo, rev)
        if snap_dir is None:
            return None
        files, mtp_keys = _find_mtp_weight_files(snap_dir)
        if not files or not mtp_keys:
            return None

        try:
            from safetensors import safe_open
            lm = getattr(model.model, "language_model", model.model)
            tc = model.config.get_text_config() if hasattr(model.config, "get_text_config") else lm.config
            dev = torch.device(device)
            dtype = next(model.parameters()).dtype

            mtp_mod = Qwen35MTPModule(tc, device=dev, dtype=dtype)
            sd: dict[str, Any] = {}
            for fp in files:
                with safe_open(str(fp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.startswith("mtp."):
                            sd[k[len("mtp."):]] = f.get_tensor(k)

            own_keys = set(mtp_mod.state_dict().keys())
            load_sd = {k: v for k, v in sd.items() if k in own_keys}
            if len(load_sd) < len(own_keys):
                missing = sorted(own_keys - set(load_sd.keys()))
                print(f"[MTPDrafter] Skipping MTP load (missing keys: {missing[:4]})", flush=True)
                return None
            mtp_mod.load_state_dict(load_sd, strict=True)

            base_head = getattr(model.lm_head, "base_head", model.lm_head)
            drafter = cls(
                mtp_module=mtp_mod,
                embed_tokens=lm.embed_tokens,
                lm_head=base_head,
                trunk_norm=lm.norm,
                text_config=tc,
                device=dev,
                dtype=dtype,
                max_slots=max_slots,
                window_size=window_size,
                use_cudagraph=use_cudagraph,
                graph_pool_handle=graph_pool_handle,
                buckets=buckets,
            )
            ring_mb = (drafter.k_ring.numel() * drafter.k_ring.element_size() * 2) / (1024 ** 2)
            print(
                f"[MTPDrafter] Loaded native MTP weights ({len(load_sd)} tensors from {snap_dir.name}, "
                f"ring={window_size} tok = {ring_mb:.0f} MB, cg={drafter.use_cudagraph})",
                flush=True,
            )
            return drafter
        except Exception as e:
            print(f"[MTPDrafter] Auto-load skipped cleanly ({type(e).__name__}: {e})", flush=True)
            return None

    def _get_runner(
        self,
        b_pad: int,
        k_store: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> _MTPGraphRunner:
        key = (int(b_pad), int(k_store), bool(do_sample), round(float(temperature), 6), round(float(top_p), 6))
        runner = self._graph_runners.get(key)
        if runner is None:
            runner = _MTPGraphRunner(
                b_pad=b_pad,
                k_store=k_store,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                mtp=self.mtp,
                embed_tokens=self.embed_tokens,
                lm_head=self.lm_head,
                k_ring=self.k_ring,
                v_ring=self.v_ring,
                window_size=self.window_size,
                hidden_size=self.hidden_size,
                dummy_slot=self.dummy_slot,
                device=self.device,
                dtype=self.dtype,
                use_cudagraph=self.use_cudagraph,
                graph_pool_handle=self.graph_pool_handle,
            )
            self._graph_runners[key] = runner
        return runner

    def pop_captured_hidden(self) -> Any | None:
        h = self._captured_hidden
        self._captured_hidden = None
        return h

    def reset_slot(self, slot_id: int) -> None:
        if 0 <= slot_id < self.max_slots:
            self.ring_ptrs[slot_id] = 0
            self.ring_lens[slot_id] = 0

    def rollback_slot(self, slot_id: int, new_len: int) -> None:
        if 0 <= slot_id < self.max_slots:
            p = max(0, int(new_len))
            self.ring_ptrs[slot_id] = p
            self.ring_lens[slot_id] = min(self.window_size, p)

    def rollback_slots_gpu(self, slot_ids_l: Any, pre_ptrs: Any, accept_lens_l: Any) -> None:
        """Vectorized GPU-side ring pointer rollback with zero host `.item()` syncs."""
        new_ptrs = (pre_ptrs + (accept_lens_l - 1).clamp_min(0)).clamp_min(0)
        self.ring_ptrs.index_copy_(0, slot_ids_l, new_ptrs)
        self.ring_lens.index_copy_(0, slot_ids_l, new_ptrs.clamp(max=self.window_size).to(torch.int32))

    @torch.no_grad()
    def draft_batch(
        self,
        last_hidden: Any,
        last_tokens: Any,
        slot_ids: Any,
        positions: Any,
        n_draft: int = 4,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        req_seeds: list[int] | None = None,
        positions_list: list[int] | None = None,
    ) -> tuple[Any, Any, Any]:
        """Autoregressively draft `n_draft` tokens using per-bucket CUDAGraphs & zero host syncs."""
        dev = self.device
        h_in = last_hidden.unsqueeze(1) if last_hidden.ndim == 2 else last_hidden  # [B, 1, H]
        tok_in = last_tokens.to(device=dev, dtype=torch.long)                      # [B]
        slot_l = slot_ids.to(device=dev, dtype=torch.long)                         # [B]
        pos_in = positions.to(device=dev, dtype=torch.long)                        # [B]
        B = int(h_in.shape[0])
        vocab_v = int(self.lm_head.out_features)
        eff_sample = bool(do_sample and temperature > 0.0)
        k_store = min(max(1, int(top_k)), vocab_v) if eff_sample else 1

        if B == 0 or n_draft <= 0:
            return (
                torch.zeros((B, max(0, n_draft)), dtype=torch.long, device=dev),
                torch.zeros((B, max(0, n_draft), k_store), dtype=torch.long, device=dev),
                torch.zeros((B, max(0, n_draft), k_store), dtype=torch.float32, device=dev),
            )

        b_pad = choose_bucket(B, self.buckets)
        runner = self._get_runner(b_pad, k_store, eff_sample, temperature, top_p)
        win = self.window_size
        min_val = torch.finfo(self.dtype).min

        # Populate static runner inputs once before the n_draft loop (vectorized on GPU)
        runner.g_h[:B].copy_(h_in)
        runner.g_tok[:B, 0].copy_(tok_in)
        runner.g_pos3[:, :B, 0].copy_(pos_in.unsqueeze(0).expand(3, -1))
        runner.g_slot_l[:B].copy_(slot_l)
        ptr_cur = self.ring_ptrs.index_select(0, slot_l)  # [B]
        runner.g_ring_pos[:B].copy_(ptr_cur % win)
        if B < b_pad:
            runner.g_h[B:].zero_()
            runner.g_tok[B:].zero_()
            runner.g_pos3[:, B:, :].zero_()
            runner.g_slot_l[B:].fill_(self.dummy_slot)
            runner.g_ring_pos[B:].zero_()

        # Build initial [b_pad, 1, 1, win] additive mask once on GPU (0 Python loops)
        runner.g_mask.fill_(min_val)
        valid_after_0 = (ptr_cur + 1).clamp(max=win)  # [B]
        valid_bool = self._win_arange.unsqueeze(0) < valid_after_0.unsqueeze(1)  # [B, win]
        runner.g_mask[:B, 0, 0, :].masked_fill_(valid_bool, 0.0)
        if B < b_pad:
            runner.g_mask[B:, 0, 0, 0] = 0.0

        draft_toks = torch.empty((B, n_draft), dtype=torch.long, device=dev)
        draft_idx = torch.empty((B, n_draft, k_store), dtype=torch.long, device=dev)
        draft_probs = torch.empty((B, n_draft, k_store), dtype=torch.float32, device=dev)

        # Precompute all [B, n_draft] SplitMix64 uniforms in 1 tiny H2D copy (0 GPU->CPU sync when positions_list passed)
        u_all_t = None
        if eff_sample:
            seeds_arr = np.asarray(
                req_seeds if req_seeds is not None else [2026 + b * 1_000_003 for b in range(B)],
                dtype=np.int64,
            )
            if positions_list is not None:
                pos0_np = np.asarray(positions_list, dtype=np.int64)
            else:
                pos0_np = pos_in.detach().cpu().numpy().astype(np.int64)
            u_cols = [
                stateless_uniform_u01_salted(seeds_arr, pos0_np + s, salt=17 + s)
                for s in range(n_draft)
            ]
            u_np = np.stack(u_cols, axis=1)  # [B, n_draft]
            u_all_t = torch.from_numpy(u_np).to(device=dev, dtype=torch.float32)

        b_idx_t = self._b_arange_max[:B]
        for step in range(n_draft):
            runner.replay_step()
            c_idx = runner.g_top_idx[:B]
            c_probs = runner.g_top_probs[:B]
            draft_idx[:, step].copy_(c_idx)
            draft_probs[:, step].copy_(c_probs)

            if not eff_sample:
                nxt = c_idx[:, 0]
            else:
                cdf = c_probs.cumsum(dim=-1)
                cdf[:, -1] = 1.0
                ch = (cdf < u_all_t[:, step : step + 1]).sum(dim=-1).clamp(max=k_store - 1).unsqueeze(-1)
                nxt = c_idx.gather(-1, ch).squeeze(-1)
            draft_toks[:, step].copy_(nxt)

            if step + 1 < n_draft:
                runner.g_h[:B].copy_(runner.g_out_h[:B])
                runner.g_tok[:B, 0].copy_(nxt)
                runner.g_pos3[:, :B, 0].add_(1)
                next_rpos = (runner.g_ring_pos[:B] + 1) % win
                runner.g_ring_pos[:B].copy_(next_rpos)
                runner.g_mask[b_idx_t, 0, 0, next_rpos] = 0.0

        # Advance GPU ring pointers & valid lengths (0 host sync)
        new_ptrs = ptr_cur + n_draft
        self.ring_ptrs.index_copy_(0, slot_l, new_ptrs)
        self.ring_lens.index_copy_(0, slot_l, new_ptrs.clamp(max=win).to(torch.int32))

        return draft_toks, draft_idx, draft_probs

    def close(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        for r in self._graph_runners.values():
            r.close()
        self._graph_runners.clear()
        self.k_ring = None
        self.v_ring = None
        self.ring_ptrs = None
        self.ring_lens = None
        self._captured_hidden = None
