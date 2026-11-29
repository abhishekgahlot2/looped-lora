#!/usr/bin/env python3
"""Generate hard-test replies with the fast engine, for Qwen3.5-9B (--model-scale 9b) or Qwen3.8-27B (--model-scale
27b). It covers the untouched model, the all-layer adapter and the loop. Replies run to the full context (--max-new
0) on every item (--limit 0). Each GPU gets its own process and a length-balanced share of the items. Finished
replies go to disk at once, and unfinished ones resume after a restart. The output is the records file that the
primary graders read."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import signal
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

# Make sibling modules importable regardless of the working directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .graders import build_prompt_for_task, grade_record, split_think_final
except ImportError:
    from graders import build_prompt_for_task, grade_record, split_think_final

# =============================================================================
# 9B and 27B settings
# =============================================================================

ENGINE_NAME = "serving_continuous_v1"

# --- Qwen3.5-9B ---
REPO_9B = "Qwen/Qwen3.5-9B"
REV_9B = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
NUM_LAYERS_9B = 32
PARAMS_PER_RANK_LAYER_9B = 57_344
HARD9B_CANDIDATE = "D4-loop_12_20_p3-r4-logprob_avg12"
HARD9B_PRESET = "loop_12_20_p3"
HARD9B_BUDGET_R = 4
HARD9B_MAX_TRAINABLE = HARD9B_BUDGET_R * NUM_LAYERS_9B * PARAMS_PER_RANK_LAYER_9B  # 7,340,032
HARD9B_TRAINABLE = 7_327_284
HARD9B_ALPHA_INIT = 0.20
HARD9B_MODE = "logprob_avg"
HARD9B_PASSES = 2
HARD9B_MD_DEPTHS = "1,2"
HARD9B_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_9b_hard/d4b-lp1220-s4/final.pt", "9f06226b0c6a9217be00d0747a5cad578d655ef6987cff5b01b4ef8e6f1bb883"),
    5: ("/work/ckpts_9b_hard/d4b-lp1220-s5/final.pt", "7c1fa671497e14ff10c30cba4cca2a2ff6626cff3f7eb888b92af6784f89ee75"),
    6: ("/work/ckpts_9b_hard/d4b-lp1220-s6/final.pt", "03b27f94118e2c24c9bee28692d4c4bee13f1040d023afd58f3f6b38eb545711"),
    7: ("/work/ckpts_9b_hard/d4b-lp1220-s7/final.pt", "c70198ec5686a3e3510c99791d7bd97f5171f945f400b3d74e3cb94dc864fd03"),
}
HARD9B_ALL_LAYER_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_9b_hard/d4b-al-s4/final.pt", "3f7adfe2d751f539889d6c3407fe02d6c4754f0195f0966d98e50fd09dc710b3"),
    5: ("/work/ckpts_9b_hard/d4b-al-s5/final.pt", "a438058f8f0cd1b2283c7163d03a96644cc2d55f60f7b956ab00504151fbe65c"),
    6: ("/work/ckpts_9b_hard/d4b-al-s6/final.pt", "3da14d197b3ec18846a6213372fd969d804d2f25de33675eb096aa6c0e8c57a7"),
    7: ("/work/ckpts_9b_hard/d4b-al-s7/final.pt", "dec65eceb039bcf921f1f93fb39f4b2a63b206bbd61653c8e37b71f32775a23b"),
}

# --- Qwen3.8-27B ---
REPO_27B = "Qwen/Qwen3.8-27B"
REV_27B = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
NUM_LAYERS_27B = 64
PARAMS_PER_RANK_LAYER_27B = 78_848
HARD27B_CANDIDATE = "C2_selfrft_pure"
HARD27B_PRESET = "loop_32_48_p3"
HARD27B_BUDGET_R = 4
HARD27B_MAX_TRAINABLE = HARD27B_BUDGET_R * NUM_LAYERS_27B * PARAMS_PER_RANK_LAYER_27B  # 20,185,088
HARD27B_TRAINABLE = 20_174_228
HARD27B_ALPHA_INIT = 0.10
HARD27B_MODE = "single"
HARD27B_PASSES = 2
HARD27B_MD_DEPTHS = "1,2"
HARD27B_CKPTS: dict[int, tuple[str, str]] = {
    4: ("/work/ckpts_27b/c2_loop_32_48_p3-s4/final.pt", "2297f3c21f004cc96e496a6b3b1be95e502da62e500b94be05dfcc3c9b1252ad"),
    5: ("/work/ckpts_27b/c2_loop_32_48_p3-s5/final.pt", "85dff87a0e7184285a23da1548534528b4f4acca6963ba2c2021517052552c64"),
    6: ("/work/ckpts_27b/c2_loop_32_48_p3-s6/final.pt", "dcf1c3930b9120b11652f0a84cdc0feb355024a67a6db48af019beb49b45c237"),
    7: ("/work/ckpts_27b/c2_loop_32_48_p3-s7/final.pt", "45c51f78ea2e517305ea55d2debe588677683851292102cf018f9d369787dad2"),
}
HARD27B_ALL_LAYER_CKPTS: dict[int, tuple[str, str]] = {}

SCALE_DEFAULTS: dict[str, dict[str, Any]] = {
    "9b": {
        "repo": REPO_9B,
        "base_rev": REV_9B,
        "candidate": HARD9B_CANDIDATE,
        "preset": HARD9B_PRESET,
        "budget_r": HARD9B_BUDGET_R,
        "num_layers": NUM_LAYERS_9B,
        "params_per_rank_layer": PARAMS_PER_RANK_LAYER_9B,
        "max_trainable": HARD9B_MAX_TRAINABLE,
        "loop_trainable": HARD9B_TRAINABLE,
        "alpha_init": HARD9B_ALPHA_INIT,
        "mode": HARD9B_MODE,
        "passes": HARD9B_PASSES,
        "md_depths": HARD9B_MD_DEPTHS,
        "effort": "default",
        "tag": "hard9b",
        "loop_ckpts": HARD9B_CKPTS,
        "all_layer_ckpts": HARD9B_ALL_LAYER_CKPTS,
    },
    "27b": {
        "repo": REPO_27B,
        "base_rev": REV_27B,
        "candidate": HARD27B_CANDIDATE,
        "preset": HARD27B_PRESET,
        "budget_r": HARD27B_BUDGET_R,
        "num_layers": NUM_LAYERS_27B,
        "params_per_rank_layer": PARAMS_PER_RANK_LAYER_27B,
        "max_trainable": HARD27B_MAX_TRAINABLE,
        "loop_trainable": HARD27B_TRAINABLE,
        "alpha_init": HARD27B_ALPHA_INIT,
        "mode": HARD27B_MODE,
        "passes": HARD27B_PASSES,
        "md_depths": HARD27B_MD_DEPTHS,
        "effort": "medium",
        "tag": "hard27b",
        "loop_ckpts": HARD27B_CKPTS,
        "all_layer_ckpts": HARD27B_ALL_LAYER_CKPTS,
    },
}


# =============================================================================
# PURE-PYTHON HELPERS (KEYS, SEEDS, ATOMIC I/O, BLIND RECORDS SCHEMA)
# =============================================================================

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def item_id_of(row: dict, idx: int) -> str:
    """Same id precedence as item_id_of() in the primary graders."""
    for k in ("id", "uuid", "question_id", "key", "problem_id"):
        v = row.get(k)
        if v is not None and str(v) != "":
            return str(v)
    return str(idx)


def make_request_key(task: str, item_id: str, sample_k: int) -> str:
    """Lossless, collision-free canonical string key for (task, id, sample_k)."""
    return json.dumps([str(task), str(item_id), int(sample_k)], separators=(",", ":"), ensure_ascii=False)


def parse_request_key(key: str) -> tuple[str, str, int] | None:
    """Inverse of make_request_key(); returns None if key is an arbitrary custom string."""
    try:
        obj = json.loads(key)
        if isinstance(obj, list) and len(obj) == 3:
            return str(obj[0]), str(obj[1]), int(obj[2])
    except Exception:
        pass
    return None


def deterministic_request_seed(eval_seed: int, key: str) -> int:
    """GPU-count-invariant deterministic seed derived solely from (eval_seed, key)."""
    digest = hashlib.sha256(f"{int(eval_seed)}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _fsync_dir_best_effort(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_text(path: Path, content: str) -> None:
    """Crash-safe atomic write via sibling temp file + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir_best_effort(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, obj: Any, indent: int | None = None) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False))


def render_prompt(
    tok,
    user_content: str,
    model_scale: str = "9b",
    enable_thinking: bool = True,
    reasoning_effort: str = "medium",
    system_content: str | None = None,
) -> str:
    """Render user prompt with exact 9B or 27B chat template."""
    msgs: list[dict[str, str]] = []
    if system_content:
        msgs.append({"role": "system", "content": system_content})
    msgs.append({"role": "user", "content": user_content})
    kw: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    if model_scale == "27b" and enable_thinking and reasoning_effort and reasoning_effort != "default":
        kw["reasoning_effort"] = reasoning_effort
    return tok.apply_chat_template(msgs, **kw)


def build_blind_records(
    records: list[dict[str, Any]],
    *,
    candidate: str,
    arm: str,
    seed: int,
    preset: str,
    mode: str,
    passes: int,
    ckpt_sha256: str | None,
    base_rev: str,
    default_task: str = "math",
    engine: str = ENGINE_NAME,
    n_handoff_pending: int = 0,
) -> dict[str, Any]:
    """Build the records JSON that the primary graders read."""
    formatted: list[dict[str, Any]] = []
    for r in records:
        if "ans" in r and r["ans"] is not None:
            final_text = str(r["ans"])
        elif "text" in r and r["text"] is not None:
            raw = str(r["text"])
            final_text = split_think_final(raw)[1] if "</think>" in raw else raw
        else:
            final_text = ""
        formatted.append({
            "task": str(r.get("task", default_task)),
            "id": str(r["id"]),
            "sample_k": int(r.get("sample_k", 0)),
            "text": final_text,
            "truncated": int(bool(r.get("truncated", 0))),
            "stop_reason": str(r.get("stop_reason", "unknown")),
            "n_tok": int(r.get("n_tok", 0)),
            "has_think_end": int(bool(r.get("has_think_end", 1))),
        })
    return {
        "candidate": candidate,
        "arm": arm,
        "seed": int(seed),
        "preset": preset,
        "mode": mode,
        "passes": int(passes),
        "ckpt_sha256": ckpt_sha256,
        "base_rev": base_rev,
        "engine": engine,
        "n_handoff_pending": int(n_handoff_pending),
        "records": formatted,
    }


# =============================================================================
# Persistence manager (pure Python, no GPU dependency)
# =============================================================================

class PersistenceManager:
    """Crash-resilient incremental volume checkpointer & automatic resume manager."""

    def __init__(
        self,
        persist_dir: str | Path,
        tag: str,
        gpu_id: int = 0,
        fsync_every: int = 5,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.tag = str(tag)
        self.gpu_id = int(gpu_id)
        self.fsync_every = max(1, int(fsync_every))

        self._completed_fp = None
        self._writes_since_fsync = 0
        self._total_appended = 0
        self._total_fsyncs = 0
        self._tmp_seq = 0
        self._last_partials: dict[str, list[int]] = {}
        self.last_load_stats: dict[str, int] = {}

    @property
    def completed_path(self) -> Path:
        return self.persist_dir / f"completed_{self.tag}_gpu{self.gpu_id}.jsonl"

    @property
    def partial_path(self) -> Path:
        return self.persist_dir / f"partial_{self.tag}_gpu{self.gpu_id}.json"

    def _ensure_completed_open(self) -> None:
        if self._completed_fp is not None:
            return
        path = self.completed_path
        path.parent.mkdir(parents=True, exist_ok=True)
        # Crash-safety: if a previous crash truncated mid-line leaving no trailing '\n',
        # terminate the damaged line before appending new JSON lines.
        if path.exists() and path.stat().st_size > 0:
            with path.open("rb+") as rf:
                rf.seek(-1, os.SEEK_END)
                last_byte = rf.read(1)
                if last_byte != b"\n":
                    rf.seek(0, os.SEEK_END)
                    rf.write(b"\n")
                    rf.flush()
                    os.fsync(rf.fileno())
        self._completed_fp = path.open("a", encoding="utf-8")

    def append_completed(self, record: dict[str, Any], force_fsync: bool = False) -> None:
        """Append a single completed request record to `completed_<tag>_gpu<g>.jsonl`."""
        if not isinstance(record, dict) or "key" not in record:
            raise ValueError("Completed record must be a dict containing 'key'")
        self._ensure_completed_open()
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
        self._completed_fp.write(line)
        self._completed_fp.flush()
        self._writes_since_fsync += 1
        self._total_appended += 1
        if force_fsync or self._writes_since_fsync >= self.fsync_every:
            os.fsync(self._completed_fp.fileno())
            self._writes_since_fsync = 0
            self._total_fsyncs += 1

    def flush(self, fsync: bool = True) -> None:
        """Flush and optionally fsync the completed JSONL handle."""
        if self._completed_fp is not None:
            self._completed_fp.flush()
            if fsync:
                os.fsync(self._completed_fp.fileno())
                self._writes_since_fsync = 0
                self._total_fsyncs += 1

    def close(self) -> None:
        if self._completed_fp is not None:
            try:
                self.flush(fsync=True)
            finally:
                self._completed_fp.close()
                self._completed_fp = None

    def __enter__(self) -> "PersistenceManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def save_partial(self, partial_map: dict[str, list[int]]) -> Path:
        """Atomically write `{key: prefix_token_ids}` snapshot to `partial_<tag>_gpu<g>.json`."""
        clean: dict[str, list[int]] = {}
        for k, v in (partial_map or {}).items():
            if isinstance(v, dict):
                v = v.get("prefix_token_ids", v.get("token_ids", []))
            if isinstance(v, (list, tuple)):
                clean[str(k)] = [int(t) for t in v]
        self._last_partials = clean
        self._tmp_seq += 1
        target = self.partial_path
        tmp = target.parent / f"{target.name}.tmp.{os.getpid()}.{self._tmp_seq}"
        try:
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(clean, f, separators=(",", ":"), ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
            _fsync_dir_best_effort(target.parent)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return target

    def clear_partial(self) -> None:
        """Atomically clear this GPU's partial snapshot after clean completion."""
        self.save_partial({})

    def flush_on_signal(self, partials_override: dict[str, list[int]] | None = None) -> None:
        """Emergency flush invoked on SIGTERM / SIGINT before process exit."""
        try:
            if partials_override is not None:
                self.save_partial(partials_override)
            elif self._last_partials:
                self.save_partial(self._last_partials)
        except Exception:
            pass
        try:
            self.flush(fsync=True)
        except Exception:
            pass

    def load_completed(self) -> dict[str, dict[str, Any]]:
        """Load & deduplicate all `completed_<tag>_*.jsonl` files across any GPU shard count."""
        pattern = f"completed_{self.tag}_*.jsonl"
        files = sorted(
            self.persist_dir.glob(pattern),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
        )
        completed: dict[str, dict[str, Any]] = {}
        n_files = 0
        n_lines = 0
        n_corrupted = 0
        n_duplicates = 0

        for fp in files:
            if not fp.is_file():
                continue
            n_files += 1
            try:
                raw_bytes = fp.read_bytes()
            except OSError as exc:
                warnings.warn(f"[PersistenceManager] Could not read {fp}: {exc}")
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
            for lineno, raw_line in enumerate(text.splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                n_lines += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    n_corrupted += 1
                    warnings.warn(
                        f"[PersistenceManager] Skipping malformed JSONL line {fp.name}:{lineno} (likely crash mid-write)"
                    )
                    continue
                if not isinstance(rec, dict) or not isinstance(rec.get("key"), str) or not rec["key"]:
                    n_corrupted += 1
                    warnings.warn(
                        f"[PersistenceManager] Skipping invalid record without string 'key' at {fp.name}:{lineno}"
                    )
                    continue
                k = rec["key"]
                if k in completed:
                    n_duplicates += 1
                    # Prefer non-truncated record if one is truncated and the other is not;
                    # otherwise newer write wins deterministically.
                    prev = completed[k]
                    prev_tr = int(bool(prev.get("truncated", 0)))
                    new_tr = int(bool(rec.get("truncated", 0)))
                    if prev_tr == 0 and new_tr == 1:
                        continue
                completed[k] = rec

        self.last_load_stats = {
            "completed_files": n_files,
            "completed_lines": n_lines,
            "completed_unique": len(completed),
            "corrupted_lines": n_corrupted,
            "duplicates_deduped": n_duplicates,
        }
        return completed

    def load_partials(self, completed_keys: set[str] | None = None) -> dict[str, list[int]]:
        """Load all `partial_<tag>_*.json` snapshots for keys not in `completed_keys`."""
        skip = completed_keys or set()
        pattern = f"partial_{self.tag}_*.json"
        files = sorted(
            [p for p in self.persist_dir.glob(pattern) if p.is_file() and ".tmp." not in p.name],
            key=lambda p: (p.stat().st_mtime_ns, p.name),
        )
        partials: dict[str, list[int]] = {}
        n_bad_files = 0
        for fp in files:
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                n_bad_files += 1
                warnings.warn(f"[PersistenceManager] Skipping corrupted partial snapshot {fp.name}")
                continue
            if not isinstance(obj, dict):
                n_bad_files += 1
                warnings.warn(f"[PersistenceManager] Skipping non-dict partial snapshot {fp.name}")
                continue
            for k, val in obj.items():
                ks = str(k)
                if ks in skip:
                    continue
                if isinstance(val, list) and val and all(isinstance(t, int) and not isinstance(t, bool) for t in val):
                    prev = partials.get(ks)
                    if prev is None or len(val) > len(prev):
                        partials[ks] = val
        self.last_load_stats["corrupted_partial_files"] = n_bad_files
        self.last_load_stats["partials_loaded"] = len(partials)
        return partials

    def filter_pending(
        self,
        payload: list[dict[str, Any]],
        completed: dict[str, dict[str, Any]] | None = None,
        partials: dict[str, list[int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return only unfinished payload items, attaching any recovered `prefix_token_ids`."""
        done = completed if completed is not None else self.load_completed()
        parts = partials if partials is not None else self.load_partials(set(done.keys()))
        remaining: list[dict[str, Any]] = []
        for item in payload:
            key = item["key"]
            if key in done:
                continue
            entry = dict(item)
            if key in parts and parts[key]:
                entry["prefix_token_ids"] = list(parts[key])
            elif "prefix_token_ids" not in entry:
                entry["prefix_token_ids"] = None
            remaining.append(entry)
        return remaining

    def make_on_complete_callback(
        self,
        key_to_meta: dict[str, dict[str, Any]],
    ) -> Callable[[dict[str, Any]], None]:
        """Build `on_complete(result_dict)` callback for `ContinuousBatchEngine.generate()`."""
        def _on_complete(res: dict[str, Any]) -> None:
            key = str(res["key"])
            meta = key_to_meta.get(key, {})
            parsed = parse_request_key(key)
            task = meta.get("task", parsed[0] if parsed else "unknown")
            rid = meta.get("id", parsed[1] if parsed else key)
            sample_k = int(meta.get("sample_k", parsed[2] if parsed else 0))
            raw_text = str(res.get("text", "") or "")
            if "ans" in res and res["ans"] is not None:
                ans = str(res["ans"])
            else:
                _, ans = split_think_final(raw_text)
            has_think_end = int(bool(res.get("has_think_end", "</think>" in raw_text)))
            rec = {
                "key": key,
                "task": str(task),
                "id": str(rid),
                "sample_k": sample_k,
                "ans": ans,
                "truncated": int(bool(res.get("truncated", 0))),
                "stop_reason": str(res.get("stop_reason", "unknown")),
                "n_tok": int(res.get("n_tok", len(res.get("token_ids") or []))),
                "has_think_end": has_think_end,
                "raw_len": len(raw_text),
            }
            self.append_completed(rec)

        return _on_complete

    def make_on_checkpoint_callback(self) -> Callable[[dict[str, list[int]]], None]:
        """Build `on_checkpoint(partials_dict)` callback for `ContinuousBatchEngine.generate()`."""
        def _on_checkpoint(partial_map: dict[str, list[int]]) -> None:
            self.save_partial(partial_map)
            self.flush(fsync=True)

        return _on_checkpoint


# =============================================================================
# CHECKPOINT VERIFICATION & PARITY HELPERS (LAZY TORCH / ENGINE IMPORT)
# =============================================================================

def verify_all_ckpts(model_scale: str = "9b") -> dict[str, Any]:
    """Verify the sha256 and trainable-parameter counts of every checkpoint of `model_scale`."""
    import torch

    spec = SCALE_DEFAULTS[model_scale]
    loop_ckpts: dict[int, tuple[str, str]] = spec["loop_ckpts"]
    al_ckpts: dict[int, tuple[str, str]] = spec["all_layer_ckpts"]
    max_trainable: int = spec["max_trainable"]
    loop_trainable: int = spec["loop_trainable"]

    assert loop_ckpts, f"No loop checkpoints found for model_scale={model_scale}"
    report: dict[str, Any] = {"model_scale": model_scale, "loop": {}, "all_layer": {}}

    for s, (p_str, expected_sha) in sorted(loop_ckpts.items()):
        p = Path(p_str)
        assert p.exists(), f"Missing {model_scale} loop checkpoint for seed {s}: {p}"
        got_sha = file_sha256(p)
        assert got_sha == expected_sha, f"SHA256 mismatch on {model_scale} loop seed {s}: {got_sha} != {expected_sha}"
        sd = torch.load(p, map_location="cpu", weights_only=True)
        numel = sum(t.numel() for t in sd.values())
        assert numel == loop_trainable, f"Param count mismatch on {model_scale} loop seed {s}: {numel} != {loop_trainable}"
        assert numel <= max_trainable, f"Over trainable budget on {model_scale} loop seed {s}: {numel} > {max_trainable}"
        report["loop"][str(s)] = {"path": p_str, "sha256": got_sha, "numel": numel, "n_tensors": len(sd)}
        print(f"[verify_ckpt_{model_scale} loop] seed {s} OK: numel={numel:,} tensors={len(sd)} sha256={got_sha[:16]}", flush=True)

    for s, (p_str, expected_sha) in sorted(al_ckpts.items()):
        p = Path(p_str)
        assert p.exists(), f"Missing {model_scale} all_layer checkpoint for seed {s}: {p}"
        got_sha = file_sha256(p)
        assert got_sha == expected_sha, f"SHA256 mismatch on {model_scale} all_layer seed {s}: {got_sha} != {expected_sha}"
        sd = torch.load(p, map_location="cpu", weights_only=True)
        numel = sum(t.numel() for t in sd.values())
        assert numel == max_trainable, f"Param count mismatch on {model_scale} all_layer seed {s}: {numel} != {max_trainable}"
        report["all_layer"][str(s)] = {"path": p_str, "sha256": got_sha, "numel": numel, "n_tensors": len(sd)}
        print(f"[verify_ckpt_{model_scale} all_layer] seed {s} OK: numel={numel:,} tensors={len(sd)} sha256={got_sha[:16]}", flush=True)

    return report


def _stop_ids(tok) -> list[int]:
    eos = tok.eos_token_id
    tid = tok.convert_tokens_to_ids("<|im_end|>")
    vals = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
    if isinstance(tid, int) and tid >= 0:
        vals.add(tid)
    return sorted(vals)


def _run_parity_check(
    engine,
    model,
    tok,
    arm: str,
    prompts: list[str],
    max_new: int = 24,
) -> dict[str, Any]:
    """Verify exact greedy token-for-token parity on `ContinuousBatchEngine`."""
    import torch

    dev = next(model.parameters()).device
    stops = _stop_ids(tok)
    stop_set = set(stops)

    if arm == "untouched":
        sample_ps = prompts[:4]
        reqs = [
            {"key": f"par_{i}", "prompt": p, "prefix_token_ids": None, "seed": 0}
            for i, p in enumerate(sample_ps)
        ]
        res_list = engine.generate(reqs, max_new_tokens=max_new, do_sample=False, eval_seed=0)
        res_by_key = {r["key"]: r for r in res_list}

        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else min(stops)
        enc = tok(sample_ps, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops, pad_token_id=pad_id)
        exact = 0
        for i, row in enumerate(o[:, enc.input_ids.shape[1]:].tolist()):
            cut = next((j for j, x in enumerate(row) if x in stop_set), len(row))
            hf_ids = row[:cut]
            eng_ids = [t for t in res_by_key[f"par_{i}"]["token_ids"] if t not in stop_set][:max_new]
            if eng_ids == hf_ids:
                exact += 1
        return {
            "kind": "continuous_vs_hf",
            "prompts": len(sample_ps),
            "max_new": max_new,
            "exact_matches": exact,
            "parity": exact == len(sample_ps),
        }

    # Adapted / looped arms: verify continuous engine vs uncached exact step-by-step forward
    sample_ps = prompts[:2]
    mnew = min(max_new, 16)
    reqs = [
        {"key": f"par_{i}", "prompt": p, "prefix_token_ids": None, "seed": 0}
        for i, p in enumerate(sample_ps)
    ]
    res_list = engine.generate(reqs, max_new_tokens=mnew, do_sample=False, eval_seed=0)
    res_by_key = {r["key"]: r for r in res_list}

    exact = 0
    with torch.no_grad():
        for i, p in enumerate(sample_ps):
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            gen_ids: list[int] = []
            for _ in range(mnew):
                out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
                nxt = int(out.logits[0, -1, :].argmax().item())
                if nxt in stop_set:
                    break
                gen_ids.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], device=dev, dtype=ids.dtype)], dim=1)
            eng_ids = [t for t in res_by_key[f"par_{i}"]["token_ids"] if t not in stop_set][:mnew]
            if eng_ids == gen_ids:
                exact += 1
    return {
        "kind": "continuous_vs_uncached",
        "prompts": len(sample_ps),
        "max_new": mnew,
        "exact_matches": exact,
        "parity": exact == len(sample_ps),
    }


def _import_engine():
    try:
        from .engine import ContinuousBatchEngine, load_model_and_arm
    except ImportError:
        from engine import ContinuousBatchEngine, load_model_and_arm
    return ContinuousBatchEngine, load_model_and_arm


# Heaviest benchmarks and longest prompts first, so no GPU is left running a single straggler
BENCHMARK_HEAVINESS_ORDER: dict[str, int] = {
    "lcb": 0,
    "lcb_v6": 0,
    "lcb_prev6": 0,
    "ifbench": 1,
    "ifeval": 1,
    "hmmt": 2,
    "hmmt2026": 2,
    "math2025": 2,
    "math": 2,
    "aime": 3,
    "aime2026": 3,
    "gpqa": 4,
    "gpqa_diamond": 4,
    "supergpqa": 4,
    "mcq": 4,
    "numeric": 5,
}


def _call_load_model_and_arm(load_model_and_arm, args_dict: dict[str, Any], device: str):
    """Call `load_model_and_arm`, passing only the options its signature accepts."""
    params = inspect.signature(load_model_and_arm).parameters
    kw: dict[str, Any] = dict(
        model_scale=args_dict["model_scale"],
        arm=args_dict["arm"],
        seed=args_dict["seed"],
        preset=args_dict["preset"],
        budget_r=args_dict["budget_r"],
        alpha_init=args_dict["alpha_init"],
        ckpt=args_dict["ckpt"],
        expected_sha256=args_dict["expected_sha256"],
        mode=args_dict["mode"],
        passes=args_dict["passes"],
        md_depths=args_dict["md_depths"],
        device=device,
    )
    if "batched_dual_tail" in params:
        kw["batched_dual_tail"] = bool(args_dict.get("batched_dual_tail", True))
    tok, model, info, ckpt_sha, cfg_meta = load_model_and_arm(**kw)
    # Also apply batched_dual_tail directly to MultiDepthLMHead if exposed on model.lm_head
    head = getattr(model, "lm_head", None)
    if head is not None and hasattr(head, "batched_dual_tail"):
        head.batched_dual_tail = bool(args_dict.get("batched_dual_tail", True))
    return tok, model, info, ckpt_sha, cfg_meta


def _build_engine(
    ContinuousBatchEngine,
    model,
    tok,
    args_dict: dict[str, Any],
    max_slots_override: int | None = None,
):
    """Build `ContinuousBatchEngine`, passing only the options its signature accepts."""
    params = inspect.signature(ContinuousBatchEngine.__init__).parameters
    kw: dict[str, Any] = dict(
        max_slots=max_slots_override if max_slots_override is not None else args_dict["max_slots"],
        kv_mem_fraction=args_dict["kv_mem_fraction"],
        page_size=args_dict["page_size"],
        use_cudagraph=not args_dict["no_cudagraph"],
    )
    optional = {
        "spec_mode": args_dict.get("spec_mode", "auto"),
        "spec_max_k": int(args_dict.get("spec_max_k", 16)),
        "spec_loop_max_k": int(args_dict.get("spec_loop_max_k", 64)),
        "batched_dual_tail": bool(args_dict.get("batched_dual_tail", True)),
    }
    for k, v in optional.items():
        if k in params:
            kw[k] = v
    return ContinuousBatchEngine(model, tok, **kw)


def _extract_runtime_telemetry(stats: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize speculative-decoding and host-RAM swap statistics across key aliases."""
    st = stats or {}
    mean_acc = float(st.get("mean_accept_len", st.get("spec_mean_accept_len", 1.0)) or 1.0)
    ngram_hits = int(st.get("ngram_hits", st.get("spec_ngram_hits", 0)) or 0)
    mtp_steps = int(st.get("mtp_steps", st.get("spec_mtp_steps", 0)) or 0)
    k32_steps = int(st.get("k32_steps", st.get("spec_k32_steps", 0)) or 0)
    k64_steps = int(st.get("k64_steps", st.get("spec_k64_steps", 0)) or 0)
    verify_steps = int(st.get("spec_verify_steps", st.get("verify_steps", 0)) or 0)
    total_acc = int(st.get("spec_total_accepted", st.get("total_accepted_tokens", 0)) or 0)
    swap_bytes_peak = int(st.get("swap_host_bytes_peak", st.get("peak_swap_host_bytes", 0)) or 0)
    n_swaps_out = int(st.get("n_swaps_out", 0) or 0)
    n_swaps_in = int(st.get("n_swaps_in", 0) or 0)
    return {
        "mean_accept_len": round(mean_acc, 3),
        "ngram_hits": ngram_hits,
        "mtp_steps": mtp_steps,
        "k32_steps": k32_steps,
        "k64_steps": k64_steps,
        "verify_steps": verify_steps,
        "spec_total_accepted": total_acc,
        "swap_host_bytes_peak": swap_bytes_peak,
        "swap_host_gb_peak": round(swap_bytes_peak / (1 << 30), 3),
        "n_swaps_out": n_swaps_out,
        "n_swaps_in": n_swaps_in,
    }


# =============================================================================
# MULTI-GPU WORKER ENTRYPOINT
# =============================================================================

def worker_fn(
    gpu_id: int,
    world: int,
    args_dict: dict[str, Any],
    remaining_payload: list[dict[str, Any]],
    parity_prompts_raw: list[str],
    meta_dir: str,
) -> None:
    """Per-GPU worker launched via `torch.multiprocessing.spawn` (or direct for 1 GPU)."""
    import torch

    ContinuousBatchEngine, load_model_and_arm = _import_engine()
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    # Length-balanced round-robin assignment across GPUs, then longest-first within each GPU
    # (heavy and long-prefix items start first so no GPU trails on a lone straggler)
    my_jobs = [x for i, x in enumerate(remaining_payload) if i % world == gpu_id]
    my_jobs.sort(
        key=lambda x: (
            BENCHMARK_HEAVINESS_ORDER.get(str(x.get("task", "")).lower(), 99),
            -(len(x.get("prefix_token_ids") or []) * 4 + len(x["prompt_text"])),
        )
    )
    need_parity = (gpu_id == 0) and bool(args_dict["check_parity"])

    if not my_jobs and not need_parity:
        atomic_write_json(
            Path(meta_dir) / f"worker_meta_gpu{gpu_id}.json",
            {
                "gpu": gpu_id,
                "sec": 0.0,
                "n_assigned": 0,
                "n_completed": 0,
                "n_trainable": None,
                "ckpt_sha256": None,
                "parity": None,
                "engine_stats": None,
                "peak_vram_gb": 0.0,
                "peak_vram_reserved_gb": 0.0,
                "telemetry": _extract_runtime_telemetry(None),
            },
        )
        print(f"[gpu {gpu_id}] 0 remaining items assigned (already completed on disk); skipping load", flush=True)
        return

    model_scale = args_dict["model_scale"]
    spec = SCALE_DEFAULTS[model_scale]
    max_budget = int(args_dict["budget_r"]) * spec["num_layers"] * spec["params_per_rank_layer"]

    t_load0 = time.time()
    tok, model, info, ckpt_sha, cfg_meta = _call_load_model_and_arm(load_model_and_arm, args_dict, device=device)
    n_trainable = int(info.get("n_trainable", 0))
    n_req_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_req_after == n_trainable, f"Trainable param mismatch after load: {n_req_after} != {n_trainable}"
    assert n_trainable <= max_budget, f"Over trainable budget: {n_trainable} > {max_budget}"

    engine = _build_engine(ContinuousBatchEngine, model, tok, args_dict)
    load_s = time.time() - t_load0

    parity = None
    if need_parity:
        rendered_par = [
            render_prompt(tok, p, model_scale=model_scale, enable_thinking=True, reasoning_effort=args_dict["effort"])
            for p in parity_prompts_raw[:4]
        ]
        parity = _run_parity_check(engine, model, tok, args_dict["arm"], rendered_par)
        print(f"[gpu 0 parity {model_scale} {args_dict['arm']}] {parity}", flush=True)
        assert parity["parity"], f"Parity check failed: {parity}"

    pm = PersistenceManager(
        persist_dir=args_dict["persist_dir"],
        tag=args_dict["tag"],
        gpu_id=gpu_id,
        fsync_every=args_dict["fsync_every"],
    )

    # Install SIGTERM / SIGINT graceful checkpoint flush handler
    def _handle_term(signum, frame):
        print(f"[gpu {gpu_id}] Received signal {signum}; flushing completed JSONL + partial snapshot...", flush=True)
        partials_now = None
        for meth in ("snapshot_partials", "get_partial_snapshots", "get_active_partials"):
            fn = getattr(engine, meth, None)
            if callable(fn):
                try:
                    partials_now = fn()
                    break
                except Exception:
                    pass
        pm.flush_on_signal(partials_now)
        pm.close()
        raise SystemExit(128 + signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_term)
    prev_sigint = signal.signal(signal.SIGINT, _handle_term)

    t0 = time.time()
    n_done_this_run = 0
    stats = None
    try:
        if my_jobs:
            key_to_meta = {
                x["key"]: {"task": x["task"], "id": x["id"], "sample_k": x["sample_k"]}
                for x in my_jobs
            }
            requests = [
                {
                    "key": x["key"],
                    "prompt": render_prompt(
                        tok,
                        x["prompt_text"],
                        model_scale=model_scale,
                        enable_thinking=True,
                        reasoning_effort=args_dict["effort"],
                    ),
                    "prefix_token_ids": x.get("prefix_token_ids"),
                    "seed": deterministic_request_seed(args_dict["eval_seed"], x["key"]),
                }
                for x in my_jobs
            ]
            n_with_prefix = sum(1 for r in requests if r["prefix_token_ids"])
            mnew = args_dict["max_new"] if args_dict["max_new"] > 0 else 0
            print(
                f"[gpu {gpu_id}] scale={model_scale} arm={args_dict['arm']} n={len(requests)} "
                f"(resumed_partial={n_with_prefix}) max_new={'MODEL_REAL_MAX_CTX' if mnew == 0 else mnew} "
                f"max_slots={args_dict['max_slots']} kv_frac={args_dict['kv_mem_fraction']} "
                f"spec={args_dict.get('spec_mode', 'auto')}(k={args_dict.get('spec_max_k', 16)}/{args_dict.get('spec_loop_max_k', 64)}) "
                f"dual_2B={args_dict.get('batched_dual_tail', True)} load={load_s:.1f}s",
                flush=True,
            )

            on_complete_base = pm.make_on_complete_callback(key_to_meta)
            on_checkpoint_cb = pm.make_on_checkpoint_callback()

            def _on_complete(res: dict[str, Any]) -> None:
                nonlocal n_done_this_run
                on_complete_base(res)
                n_done_this_run += 1

            gen_kw: dict[str, Any] = dict(
                max_new_tokens=mnew,
                do_sample=not args_dict["greedy"],
                temperature=args_dict["temp"],
                top_p=args_dict["top_p"],
                top_k=args_dict["top_k"],
                eval_seed=args_dict["eval_seed"],
                on_complete=_on_complete,
                on_checkpoint=on_checkpoint_cb,
                checkpoint_every_s=args_dict["checkpoint_every_s"],
            )
            # Keep this longest-first order instead of the engine's default shortest-first sort
            gen_params = inspect.signature(engine.generate).parameters
            if "sort_by_length" in gen_params:
                gen_kw["sort_by_length"] = False

            results = engine.generate(requests, **gen_kw)

            # Fallback safety: if an engine implementation returned results without invoking on_complete
            # for every item, persist any missing results right now.
            if n_done_this_run < len(results):
                existing_done = pm.load_completed()
                for res in results:
                    if res["key"] not in existing_done:
                        on_complete_base(res)
                        n_done_this_run += 1

            pm.flush(fsync=True)
            pm.clear_partial()
            stats = engine.get_stats()
    finally:
        peak_vram_gb = round(torch.cuda.max_memory_allocated(gpu_id) / (1 << 30), 3) if torch.cuda.is_available() else 0.0
        peak_vram_resv_gb = round(torch.cuda.max_memory_reserved(gpu_id) / (1 << 30), 3) if torch.cuda.is_available() else 0.0
        try:
            engine.close()
        except Exception:
            pass
        pm.close()
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    dt = time.time() - t0
    telem = _extract_runtime_telemetry(stats)
    atomic_write_json(
        Path(meta_dir) / f"worker_meta_gpu{gpu_id}.json",
        {
            "gpu": gpu_id,
            "sec": round(dt, 2),
            "load_s": round(load_s, 2),
            "n_assigned": len(my_jobs),
            "n_completed": n_done_this_run,
            "n_trainable": n_trainable,
            "ckpt_sha256": ckpt_sha,
            "cfg_meta": cfg_meta,
            "parity": parity,
            "peak_vram_gb": peak_vram_gb,
            "peak_vram_reserved_gb": peak_vram_resv_gb,
            "telemetry": telem,
            "engine_stats": stats,
        },
        indent=2,
    )
    tps = (stats or {}).get("agg_tok_s", 0.0)
    preempts = (stats or {}).get("n_preemptions", 0)
    print(
        f"[gpu {gpu_id}] finished {n_done_this_run}/{len(my_jobs)} in {dt:.1f}s "
        f"(agg_tok_s={tps:.1f}, preemptions={preempts}, "
        f"spec_G={telem['mean_accept_len']:.2f}, ngram_hits={telem['ngram_hits']}, "
        f"mtp_steps={telem['mtp_steps']}, k32={telem['k32_steps']}, k64={telem['k64_steps']}, "
        f"peak_vram={peak_vram_gb:.2f}GB, swap_host_peak={telem['swap_host_gb_peak']:.2f}GB)",
        flush=True,
    )


# =============================================================================
# DATASET LOADING & CLI ARGUMENT RESOLUTION
# =============================================================================

def resolve_scale_args(args: argparse.Namespace) -> argparse.Namespace:
    """Fill scale-specific defaults for 9B vs 27B whenever not overridden on CLI."""
    spec = SCALE_DEFAULTS[args.model_scale]
    if args.preset is None:
        args.preset = spec["preset"]
    if args.alpha_init is None:
        args.alpha_init = spec["alpha_init"]
    if args.mode is None:
        args.mode = spec["mode"]
    if args.passes is None:
        args.passes = spec["passes"]
    if args.md_depths is None:
        args.md_depths = spec["md_depths"]
    if args.effort is None:
        args.effort = spec["effort"]
    if args.tag is None:
        args.tag = spec["tag"]
    return args


def load_eval_payload(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict]], dict[str, int]]:
    """Build deterministic list of evaluation rollout requests matching eval_test_9b.py."""
    items_by_task: dict[str, dict[str, dict]] = {}
    total_in_file: dict[str, int] = {}
    payload: list[dict[str, Any]] = []

    if args.custom_jsonl:
        fp = Path(args.custom_jsonl)
        rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        tname = args.custom_task
        total_in_file[tname] = len(rows)
        if args.limit > 0:
            print(f"[NOTICE] Explicit --limit={args.limit} on {tname}: evaluating {min(args.limit, len(rows))}/{len(rows)}", flush=True)
            rows = rows[:args.limit]
        items_by_task[tname] = {item_id_of(r, i): r for i, r in enumerate(rows)}
        for i, r in enumerate(rows):
            rid = item_id_of(r, i)
            pt = build_prompt_for_task(tname, r)
            for sk in range(args.k_rollouts):
                payload.append({
                    "key": make_request_key(tname, rid, sk),
                    "task": tname,
                    "id": rid,
                    "sample_k": sk,
                    "prompt_text": pt,
                })
    else:
        dev_dir = Path(args.dev_dir)
        # Order benchmarks heaviest first: lcb -> ifbench/ifeval -> math/hmmt -> aime -> gpqa
        req_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        req_tasks.sort(key=lambda t: BENCHMARK_HEAVINESS_ORDER.get(t.lower(), 99))
        for tname in req_tasks:
            fp = dev_dir / f"dev_{tname}.jsonl"
            rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            total_in_file[tname] = len(rows)
            if args.limit > 0:
                print(f"[NOTICE] Explicit --limit={args.limit} on {tname}: evaluating {min(args.limit, len(rows))}/{len(rows)}", flush=True)
                rows = rows[:args.limit]
            items_by_task[tname] = {item_id_of(r, i): r for i, r in enumerate(rows)}
            k_rep = args.k_rollouts if tname in ("math2025", "math") else 1
            for i, r in enumerate(rows):
                rid = item_id_of(r, i)
                pt = build_prompt_for_task(tname, r)
                for sk in range(k_rep):
                    payload.append({
                        "key": make_request_key(tname, rid, sk),
                        "task": tname,
                        "id": rid,
                        "sample_k": sk,
                        "prompt_text": pt,
                    })

    if args.only_ids:
        keep_ids = set()
        for tok_id in args.only_ids.split(","):
            tok_id = tok_id.strip()
            if ":" in tok_id:
                tk, rid = tok_id.split(":", 1)
                keep_ids.add((tk, rid))
        payload = [x for x in payload if (x["task"], str(x["id"])) in keep_ids]
        print(f"[FILTER --only-ids] kept {len(payload)} items", flush=True)

    if args.num_shards > 1:
        payload = [x for i, x in enumerate(payload) if i % args.num_shards == args.shard_id]

    return payload, items_by_task, total_in_file


def _item_has_local_labels(task: str, item: dict) -> bool:
    if task in ("math2025", "math", "numeric"):
        return bool(item.get("gold") or item.get("answer"))
    if task in ("supergpqa", "mcq"):
        return bool(item.get("answer_letter") or item.get("gold"))
    if task in ("lcb_prev6", "lcb"):
        return bool(item.get("public_test_cases") or item.get("private_test_cases"))
    if task in ("ifeval", "ifbench"):
        return bool(item.get("instruction_id_list"))
    return False


def grade_locally(
    all_recs: list[dict[str, Any]],
    items_by_task: dict[str, dict[str, dict]],
    total_in_file: dict[str, int],
    out_dir: Path,
    tag: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run local programmatic dev grading (safe no-op accuracy=0 if hidden test file has no labels)."""
    tasks_summary: dict[str, Any] = {}
    tot_c, tot_n, tot_tr, tot_r = 0.0, 0, 0, 0

    for tname, item_map in items_by_task.items():
        trecs = [r for r in all_recs if r.get("task") == tname]
        if not trecs:
            continue
        has_labels = any(_item_has_local_labels(tname, item_map[r["id"]]) for r in trecs if r["id"] in item_map)
        trunc_tot = sum(int(bool(r.get("truncated", 0))) for r in trecs)
        no_end = sum(1 - int(bool(r.get("has_think_end", 1))) for r in trecs)
        mean_tok = round(sum(int(r.get("n_tok", 0)) for r in trecs) / len(trecs), 1)
        max_tok = max(int(r.get("n_tok", 0)) for r in trecs)

        bits: dict[str, list[int]] = {}
        if has_labels:
            if tname in ("lcb_prev6", "lcb") and len(trecs) > 4:
                n_w = min(16, max(4, os.cpu_count() or 8))
                with ThreadPoolExecutor(max_workers=n_w) as ex:
                    cs = list(ex.map(
                        lambda r: grade_record(tname, r.get("ans", ""), int(bool(r.get("truncated", 0))), item_map[r["id"]]),
                        trecs,
                    ))
                for r, c in zip(trecs, cs):
                    bits.setdefault(r["id"], []).append(c)
            else:
                for r in trecs:
                    item = item_map.get(r["id"])
                    c = grade_record(tname, r.get("ans", ""), int(bool(r.get("truncated", 0))), item) if item else 0
                    bits.setdefault(r["id"], []).append(c)
        else:
            for r in trecs:
                bits.setdefault(r["id"], []).append(0)

        item_scores = {k: sum(v) / len(v) for k, v in bits.items()}
        c_sum = sum(item_scores.values())
        n_it = len(item_scores)
        tot_c += c_sum
        tot_n += n_it
        tot_tr += trunc_tot
        tot_r += len(trecs)
        acc = round(100.0 * c_sum / max(1, n_it), 2)
        tr_pct = round(100.0 * trunc_tot / max(1, len(trecs)), 2)
        sr_counts: dict[str, int] = {}
        for r in trecs:
            sr = str(r.get("stop_reason", "unknown"))
            sr_counts[sr] = sr_counts.get(sr, 0) + 1

        tasks_summary[tname] = {
            "has_labels": has_labels,
            "correct": round(c_sum, 2),
            "n_items": n_it,
            "n_total_in_file": total_in_file.get(tname, n_it),
            "n_rollouts": len(trecs),
            "acc": acc if has_labels else None,
            "trunc": trunc_tot,
            "trunc_pct": tr_pct,
            "stop_reasons": sr_counts,
            "no_think_end": no_end,
            "mean_tok": mean_tok,
            "max_tok": max_tok,
        }
        if has_labels:
            atomic_write_json(out_dir / f"{tag}_{tname}_bits.json", item_scores)
            print(
                f"[RESULT {tag} {tname:10s}] {c_sum:5.1f}/{n_it:3d} (of {total_in_file.get(tname, n_it)}) = "
                f"{acc:6.2f}% | trunc={trunc_tot}/{len(trecs)} ({tr_pct:.2f}%) sr={sr_counts} "
                f"mean_tok={mean_tok} max_tok={max_tok}",
                flush=True,
            )
        else:
            print(
                f"[BLIND  {tag} {tname:10s}] n_items={n_it}/{total_in_file.get(tname, n_it)} rollouts={len(trecs)} | "
                f"trunc={trunc_tot}/{len(trecs)} ({tr_pct:.2f}%) sr={sr_counts} mean_tok={mean_tok} max_tok={max_tok}",
                flush=True,
            )

    pooled = {
        "correct": round(tot_c, 2),
        "n_items": tot_n,
        "acc": round(100.0 * tot_c / max(1, tot_n), 2),
        "trunc": tot_tr,
        "n_rollouts": tot_r,
        "trunc_pct": round(100.0 * tot_tr / max(1, tot_r), 2),
    }
    return tasks_summary, pooled


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-scale", default="9b", choices=["9b", "27b"], help="Model scale (9b or 27b)")
    ap.add_argument("--arm", default="loop", choices=["untouched", "all_layer", "loop"])
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--preset", default=None, help="Defaults to loop_12_20_p3 (9b) or loop_32_48_p3 (27b)")
    ap.add_argument("--budget-r", type=int, default=4)
    ap.add_argument("--alpha-init", type=float, default=None, help="Defaults to 0.20 (9b) or 0.10 (27b)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--mode", default=None, choices=["single", "prob_avg", "logprob_avg", "loopcd"])
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--md-depths", default=None)
    ap.add_argument("--tasks", default="lcb_prev6,ifeval,math2025,supergpqa")
    ap.add_argument("--dev-dir", default="/work/data_r3/dev")
    ap.add_argument("--custom-jsonl", default=None)
    ap.add_argument("--custom-task", default="math", choices=["math", "mcq", "lcb", "ifeval", "ifbench", "numeric"])
    ap.add_argument("--k-rollouts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--effort", default=None, help="Reasoning effort (default on 9b; medium on 27b)")
    ap.add_argument("--max-new", type=int, default=0, help="0 = model real max_position_embeddings - prefill_len (262,144)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--eval-seed", type=int, default=2026)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--only-ids", default=None, help="Optional comma-separated task:id filter")
    # Continuous batching and speculative decoding settings (bf16 KV, no FP8 KV)
    ap.add_argument("--max-slots", type=int, default=None, help="Max concurrent active decode slots (None = auto)")
    ap.add_argument("--kv-mem-fraction", type=float, default=0.72, help="Fraction of free VRAM dedicated to paged BF16 KV pool")
    ap.add_argument("--page-size", type=int, default=128)
    ap.add_argument("--no-cudagraph", action="store_true")
    ap.add_argument(
        "--spec-mode",
        default="auto",
        choices=["off", "auto", "ngram", "mtp", "ngram+mtp"],
        help="Lossless speculative decoding mode (default: auto = ngram+mtp if mtp.* present else ngram)",
    )
    ap.add_argument("--spec-max-k", type=int, default=16, help="Max verify block size K on normal text (default: 16)")
    ap.add_argument("--spec-loop-max-k", type=int, default=64, help="Escalated verify block size K on cyclic repetition tails (default: 64)")
    ap.add_argument(
        "--batched-dual-tail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Batch depth-1 & depth-2 MultiDepthLMHead tails as [2B, ...] in one fused pass (default: True)",
    )
    # Persistent volume checkpointing & resume
    ap.add_argument("--persist-dir", default=None, help="Persistent volume dir for completed/partial checkpoints (defaults to --out)")
    ap.add_argument("--checkpoint-every-s", type=float, default=60.0)
    ap.add_argument("--fsync-every", type=int, default=5)
    ap.add_argument("--no-resume", action="store_true", help="Ignore prior completed/partial files in --persist-dir")
    # Verification & outputs
    ap.add_argument("--verify-all-ckpts", action="store_true")
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save-records-json", default=None, help="Write blind-grader-compatible {'records': [...]} JSON here")
    # CPU merge utility for multi-node sharded runs
    ap.add_argument("--merge-only", action="store_true", help="CPU-only merge of --merge-records files + local grading")
    ap.add_argument("--merge-records", default=None, help="Comma-separated *_records.json files to merge")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = resolve_scale_args(ap.parse_args())
    spec = SCALE_DEFAULTS[args.model_scale]

    out_dir = Path(args.out) if args.out else Path(os.environ.get("JOB_OUT", "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    persist_dir = Path(args.persist_dir) if args.persist_dir else out_dir
    persist_dir.mkdir(parents=True, exist_ok=True)
    args.persist_dir = str(persist_dir)

    if args.verify_all_ckpts:
        rep = verify_all_ckpts(args.model_scale)
        atomic_write_json(out_dir / "ckpts_verified.json", rep, indent=2)

    payload, items_by_task, total_in_file = load_eval_payload(args)

    # --- Verify-only mode ---
    if args.verify_only:
        import torch

        ContinuousBatchEngine, load_model_and_arm = _import_engine()
        max_budget = int(args.budget_r) * spec["num_layers"] * spec["params_per_rank_layer"]
        tok, model, info, ckpt_sha, cfg_meta = _call_load_model_and_arm(load_model_and_arm, vars(args), device="cuda:0")
        n_req_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_req_after == info["n_trainable"], f"Trainable count mismatch: {n_req_after} != {info['n_trainable']}"
        assert n_req_after <= max_budget, f"Over trainable budget: {n_req_after} > {max_budget}"

        engine = _build_engine(
            ContinuousBatchEngine,
            model,
            tok,
            vars(args),
            max_slots_override=min(4, args.max_slots) if args.max_slots else 4,
        )
        sample_ps = [
            render_prompt(tok, x["prompt_text"], model_scale=args.model_scale, enable_thinking=True, reasoning_effort=args.effort)
            for x in payload[:4]
        ]
        try:
            par = _run_parity_check(engine, model, tok, args.arm, sample_ps, max_new=24)
        finally:
            engine.close()
        res = {
            "model_scale": args.model_scale,
            "candidate": spec["candidate"],
            "arm": args.arm,
            "seed": args.seed,
            "preset": args.preset,
            "mode": args.mode,
            "passes": args.passes,
            "md_depths": args.md_depths,
            "n_trainable": info["n_trainable"],
            "max_trainable": max_budget,
            "ckpt_sha256": ckpt_sha,
            "base_rev": spec["base_rev"],
            "engine": ENGINE_NAME,
            "parity": par,
            "cfg_meta": cfg_meta,
        }
        atomic_write_json(out_dir / f"verify_{args.tag}.json", res, indent=2)
        print(f"[VERIFY_ONLY {args.tag}] {json.dumps(res)}", flush=True)
        assert par["parity"], f"Parity check failed: {par}"
        return

    t0 = time.time()
    all_recs: list[dict[str, Any]] = []
    parity = None
    n_trainable = 0
    ckpt_sha = args.expected_sha256
    gpu_stats: list[dict[str, Any]] = []
    peak_vram_gb_max = 0.0
    peak_vram_resv_gb_max = 0.0
    worker_telems: list[dict[str, Any]] = []

    # --- Optional CPU-only multi-shard records merge ---
    if args.merge_only:
        assert args.merge_records, "--merge-only requires --merge-records <comma-separated *_records.json>"
        seen: dict[tuple[str, str, int], dict[str, Any]] = {}
        for mp_s in [p.strip() for p in args.merge_records.split(",") if p.strip()]:
            md = json.loads(Path(mp_s).read_text(encoding="utf-8"))
            if isinstance(md, dict) and ckpt_sha is None and md.get("ckpt_sha256"):
                ckpt_sha = md["ckpt_sha256"]
            recs_in = md["records"] if isinstance(md, dict) and "records" in md else md
            for r in recs_in:
                task_r = str(r.get("task", args.custom_task))
                rid_r = str(r["id"])
                sk_r = int(r.get("sample_k", 0))
                rec_norm = dict(r)
                rec_norm["task"] = task_r
                rec_norm["id"] = rid_r
                rec_norm["sample_k"] = sk_r
                if "ans" not in rec_norm and "text" in rec_norm:
                    rec_norm["ans"] = rec_norm["text"]
                seen[(task_r, rid_r, sk_r)] = rec_norm
        all_recs = list(seen.values())
    else:
        import torch
        import torch.multiprocessing as mp

        # Automatic resume on startup: read all completed & partial checkpoints from persist_dir
        pm_reader = PersistenceManager(persist_dir=persist_dir, tag=args.tag, gpu_id=0, fsync_every=args.fsync_every)
        if args.no_resume:
            completed_map: dict[str, dict[str, Any]] = {}
            partial_map: dict[str, list[int]] = {}
            remaining = [dict(x, prefix_token_ids=None) for x in payload]
        else:
            completed_map = pm_reader.load_completed()
            partial_map = pm_reader.load_partials(set(completed_map.keys()))
            remaining = pm_reader.filter_pending(payload, completed_map, partial_map)

        n_already = len(payload) - len(remaining)
        n_partial = sum(1 for x in remaining if x.get("prefix_token_ids"))
        print(
            f"[RESUME {args.tag}] persist_dir={persist_dir} total={len(payload)} "
            f"already_completed={n_already} remaining={len(remaining)} "
            f"resumed_partial={n_partial} load_stats={pm_reader.last_load_stats}",
            flush=True,
        )

        # Heaviest benchmark and longest prompt first, before round-robin GPU sharding
        remaining_sorted = sorted(
            remaining,
            key=lambda x: (
                BENCHMARK_HEAVINESS_ORDER.get(str(x.get("task", "")).lower(), 99),
                -(len(x["prompt_text"]) + 4 * len(x.get("prefix_token_ids") or [])),
            ),
        )

        peak_vram_gb_max = 0.0
        peak_vram_resv_gb_max = 0.0
        worker_telems: list[dict[str, Any]] = []

        if remaining_sorted or args.check_parity:
            n_gpus = max(1, torch.cuda.device_count())
            n_workers = n_gpus if remaining_sorted else 1
            meta_dir = out_dir / f"worker_meta_{args.tag}"
            meta_dir.mkdir(parents=True, exist_ok=True)
            parity_prompts_raw = [x["prompt_text"] for x in payload[:4]]
            args_dict = vars(args)

            if n_workers == 1:
                worker_fn(0, 1, args_dict, remaining_sorted, parity_prompts_raw, str(meta_dir))
            else:
                mp.spawn(
                    worker_fn,
                    args=(n_workers, args_dict, remaining_sorted, parity_prompts_raw, str(meta_dir)),
                    nprocs=n_workers,
                    join=True,
                )

            for g in range(n_workers):
                mf = meta_dir / f"worker_meta_gpu{g}.json"
                if mf.exists():
                    d = json.loads(mf.read_text(encoding="utf-8"))
                    if d.get("parity") is not None:
                        parity = d["parity"]
                    if d.get("n_trainable") is not None:
                        n_trainable = int(d["n_trainable"])
                    if d.get("ckpt_sha256"):
                        ckpt_sha = d["ckpt_sha256"]
                    peak_vram_gb_max = max(peak_vram_gb_max, float(d.get("peak_vram_gb", 0.0) or 0.0))
                    peak_vram_resv_gb_max = max(peak_vram_resv_gb_max, float(d.get("peak_vram_reserved_gb", 0.0) or 0.0))
                    if d.get("telemetry"):
                        worker_telems.append(d["telemetry"])
                    if d.get("engine_stats"):
                        gpu_stats.append({
                            "gpu": g,
                            "peak_vram_gb": d.get("peak_vram_gb", 0.0),
                            **d["engine_stats"],
                        })
        else:
            print(f"[RESUME {args.tag}] 100% of {len(payload)} items already completed on disk; skipping GPU run!", flush=True)

        # Reload merged completed set across all shards & prior restarts in exact payload order
        final_completed = pm_reader.load_completed()
        missing_keys = [x["key"] for x in payload if x["key"] not in final_completed]
        if missing_keys:
            raise RuntimeError(
                f"Incomplete evaluation for tag={args.tag}: {len(missing_keys)}/{len(payload)} items missing "
                f"(first 5: {missing_keys[:5]})"
            )
        all_recs = [final_completed[x["key"]] for x in payload]

        # Fill in the default checkpoint sha256 when a GPU had nothing left to resume
        if ckpt_sha is None and args.arm != "untouched":
            ckpt_table = spec["loop_ckpts"] if args.arm == "loop" else spec["all_layer_ckpts"]
            if args.seed in ckpt_table and not args.ckpt:
                ckpt_sha = ckpt_table[args.seed][1]

    # Write the records JSON that the primary graders read
    effective_preset = "untouched" if args.arm == "untouched" else ("all_layer" if args.arm == "all_layer" else args.preset)
    blind_records = build_blind_records(
        all_recs,
        candidate=spec["candidate"],
        arm=args.arm,
        seed=args.seed,
        preset=effective_preset,
        mode=args.mode,
        passes=args.passes,
        ckpt_sha256=ckpt_sha,
        base_rev=spec["base_rev"],
        default_task=args.custom_task,
        engine=ENGINE_NAME,
        n_handoff_pending=0,
    )
    rec_out = out_dir / f"{args.tag}_records.json"
    atomic_write_json(rec_out, blind_records)
    if args.save_records_json:
        atomic_write_json(Path(args.save_records_json), blind_records)

    # Local programmatic grading (dev benchmarks or labeled custom JSONL)
    tasks_summary, pooled = grade_locally(all_recs, items_by_task, total_in_file, out_dir, args.tag)

    agg_tok_s_total = round(sum(float(s.get("agg_tok_s", 0.0)) for s in gpu_stats), 1) if gpu_stats else None
    total_gen_tokens = sum(int(s.get("total_gen_tokens", 0)) for s in gpu_stats) if gpu_stats else None
    total_preemptions = sum(int(s.get("n_preemptions", 0)) for s in gpu_stats) if gpu_stats else 0

    _telems = worker_telems if not args.merge_only else []
    _tot_vsteps = sum(t["verify_steps"] for t in _telems)
    _mean_accept = (
        round(
            sum(t["mean_accept_len"] * max(1, t["verify_steps"]) for t in _telems)
            / max(1, sum(max(1, t["verify_steps"]) for t in _telems)),
            3,
        )
        if _telems
        else None
    )
    _swap_host_bytes_peak = max((t["swap_host_bytes_peak"] for t in _telems), default=0)
    spec_summary = {
        "spec_mode": args.spec_mode,
        "spec_max_k": args.spec_max_k,
        "spec_loop_max_k": args.spec_loop_max_k,
        "batched_dual_tail": args.batched_dual_tail,
        "mean_accept_len": _mean_accept,
        "ngram_hits": sum(t["ngram_hits"] for t in _telems),
        "mtp_steps": sum(t["mtp_steps"] for t in _telems),
        "k32_steps": sum(t["k32_steps"] for t in _telems),
        "k64_steps": sum(t["k64_steps"] for t in _telems),
        "verify_steps": _tot_vsteps,
        "spec_total_accepted": sum(t["spec_total_accepted"] for t in _telems),
    }

    summary = {
        "model_scale": args.model_scale,
        "candidate": spec["candidate"],
        "tag": args.tag,
        "arm": args.arm,
        "seed": args.seed,
        "preset": effective_preset,
        "mode": args.mode,
        "passes": args.passes,
        "md_depths": args.md_depths,
        "effort": args.effort,
        "n_trainable": n_trainable,
        "max_trainable": int(args.budget_r) * spec["num_layers"] * spec["params_per_rank_layer"],
        "ckpt_sha256": ckpt_sha,
        "base_rev": spec["base_rev"],
        "engine": ENGINE_NAME,
        "n_handoff_pending": 0,
        "parity": parity,
        "total_s": round(time.time() - t0, 1),
        "n_gpus_used": len(gpu_stats),
        "total_gen_tokens": total_gen_tokens,
        "agg_tok_s_total": agg_tok_s_total,
        "total_preemptions": total_preemptions,
        "peak_vram_gb": round(peak_vram_gb_max, 3) if not args.merge_only else 0.0,
        "peak_vram_reserved_gb": round(peak_vram_resv_gb_max, 3) if not args.merge_only else 0.0,
        "swap_host_bytes_peak": _swap_host_bytes_peak,
        "swap_host_gb_peak": round(_swap_host_bytes_peak / (1 << 30), 3),
        "spec_summary": spec_summary,
        "gpu_stats": gpu_stats,
        "tasks": tasks_summary,
        "pooled": pooled,
        "records_path": str(rec_out),
    }
    atomic_write_json(out_dir / f"summary_{args.tag}.json", summary, indent=2)
    print(
        f"[DONE {args.tag}] engine={ENGINE_NAME} scale={args.model_scale} pooled={pooled} "
        f"agg_tok_s={agg_tok_s_total} spec_G={_mean_accept} peak_vram={summary['peak_vram_gb']}GB "
        f"swap_host_peak={summary['swap_host_gb_peak']}GB preemptions={total_preemptions} total_s={summary['total_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
