#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Multi-Dataset Weighted LeRobot v3.0 Loader & ``action_valid_steps`` Loss Adapter for Tianji Pi0.5 SFT.

Provides:
  1. ``MultiSourceLeRobotV3Dataset``: Wraps multiple immutable LeRobot v3.0 roots
     (e.g. ``0.65 L0_v2 + 0.35 DAgger``), resolving ``task_index -> prompt`` independently
     via each dataset's own ``meta/tasks.parquet`` BEFORE OpenPI repack/tokenization,
     clamping tail steps ``actions[valid_k:] = actions[valid_k - 1]``, emitting
     ``action_loss_mask`` ``(H,)``, and rejecting ``frame_source == 4`` (``INJECTED_MISTAKE``).
  2. ``MaskPreservingTransformedDataset``: Preserves ``action_loss_mask`` & ``action_valid_steps``
     across ``openpi.training.data_loader.transform_dataset`` without re-decoding video frames.
  3. ``RLinfWeightedMixtureSampler``: Deterministic rank-sharded weighted sampler for 8xH100 FSDP
     with ``set_start_batch`` O(1) index fast-forwarding for mid-epoch checkpoint resume.
  4. ``compute_masked_pi0_sft_loss``: ``action_valid_steps`` / ``action_loss_mask`` SFT loss
     reduction for ``rlinf/models/embodiment/openpi/pi0.py`` (bit-identical to ``.mean()`` when all
     horizon steps are valid).
  5. ``compute_rlinf_mixture_norm_stats``: CLI & API computing weighted 5000-bin OpenPI
     ``RunningStats`` ``norm_stats.json`` across ``dataset_dirs`` + ``dataset_weights`` for fresh
     ``pi05_base`` co-training, plus unified ``prompts.json`` export.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import shutil
import tempfile
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

JOINT_DIM: int = 16
DEFAULT_HORIZON: int = 60
DELTA_MASK: np.ndarray = np.array(
    [True] * 7 + [False] + [True] * 7 + [False], dtype=bool
)
JOINT_ARM_DIMS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
JOINT_GRIPPER_DIMS: tuple[int, ...] = (7, 15)

CONTROL_SOURCE_SCRIPTED_EXPERT: int = 0
CONTROL_SOURCE_POLICY: int = 1
CONTROL_SOURCE_RULE_TAKEOVER: int = 2
CONTROL_SOURCE_HIL_TAKEOVER: int = 3
CONTROL_SOURCE_INJECTED_MISTAKE: int = 4
EXPERT_SOURCES: tuple[int, ...] = (0, 2, 3)

WEIGHTED_FRAME_INDICES_RELPATH: Path = Path("meta") / "weighted_frame_indices.npy"


def _resolve_use_weighted_frame_indices(
    use_weighted_frame_indices: bool | None,
    dataset_root: Path,
) -> bool:
    """Resolve whether ``<dataset_root>/meta/weighted_frame_indices.npy`` should be loaded.

    When ``use_weighted_frame_indices`` is ``None``, checks
    ``os.environ.get("TIANJI_USE_WEIGHTED_INDICES", "auto")``:
      * ``"0" | "false" | "no" | "off"`` -> disabled (``False``)
      * ``"1" | "true" | "yes" | "on"`` -> require/enable (``True``)
      * ``"auto"`` (default) -> enable automatically iff ``meta/weighted_frame_indices.npy`` exists
    """
    w_path = dataset_root / WEIGHTED_FRAME_INDICES_RELPATH
    if use_weighted_frame_indices is not None:
        enabled = bool(use_weighted_frame_indices)
        if enabled and not w_path.is_file():
            raise FileNotFoundError(
                f"use_weighted_frame_indices=True requires {w_path}, which does not exist"
            )
        return enabled

    env_val = os.environ.get("TIANJI_USE_WEIGHTED_INDICES", "auto").strip().lower()
    if env_val in ("0", "false", "no", "off"):
        return False
    if env_val in ("1", "true", "yes", "on"):
        if not w_path.is_file():
            raise FileNotFoundError(
                f"TIANJI_USE_WEIGHTED_INDICES={env_val!r} requires {w_path}, which does not exist"
            )
        return True
    if env_val in ("", "auto"):
        return w_path.is_file()
    raise ValueError(
        f"Invalid TIANJI_USE_WEIGHTED_INDICES={env_val!r}; "
        "expected 'auto', '1'/'true'/'yes'/'on', or '0'/'false'/'no'/'off'"
    )


def _resolve_video_decoder_cache_size(default: int = 64, minimum: int = 12) -> int:
    """Resolve per-worker video decoder LRU limit from ``TIANJI_VIDEO_DECODER_CACHE_SIZE``.

    On Johor H100 nodes (6 workers/GPU x 8 GPUs = 48 workers/node with 1.8 TiB RAM), setting
    ``TIANJI_VIDEO_DECODER_CACHE_SIZE=256..3600`` avoids ``/vePFS`` MP4 re-open thrashing.
    """
    raw = os.environ.get("TIANJI_VIDEO_DECODER_CACHE_SIZE", "").strip()
    if not raw:
        return max(minimum, int(default))
    return max(minimum, int(raw))


def _resolve_video_decoder_trim_every(default: int = 64) -> int:
    """Resolve eviction interval for ``gc.collect() + libc.malloc_trim(0)`` (0 disables)."""
    raw = os.environ.get("TIANJI_VIDEO_DECODER_TRIM_EVERY", "").strip()
    if not raw:
        return max(0, int(default))
    return max(0, int(raw))


_LIBC_HANDLE: Any = None
_LIBC_LOAD_FAILED: bool = False


def _trim_glibc_heap() -> bool:
    """Reclaim native FFmpeg/TorchCodec/PyAV arena memory via ``gc.collect()`` + ``malloc_trim(0)``.

    Safe no-op on non-glibc platforms (macOS, musl, Windows).
    """
    global _LIBC_HANDLE, _LIBC_LOAD_FAILED
    gc.collect()
    if _LIBC_LOAD_FAILED:
        return False
    try:
        if _LIBC_HANDLE is None:
            _LIBC_HANDLE = ctypes.CDLL("libc.so.6")
        _LIBC_HANDLE.malloc_trim(0)
        return True
    except Exception:
        _LIBC_LOAD_FAILED = True
        return False


class _DecoderLRUCache:
    """Per-process bounded LRU cache for video decoders with throttled glibc ``malloc_trim(0)``."""

    def __init__(
        self,
        maxsize: int,
        *,
        trim_every: int | None = None,
        close_fn: Callable[[Any], None] | None = None,
    ):
        self.maxsize: int = max(1, int(maxsize))
        self.trim_every: int = (
            _resolve_video_decoder_trim_every(default=64)
            if trim_every is None
            else max(0, int(trim_every))
        )
        self._close_fn = close_fn
        self._pid: int = -1
        self._cache: OrderedDict[Any, Any] = OrderedDict()
        self.evictions: int = 0
        self.trims: int = 0

    def _ensure_pid(self) -> None:
        pid = os.getpid()
        if self._pid != pid:
            self._cache.clear()
            self._pid = pid
            self.evictions = 0
            self.trims = 0

    def get_or_open(self, key: Any, factory: Callable[[], Any]) -> Any:
        self._ensure_pid()
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        entry = factory()
        self._cache[key] = entry
        while len(self._cache) > self.maxsize:
            _, evicted = self._cache.popitem(last=False)
            if self._close_fn is not None:
                try:
                    self._close_fn(evicted)
                except Exception:
                    pass
            del evicted
            self.evictions += 1
            if self.trim_every > 0 and self.evictions % self.trim_every == 0:
                _trim_glibc_heap()
                self.trims += 1
        return entry

    def clear(self) -> None:
        if self._close_fn is not None:
            for entry in self._cache.values():
                try:
                    self._close_fn(entry)
                except Exception:
                    pass
        self._cache.clear()

    def __len__(self) -> int:
        self._ensure_pid()
        return len(self._cache)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "maxsize": self.maxsize,
            "trim_every": self.trim_every,
            "_close_fn": self._close_fn,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.maxsize = int(state["maxsize"])
        self.trim_every = int(state["trim_every"])
        self._close_fn = state.get("_close_fn")
        self._pid = -1
        self._cache = OrderedDict()
        self.evictions = 0
        self.trims = 0


_TORCHCODEC_DECODER_CACHE: _DecoderLRUCache | None = None


def _get_torchcodec_decoder_cache() -> _DecoderLRUCache:
    global _TORCHCODEC_DECODER_CACHE
    if _TORCHCODEC_DECODER_CACHE is None:
        _TORCHCODEC_DECODER_CACHE = _DecoderLRUCache(
            maxsize=_resolve_video_decoder_cache_size(default=640, minimum=12),
            trim_every=_resolve_video_decoder_trim_every(default=64),
        )
    return _TORCHCODEC_DECODER_CACHE


def _get_torchcodec_decoder(mp4_path: Path) -> Any:
    from torchcodec.decoders import VideoDecoder

    seek_mode = os.environ.get("TIANJI_VIDEO_SEEK_MODE", "approximate")
    cache = _get_torchcodec_decoder_cache()
    return cache.get_or_open(
        mp4_path,
        lambda: VideoDecoder(
            str(mp4_path),
            device="cpu",
            num_ffmpeg_threads=1,
            seek_mode=seek_mode,
        ),
    )


def _close_av_container(container: Any) -> None:
    container.close()


class _ArrowListColumnAccessor:
    """Zero-copy per-chunk NumPy accessor over an Arrow ``ChunkedArray`` of list/fixed-size-list rows.

    Eliminates per-item ``pa.Table.slice`` + ``pc.list_flatten`` overhead while staying backed
    by the OS-shared Arrow memory map (no private per-worker dense copy).
    """

    def __init__(self, chunked_array: pa.ChunkedArray):
        self._chunk_ends: list[int] = []
        # Each tuple: (kind, chunk_start, vals_or_chunk, offsets_or_none, fixed_width, base_elem)
        # kind: 0 = FixedSizeListArray, 1 = ListArray/LargeListArray, 2 = generic fallback
        self._chunks: list[tuple[int, int, Any, np.ndarray | None, int, int]] = []
        cursor = 0
        for chunk in chunked_array.chunks:
            n = len(chunk)
            if n == 0:
                continue
            ctype = chunk.type
            if pa.types.is_fixed_size_list(ctype):
                w = int(ctype.list_size)
                vals = chunk.values.to_numpy(zero_copy_only=False)
                base_elem = int(chunk.offset) * w
                self._chunks.append((0, cursor, vals, None, w, base_elem))
            elif pa.types.is_list(ctype) or pa.types.is_large_list(ctype):
                offs = chunk.offsets.to_numpy(zero_copy_only=False)
                vals = chunk.values.to_numpy(zero_copy_only=False)
                self._chunks.append((1, cursor, vals, offs, 0, 0))
            else:
                self._chunks.append((2, cursor, chunk, None, 0, 0))
            cursor += n
            self._chunk_ends.append(cursor)
        self._total_len = cursor

    def read_row_float32(self, row_idx: int) -> np.ndarray:
        ci = bisect_right(self._chunk_ends, row_idx)
        kind, c_start, vals, offs, w, base_elem = self._chunks[ci]
        loc = row_idx - c_start
        if kind == 0:
            s = base_elem + loc * w
            return np.asarray(vals[s : s + w], dtype=np.float32).copy()
        if kind == 1:
            assert offs is not None
            return np.asarray(vals[int(offs[loc]) : int(offs[loc + 1])], dtype=np.float32).copy()
        return np.asarray(vals[loc].values.to_numpy(), dtype=np.float32).copy()

    def read_slice_flat_float32(self, start_idx: int, end_idx: int) -> np.ndarray:
        if end_idx <= start_idx:
            return np.empty((0,), dtype=np.float32)
        ci = bisect_right(self._chunk_ends, start_idx)
        c_end = self._chunk_ends[ci]
        # Fast path (~99.99% of calls): entire [start_idx, end_idx) resides inside one Arrow chunk
        if end_idx <= c_end:
            kind, c_start, vals, offs, w, base_elem = self._chunks[ci]
            loc0 = start_idx - c_start
            loc1 = end_idx - c_start
            if kind == 0:
                s0 = base_elem + loc0 * w
                s1 = base_elem + loc1 * w
                return np.asarray(vals[s0:s1], dtype=np.float32).copy()
            if kind == 1:
                assert offs is not None
                return np.asarray(vals[int(offs[loc0]) : int(offs[loc1])], dtype=np.float32).copy()
            return np.asarray(
                pc.list_flatten(vals.slice(loc0, loc1 - loc0)).to_numpy(), dtype=np.float32
            ).copy()

        # Rare cross-chunk horizon boundary
        parts: list[np.ndarray] = []
        pos = start_idx
        while pos < end_idx:
            ci = bisect_right(self._chunk_ends, pos)
            c_end = self._chunk_ends[ci]
            seg_end = min(end_idx, c_end)
            kind, c_start, vals, offs, w, base_elem = self._chunks[ci]
            loc0 = pos - c_start
            loc1 = seg_end - c_start
            if kind == 0:
                s0 = base_elem + loc0 * w
                s1 = base_elem + loc1 * w
                parts.append(np.asarray(vals[s0:s1], dtype=np.float32))
            elif kind == 1:
                assert offs is not None
                parts.append(np.asarray(vals[int(offs[loc0]) : int(offs[loc1])], dtype=np.float32))
            else:
                parts.append(
                    np.asarray(
                        pc.list_flatten(vals.slice(loc0, loc1 - loc0)).to_numpy(), dtype=np.float32
                    )
                )
            pos = seg_end
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


SMALL_ROOTFS_THRESHOLD_BYTES: int = 100 * (1 << 30)  # 100 GiB (H100 /dev/vdb overlay is ~59 GiB)
MIN_SHM_FREE_BYTES: int = 16 * (1 << 30)  # 16 GiB minimum free /dev/shm to host caches


def _existing_ancestor(path: str | Path) -> Path:
    cur = Path(path).expanduser()
    if not cur.is_absolute():
        cur = (Path.cwd() / cur).resolve()
    while cur != cur.parent:
        try:
            if cur.exists():
                break
        except OSError:
            pass
        cur = cur.parent
    return cur


def _is_small_overlay_filesystem(
    path: str | Path,
    *,
    threshold_bytes: int = SMALL_ROOTFS_THRESHOLD_BYTES,
) -> bool:
    """Return True when ``path`` resides on a small (<100 GiB) container root overlay such as 59 GiB ``/dev/vdb``."""
    try:
        probe = _existing_ancestor(path)
        if str(probe).startswith(("/dev/shm", "/vePFS")):
            return False
        usage = shutil.disk_usage(probe)
        return int(usage.total) < int(threshold_bytes)
    except OSError:
        return False


def _usable_shm_root(min_free_bytes: int = MIN_SHM_FREE_BYTES) -> Path | None:
    shm = Path("/dev/shm")
    try:
        if shm.is_dir() and os.access(shm, os.W_OK):
            if int(shutil.disk_usage(shm).free) >= int(min_free_bytes):
                return shm
    except OSError:
        pass
    return None


def ensure_off_small_rootfs_env(shm_namespace: str = "gary_h100") -> dict[str, str]:
    """Redirect mutable cache/temp env vars off small (<100 GiB) container root disks onto ``/dev/shm`` / ``/vePFS``.

    Safe no-op on standard workstations whose ``/`` exceeds 100 GiB or when ``/dev/shm`` lacks space.
    """
    applied: dict[str, str] = {}
    if not _is_small_overlay_filesystem("/"):
        return applied
    shm = _usable_shm_root()
    if shm is None:
        return applied

    shm_base = shm / shm_namespace
    vepfs_cache = Path("/vePFS/gary/.cache") if Path("/vePFS/gary").is_dir() else None

    persistent_defaults = {
        "OPENPI_DATA_HOME": str(vepfs_cache / "openpi") if vepfs_cache else str(shm_base / "openpi"),
        "HF_HOME": str(vepfs_cache / "huggingface") if vepfs_cache else str(shm_base / "huggingface"),
        "PIP_CACHE_DIR": str(vepfs_cache / "pip") if vepfs_cache else str(shm_base / "pip"),
    }
    for key, target in persistent_defaults.items():
        cur = os.environ.get(key, "").strip()
        if not cur or _is_small_overlay_filesystem(cur):
            Path(target).mkdir(parents=True, exist_ok=True)
            os.environ[key] = target
            applied[key] = target

    shm_defaults = {
        "TMPDIR": str(shm_base / "tmp"),
        "XDG_CACHE_HOME": str(shm_base / "xdg_cache"),
        "HF_DATASETS_CACHE": str(shm_base / "hf_datasets"),
        "RLINF_HF_PARQUET_CACHE_DIR": str(shm_base / "hf_datasets"),
        "TORCH_HOME": str(shm_base / "torch"),
        "TRITON_CACHE_DIR": str(shm_base / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(shm_base / "inductor"),
        "JAX_COMPILATION_CACHE_DIR": str(shm_base / "jax_cache"),
        "WANDB_DIR": str(shm_base / "wandb"),
        "WANDB_CACHE_DIR": str(shm_base / "wandb_cache"),
        "RAY_TEMP_DIR": str(shm_base / "ray"),
        "RAY_SPILL_DIR": str(shm_base / "ray_spill"),
    }
    for key, target in shm_defaults.items():
        cur = os.environ.get(key, "").strip()
        if not cur or _is_small_overlay_filesystem(cur):
            Path(target).mkdir(parents=True, exist_ok=True)
            os.environ[key] = target
            applied[key] = target

    if "TMPDIR" in applied:
        try:
            os.chmod(applied["TMPDIR"], 0o700)
        except OSError:
            pass
        tempfile.tempdir = None
    return applied


def _resolve_node_local_hf_cache_dir() -> str | None:
    """Keep Arrow memory-mapped parquet caches on node-local RAM (/dev/shm) rather than /vePFS or 59 GiB /dev/vdb."""
    shm = _usable_shm_root()
    for var_name in ("RLINF_HF_PARQUET_CACHE_DIR", "HF_DATASETS_CACHE"):
        cand = os.environ.get(var_name, "").strip()
        if not cand or cand.startswith("/vePFS"):
            continue
        if shm is not None and _is_small_overlay_filesystem(cand):
            # Refuse to write 15-30 GiB Arrow caches onto a 59 GiB container root overlay (/root/.cache or /tmp).
            continue
        try:
            Path(cand).mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    if shm is not None:
        preferred = shm / "gary_h100" / "hf_datasets"
        if (shm / "gary_h100").is_dir():
            preferred.mkdir(parents=True, exist_ok=True)
            return str(preferred)
        uid = os.getuid() if hasattr(os, "getuid") else 0
        local_dir = shm / f"rlinf_hf_parquet_uid{uid}"
        local_dir.mkdir(parents=True, exist_ok=True)
        return str(local_dir)
    return None


def _read_tasks_map(tasks_parquet_path: Path) -> dict[int, str]:
    """Read ``task_index -> prompt`` supporting both column and index layouts in ``tasks.parquet``."""
    tbl = pq.read_table(tasks_parquet_path)
    names = list(tbl.column_names)
    if "task_index" in names:
        txt_col = None
        for cand in ("task", "__index_level_0__"):
            if cand in names:
                txt_col = cand
                break
        if txt_col is None:
            others = [c for c in names if c != "task_index"]
            if len(others) == 1:
                txt_col = others[0]
        if txt_col is not None:
            return {
                int(ti): str(txt)
                for ti, txt in zip(
                    tbl["task_index"].to_pylist(), tbl[txt_col].to_pylist()
                )
            }
    raise ValueError(
        f"Unrecognized tasks.parquet schema under {tasks_parquet_path}: {names}"
    )


class _ArrowRowsFallback:
    """Pure-PyArrow fallback matching ``datasets.Dataset.with_format('arrow')`` slice & ``.data`` API."""

    def __init__(self, table: pa.Table):
        self.data = table

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, s: slice) -> pa.Table:
        start, stop, _ = s.indices(len(self.data))
        return self.data.slice(start, max(0, stop - start))


class OpenPiRunningStats:
    """Exact replica of ``openpi.shared.normalize.RunningStats`` (5000-bin quantile histogram)."""

    def __init__(self, num_quantile_bins: int = 5000):
        self._count = 0
        self._mean: np.ndarray | None = None
        self._mean_of_squares: np.ndarray | None = None
        self._min: np.ndarray | None = None
        self._max: np.ndarray | None = None
        self._histograms: list[np.ndarray] | None = None
        self._bin_edges: list[np.ndarray] | None = None
        self._num_quantile_bins = int(num_quantile_bins)

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64).reshape(-1, batch.shape[-1])
        n, d = batch.shape
        if n == 0:
            return
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [
                np.zeros(self._num_quantile_bins, dtype=np.float64) for _ in range(d)
            ]
            self._bin_edges = [
                np.linspace(
                    self._min[i] - 1e-10,
                    self._max[i] + 1e-10,
                    self._num_quantile_bins + 1,
                )
                for i in range(d)
            ]
        else:
            assert self._max is not None and self._min is not None
            assert self._histograms is not None and self._bin_edges is not None
            new_max, new_min = np.max(batch, axis=0), np.min(batch, axis=0)
            changed = bool(np.any(new_max > self._max) or np.any(new_min < self._min))
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)
            if changed:
                for i in range(len(self._histograms)):
                    new_edges = np.linspace(
                        self._min[i], self._max[i], self._num_quantile_bins + 1
                    )
                    self._histograms[i], _ = np.histogram(
                        self._bin_edges[i][:-1],
                        bins=new_edges,
                        weights=self._histograms[i],
                    )
                    self._bin_edges[i] = new_edges
        assert self._mean is not None and self._mean_of_squares is not None
        assert self._histograms is not None and self._bin_edges is not None
        self._count += n
        self._mean += (np.mean(batch, axis=0) - self._mean) * (n / self._count)
        self._mean_of_squares += (np.mean(batch**2, axis=0) - self._mean_of_squares) * (
            n / self._count
        )
        for i in range(d):
            h, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += h

    def stats(self) -> dict[str, list[float]]:
        if self._count == 0 or self._mean is None or self._mean_of_squares is None:
            raise ValueError("Cannot finalize OpenPiRunningStats on empty stream")
        assert self._histograms is not None and self._bin_edges is not None
        std = np.sqrt(np.maximum(0.0, self._mean_of_squares - self._mean**2))
        qs: list[list[float]] = []
        for q in (0.01, 0.99):
            qs.append(
                [
                    float(
                        e[
                            min(
                                int(np.searchsorted(np.cumsum(h), q * self._count)),
                                len(e) - 1,
                            )
                        ]
                    )
                    for h, e in zip(self._histograms, self._bin_edges)
                ]
            )
        return {
            "mean": self._mean.tolist(),
            "std": std.tolist(),
            "q01": qs[0],
            "q99": qs[1],
        }


def _merge_weighted_stats(
    stats_list: Sequence[OpenPiRunningStats],
    weights: np.ndarray,
    *,
    num_quantile_bins: int = 5000,
) -> dict[str, list[float]]:
    if len(stats_list) == 1:
        return stats_list[0].stats()
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    dim = len(stats_list[0]._mean)  # type: ignore[arg-type]
    mean_mix = np.zeros(dim, dtype=np.float64)
    sq_mix = np.zeros(dim, dtype=np.float64)
    min_all = np.full(dim, np.inf, dtype=np.float64)
    max_all = np.full(dim, -np.inf, dtype=np.float64)

    for rs, wk in zip(stats_list, w.tolist()):
        assert rs._mean is not None and rs._mean_of_squares is not None
        assert rs._min is not None and rs._max is not None
        mean_mix += wk * rs._mean
        sq_mix += wk * rs._mean_of_squares
        min_all = np.minimum(min_all, rs._min)
        max_all = np.maximum(max_all, rs._max)

    std_mix = np.sqrt(np.maximum(0.0, sq_mix - mean_mix**2))
    q01_out: list[float] = []
    q99_out: list[float] = []
    for d in range(dim):
        lo, hi = float(min_all[d]), float(max_all[d])
        if hi <= lo:
            lo -= 1e-10
            hi += 1e-10
        edges = np.linspace(lo, hi, int(num_quantile_bins) + 1)
        cdf_mix = np.zeros(len(edges), dtype=np.float64)
        for rs, wk in zip(stats_list, w.tolist()):
            assert rs._histograms is not None and rs._bin_edges is not None
            cdf_k = np.concatenate(
                [[0.0], np.cumsum(rs._histograms[d]) / float(max(1, rs._count))]
            )
            cdf_mix += wk * np.interp(
                edges, rs._bin_edges[d], cdf_k, left=0.0, right=1.0
            )
        cum = cdf_mix[1:]
        q01_out.append(
            float(edges[min(int(np.searchsorted(cum, 0.01)), len(edges) - 1)])
        )
        q99_out.append(
            float(edges[min(int(np.searchsorted(cum, 0.99)), len(edges) - 1)])
        )
    return {
        "mean": mean_mix.tolist(),
        "std": std_mix.tolist(),
        "q01": q01_out,
        "q99": q99_out,
    }


def compute_rlinf_mixture_norm_stats(
    dataset_dirs: Sequence[str | Path],
    dataset_weights: Sequence[float],
    out_path: str | Path,
    *,
    prompts_out_path: str | Path | None = None,
    horizon: int = DEFAULT_HORIZON,
    num_quantile_bins: int = 5000,
    use_weighted_frame_indices: bool = False,
    anchor_gripper_quantiles: bool = False,
    require_expert_only_flags: Sequence[bool] | None = None,
    reject_mistake_source: bool = True,
) -> dict[str, Any]:
    """Compute unified weighted ``norm_stats.json`` (and optional ``prompts.json``) for RLinf SFT."""
    if len(dataset_dirs) == 0 or len(dataset_dirs) != len(dataset_weights):
        raise ValueError(
            "dataset_dirs and dataset_weights must be non-empty and equal length"
        )
    w = np.asarray(dataset_weights, dtype=np.float64)
    if np.any(w <= 0) or not np.all(np.isfinite(w)):
        raise ValueError(f"Invalid dataset_weights: {dataset_weights}")
    w_norm = w / float(np.sum(w))
    exp_flags = (
        [bool(x) for x in require_expert_only_flags]
        if require_expert_only_flags is not None
        else [False] * len(dataset_dirs)
    )
    if len(exp_flags) != len(dataset_dirs):
        raise ValueError(
            f"require_expert_only_flags length {len(exp_flags)} != dataset_dirs length {len(dataset_dirs)}"
        )

    state_rs: list[OpenPiRunningStats] = []
    act_rs: list[OpenPiRunningStats] = []
    per_ds_prompts: list[list[str]] = []
    prompt_modes: list[str] = []
    schemes: list[str] = []

    for root_in, req_expert in zip(dataset_dirs, exp_flags, strict=True):
        root = Path(root_in).expanduser().resolve()
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
        if info.get("prompt_mode"):
            prompt_modes.append(str(info["prompt_mode"]))
        if info.get("subtask_scheme"):
            schemes.append(str(info["subtask_scheme"]))

        tmap = _read_tasks_map(root / "meta" / "tasks.parquet")
        per_ds_prompts.append(
            [txt for _, txt in sorted(tmap.items(), key=lambda x: x[0])]
        )

        features = info.get("features", {})
        state_key = "observation.state" if "observation.state" in features else "state"
        action_key = "action" if "action" in features else "actions"

        w_counts: np.ndarray | None = None
        w_path = root / WEIGHTED_FRAME_INDICES_RELPATH
        if use_weighted_frame_indices and w_path.is_file():
            w_idx = np.asarray(np.load(w_path), dtype=np.int64).reshape(-1)
            total_expected = int(info.get("total_frames", 0))
            if len(w_idx) == 0 or int(w_idx.min()) < 0:
                raise ValueError(f"Invalid weighted_frame_indices.npy under {w_path}")
            if total_expected > 0 and int(w_idx.max()) >= total_expected:
                raise ValueError(
                    f"Out-of-bounds index {int(w_idx.max())} in {w_path} (total_frames={total_expected})"
                )
            w_counts = np.bincount(w_idx, minlength=max(total_expected, int(w_idx.max()) + 1))

        rs_s = OpenPiRunningStats(num_quantile_bins=num_quantile_bins)
        rs_a = OpenPiRunningStats(num_quantile_bins=num_quantile_bins)
        pq_files = sorted((root / "data").glob("*/*.parquet"))
        row_cursor = 0
        for pq_f in pq_files:
            with pa.memory_map(str(pq_f), "r") as mm:
                pf = pq.ParquetFile(mm)
                avail = set(pf.schema_arrow.names)
                has_valid = "action_valid_steps" in avail
                has_fsrc = "frame_source" in avail
                cols = [state_key, action_key]
                if has_valid:
                    cols.append("action_valid_steps")
                if has_fsrc:
                    cols.append("frame_source")
                for batch in pf.iter_batches(batch_size=50_000, columns=cols):
                    cmap = {c: batch.column(i) for i, c in enumerate(cols)}
                    nb = len(batch)
                    if nb == 0:
                        continue
                    batch_start = row_cursor
                    row_cursor += nb

                    keep_m = np.ones(nb, dtype=bool)
                    if has_fsrc:
                        fsrc = (
                            cmap["frame_source"]
                            .to_numpy(zero_copy_only=False)
                            .astype(np.int64)
                        )
                        if bool(np.any(fsrc == CONTROL_SOURCE_INJECTED_MISTAKE)):
                            if reject_mistake_source:
                                raise ValueError(
                                    f"Mistake frame_source==4 detected in {pq_f}!"
                                )
                            keep_m &= fsrc != CONTROL_SOURCE_INJECTED_MISTAKE
                        if req_expert:
                            keep_m &= np.isin(fsrc, EXPERT_SOURCES)

                    if w_counts is not None:
                        end_c = min(batch_start + nb, len(w_counts))
                        mult = np.zeros(nb, dtype=np.int64)
                        if end_c > batch_start:
                            mult[: end_c - batch_start] = w_counts[batch_start:end_c]
                        mult[~keep_m] = 0
                        if not bool(np.any(mult > 0)):
                            continue
                    elif not bool(np.any(keep_m)):
                        continue
                    else:
                        mult = None

                    st = np.asarray(
                        pc.list_flatten(cmap[state_key]).to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    ).reshape(nb, JOINT_DIM)
                    flat_act = np.asarray(
                        pc.list_flatten(cmap[action_key]).to_numpy(
                            zero_copy_only=False
                        ),
                        dtype=np.float32,
                    )
                    if flat_act.size == nb * horizon * JOINT_DIM:
                        ac = flat_act.reshape(nb, horizon, JOINT_DIM).copy()
                        vk_arr: np.ndarray | None = None
                        if has_valid:
                            vk_arr = np.clip(
                                cmap["action_valid_steps"]
                                .to_numpy(zero_copy_only=False)
                                .astype(np.int64),
                                1,
                                horizon,
                            )
                        if mult is not None:
                            st = np.repeat(st, mult, axis=0)
                            ac = np.repeat(ac, mult, axis=0)
                            if vk_arr is not None:
                                vk_arr = np.repeat(vk_arr, mult, axis=0)
                        elif not bool(np.all(keep_m)):
                            st = st[keep_m]
                            ac = ac[keep_m]
                            if vk_arr is not None:
                                vk_arr = vk_arr[keep_m]
                        ac[..., DELTA_MASK] -= st[:, None, DELTA_MASK]
                        rs_s.update(st)
                        if vk_arr is not None and bool(np.any(vk_arr < horizon)):
                            mask = (
                                np.arange(horizon, dtype=np.int64)[None, :]
                                < vk_arr[:, None]
                            )
                            rs_a.update(ac[mask])
                        else:
                            rs_a.update(ac.reshape(-1, JOINT_DIM))
                    else:
                        ac_step = flat_act.reshape(nb, JOINT_DIM).copy()
                        if mult is not None:
                            st = np.repeat(st, mult, axis=0)
                            ac_step = np.repeat(ac_step, mult, axis=0)
                        elif not bool(np.all(keep_m)):
                            st = st[keep_m]
                            ac_step = ac_step[keep_m]
                        ac_step[:, DELTA_MASK] -= st[:, DELTA_MASK]
                        rs_s.update(st)
                        rs_a.update(ac_step)
        if rs_s._count == 0 or rs_a._count == 0:
            raise ValueError(
                f"No valid frames retained for norm_stats under {root} "
                f"(require_expert_only={req_expert}, use_weighted_frame_indices={use_weighted_frame_indices})"
            )
        state_rs.append(rs_s)
        act_rs.append(rs_a)

    payload = {
        "norm_stats": {
            "state": _merge_weighted_stats(
                state_rs, w_norm, num_quantile_bins=num_quantile_bins
            ),
            "actions": _merge_weighted_stats(
                act_rs, w_norm, num_quantile_bins=num_quantile_bins
            ),
        }
    }
    if anchor_gripper_quantiles:
        for sec in ("state", "actions"):
            q01_list = payload["norm_stats"][sec]["q01"]
            q99_list = payload["norm_stats"][sec]["q99"]
            for gd in JOINT_GRIPPER_DIMS:
                if gd < len(q01_list) and gd < len(q99_list):
                    q01_list[gd] = 0.0
                    q99_list[gd] = 1.0

    dst = Path(out_path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dst)

    if prompts_out_path is not None:
        merged_prompts: list[str] = []
        seen: set[str] = set()
        for plist in sorted(per_ds_prompts, key=len, reverse=True):
            for p in plist:
                if p not in seen:
                    seen.add(p)
                    merged_prompts.append(p)
        p_doc: dict[str, Any] = {
            "prompt_mode": "subtask"
            if ("subtask" in prompt_modes or len(merged_prompts) > 4)
            else "global",
            "prompts": merged_prompts,
            "task_index": {p: i for i, p in enumerate(merged_prompts)},
        }
        if schemes:
            p_doc["subtask_scheme"] = schemes[0]
        p_dst = Path(prompts_out_path).expanduser()
        p_dst.parent.mkdir(parents=True, exist_ok=True)
        p_dst.write_text(
            json.dumps(p_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return payload


def build_tianji_16d_action_dim_weights(
    *,
    gripper_loss_weight: float = 1.0,
    action_span_weight_power: float = 0.0,
    norm_stats_path: str | Path | None = None,
    action_env_dim: int = JOINT_DIM,
) -> torch.Tensor | None:
    """Build normalized 16D SFT action dimension weights (mean == 1.0).

    Returns ``None`` when ``gripper_loss_weight == 1.0`` and
    ``action_span_weight_power == 0.0`` (zero-overhead legacy path).
    """
    grip_w = float(gripper_loss_weight)
    span_p = float(action_span_weight_power)
    if grip_w == 1.0 and span_p == 0.0:
        return None

    env_dim = int(action_env_dim)
    if env_dim <= 0:
        raise ValueError(f"action_env_dim must be > 0, got {action_env_dim!r}")
    if grip_w < 0.0 or not np.isfinite(grip_w):
        raise ValueError(
            f"gripper_loss_weight must be finite and >= 0, got {gripper_loss_weight!r}"
        )
    if span_p < 0.0 or not np.isfinite(span_p):
        raise ValueError(
            f"action_span_weight_power must be finite and >= 0, got {action_span_weight_power!r}"
        )

    w = np.ones(env_dim, dtype=np.float64)
    joint_dims = [d for d in JOINT_ARM_DIMS if d < env_dim]

    if span_p > 0.0 and norm_stats_path is not None and len(joint_dims) > 0:
        ns_file = Path(norm_stats_path).expanduser()
        if ns_file.is_file():
            doc = json.loads(ns_file.read_text(encoding="utf-8"))
            act_stats = doc.get("norm_stats", doc).get("actions", {})
            q01 = act_stats.get("q01")
            q99 = act_stats.get("q99")
            if q01 is not None and q99 is not None:
                q01_arr = np.asarray(q01, dtype=np.float64)
                q99_arr = np.asarray(q99, dtype=np.float64)
                valid_j = [
                    d for d in joint_dims if d < len(q01_arr) and d < len(q99_arr)
                ]
                if valid_j:
                    span_d = np.maximum(q99_arr[valid_j] - q01_arr[valid_j], 1e-4)
                    rel_span = span_d / float(np.mean(span_d))
                    j_w = np.power(rel_span, span_p)
                    j_w = j_w / max(float(np.mean(j_w)), 1e-12)
                    w[valid_j] = j_w

    if env_dim >= 16:
        w[list(JOINT_GRIPPER_DIMS)] = grip_w

    w_mean = float(np.mean(w))
    if w_mean <= 0.0:
        raise ValueError("Action dimension weights sum to zero")
    w = (w / w_mean).astype(np.float32)
    return torch.from_numpy(w)


def compute_masked_pi0_sft_loss(
    per_elem_sq_error: torch.Tensor,
    *,
    action_valid_steps: torch.Tensor | None = None,
    action_loss_mask: torch.Tensor | None = None,
    action_env_dim: int | None = None,
    dim_weights: torch.Tensor | Sequence[float] | np.ndarray | None = None,
    horizon_decay_tau: float | None = None,
    time_weights: torch.Tensor | Sequence[float] | np.ndarray | None = None,
) -> torch.Tensor:
    """Drop-in masked & weighted Flow-Matching MSE reduction for ``rlinf/models/embodiment/openpi/pi0.py``.

    When optional weights are inactive and ``action_valid_steps`` / ``action_loss_mask``
    cover all horizon steps, returns ``err_f.mean()`` bit-identically.
    """
    err_f = per_elem_sq_error.float()
    if action_env_dim is not None and 0 < int(action_env_dim) < err_f.shape[-1]:
        err_f = err_f[:, :, : int(action_env_dim)]
    bsize, horizon, action_dim = err_f.shape

    tau_val = float(horizon_decay_tau) if horizon_decay_tau is not None else 0.0
    has_dim_w = dim_weights is not None
    has_time_w = (time_weights is not None) or (tau_val > 0.0)

    if not has_dim_w and not has_time_w:
        if action_loss_mask is not None:
            mask = (
                action_loss_mask.squeeze(-1)
                if action_loss_mask.ndim == 3
                else action_loss_mask
            )
            if mask.dtype == torch.bool and bool(mask.all()):
                return err_f.mean()
            mask_f = mask.to(device=err_f.device, dtype=torch.float32)
        elif action_valid_steps is not None:
            vk = action_valid_steps.to(device=err_f.device, dtype=torch.long).reshape(
                bsize
            )
            if bool((vk >= horizon).all()):
                return err_f.mean()
            grid = torch.arange(horizon, device=err_f.device, dtype=torch.long)[
                None, :
            ]
            mask_f = (grid < vk[:, None]).to(dtype=torch.float32)
        else:
            return err_f.mean()

        denom = mask_f.sum().clamp_min(1.0) * float(action_dim)
        return (err_f * mask_f[:, :, None]).sum() / denom

    if action_loss_mask is not None:
        mask = (
            action_loss_mask.squeeze(-1)
            if action_loss_mask.ndim == 3
            else action_loss_mask
        )
        mask_f = mask.to(device=err_f.device, dtype=torch.float32)
    elif action_valid_steps is not None:
        vk = action_valid_steps.to(device=err_f.device, dtype=torch.long).reshape(bsize)
        grid = torch.arange(horizon, device=err_f.device, dtype=torch.long)[None, :]
        mask_f = (grid < vk[:, None]).to(dtype=torch.float32)
    else:
        mask_f = torch.ones(
            (bsize, horizon), device=err_f.device, dtype=torch.float32
        )

    if has_dim_w:
        w_dim = (
            dim_weights.to(device=err_f.device, dtype=torch.float32).reshape(-1)
            if isinstance(dim_weights, torch.Tensor)
            else torch.as_tensor(
                dim_weights, device=err_f.device, dtype=torch.float32
            ).reshape(-1)
        )
        if w_dim.numel() != action_dim:
            raise ValueError(
                f"dim_weights length {w_dim.numel()} does not match action_dim {action_dim}"
            )
        w_dim = w_dim / w_dim.mean().clamp_min(1e-8)
        err_f = err_f * w_dim[None, None, :]

    if time_weights is not None:
        w_time = (
            time_weights.to(device=err_f.device, dtype=torch.float32).reshape(horizon)
            if isinstance(time_weights, torch.Tensor)
            else torch.as_tensor(
                time_weights, device=err_f.device, dtype=torch.float32
            ).reshape(horizon)
        )
        w_step = mask_f * w_time[None, :]
    elif tau_val > 0.0:
        w_time = torch.exp(
            -torch.arange(horizon, device=err_f.device, dtype=torch.float32) / tau_val
        )
        w_step = mask_f * w_time[None, :]
    else:
        w_step = mask_f

    denom = w_step.sum().clamp_min(1e-6) * float(action_dim)
    return (err_f * w_step[:, :, None]).sum() / denom


class _SingleV3ShardDataset(Dataset[dict[str, Any]]):
    """Single-root LeRobot v3.0 reader emitting ``TianjiRepackTransform``-compatible dict items."""

    def __init__(
        self,
        root: str | Path,
        *,
        horizon: int | None = None,
        require_expert_only: bool = False,
        reject_mistake_source: bool = True,
        max_task_index: int | None = None,
        use_weighted_frame_indices: bool | None = None,
        decode_videos: bool = True,
    ):
        self.root = Path(root).expanduser().resolve()
        self.require_expert_only = bool(require_expert_only)
        self.reject_mistake_source = bool(reject_mistake_source)
        self.decode_videos = bool(decode_videos)

        info = json.loads(
            (self.root / "meta" / "info.json").read_text(encoding="utf-8")
        )
        self.fps = float(info.get("fps", 30.0))
        self.horizon = int(
            horizon
            if horizon is not None
            else info.get("action_horizon", DEFAULT_HORIZON)
        )

        features = info["features"]
        if "observation.state" in features:
            self.state_key, self.action_key = "observation.state", "action"
            self.video_keys = (
                "observation.images.cam_high",
                "observation.images.cam_left_wrist",
                "observation.images.cam_right_wrist",
            )
        else:
            self.state_key, self.action_key = "state", "actions"
            self.video_keys = ("image", "extra_view_image-0", "extra_view_image-1")

        width = features[self.action_key]["shape"]
        if features[self.state_key]["shape"] != [JOINT_DIM] or width not in (
            [JOINT_DIM],
            [self.horizon * JOINT_DIM],
        ):
            raise ValueError(
                f"Tianji joint SFT expects {JOINT_DIM}-D state and {JOINT_DIM} or "
                f"{self.horizon * JOINT_DIM} action values; found {features[self.state_key].get('shape')} and {width}"
            )
        self.precomputed = width != [JOINT_DIM]
        self.video_path = str(
            info.get(
                "video_path",
                "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            )
        )
        data_tmpl = str(
            info.get(
                "data_path",
                "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            )
        )

        ep_cols = [
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        ]
        if self.decode_videos:
            for vk in self.video_keys:
                ep_cols.extend(
                    f"videos/{vk}/{field}"
                    for field in ("chunk_index", "file_index", "from_timestamp")
                )

        ep_meta_path = self.root / "meta" / "episodes"
        ep_schema_names = set(
            pq.read_schema(sorted(ep_meta_path.glob("*/*.parquet"))[0]).names
        )
        use_dataset_range = (
            "dataset_from_index" in ep_schema_names
            and "dataset_to_index" in ep_schema_names
        )
        if use_dataset_range:
            episodes_tbl = pq.read_table(
                ep_meta_path, columns=[c for c in ep_cols if c in ep_schema_names]
            )
            self.episodes = sorted(
                episodes_tbl.to_pylist(), key=lambda ep: int(ep["dataset_from_index"])
            )
        else:
            raw_ep_rows = sorted(
                (
                    row
                    for f in sorted(ep_meta_path.glob("*/*.parquet"))
                    for row in pq.read_table(f).to_pylist()
                ),
                key=lambda r: int(r["episode_index"]),
            )
            cur = 0
            self.episodes = []
            for r in raw_ep_rows:
                ln = int(r["length"])
                r_copy = dict(r)
                r_copy["dataset_from_index"] = cur
                r_copy["dataset_to_index"] = cur + ln
                cur += ln
                self.episodes.append(r_copy)

        self.ends = [int(ep["dataset_to_index"]) for ep in self.episodes]
        start = 0
        files: list[str] = []
        for ep in self.episodes:
            if (
                int(ep["dataset_from_index"]) != start
                or int(ep["dataset_to_index"]) <= start
            ):
                raise ValueError(
                    f"Invalid LeRobot v3 episode range at dataset index {start} in {self.root}"
                )
            start = int(ep["dataset_to_index"])
            rel_pq = data_tmpl.format(
                chunk_index=int(ep["data/chunk_index"]),
                file_index=int(ep["data/file_index"]),
            )
            files.append(str(self.root / rel_pq))

        self.tasks = _read_tasks_map(self.root / "meta" / "tasks.parquet")

        unique_files = list(dict.fromkeys(files))
        pq_schema = set(pq.read_schema(unique_files[0]).names)
        read_cols = [self.state_key, self.action_key, "task_index"]
        self.has_timestamp = "timestamp" in pq_schema
        self.has_frame_index = "frame_index" in pq_schema
        if self.has_timestamp:
            read_cols.append("timestamp")
        elif self.has_frame_index:
            read_cols.append("frame_index")
        self.has_valid_steps = "action_valid_steps" in pq_schema
        if self.has_valid_steps:
            read_cols.append("action_valid_steps")
        self.has_frame_source = "frame_source" in pq_schema
        if self.has_frame_source:
            read_cols.append("frame_source")

        try:
            from datasets import Dataset as HFDataset

            self.rows: Any = HFDataset.from_parquet(
                unique_files,
                columns=read_cols,
                cache_dir=_resolve_node_local_hf_cache_dir(),
            ).with_format("arrow")
        except ImportError:
            self.rows = _ArrowRowsFallback(
                pa.concat_tables(
                    [pq.read_table(f, columns=read_cols) for f in unique_files]
                )
            )
        total_expected = int(info.get("total_frames", start))
        if len(self.rows) != start or start != total_expected:
            raise ValueError(
                f"LeRobot episode ranges cover {start} frames; parquet has {len(self.rows)}, metadata has {total_expected}"
            )

        # Preload lightweight int16 valid_steps array for O(1) mask lookup without touching video decoders
        if self.has_valid_steps:
            raw_vk = np.asarray(
                self.rows.data.column("action_valid_steps").to_numpy(
                    zero_copy_only=False
                ),
                dtype=np.int64,
            )
            self._all_valid_steps: np.ndarray | None = np.clip(
                raw_vk, 1, self.horizon
            ).astype(np.int16)
        else:
            self._all_valid_steps = None

        keep_mask = np.ones(len(self.rows), dtype=bool)
        has_filter = False

        if self.has_frame_source:
            fsrc = np.asarray(
                self.rows.data.column("frame_source").to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            if bool(np.any(fsrc == CONTROL_SOURCE_INJECTED_MISTAKE)):
                if self.reject_mistake_source:
                    raise ValueError(
                        f"Contaminated frame_source==4 (INJECTED_MISTAKE) detected under {self.root}"
                    )
                keep_mask &= fsrc != CONTROL_SOURCE_INJECTED_MISTAKE
                has_filter = True
            if self.require_expert_only:
                exp_m = np.isin(fsrc, EXPERT_SOURCES)
                if not bool(np.all(exp_m)):
                    keep_mask &= exp_m
                    has_filter = True

        self.max_task_index = (
            int(max_task_index) if max_task_index is not None else None
        )
        if self.max_task_index is not None:
            task_col = np.asarray(
                self.rows.data.column("task_index").to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            t_m = task_col <= self.max_task_index
            keep_mask &= t_m
            has_filter = True

        self._valid_mask: np.ndarray | None = keep_mask if has_filter else None
        self.weighted_indices_path: Path = self.root / WEIGHTED_FRAME_INDICES_RELPATH
        self.using_weighted_frame_indices: bool = _resolve_use_weighted_frame_indices(
            use_weighted_frame_indices, self.root
        )
        if self.using_weighted_frame_indices and self.weighted_indices_path.is_file():
            raw_len = len(self.rows)
            w_idx = np.asarray(
                np.load(self.weighted_indices_path), dtype=np.int64
            ).reshape(-1)
            if len(w_idx) == 0:
                raise ValueError(
                    f"Empty weighted_frame_indices.npy under {self.weighted_indices_path}"
                )
            if int(w_idx.min()) < 0 or int(w_idx.max()) >= raw_len:
                raise ValueError(
                    f"Out-of-bounds raw frame index in {self.weighted_indices_path}: "
                    f"range [{int(w_idx.min())}, {int(w_idx.max())}] outside [0, {raw_len})"
                )
            if self._valid_mask is not None:
                w_idx = w_idx[self._valid_mask[w_idx]]
            if len(w_idx) == 0:
                raise ValueError(
                    f"0 valid frames retained in weighted_frame_indices.npy after filtering under {self.root}"
                )
            self._valid_indices: np.ndarray | None = np.ascontiguousarray(
                w_idx, dtype=np.int64
            )
        elif has_filter:
            valid_indices = np.flatnonzero(keep_mask)
            if len(valid_indices) == 0:
                raise ValueError(
                    f"0 valid frames retained after filtering under {self.root}"
                )
            self._valid_indices = valid_indices
        else:
            self._valid_indices = None

        self._mask_lut: np.ndarray = (
            np.arange(self.horizon, dtype=np.int64)[None, :]
            < np.arange(self.horizon + 1, dtype=np.int64)[:, None]
        )

        # Lazily bound per-PID zero-copy Arrow column views (omitted on pickle for spawned workers)
        self._view_pid: int = -1
        self._state_accessor: _ArrowListColumnAccessor | None = None
        self._action_accessor: _ArrowListColumnAccessor | None = None
        self._task_indices: np.ndarray | None = None
        self._timestamps: np.ndarray | None = None
        self._frame_indices: np.ndarray | None = None

        self._max_av_cache = _resolve_video_decoder_cache_size(default=64, minimum=12)
        self._av_cache = _DecoderLRUCache(
            maxsize=self._max_av_cache,
            trim_every=_resolve_video_decoder_trim_every(default=64),
            close_fn=_close_av_container,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_view_pid"] = -1
        state["_state_accessor"] = None
        state["_action_accessor"] = None
        state["_task_indices"] = None
        state["_timestamps"] = None
        state["_frame_indices"] = None
        return state

    def _ensure_fast_views(self) -> None:
        pid = os.getpid()
        if self._view_pid == pid and self._state_accessor is not None:
            return
        tbl = self.rows.data
        self._state_accessor = _ArrowListColumnAccessor(tbl.column(self.state_key))
        self._action_accessor = _ArrowListColumnAccessor(tbl.column(self.action_key))
        self._task_indices = np.asarray(
            tbl.column("task_index").to_numpy(zero_copy_only=False), dtype=np.int64
        )
        if self.has_timestamp:
            self._timestamps = np.asarray(
                tbl.column("timestamp").to_numpy(zero_copy_only=False), dtype=np.float64
            )
            self._frame_indices = None
        elif self.has_frame_index:
            self._timestamps = None
            self._frame_indices = np.asarray(
                tbl.column("frame_index").to_numpy(zero_copy_only=False), dtype=np.int64
            )
        else:
            self._timestamps = None
            self._frame_indices = None
        self._view_pid = pid

    def __len__(self) -> int:
        return (
            int(len(self._valid_indices))
            if self._valid_indices is not None
            else len(self.rows)
        )

    def get_valid_steps(self, index: int) -> int:
        n = len(self)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError(index)
        raw_index = (
            int(self._valid_indices[index])
            if self._valid_indices is not None
            else int(index)
        )
        if self._all_valid_steps is None:
            return self.horizon
        return int(self._all_valid_steps[raw_index])

    def _decode_frame(
        self, mp4_path: Path, from_ts: float, rel_ts: float
    ) -> np.ndarray:
        time_in_file = float(from_ts) + float(rel_ts)
        try:
            try:
                from rlinf.data.datasets.openpi import (
                    tianji_sft_data_loader as tianji_loader,
                )

                decoder_fn = tianji_loader._video_decoder
            except ImportError:
                decoder_fn = _get_torchcodec_decoder
            decoder = decoder_fn(mp4_path)
            frame_idx = round(time_in_file * decoder.metadata.average_fps)
            arr = decoder[frame_idx]
            return arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
        except ImportError:
            import av

            container = self._av_cache.get_or_open(
                mp4_path, lambda: av.open(str(mp4_path))
            )
            stream = container.streams.video[0]
            tb = (
                float(stream.time_base)
                if stream.time_base is not None
                else (1.0 / self.fps)
            )
            target_idx = max(0, int(round(time_in_file * self.fps)))
            seek_pts = max(
                0,
                int(max(0.0, time_in_file - 0.5 / self.fps) // max(tb, 1e-9)),
            )
            container.seek(seek_pts, backward=True, any_frame=False, stream=stream)
            last = None
            for frame in container.decode(stream):
                last = frame
                cur = (
                    int(round(float(frame.pts * stream.time_base) * self.fps))
                    if frame.pts is not None and stream.time_base is not None
                    else target_idx
                )
                if cur >= target_idx:
                    break
            if last is None:
                container.seek(0, backward=True, any_frame=False, stream=stream)
                for frame in container.decode(stream):
                    last = frame
                    break
            assert last is not None
            return last.to_ndarray(format="rgb24")

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._ensure_fast_views()
        assert self._state_accessor is not None
        assert self._action_accessor is not None
        assert self._task_indices is not None

        raw_index = (
            int(self._valid_indices[index])
            if self._valid_indices is not None
            else int(index)
        )
        ep = self.episodes[bisect_right(self.ends, raw_index)]

        if self.precomputed:
            end = raw_index + 1
        else:
            end = min(raw_index + self.horizon, int(ep["dataset_to_index"]))
            if self._valid_mask is not None:
                invalid_rel = np.flatnonzero(~self._valid_mask[raw_index:end])
                if len(invalid_rel) > 0:
                    end = max(raw_index + 1, raw_index + int(invalid_rel[0]))

        state = self._state_accessor.read_row_float32(raw_index)
        actions = self._action_accessor.read_slice_flat_float32(
            raw_index, end
        ).reshape(-1, JOINT_DIM)
        if len(actions) < self.horizon:
            actions = np.pad(
                actions, ((0, self.horizon - len(actions)), (0, 0)), mode="edge"
            )

        valid_k = (
            int(self._all_valid_steps[raw_index])
            if self._all_valid_steps is not None
            else self.horizon
        )
        if valid_k < self.horizon:
            actions[valid_k:] = actions[valid_k - 1]
        loss_mask = self._mask_lut[valid_k].copy()

        prompt_str = self.tasks[int(self._task_indices[raw_index])]
        result: dict[str, Any] = {
            "state": state,
            "actions": actions,
            "prompt": prompt_str,
            "task": prompt_str,
            "action_valid_steps": np.int64(valid_k),
            "action_loss_mask": loss_mask,
        }

        if self.decode_videos:
            if self._timestamps is not None:
                rel_ts = float(self._timestamps[raw_index])
            elif self._frame_indices is not None:
                rel_ts = float(self._frame_indices[raw_index]) / float(self.fps)
            else:
                rel_ts = float(raw_index - int(ep["dataset_from_index"])) / float(
                    self.fps
                )

            for key, out_key in zip(
                self.video_keys,
                ("image", "extra_view_image-0", "extra_view_image-1"),
                strict=True,
            ):
                prefix = f"videos/{key}/"
                rel_mp4 = self.video_path.format(
                    video_key=key,
                    chunk_index=int(ep[prefix + "chunk_index"]),
                    file_index=int(ep[prefix + "file_index"]),
                )
                from_ts = float(ep.get(prefix + "from_timestamp", 0.0))
                result[out_key] = self._decode_frame(
                    self.root / rel_mp4, from_ts, rel_ts
                )

        return result


class MultiSourceLeRobotV3Dataset(Dataset[dict[str, Any]]):
    """Multi-directory LeRobot v3.0 wrapper for RLinf OpenPI ``tianji_stage1_joint_h60``."""

    def __init__(
        self,
        dataset_dirs: Sequence[str | Path],
        dataset_weights: Sequence[float] | None = None,
        *,
        horizon: int | None = None,
        transforms: Sequence[Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
        require_expert_only_flags: Sequence[bool] | None = None,
        reject_mistake_source: bool = True,
        max_task_index: int | None = None,
        use_weighted_frame_indices: bool | None = None,
        decode_videos: bool = True,
    ):
        if not dataset_dirs:
            raise ValueError("dataset_dirs must be non-empty")
        w = (
            np.ones(len(dataset_dirs), dtype=np.float64)
            if dataset_weights is None
            else np.asarray(dataset_weights, dtype=np.float64)
        )
        if len(w) != len(dataset_dirs) or np.any(w <= 0) or not np.all(np.isfinite(w)):
            raise ValueError(
                f"Invalid dataset_weights={dataset_weights} for {len(dataset_dirs)} dirs"
            )
        self.weights = w / float(np.sum(w))
        self.transforms = list(transforms) if transforms is not None else []

        exp_flags = (
            [bool(x) for x in require_expert_only_flags]
            if require_expert_only_flags is not None
            else [False] * len(dataset_dirs)
        )
        if len(exp_flags) != len(dataset_dirs):
            raise ValueError(
                f"require_expert_only_flags length {len(exp_flags)} != dataset_dirs length {len(dataset_dirs)}"
            )
        self.datasets = [
            _SingleV3ShardDataset(
                d,
                horizon=horizon,
                require_expert_only=req,
                reject_mistake_source=reject_mistake_source,
                max_task_index=max_task_index,
                use_weighted_frame_indices=use_weighted_frame_indices,
                decode_videos=decode_videos,
            )
            for d, req in zip(dataset_dirs, exp_flags, strict=True)
        ]
        self.horizon = self.datasets[0].horizon
        self.dataset_sizes = tuple(len(d) for d in self.datasets)
        self._cum = np.cumsum(self.dataset_sizes, dtype=np.int64)
        self._last_item_mask: tuple[int, np.int64, np.ndarray] | None = None

    def __len__(self) -> int:
        return int(self._cum[-1])

    def _locate(self, global_idx: int) -> tuple[int, int]:
        i = int(global_idx)
        if not 0 <= i < len(self):
            raise IndexError(global_idx)
        ds_id = int(np.searchsorted(self._cum, i, side="right"))
        loc = i - (0 if ds_id == 0 else int(self._cum[ds_id - 1]))
        return ds_id, loc

    def get_action_mask(self, global_idx: int) -> tuple[np.int64, np.ndarray]:
        ds_id, loc = self._locate(global_idx)
        shard = self.datasets[ds_id]
        valid_k = shard.get_valid_steps(loc)
        return np.int64(valid_k), shard._mask_lut[valid_k].copy()

    def __getitem__(self, global_idx: int) -> dict[str, Any]:
        ds_id, loc = self._locate(global_idx)
        sample = self.datasets[ds_id][loc]
        loss_mask = sample["action_loss_mask"]
        valid_steps = sample["action_valid_steps"]
        self._last_item_mask = (int(global_idx), valid_steps, loss_mask)
        if not self.transforms:
            return sample
        out: Mapping[str, Any] = sample
        for fn in self.transforms:
            out = fn(dict(out))
        res = dict(out)
        res["action_loss_mask"] = loss_mask
        res["action_valid_steps"] = valid_steps
        return res


class MaskPreservingTransformedDataset(Dataset[dict[str, Any]]):
    """Wraps ``openpi.training.data_loader.transform_dataset(raw, data_config)`` while preserving masks."""

    def __init__(
        self,
        raw_dataset: MultiSourceLeRobotV3Dataset,
        transformed_dataset: Dataset[Any],
    ):
        self._dataset = raw_dataset
        self._transformed = transformed_dataset

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        raw_item = self._transformed[index]
        out = raw_item if isinstance(raw_item, dict) else dict(raw_item)
        if "action_valid_steps" in out and "action_loss_mask" in out:
            return out
        cached = getattr(self._dataset, "_last_item_mask", None)
        if cached is not None and cached[0] == int(index):
            out["action_valid_steps"] = cached[1]
            out["action_loss_mask"] = cached[2]
            return out
        valid_k, mask = self._dataset.get_action_mask(index)
        out["action_valid_steps"] = valid_k
        out["action_loss_mask"] = mask
        return out


class RLinfWeightedMixtureSampler(Sampler[int]):
    """Rank-sharded weighted sampler over ``MultiSourceLeRobotV3Dataset`` with O(1) mid-epoch resume.

    Uses 64-bit NumPy ``PCG64`` permutations/choices rather than ``torch.multinomial``,
    supporting ``> 2**24`` (``16,777,216``) resampled frames without float32 category limits.
    """

    def __init__(
        self,
        dataset: MultiSourceLeRobotV3Dataset | Any | None = None,
        *,
        dataset_sizes: Sequence[int] | None = None,
        weights: Sequence[float] | None = None,
        num_samples_per_epoch: int | None = None,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 42,
        drop_last_batch_size: int | None = None,
    ):
        if dataset is not None:
            sizes = tuple(int(s) for s in dataset.dataset_sizes)
            raw_w = np.asarray(dataset.weights, dtype=np.float64)
        else:
            if dataset_sizes is None:
                raise ValueError(
                    "Provide either dataset=... or dataset_sizes=..."
                )
            sizes = tuple(int(s) for s in dataset_sizes)
            raw_w = (
                np.ones(len(sizes), dtype=np.float64)
                if weights is None
                else np.asarray(weights, dtype=np.float64)
            )
        if not sizes or any(s <= 0 for s in sizes):
            raise ValueError(f"All dataset_sizes must be > 0, got {sizes}")
        if len(raw_w) != len(sizes) or np.any(raw_w <= 0) or not np.all(np.isfinite(raw_w)):
            raise ValueError(f"Invalid weights={raw_w} for dataset_sizes={sizes}")

        self.sizes = sizes
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes, dtype=np.int64)[:-1]])
        self.weights = raw_w / float(np.sum(raw_w))
        self.num_replicas = (
            int(num_replicas)
            if num_replicas is not None
            else (
                torch.distributed.get_world_size()
                if torch.distributed.is_initialized()
                else 1
            )
        )
        self.rank = (
            int(rank)
            if rank is not None
            else (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized()
                else 0
            )
        )
        self.seed = int(seed)
        self.epoch = 0
        self._start_index = 0

        raw_total = (
            int(num_samples_per_epoch)
            if num_samples_per_epoch is not None
            else sum(self.sizes)
        )
        per_rank = max(1, raw_total // self.num_replicas)
        if (
            drop_last_batch_size is not None
            and drop_last_batch_size > 1
            and per_rank >= drop_last_batch_size
        ):
            per_rank = (per_rank // drop_last_batch_size) * drop_last_batch_size
        self.num_samples = per_rank
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._start_index = 0

    def set_start_batch(self, batch_offset: int, batch_size: int | None = None) -> None:
        if batch_offset < 0:
            raise ValueError(f"batch_offset must be non-negative, got {batch_offset}")
        step = max(1, int(batch_size or 1))
        self._start_index = int(batch_offset) * step

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        rng = np.random.Generator(np.random.PCG64(self.seed + self.epoch * 1_000_003))
        if len(self.sizes) == 1:
            sz = int(self.sizes[0])
            cyc, rem = divmod(self.total_size, sz)
            draws = [rng.permutation(sz) for _ in range(cyc)]
            if rem > 0:
                draws.append(rng.choice(sz, size=rem, replace=False))
            global_idx = np.concatenate(draws, axis=0)
        else:
            cdf = np.cumsum(self.weights)
            cdf[-1] = 1.0
            u0 = float(rng.uniform(0.0, 1.0))
            grid = (np.arange(self.total_size, dtype=np.float64) + u0) / float(
                self.total_size
            )
            ds_ids = rng.permutation(
                np.clip(
                    np.searchsorted(cdf, grid, side="right"), 0, len(self.sizes) - 1
                )
            )

            global_idx = np.empty(self.total_size, dtype=np.int64)
            for k, sz in enumerate(self.sizes):
                pos = np.nonzero(ds_ids == k)[0]
                if len(pos) == 0:
                    continue
                cyc, rem = divmod(len(pos), sz)
                draws = [rng.permutation(sz) for _ in range(cyc)]
                if rem > 0:
                    draws.append(rng.choice(sz, size=rem, replace=False))
                global_idx[pos] = int(self.offsets[k]) + np.concatenate(draws, axis=0)

        rank_indices = global_idx[
            self.rank : self.total_size : self.num_replicas
        ].tolist()
        start = self._start_index
        self._start_index = 0
        return iter(rank_indices[start:])


def _parse_bool_flag(val: str) -> bool:
    norm = str(val).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(
        f"Invalid boolean flag {val!r}; expected true/false (or 1/0)"
    )


def _main() -> None:
    ap = argparse.ArgumentParser(
        description="Compute weighted mixture norm_stats.json & prompts.json for RLinf Tianji Pi0.5 SFT."
    )
    ap.add_argument(
        "--dataset-dirs",
        nargs="+",
        required=True,
        help="List of LeRobot v3.0 directories",
    )
    ap.add_argument(
        "--dataset-weights",
        nargs="+",
        type=float,
        required=True,
        help="Mixture weights (e.g. 0.65 0.35)",
    )
    ap.add_argument(
        "--out-norm-stats", type=Path, required=True, help="Output norm_stats.json path"
    )
    ap.add_argument(
        "--out-prompts",
        type=Path,
        default=None,
        help="Optional output prompts.json path",
    )
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    ap.add_argument(
        "--use-weighted-frame-indices",
        action="store_true",
        help="Weight per-dataset norm_stats by meta/weighted_frame_indices.npy when present (uniform fallback if absent)",
    )
    ap.add_argument(
        "--anchor-gripper-quantiles",
        action="store_true",
        help="Anchor gripper dims (7, 15) quantiles to q01=0.0, q99=1.0 in state and actions",
    )
    ap.add_argument(
        "--require-expert-only-flags",
        nargs="+",
        type=_parse_bool_flag,
        default=None,
        help="Optional per-dataset true/false flags matching --dataset-dirs (filter to expert sources 0, 2, 3)",
    )
    args = ap.parse_args()

    compute_rlinf_mixture_norm_stats(
        args.dataset_dirs,
        args.dataset_weights,
        args.out_norm_stats,
        prompts_out_path=args.out_prompts,
        horizon=args.horizon,
        use_weighted_frame_indices=args.use_weighted_frame_indices,
        anchor_gripper_quantiles=args.anchor_gripper_quantiles,
        require_expert_only_flags=args.require_expert_only_flags,
    )
    print(
        f"[multi_source_lerobot_v3] Wrote mixture norm_stats -> {args.out_norm_stats} "
        f"(weighted_indices={args.use_weighted_frame_indices}, "
        f"anchor_gripper_quantiles={args.anchor_gripper_quantiles}, "
        f"require_expert_only_flags={args.require_expert_only_flags})",
        flush=True,
    )
    if args.out_prompts is not None:
        print(
            f"[multi_source_lerobot_v3] Wrote merged prompts -> {args.out_prompts}",
            flush=True,
        )


if __name__ == "__main__":
    _main()
