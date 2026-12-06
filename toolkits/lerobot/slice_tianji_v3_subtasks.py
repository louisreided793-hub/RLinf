#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build zero-video-copy prefix-subtask LeRobot v3.0 datasets from Tianji exports.

Slices each episode of a clean Tianji LeRobot v3.0 subtask dataset (e.g.
``pi05_subtask_v30`` with ``task_index`` ``0..17``) to frames with
``task_index <= max_task_index`` (e.g. ``0..4`` for ``first5``, ``0..7`` for
``first8``), verifying that every episode's kept frames form a strict contiguous
prefix ``[0, L_ep)`` starting at frame 0 so camera MP4 ``from_timestamp`` +
per-frame ``timestamp`` remain 100% aligned via a relative ``videos`` symlink.

Rewrites:
  - ``data/chunk-*/file-*.parquet`` (sliced prefix with contiguous global ``index``)
  - ``meta/episodes/chunk-000/file-000.parquet`` (contiguous ``dataset_from_index`` / ``dataset_to_index``)
  - ``meta/tasks.parquet`` (filtered ``0..max_task_index`` with pandas ``Index(name='task')``)
  - ``meta/info.json`` & ``meta/stats.json``
  - ``prompts.json``
  - ``videos -> ../<src_name>/videos`` (relative zero-copy symlink)
  - ``norm_stats.json`` & ``norm_stats/<repo_id>/norm_stats.json`` (exact OpenPI
    5000-bin quantile ``RunningStats`` matching ``TianjiJointInputs`` delta-arm
    + absolute-gripper normalization)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

JOINT_DIM = 16
DELTA_MASK = np.array([True] * 7 + [False] + [True] * 7 + [False], dtype=bool)


class RunningStats:
    """Exact replica of ``openpi.shared.normalize.RunningStats`` (5000-bin quantile histogram)."""

    def __init__(self, num_quantile_bins: int = 5000) -> None:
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
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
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
        self._mean_of_squares += (
            np.mean(batch**2, axis=0) - self._mean_of_squares
        ) * (n / self._count)
        for i in range(d):
            h, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += h

    def to_dict(self) -> dict[str, list[float]]:
        if self._count < 2 or self._mean is None or self._mean_of_squares is None:
            raise ValueError("Cannot compute statistics for fewer than 2 vectors.")
        assert self._histograms is not None and self._bin_edges is not None
        std = np.sqrt(np.maximum(0.0, self._mean_of_squares - self._mean**2))
        quantiles: list[list[float]] = []
        for q in (0.01, 0.99):
            target = q * self._count
            q_vals = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                idx = min(int(np.searchsorted(np.cumsum(hist), target)), len(edges) - 1)
                q_vals.append(float(edges[idx]))
            quantiles.append(q_vals)
        return {
            "mean": self._mean.tolist(),
            "std": std.tolist(),
            "q01": quantiles[0],
            "q99": quantiles[1],
        }


def write_v30_tasks_parquet(tasks_catalog: list[str], out_path: Path) -> None:
    """Write LeRobot v3.0 ``meta/tasks.parquet`` with pandas ``Index(name='task')`` metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pandas_meta = {
        "index_columns": ["task"],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": "task",
                "field_name": "task",
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            },
        ],
        "attributes": {},
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.0",
    }
    schema = pa.schema(
        [("task_index", pa.int64()), ("task", pa.string())],
        metadata={b"pandas": json.dumps(pandas_meta).encode("utf-8")},
    )
    table = pa.table(
        {
            "task_index": pa.array(list(range(len(tasks_catalog))), type=pa.int64()),
            "task": pa.array([str(t) for t in tasks_catalog], type=pa.string()),
        },
        schema=schema,
    )
    pq.write_table(table, str(out_path))


def _inspect_prefix_length(args: tuple[str, int]) -> tuple[int, list[int]]:
    pq_path, max_task_index = args
    tbl = pq.read_table(pq_path, columns=["task_index", "frame_index", "timestamp"])
    ti = tbl["task_index"].to_numpy(zero_copy_only=False)
    fi = tbl["frame_index"].to_numpy(zero_copy_only=False)
    ts = tbl["timestamp"].to_numpy(zero_copy_only=False)
    keep = np.flatnonzero(ti <= max_task_index)
    if len(keep) == 0:
        raise ValueError(f"No frames with task_index <= {max_task_index} in {pq_path}")
    prefix_len = len(keep)
    if not np.array_equal(keep, np.arange(prefix_len)):
        raise ValueError(
            f"Non-contiguous task_index <= {max_task_index} in {pq_path}: "
            f"expected [0, {prefix_len}), got first/last {keep[:5]}/{keep[-5:]}"
        )
    if not np.array_equal(fi[:prefix_len], np.arange(prefix_len)):
        raise ValueError(f"frame_index mismatch in prefix of {pq_path}")
    if prefix_len > 1 and np.any(np.diff(ts[:prefix_len]) <= 0):
        raise ValueError(f"Non-increasing timestamp in prefix of {pq_path}")
    seen_tis = list(dict.fromkeys(int(x) for x in ti[:prefix_len].tolist()))
    return prefix_len, seen_tis


def _write_sliced_episode(job: dict[str, Any]) -> dict[str, Any]:
    src_pq = Path(job["src_pq"])
    dst_pq = Path(job["dst_pq"])
    prefix_len = int(job["prefix_len"])
    dataset_from = int(job["dataset_from"])
    state_key = str(job["state_key"])
    action_key = str(job["action_key"])
    horizon = int(job["horizon"])
    precomputed = bool(job["precomputed"])

    tbl = pq.read_table(src_pq)
    sub_tbl = tbl.slice(0, prefix_len)

    # Verify final kept frame's precomputed chunk is clamped (no future-subtask leakage).
    state_arr = np.stack(
        sub_tbl[state_key].to_numpy(zero_copy_only=False)
    ).astype(np.float32)
    act_arr = np.stack(
        sub_tbl[action_key].to_numpy(zero_copy_only=False)
    ).astype(np.float32)
    if precomputed:
        last_chunk = act_arr[-1].reshape(horizon, JOINT_DIM)
        if not np.allclose(last_chunk, last_chunk[0:1], atol=1e-6):
            raise ValueError(
                f"Unclamped action chunk at end of prefix (frame {prefix_len - 1}) in {src_pq}"
            )

    new_index = pa.array(
        np.arange(dataset_from, dataset_from + prefix_len, dtype=np.int64),
        type=pa.int64(),
    )
    idx_col_pos = sub_tbl.schema.get_field_index("index")
    sub_tbl = sub_tbl.set_column(idx_col_pos, "index", new_index)

    dst_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = dst_pq.with_suffix(".tmp")
    pq.write_table(sub_tbl, str(tmp_pq), compression="zstd")
    tmp_pq.replace(dst_pq)

    stride = max(1, min(10, prefix_len))
    sub_s = state_arr[::stride].astype(np.float64)
    sub_a = act_arr[::stride].astype(np.float64)
    return {
        "episode_index": int(job["episode_index"]),
        "stats": {
            state_key: {
                "count": int(len(sub_s)),
                "min": sub_s.min(0).tolist(),
                "max": sub_s.max(0).tolist(),
                "sum": sub_s.sum(0).tolist(),
                "sq": (sub_s**2).sum(0).tolist(),
            },
            action_key: {
                "count": int(len(sub_a)),
                "min": sub_a.min(0).tolist(),
                "max": sub_a.max(0).tolist(),
                "sum": sub_a.sum(0).tolist(),
                "sq": (sub_a**2).sum(0).tolist(),
            },
        },
    }


def compute_tianji_joint_norm_stats(
    dataset_root: Path,
    *,
    state_key: str,
    action_key: str,
    horizon: int,
    precomputed: bool,
    parquet_files: list[Path],
) -> dict[str, Any]:
    """Compute exact 5000-bin quantile ``norm_stats`` matching ``TianjiJointInputs``."""
    del dataset_root
    rs_state = RunningStats(num_quantile_bins=5000)
    rs_actions = RunningStats(num_quantile_bins=5000)

    for pq_file in parquet_files:
        tbl = pq.read_table(pq_file, columns=[state_key, action_key])
        st = np.stack(tbl[state_key].to_numpy(zero_copy_only=False)).astype(np.float32)
        raw_act = np.stack(tbl[action_key].to_numpy(zero_copy_only=False)).astype(
            np.float32
        )
        if precomputed:
            ac = raw_act.reshape(len(st), horizon, JOINT_DIM).copy()
        else:
            n = len(st)
            idx = np.minimum(
                np.arange(n)[:, None] + np.arange(horizon)[None, :], n - 1
            )
            ac = raw_act[idx].copy()
        ac[..., DELTA_MASK] -= st[:, None, DELTA_MASK]
        rs_state.update(st)
        rs_actions.update(ac.reshape(-1, JOINT_DIM))

    return {
        "norm_stats": {
            "state": rs_state.to_dict(),
            "actions": rs_actions.to_dict(),
        }
    }


def slice_tianji_v3_dataset(
    src_dir: Path,
    out_dir: Path,
    *,
    max_task_index: int,
    repo_id: str | None = None,
    workers: int = 16,
    overwrite: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    src_dir = Path(src_dir).resolve()
    out_dir = Path(out_dir)
    if out_dir.resolve() == src_dir:
        raise ValueError(f"src_dir and out_dir must differ: {src_dir}")
    if max_task_index < 0:
        raise ValueError(f"max_task_index must be >= 0, got {max_task_index}")

    info_path = src_dir / "meta/info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot info.json at {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError(
            f"Expected LeRobot codebase_version='v3.0', got {info.get('codebase_version')!r}"
        )

    features = info["features"]
    state_key = "observation.state" if "observation.state" in features else "state"
    action_key = "action" if "action" in features else "actions"
    video_keys = [k for k, v in features.items() if v.get("dtype") == "video"]
    horizon = int(info.get("action_horizon", 60))
    fps = float(info.get("fps", 30))
    precomputed = features[action_key]["shape"] == [horizon * JOINT_DIM]

    # 1. Read & filter tasks.parquet
    tasks_tbl = pq.read_table(src_dir / "meta/tasks.parquet")
    task_col_name = "task" if "task" in tasks_tbl.column_names else "__index_level_0__"
    task_pairs = sorted(
        [
            (int(ti), str(text))
            for ti, text in zip(
                tasks_tbl["task_index"].to_pylist(),
                tasks_tbl[task_col_name].to_pylist(),
                strict=True,
            )
            if 0 <= int(ti) <= max_task_index
        ],
        key=lambda x: x[0],
    )
    expected_tis = list(range(max_task_index + 1))
    actual_tis = [ti for ti, _ in task_pairs]
    if actual_tis != expected_tis:
        raise ValueError(
            f"Filtered task_index {actual_tis} does not match expected 0..{max_task_index}"
        )
    tasks_catalog = [text for _, text in task_pairs]

    # 2. Read episode metadata rows
    ep_files = sorted((src_dir / "meta/episodes").rglob("*.parquet"))
    ep_schema = pq.read_table(ep_files[0]).schema
    episodes = sorted(
        [row for f in ep_files for row in pq.read_table(f).to_pylist()],
        key=lambda r: int(r["episode_index"]),
    )
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError(
            f"Episode count mismatch: {len(episodes)} vs info.total_episodes={info['total_episodes']}"
        )

    # 3. Inspect prefix contiguity across all episodes in parallel
    src_pqs = [
        str(
            src_dir
            / info["data_path"].format(
                chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
            )
        )
        for ep in episodes
    ]
    n_workers = max(1, min(int(workers), len(episodes)))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        prefix_results = list(
            pool.map(
                _inspect_prefix_length, [(p, max_task_index) for p in src_pqs]
            )
        )

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory {out_dir} already exists; pass --overwrite to replace."
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4. Prepare slice jobs with contiguous dataset_from_index / dataset_to_index
    cursor = 0
    slice_jobs: list[dict[str, Any]] = []
    updated_episodes: list[dict[str, Any]] = []
    dst_pqs: list[Path] = []
    for ep, src_pq_str, (prefix_len, seen_tis) in zip(
        episodes, src_pqs, prefix_results, strict=True
    ):
        rel_data = info["data_path"].format(
            chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
        )
        dst_pq = out_dir / rel_data
        dst_pqs.append(dst_pq)
        slice_jobs.append(
            {
                "episode_index": int(ep["episode_index"]),
                "src_pq": src_pq_str,
                "dst_pq": str(dst_pq),
                "prefix_len": prefix_len,
                "dataset_from": cursor,
                "state_key": state_key,
                "action_key": action_key,
                "horizon": horizon,
                "precomputed": precomputed,
            }
        )
        new_ep = dict(ep)
        new_ep["length"] = int(prefix_len)
        new_ep["dataset_from_index"] = int(cursor)
        new_ep["dataset_to_index"] = int(cursor + prefix_len)
        new_ep["tasks"] = [tasks_catalog[ti] for ti in seen_tis]
        for v_key in video_keys:
            from_ts = float(new_ep[f"videos/{v_key}/from_timestamp"])
            new_ep[f"videos/{v_key}/to_timestamp"] = from_ts + float(prefix_len) / fps
        updated_episodes.append(new_ep)
        cursor += prefix_len

    total_frames = cursor

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        ep_stat_outputs = list(pool.map(_write_sliced_episode, slice_jobs))
    ep_stat_outputs.sort(key=lambda r: r["episode_index"])

    # 5. Symlink videos -> ../<src_name>/videos
    src_videos = src_dir / "videos"
    if not src_videos.is_dir():
        raise FileNotFoundError(f"Missing videos directory at {src_videos}")
    rel_videos_target = os.path.relpath(src_videos, start=out_dir.resolve())
    os.symlink(rel_videos_target, out_dir / "videos")

    # 6. Write meta/{episodes, tasks.parquet, info.json, stats.json}
    ep_out_path = out_dir / "meta/episodes/chunk-000/file-000.parquet"
    ep_out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(updated_episodes, schema=ep_schema), str(ep_out_path)
    )
    write_v30_tasks_parquet(tasks_catalog, out_dir / "meta/tasks.parquet")

    new_info = dict(info)
    new_info["total_frames"] = int(total_frames)
    new_info["total_tasks"] = len(tasks_catalog)
    new_info["total_episodes"] = len(updated_episodes)
    new_info["max_task_index"] = int(max_task_index)
    new_info["sliced_from"] = str(src_dir)
    (out_dir / "meta/info.json").write_text(
        json.dumps(new_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stats_doc: dict[str, Any] = {}
    for nm in (state_key, action_key):
        agg = [r["stats"][nm] for r in ep_stat_outputs]
        c = sum(int(a["count"]) for a in agg)
        mean = np.sum([a["sum"] for a in agg], axis=0) / max(1, c)
        std = np.sqrt(
            np.maximum(
                0.0, np.sum([a["sq"] for a in agg], axis=0) / max(1, c) - mean**2
            )
        )
        stats_doc[nm] = {
            "min": np.min([a["min"] for a in agg], axis=0).tolist(),
            "max": np.max([a["max"] for a in agg], axis=0).tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "count": [int(c)],
        }
    (out_dir / "meta/stats.json").write_text(
        json.dumps(stats_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 7. Write prompts.json
    src_prompts = {}
    if (src_dir / "prompts.json").is_file():
        src_prompts = json.loads((src_dir / "prompts.json").read_text(encoding="utf-8"))
    prompts_doc: dict[str, Any] = {
        "prompt_mode": src_prompts.get("prompt_mode", info.get("prompt_mode", "subtask")),
        "vehicle_specific_prompt": bool(
            src_prompts.get(
                "vehicle_specific_prompt", info.get("vehicle_specific_prompt", False)
            )
        ),
        "prompts": list(tasks_catalog),
        "task_index": {text: idx for idx, text in enumerate(tasks_catalog)},
        "max_task_index": int(max_task_index),
    }
    if "subtask_scheme" in src_prompts:
        prompts_doc["subtask_scheme"] = (
            f"{src_prompts['subtask_scheme']}_first{len(tasks_catalog)}"
        )
    (out_dir / "prompts.json").write_text(
        json.dumps(prompts_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 8. Compute exact quantile norm_stats.json over all sliced frames
    resolved_repo_id = repo_id or f"{out_dir.name}_joint30hz"
    norm_payload = compute_tianji_joint_norm_stats(
        out_dir,
        state_key=state_key,
        action_key=action_key,
        horizon=horizon,
        precomputed=precomputed,
        parquet_files=dst_pqs,
    )
    norm_serialized = json.dumps(norm_payload, indent=2) + "\n"
    (out_dir / "norm_stats.json").write_text(norm_serialized, encoding="utf-8")
    for sub_id in dict.fromkeys((resolved_repo_id, "tianji_stage1_joint_h60")):
        sub_ns = out_dir / "norm_stats" / sub_id / "norm_stats.json"
        sub_ns.parent.mkdir(parents=True, exist_ok=True)
        sub_ns.write_text(norm_serialized, encoding="utf-8")

    # 9. Verify video symlink & exact frame alignment against src_dir
    if verify:
        for ep in updated_episodes:
            for v_key in video_keys:
                vp = out_dir / info["video_path"].format(
                    video_key=v_key,
                    chunk_index=ep[f"videos/{v_key}/chunk_index"],
                    file_index=ep[f"videos/{v_key}/file_index"],
                )
                if not vp.is_file():
                    raise FileNotFoundError(f"Broken video symlink/file: {vp}")
        for sample_ep_idx in (0, len(updated_episodes) // 2, len(updated_episodes) - 1):
            src_ep = episodes[sample_ep_idx]
            dst_ep = updated_episodes[sample_ep_idx]
            src_t = pq.read_table(
                src_pqs[sample_ep_idx], columns=["timestamp", state_key, action_key]
            )
            dst_t = pq.read_table(
                dst_pqs[sample_ep_idx], columns=["timestamp", state_key, action_key]
            )
            L_ep = dst_ep["length"]
            assert len(dst_t) == L_ep
            for f_i in (0, L_ep // 2, L_ep - 1):
                assert src_t["timestamp"][f_i].as_py() == dst_t["timestamp"][f_i].as_py()
                assert src_t[state_key][f_i].as_py() == dst_t[state_key][f_i].as_py()
                assert src_t[action_key][f_i].as_py() == dst_t[action_key][f_i].as_py()
            for v_key in video_keys:
                assert (
                    src_ep[f"videos/{v_key}/from_timestamp"]
                    == dst_ep[f"videos/{v_key}/from_timestamp"]
                )

    norm_sha256 = hashlib.sha256(norm_serialized.encode("utf-8")).hexdigest()
    prompts_sha256 = hashlib.sha256(
        (out_dir / "prompts.json").read_bytes()
    ).hexdigest()
    elapsed = time.perf_counter() - t0
    summary = {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir.resolve()),
        "videos_symlink": os.readlink(out_dir / "videos"),
        "max_task_index": int(max_task_index),
        "total_episodes": len(updated_episodes),
        "total_frames": int(total_frames),
        "total_tasks": len(tasks_catalog),
        "norm_stats_sha256": norm_sha256,
        "prompts_sha256": prompts_sha256,
        "elapsed_s": round(elapsed, 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Source clean LeRobot v3.0 subtask dataset root (e.g. pi05_subtask_v30)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination sliced LeRobot v3.0 dataset root",
    )
    parser.add_argument(
        "--max-task-index",
        type=int,
        required=True,
        help="Inclusive maximum task_index to keep (e.g. 4 for first5, 7 for first8)",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Optional norm_stats repo_id subdirectory name",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of CPU worker processes (default: 16)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory if it already exists",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-slice alignment verification",
    )
    args = parser.parse_args()
    slice_tianji_v3_dataset(
        args.src,
        args.out,
        max_task_index=args.max_task_index,
        repo_id=args.repo_id,
        workers=args.workers,
        overwrite=args.overwrite,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
