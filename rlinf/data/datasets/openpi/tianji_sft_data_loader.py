# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read local Tianji LeRobot v3.0 exports for OpenPI joint-space SFT."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

_DEFAULT_VIDEO_DECODER_CACHE_SIZE = max(
    1, int(os.environ.get("TIANJI_VIDEO_DECODER_CACHE_SIZE", "640"))
)
_DEFAULT_VIDEO_SEEK_MODE = os.environ.get("TIANJI_VIDEO_SEEK_MODE", "approximate")


@lru_cache(maxsize=_DEFAULT_VIDEO_DECODER_CACHE_SIZE)
def _video_decoder(path: Path):
    from torchcodec.decoders import VideoDecoder

    # L0_v2 has 600 MP4 files (200 episodes x 3 camera views). Caching 640 CPU
    # decoders per spawned worker (~1.8 GB RSS/worker on 1.8 TiB H100 nodes)
    # keeps all episode decoders warm under global random shuffle.
    # Verified on LoopSim 30 fps CFR H.264 exports (GOP=30): seek_mode="approximate"
    # matches seek_mode="exact" bit-for-bit (max_abs_pixel_diff == 0) without
    # scanning ~20k container packets on open.
    return VideoDecoder(
        str(path),
        device="cpu",
        num_ffmpeg_threads=1,
        seek_mode=_DEFAULT_VIDEO_SEEK_MODE,
    )


def _resolve_node_local_hf_cache_dir() -> str | None:
    """Keep Arrow memory-mapped parquet caches on node-local RAM (/dev/shm) rather than /vePFS or 59 GiB /dev/vdb."""
    from rlinf.data.datasets.multi_source_lerobot_v3 import (
        _resolve_node_local_hf_cache_dir as _resolve_safe_hf_cache_dir,
    )

    return _resolve_safe_hf_cache_dir()


def _resolve_max_task_index(cfg: Any) -> int | None:
    cfg_val = OmegaConf.select(
        cfg, "actor.model.openpi_data.max_task_index", default=None
    )
    if cfg_val is not None:
        return int(cfg_val)
    env_val = os.environ.get("TIANJI_SFT_MAX_TASK_INDEX", "").strip()
    if env_val:
        return int(env_val)
    return None


def _ensure_jax_cpu_when_cuda_hidden() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not os.environ.get(
        "JAX_PLATFORMS"
    ):
        os.environ["JAX_PLATFORMS"] = "cpu"
        if "jax" in sys.modules:
            try:
                import jax

                jax.config.update("jax_platforms", "cpu")
            except Exception:
                pass


def _apply_tianji_state_noise_config(
    config: Any, cfg: Any, *, eval_dataset: bool = False
) -> Any:
    if eval_dataset or not dataclasses.is_dataclass(getattr(config, "data", None)):
        return config
    data_factory = config.data
    if not hasattr(data_factory, "state_noise_std"):
        return config
    raw_std = OmegaConf.select(cfg, "data.state_noise_std", default=None)
    raw_prob = OmegaConf.select(cfg, "data.state_noise_prob", default=None)
    updates: dict[str, Any] = {}
    if raw_std is not None:
        updates["state_noise_std"] = float(raw_std)
    if raw_prob is not None:
        updates["state_noise_prob"] = float(raw_prob)
    if not updates:
        return config
    return dataclasses.replace(
        config, data=dataclasses.replace(data_factory, **updates)
    )


class TianjiV3Dataset:
    """Read a frame, its task and synchronized cameras, and an absolute action window."""

    def __init__(
        self,
        root: Path,
        info: dict,
        horizon: int,
        max_task_index: int | None = None,
    ):
        import pandas as pd
        import pyarrow.parquet as pq
        from datasets import Dataset

        self.root = root
        self.horizon = horizon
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
        if features[self.state_key]["shape"] != [16] or width not in (
            [16],
            [horizon * 16],
        ):
            raise ValueError(
                f"Tianji joint SFT expects 16-D state and 16 or {horizon * 16} action values; "
                f"found {features[self.state_key]['shape']} and {width}"
            )
        self.precomputed = width != [16]
        self.video_path = info["video_path"]
        columns = [
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        ]
        for key in self.video_keys:
            columns.extend(
                f"videos/{key}/{field}"
                for field in ("chunk_index", "file_index", "from_timestamp")
            )
        episodes = pq.read_table(root / "meta/episodes", columns=columns)
        self.episodes = sorted(
            episodes.to_pylist(), key=lambda ep: ep["dataset_from_index"]
        )
        self.ends = [ep["dataset_to_index"] for ep in self.episodes]
        start = 0
        files = []
        for ep in self.episodes:
            if ep["dataset_from_index"] != start or ep["dataset_to_index"] <= start:
                raise ValueError(
                    f"Invalid LeRobot v3 episode range at dataset index {start}"
                )
            start = ep["dataset_to_index"]
            path = info["data_path"].format(
                chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
            )
            files.append(str(root / path))
        tasks = pd.read_parquet(root / "meta/tasks.parquet")
        self.tasks = {int(index): text for text, index in tasks["task_index"].items()}
        # HF Datasets memory-maps the decoded numeric columns. Workers share the cache
        # instead of independently expanding a full shard of precomputed action windows.
        self.rows = Dataset.from_parquet(
            list(dict.fromkeys(files)),
            columns=[self.state_key, self.action_key, "timestamp", "task_index"],
            cache_dir=_resolve_node_local_hf_cache_dir(),
        ).with_format("arrow")
        if len(self.rows) != start or start != info["total_frames"]:
            raise ValueError(
                f"LeRobot episode ranges cover {start} frames; parquet has {len(self.rows)}, metadata has {info['total_frames']}"
            )
        self.max_task_index = (
            int(max_task_index) if max_task_index is not None else None
        )
        self._valid_mask: np.ndarray | None = None
        self._valid_indices: np.ndarray | None = None
        if self.max_task_index is not None:
            task_col = np.asarray(
                self.rows.data.column("task_index").to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            valid_mask = task_col <= self.max_task_index
            valid_indices = np.flatnonzero(valid_mask)
            if len(valid_indices) == 0:
                raise ValueError(
                    f"No frames with task_index <= {self.max_task_index} found under {root}"
                )
            self._valid_mask = valid_mask
            self._valid_indices = valid_indices

    def __len__(self) -> int:
        if self._valid_indices is not None:
            return len(self._valid_indices)
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        import pyarrow.compute as pc

        if not 0 <= index < len(self):
            raise IndexError(index)
        raw_index = (
            int(self._valid_indices[index])
            if self._valid_indices is not None
            else int(index)
        )
        ep = self.episodes[bisect_right(self.ends, raw_index)]
        if self.precomputed:
            end = raw_index + 1
        else:
            end = min(raw_index + self.horizon, ep["dataset_to_index"])
            if self._valid_mask is not None:
                invalid_rel = np.flatnonzero(~self._valid_mask[raw_index:end])
                if len(invalid_rel) > 0:
                    end = max(raw_index + 1, raw_index + int(invalid_rel[0]))
        rows = self.rows[raw_index:end]
        actions = pc.list_flatten(rows[self.action_key]).to_numpy().reshape(-1, 16)
        if len(actions) < self.horizon:
            actions = np.pad(
                actions, ((0, self.horizon - len(actions)), (0, 0)), mode="edge"
            )
        result = {
            "state": rows[self.state_key][0].values.to_numpy(),
            "actions": actions,
            "prompt": self.tasks[rows["task_index"][0].as_py()],
        }
        timestamp = rows["timestamp"][0].as_py()
        for key, output in zip(
            self.video_keys,
            ("image", "extra_view_image-0", "extra_view_image-1"),
            strict=True,
        ):
            prefix = f"videos/{key}/"
            path = self.video_path.format(
                video_key=key,
                chunk_index=ep[prefix + "chunk_index"],
                file_index=ep[prefix + "file_index"],
            )
            decoder = _video_decoder(self.root / path)
            time_in_file = ep[prefix + "from_timestamp"] + timestamp
            frame = round(time_in_file * decoder.metadata.average_fps)
            result[output] = decoder[frame].numpy()
        return result


def build_tianji_sft_dataloader(
    cfg: Any, world_size: int, rank: int, data_paths: Any, eval_dataset: bool = False
) -> tuple[Any, Any]:
    """Use the v3 reader for local v3 data and the official loader for other sources."""
    from rlinf.data.datasets.openpi.official_sft_data_loader import (
        EpochOffsetDistributedSampler,
        FiniteOpenPIDataLoader,
        build_official_openpi_sft_config,
        build_official_openpi_sft_dataloader,
    )
    from rlinf.data.storage.lerobot import (
        resolve_lerobot_dataset_root,
        resolve_lerobot_repo_id,
    )

    if not eval_dataset and bool(
        OmegaConf.select(cfg, "data.multi_source_enabled", default=False)
    ):
        _ensure_jax_cpu_when_cuda_hidden()
        from openpi.training import data_loader

        from rlinf.data.datasets.multi_source_lerobot_v3 import (
            MaskPreservingTransformedDataset,
            MultiSourceLeRobotV3Dataset,
            RLinfWeightedMixtureSampler,
        )

        dataset_dirs = list(OmegaConf.select(cfg, "data.dataset_dirs") or [])
        if not dataset_dirs:
            raise ValueError(
                "data.multi_source_enabled=True requires data.dataset_dirs"
            )
        weights_cfg = OmegaConf.select(cfg, "data.dataset_weights", default=None)
        dataset_weights = list(weights_cfg) if weights_cfg is not None else None
        req_cfg = OmegaConf.select(cfg, "data.require_expert_only_flags", default=None)
        require_flags = [bool(x) for x in req_cfg] if req_cfg is not None else None

        config = build_official_openpi_sft_config(
            cfg, world_size, str(dataset_dirs[0]), eval_dataset
        )
        config = _apply_tianji_state_noise_config(
            config, cfg, eval_dataset=eval_dataset
        )
        data_config = config.data.create(config.assets_dirs, config.model)
        max_task_index = _resolve_max_task_index(cfg)
        local_batch_size = max(1, config.batch_size // world_size)
        raw = MultiSourceLeRobotV3Dataset(
            dataset_dirs,
            dataset_weights,
            horizon=config.model.action_horizon,
            require_expert_only_flags=require_flags,
            max_task_index=max_task_index,
        )
        transformed = data_loader.transform_dataset(raw, data_config)
        dataset = MaskPreservingTransformedDataset(raw, transformed)
        sampler = RLinfWeightedMixtureSampler(
            raw,
            num_replicas=world_size,
            rank=rank,
            seed=config.seed,
            drop_last_batch_size=local_batch_size,
        )
        loader = data_loader.TorchDataLoader(
            dataset,
            local_batch_size=local_batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=config.num_workers,
            seed=config.seed,
            framework="pytorch",
        )
        wrapped = FiniteOpenPIDataLoader(
            data_loader.DataLoaderImpl(data_config, loader)
        )
        return wrapped, data_config

    repo_id = resolve_lerobot_repo_id(data_paths)
    root = resolve_lerobot_dataset_root(repo_id) if repo_id else None
    info_path = root / "meta/info.json" if root else None
    info = (
        json.loads(info_path.read_text()) if info_path and info_path.is_file() else {}
    )
    if info.get("codebase_version") != "v3.0":
        return build_official_openpi_sft_dataloader(
            cfg, world_size, rank, data_paths, eval_dataset
        )

    _ensure_jax_cpu_when_cuda_hidden()
    from openpi.training import data_loader

    config = build_official_openpi_sft_config(cfg, world_size, data_paths, eval_dataset)
    config = _apply_tianji_state_noise_config(config, cfg, eval_dataset=eval_dataset)
    data_config = config.data.create(config.assets_dirs, config.model)
    max_task_index = _resolve_max_task_index(cfg)
    raw = TianjiV3Dataset(
        root, info, config.model.action_horizon, max_task_index=max_task_index
    )
    dataset = data_loader.transform_dataset(raw, data_config)
    sampler = EpochOffsetDistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=not eval_dataset,
        seed=config.seed,
        drop_last=True,
    )
    loader = data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size // world_size,
        shuffle=False,
        sampler=sampler,
        num_workers=config.num_workers,
        seed=config.seed,
        framework="pytorch",
    )
    wrapped = FiniteOpenPIDataLoader(data_loader.DataLoaderImpl(data_config, loader))
    return wrapped, data_config
