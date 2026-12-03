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

import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


@lru_cache(maxsize=12)
def _video_decoder(path: Path):
    from torchcodec.decoders import VideoDecoder

    # Each spawned data worker reuses a bounded set of CPU decoders.
    return VideoDecoder(
        str(path), device="cpu", num_ffmpeg_threads=1, seek_mode="approximate"
    )


class TianjiV3Dataset:
    """Read a frame, its task and synchronized cameras, and an absolute action window."""

    def __init__(self, root: Path, info: dict, horizon: int):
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
        ).with_format("arrow")
        if len(self.rows) != start or start != info["total_frames"]:
            raise ValueError(
                f"LeRobot episode ranges cover {start} frames; parquet has {len(self.rows)}, metadata has {info['total_frames']}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        import pyarrow.compute as pc

        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = self.episodes[bisect_right(self.ends, index)]
        end = (
            index + 1
            if self.precomputed
            else min(index + self.horizon, ep["dataset_to_index"])
        )
        rows = self.rows[index:end]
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
        build_official_openpi_sft_config,
        build_official_openpi_sft_dataloader,
    )
    from rlinf.data.storage.lerobot import (
        resolve_lerobot_dataset_root,
        resolve_lerobot_repo_id,
    )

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

    from openpi.training import data_loader
    from torch.utils.data.distributed import DistributedSampler

    config = build_official_openpi_sft_config(cfg, world_size, data_paths, eval_dataset)
    data_config = config.data.create(config.assets_dirs, config.model)
    raw = TianjiV3Dataset(root, info, config.model.action_horizon)
    dataset = data_loader.transform_dataset(raw, data_config)
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset, world_size, rank, shuffle=not eval_dataset, drop_last=True
        )
    loader = data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size // world_size,
        shuffle=sampler is None and not eval_dataset,
        sampler=sampler,
        num_workers=config.num_workers,
        seed=config.seed,
        framework="pytorch",
    )
    return data_loader.DataLoaderImpl(data_config, loader), data_config
