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

"""Adapters for the official OpenPI PyTorch SFT data loader."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from omegaconf import OmegaConf
from torch.utils.data.distributed import DistributedSampler

from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
from rlinf.models.embodiment.openpi.transforms.pipeline import (
    norm_stats_path_from_data_kwargs,
    select_openpi_norm_stats,
)


def _unwrap_torch_dataloader(openpi_loader: Any) -> Any:
    if openpi_loader is None:
        return None
    return getattr(openpi_loader, "_data_loader", None) or getattr(
        openpi_loader, "torch_loader", None
    )


class EpochOffsetDistributedSampler(DistributedSampler):
    """``DistributedSampler`` with O(1) index-space fast-forwarding for mid-epoch resume."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._start_index = 0

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self._start_index = 0

    def set_start_batch(self, batch_offset: int, batch_size: int | None = None) -> None:
        if batch_offset < 0:
            raise ValueError(f"batch_offset must be non-negative, got {batch_offset}")
        step = max(1, int(batch_size or 1))
        self._start_index = int(batch_offset) * step

    def __iter__(self):
        indices = list(super().__iter__())
        start = self._start_index
        self._start_index = 0
        return iter(indices[start:])


class FiniteOpenPIDataLoader:
    """Single-epoch, checkpoint-resumable wrapper around OpenPI's ``DataLoaderImpl``.

    OpenPI's ``TorchDataLoader.__iter__`` loops forever with ``while True:`` when
    ``num_batches=None``, preventing ``FSDPSftWorker.run_training`` from seeing
    ``StopIteration`` and advancing ``DistributedSampler.set_epoch``. This wrapper
    yields exactly one finite pass through the inner PyTorch ``DataLoader`` per
    ``iter()`` call while preserving ``_data_loader`` and ``data_config()``
    compatibility with ``is_official_openpi_sft_dataloader`` and
    ``get_official_openpi_sft_num_batches``.
    """

    def __init__(self, openpi_data_loader: Any) -> None:
        self._openpi_loader = openpi_data_loader
        self._data_loader = openpi_data_loader._data_loader
        self._data_config = openpi_data_loader.data_config()
        self._iter_offset = 0
        self._pending_start_batch = 0

    def data_config(self) -> Any:
        return self._data_config

    def __len__(self) -> int:
        return get_official_openpi_sft_num_batches(self)

    def set_epoch(self, epoch: int) -> None:
        del epoch
        self._pending_start_batch = 0
        self._iter_offset = 0

    def set_start_batch(self, batch_offset: int) -> None:
        if batch_offset < 0:
            raise ValueError(f"batch_offset must be non-negative, got {batch_offset}")
        self._pending_start_batch = int(batch_offset)
        self._iter_offset = int(batch_offset)

    def state_dict(self) -> dict[str, Any]:
        return {"_rlinf_data_iter_offset": self._iter_offset}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        offset = int(state.get("_rlinf_data_iter_offset", state.get("iter_offset", 0)))
        self.set_start_batch(offset)

    def __iter__(self):
        torch_loader = _unwrap_torch_dataloader(self._data_loader)
        start_batch = self._pending_start_batch
        self._pending_start_batch = 0
        self._iter_offset = start_batch
        if torch_loader is None:
            return self._iterate_fallback(start_batch)

        sampler = getattr(torch_loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_start_batch"):
            sampler.set_start_batch(start_batch, torch_loader.batch_size)
            skip_batches = 0
        else:
            skip_batches = start_batch
        raw_iter = iter(torch_loader)
        return self._iterate_torch_batches(raw_iter, start_batch, skip_batches)

    def _iterate_torch_batches(
        self, raw_iter: Any, start_batch: int, skip_batches: int
    ):
        import jax
        import torch
        from openpi.models import model as _model

        sharding = getattr(self._data_loader, "_sharding", None)
        num_batches_cap = getattr(self._data_loader, "_num_batches", None)
        yielded = 0
        for batch_idx, batch in enumerate(raw_iter):
            if batch_idx < skip_batches:
                continue
            if (
                num_batches_cap is not None
                and (start_batch + yielded) >= num_batches_cap
            ):
                return
            if sharding is not None:
                batch = jax.tree.map(
                    lambda x: jax.make_array_from_process_local_data(sharding, x),
                    batch,
                )
            else:
                batch = jax.tree.map(torch.as_tensor, batch)
            obs = _model.Observation.from_dict(batch)
            actions = batch["actions"]
            yielded += 1
            self._iter_offset = start_batch + yielded
            if "action_loss_mask" in batch or "action_valid_steps" in batch:
                yield {
                    "observation": obs,
                    "actions": actions,
                    "action_loss_mask": batch.get("action_loss_mask"),
                    "action_valid_steps": batch.get("action_valid_steps"),
                }
            else:
                yield obs, actions

    def _iterate_fallback(self, start_batch: int):
        yielded = 0
        for batch_idx, item in enumerate(self._openpi_loader):
            if batch_idx < start_batch:
                continue
            yielded += 1
            self._iter_offset = start_batch + yielded
            yield item


def build_official_openpi_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[Any, Any]:
    """Build the SFT loader provided by OpenPI for a LeRobot dataset."""
    del rank
    import openpi.training.data_loader as openpi_data_loader

    config = build_official_openpi_sft_config(cfg, world_size, data_paths, eval_dataset)
    data_loader = openpi_data_loader.create_data_loader(
        config, framework="pytorch", shuffle=not eval_dataset
    )
    if _unwrap_torch_dataloader(getattr(data_loader, "_data_loader", None)) is not None:
        data_loader = FiniteOpenPIDataLoader(data_loader)
    return data_loader, data_loader.data_config()


def build_official_openpi_sft_config(
    cfg: Any,
    world_size: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> Any:
    """Resolve the shared model, normalization and dataset configuration."""
    repo_id = resolve_lerobot_repo_id(data_paths)
    if repo_id is None:
        raise ValueError(
            "OpenPI SFT requires data.train_data_paths to be set to a local "
            "dataset path or LeRobot repo id."
        )

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    model_cfg = cfg.actor.model
    batch_size = cfg.actor.micro_batch_size
    if eval_dataset:
        batch_size = cfg.actor.get("eval_batch_size", batch_size)

    data_kwargs = OmegaConf.select(model_cfg, "openpi_data", default=None)
    if data_kwargs is not None:
        data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
    if not norm_stats_path_from_data_kwargs(data_kwargs):
        select_openpi_norm_stats(None, norm_stats_path=None)

    config = get_openpi_config(
        model_cfg.openpi.config_name,
        model_path=model_cfg.model_path,
        batch_size=batch_size * world_size,
        repo_id=repo_id,
        data_kwargs=data_kwargs,
    )
    config = dataclasses.replace(
        config,
        num_workers=int(
            OmegaConf.select(cfg, "data.num_workers", default=config.num_workers)
        ),
        seed=int(OmegaConf.select(cfg, "actor.seed", default=config.seed)),
    )
    _validate_openpi_model_shape(model_cfg, config)

    return config


def get_official_openpi_sft_num_batches(data_loader: Any) -> int:
    """Return the inner PyTorch ``DataLoader`` length used by OpenPI."""
    openpi_loader = getattr(data_loader, "_data_loader", None)
    torch_loader = _unwrap_torch_dataloader(openpi_loader)
    if torch_loader is None:
        raise TypeError(
            "OpenPI dataloader does not expose an inner torch DataLoader; "
            "cannot infer steps per epoch from len()."
        )
    return len(torch_loader)


def is_official_openpi_sft_dataloader(data_loader: Any) -> bool:
    """Return whether ``data_loader`` has OpenPI's loader wrapper layout."""
    return getattr(data_loader, "_data_loader", None) is not None


def _validate_openpi_model_shape(model_cfg: Any, openpi_config: Any) -> None:
    """Keep the local Pi0 architecture consistent with the OpenPI config.

    The official loader sizes the SFT action window from
    ``TrainConfig.model.action_horizon``, not ``num_action_chunks`` (that field
    is the env-executed chunk). ``get_model`` already builds the network from
    the same TrainConfig unless YAML overrides ``openpi.action_horizon``.
    """
    yaml_horizon = OmegaConf.select(model_cfg, "openpi.action_horizon", default=None)
    official_horizon = int(openpi_config.model.action_horizon)
    if yaml_horizon is not None and int(yaml_horizon) != official_horizon:
        raise ValueError(
            "openpi SFT data uses TrainConfig.model.action_horizon="
            f"{official_horizon} from {model_cfg.openpi.config_name}; "
            f"openpi.action_horizon={int(yaml_horizon)} would build a different "
            "network. Unset it, or change the TrainConfig."
        )

    local_action_dim = int(model_cfg.openpi.model_action_dim)
    official_action_dim = int(openpi_config.model.action_dim)
    if local_action_dim != official_action_dim:
        raise ValueError(
            "openpi SFT model action dim must match the official OpenPI "
            f"config: actor.model.openpi.model_action_dim={local_action_dim}, "
            f"{model_cfg.openpi.config_name}.model.action_dim="
            f"{official_action_dim}."
        )
