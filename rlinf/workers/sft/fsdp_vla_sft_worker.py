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
import logging
import os
from typing import Any

import torch
from omegaconf import DictConfig
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.config import SupportedModel
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.utils import get_rng_state, seed_everything, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker, use_async_metrics


def _is_openpi_resumable_dataloader(data_loader: Any) -> bool:
    if data_loader is None or isinstance(data_loader, StatefulDataLoader):
        return False
    if hasattr(data_loader, "state_dict") and hasattr(data_loader, "load_state_dict"):
        return True
    return getattr(data_loader, "_data_loader", None) is not None


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

    def init_worker(self):
        # SFT forwards draw augmentation, noise and time from the global RNGs;
        # seed them per rank so runs follow actor.seed.
        seed_everything(self.cfg.actor.seed + self._rank)
        super().init_worker()

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi import (
                build_openpi_sft_dataloader,
            )

            return build_openpi_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.LINGBOTVLA:
            from rlinf.models.embodiment.lingbotvla.sft_builder import (
                build_lingbot_sft_dataloader,
            )

            return build_lingbot_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.DREAMZERO:
            from rlinf.data.datasets.dreamzero import (
                build_dreamzero_sft_dataloader,
            )

            return build_dreamzero_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.COSMOS3:
            from rlinf.data.datasets.cosmos3 import (
                build_cosmos3_sft_dataloader,
            )

            return build_cosmos3_sft_dataloader(self.cfg, data_paths, eval_dataset)
        elif model_type == SupportedModel.EVO1:
            from rlinf.models.embodiment.evo1.sft_builder import (
                build_evo1_sft_dataloader,
            )

            return build_evo1_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.FASTWAM:
            from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

            return build_fastwam_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def get_eval_model_output(self, batch: dict[str, Any]):
        # now the eval is not supported for embodied sft
        raise NotImplementedError("eval is not supported for embodied sft right now.")

    def get_train_model_output(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        with self.amp_context:
            output = self.model(forward_type=ForwardType.SFT, data=batch)

        if isinstance(output, torch.Tensor):
            loss = output
        else:
            loss = output["loss"]

        async_metrics = use_async_metrics()
        step_metrics: dict[str, Any] = {
            "loss": loss.detach() if async_metrics else loss.detach().item()
        }
        if isinstance(output, dict):
            for key, value in output.items():
                if key == "loss":
                    continue
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        step_metrics[key] = (
                            value.detach() if async_metrics else value.detach().item()
                        )
                elif isinstance(value, (float, int)):
                    step_metrics[key] = value
        return loss, step_metrics

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        self._save_data_checkpoint(save_path)

    def _save_data_checkpoint(self, save_path: str) -> None:
        """Save per-rank data order and RNG state alongside the model checkpoint."""
        state: dict[str, Any] | None = None
        if isinstance(self.data_loader, StatefulDataLoader):
            state = self.data_loader.state_dict()
            state["_rlinf_data_epoch"] = self._data_epoch
            state["_rlinf_data_iter_offset"] = getattr(self, "_data_iter_offset", 0)
        elif _is_openpi_resumable_dataloader(self.data_loader):
            loader_state = (
                dict(self.data_loader.state_dict())
                if hasattr(self.data_loader, "state_dict")
                else {}
            )
            worker_offset = int(getattr(self, "_data_iter_offset", 0))
            loader_offset = int(
                loader_state.get("_rlinf_data_iter_offset", worker_offset)
            )
            # When background prefetch is active, loader_state may be ahead by
            # the prefetch queue depth; worker_offset tracks exact consumed batches.
            if getattr(self, "_prefetch_q", None) is not None:
                iter_offset = worker_offset
            else:
                iter_offset = loader_offset if loader_offset > 0 else worker_offset
            state = {
                **loader_state,
                "_rlinf_data_epoch": int(self._data_epoch),
                "_rlinf_data_iter_offset": iter_offset,
            }

        if state is None:
            return

        all_states = [None] * self._world_size
        torch.distributed.all_gather_object(all_states, state)

        if self._rank == 0:
            torch.save(all_states, os.path.join(save_path, "data.pt"))

        torch.distributed.barrier()

        rng_state = get_rng_state()
        all_rng_states = [None] * self._world_size
        torch.distributed.all_gather_object(all_rng_states, rng_state)
        if self._rank == 0:
            torch.save(all_rng_states, os.path.join(save_path, "rng.pt"))

        torch.distributed.barrier()

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)
        self._load_data_checkpoint(load_path)

    def _load_data_checkpoint(self, load_path: str) -> None:
        """Restore data order before the RNG state used by the next model forward."""
        stop_prefetch = getattr(self, "_stop_prefetch", None)
        if callable(stop_prefetch):
            stop_prefetch()
        is_stateful = isinstance(self.data_loader, StatefulDataLoader)
        is_openpi = _is_openpi_resumable_dataloader(self.data_loader)
        if not (is_stateful or is_openpi):
            return

        data_path = os.path.join(load_path, "data.pt")
        if not os.path.exists(data_path):
            logging.warning(
                "No data checkpoint found at %s; keeping fresh dataloader iterator.",
                data_path,
            )
            return

        all_states = torch.load(data_path, weights_only=False)
        if len(all_states) != self._world_size:
            saved_epoch = (
                int(all_states[0].get("_rlinf_data_epoch", 0))
                if len(all_states) > 0 and isinstance(all_states[0], dict)
                else 0
            )
            if self._rank == 0:
                logging.warning(
                    "Data checkpoint world_size=%d differs from current world_size=%d; "
                    "advancing to fresh shuffled epoch %d instead of restoring per-rank offsets.",
                    len(all_states),
                    self._world_size,
                    saved_epoch + 1,
                )
            self._data_epoch = saved_epoch + 1
            self._data_iter_offset = 0
            forward_set_epoch(self.data_loader, self._data_epoch)
            self.data_iter = iter(self.data_loader)
        else:
            state = dict(all_states[self._rank])
            self._data_epoch = int(state.pop("_rlinf_data_epoch", 0))
            iter_offset = int(state.pop("_rlinf_data_iter_offset", 0))
            self._data_iter_offset = iter_offset
            forward_set_epoch(self.data_loader, self._data_epoch)

            if is_stateful:
                self.data_loader.load_state_dict(state)
                self.data_iter = iter(self.data_loader)
            else:
                if hasattr(self.data_loader, "load_state_dict"):
                    self.data_loader.load_state_dict(
                        {"_rlinf_data_iter_offset": iter_offset, **state}
                    )
                else:
                    openpi_loader = getattr(self.data_loader, "_data_loader", None)
                    torch_loader = getattr(
                        openpi_loader, "_data_loader", None
                    ) or getattr(openpi_loader, "torch_loader", None)
                    sampler = getattr(torch_loader, "sampler", None)
                    if sampler is not None and hasattr(sampler, "set_start_batch"):
                        sampler.set_start_batch(iter_offset, torch_loader.batch_size)
                self.data_iter = iter(self.data_loader)

        rng_path = os.path.join(load_path, "rng.pt")
        if os.path.exists(rng_path):
            all_rng_states = torch.load(rng_path, weights_only=False)
            if len(all_rng_states) == self._world_size:
                set_rng_state(all_rng_states[self._rank])
            else:
                seed_everything(
                    int(self.cfg.actor.seed) + self._rank + int(self.global_step)
                )

        torch.distributed.barrier()

    def get_max_steps_per_epoch(self):
        if self.data_loader is None:
            return 0
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi import (
                get_official_openpi_sft_num_batches,
                is_official_openpi_sft_dataloader,
            )

            num_batches = (
                get_official_openpi_sft_num_batches(self.data_loader)
                if is_official_openpi_sft_dataloader(self.data_loader)
                else len(self.data_loader)
            )
        else:
            return super().get_max_steps_per_epoch()
        return max(1, num_batches // self.gradient_accumulation)
