# Copyright 2025 The RLinf Authors.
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

import dataclasses
import gc
import logging
import os
import queue
import threading
from abc import abstractmethod
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models import get_model
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import clear_memory


def _env_flag(name: str, default: bool = True) -> bool:
    """Parse boolean env var with default when unset or empty."""
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() not in ("0", "false", "no", "off")


def use_async_metrics() -> bool:
    """Whether to keep step metrics on GPU and report delayed by 1 step."""
    return torch.cuda.is_available() and _env_flag("RLINF_ASYNC_METRICS", default=True)


def _map_tree(fn, x):
    """Recursively apply ``fn`` to all ``torch.Tensor`` leaves in nested containers."""
    if isinstance(x, torch.Tensor):
        return fn(x)
    if isinstance(x, dict):
        return type(x)((k, _map_tree(fn, v)) for k, v in x.items())
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*[_map_tree(fn, v) for v in x])
    if isinstance(x, (list, tuple)):
        return type(x)(_map_tree(fn, v) for v in x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.replace(
            x,
            **{
                f.name: _map_tree(fn, getattr(x, f.name))
                for f in dataclasses.fields(x)
                if f.init
            },
        )
    return x


def _pin_tree(x):
    """Recursively pin all CPU tensors in ``x`` for non-blocking CUDA H2D copies."""
    if not torch.cuda.is_available():
        return x
    return _map_tree(
        lambda t: t.pin_memory()
        if (t.device.type == "cpu" and not t.is_pinned())
        else t,
        x,
    )


def _to_device_tree(x, device):
    """Recursively move all tensors in ``x`` to ``device`` with ``non_blocking=True``."""
    return _map_tree(
        lambda t: t.to(device, non_blocking=True) if t.device != device else t,
        x,
    )


class FSDPSftWorker(FSDPModelManager, Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)

        self.cfg = cfg
        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = Worker.torch_platform.current_device()

        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        # set the global batch size, micro batch size, eval batch size and gradient accumulation
        self.global_batch_size = self.cfg.actor.global_batch_size
        self.micro_batch_size = self.cfg.actor.micro_batch_size
        self.eval_batch_size = self.cfg.actor.get("eval_batch_size", 1)

        assert (
            self.global_batch_size % (self.micro_batch_size * self._world_size) == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.global_batch_size // self.micro_batch_size // self._world_size
        )

        # if train_data_paths is not set, the code will just eval the model
        if self.cfg.data.get("train_data_paths") is None:
            logging.warning("train_data_paths is not set, will just eval the model")
            assert self.cfg.data.get("val_data_paths") is not None, (
                "train_data_paths is not set, val_data_paths must be set"
            )
            self.data_loader = None
            self.data_iter = None
        else:
            node_local_rank = getattr(self, "_node_local_rank", -1)
            is_multi_rank_dist = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and self._world_size > 1
                and node_local_rank >= 0
            )
            if is_multi_rank_dist:
                if node_local_rank == 0:
                    self.data_loader, self.data_config = self.build_dataloader(
                        self.cfg.data.train_data_paths, eval_dataset=False
                    )
                torch.distributed.barrier()
                if node_local_rank != 0:
                    self.data_loader, self.data_config = self.build_dataloader(
                        self.cfg.data.train_data_paths, eval_dataset=False
                    )
                torch.distributed.barrier()
            else:
                self.data_loader, self.data_config = self.build_dataloader(
                    self.cfg.data.train_data_paths, eval_dataset=False
                )
            self.data_iter = iter(self.data_loader)

        if self.cfg.data.get("val_data_paths") is not None:
            self.eval_data_loader, self.eval_data_config = self.build_dataloader(
                self.cfg.data.val_data_paths, eval_dataset=True
            )
        else:
            self.eval_data_loader = None

        self.global_step = 0
        # set the dataloader epoch and data iter offset
        self._data_epoch = 0
        self._data_iter_offset = 0
        self._prefetch_q = None
        self._prefetch_stop = None
        self._pending_metrics = None
        self._gc_n = 0

    def init_worker(self):
        self._infer_total_training_steps()
        self.setup_model_and_optimizer()

        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()
            self.offload_optimizer()

    def _infer_total_training_steps(self) -> None:
        """Derive the scheduler horizon from an explicit null config value."""
        optim_cfg = self.cfg.actor.optim
        if (
            "total_training_steps" not in optim_cfg
            or optim_cfg.total_training_steps is not None
        ):
            return

        steps_per_epoch = self.get_max_steps_per_epoch()
        max_epochs = self.cfg.runner.get("max_epochs", -1)
        max_steps = self.cfg.runner.get("max_steps", -1)

        step_limits = []
        if max_epochs > 0:
            step_limits.append(steps_per_epoch * max_epochs)
        if max_steps >= 0:
            step_limits.append(max_steps)

        total_steps = min(step_limits) if step_limits else steps_per_epoch
        optim_cfg.total_training_steps = max(1, total_steps)

    def model_provider_func(self):
        model = get_model(self.cfg.actor.model)
        if model is not None:
            return model
        return super().model_provider_func()

    def set_global_step(self, global_step):
        self.global_step = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def get_max_steps_per_epoch(self):
        if self.data_loader is not None:
            return max(1, len(self.data_loader) // self.gradient_accumulation)
        return 0

    def run_eval(self):
        assert self.eval_data_loader is not None, "eval_data_loader is not set"

        # reset the eval_data_iter
        eval_data_iter = iter(self.eval_data_loader)

        with self.worker_timer():
            eval_step = len(eval_data_iter)
            eval_pbar = tqdm(
                initial=0,
                total=eval_step,
                desc="Evaluate Step",
                dynamic_ncols=True,
            )
            self.model.eval()
            total = eval_step * self.eval_batch_size
            correct = 0

            # get the next batch
            for _ in range(eval_step):
                correct += self.get_eval_model_output(next(eval_data_iter))
                eval_pbar.update(1)

            metrics = {
                "eval_accuracy": float(correct / max(1, total)),
            }
            metrics = all_reduce_dict(metrics, op=torch.distributed.ReduceOp.AVG)
            return metrics

    def _next_batch_sync(self):
        try:
            batch = next(self.data_iter)
            self._data_iter_offset += 1
        except StopIteration:
            self._data_epoch += 1
            logging.info(
                f"[INFO] data_iter exhausted, reset iterator self._data_epoch {self._data_epoch}"
            )
            forward_set_epoch(self.data_loader, self._data_epoch)
            self.data_iter = iter(self.data_loader)
            batch = next(self.data_iter)
            self._data_iter_offset = 1
        return batch

    def _stop_prefetch(self) -> None:
        """Stop the background pinned-memory prefetch thread, if running."""
        stop_ev = getattr(self, "_prefetch_stop", None)
        if stop_ev is not None:
            stop_ev.set()
        q = getattr(self, "_prefetch_q", None)
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        self._prefetch_q = None
        self._prefetch_stop = None

    def _next_batch(self):
        if not (torch.cuda.is_available() and _env_flag("RLINF_PREFETCH", default=True)):
            return self._next_batch_sync()

        if getattr(self, "_prefetch_q", None) is None:
            depth = max(1, int(os.environ.get("RLINF_PREFETCH_DEPTH", "2")))
            q: queue.Queue = queue.Queue(maxsize=depth)
            stop_ev = threading.Event()
            self._prefetch_q = q
            self._prefetch_stop = stop_ev
            dev = Worker.torch_platform.current_device()
            start_epoch = int(getattr(self, "_data_epoch", 0))
            start_offset = int(getattr(self, "_data_iter_offset", 0))

            def _worker():
                if torch.cuda.is_available():
                    torch.cuda.set_device(dev)
                fetch_epoch = start_epoch
                fetch_offset = start_offset
                while not stop_ev.is_set():
                    try:
                        try:
                            batch = next(self.data_iter)
                            fetch_offset += 1
                        except StopIteration:
                            fetch_epoch += 1
                            logging.info(
                                f"[INFO] data_iter exhausted, reset iterator self._data_epoch {fetch_epoch}"
                            )
                            forward_set_epoch(self.data_loader, fetch_epoch)
                            self.data_iter = iter(self.data_loader)
                            batch = next(self.data_iter)
                            fetch_offset = 1
                        item = ("ok", _pin_tree(batch), fetch_epoch, fetch_offset)
                    except BaseException as exc:  # noqa: BLE001
                        item = ("err", exc, fetch_epoch, fetch_offset)
                    while not stop_ev.is_set():
                        try:
                            q.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if item[0] == "err":
                        return

            threading.Thread(
                target=_worker, name="rlinf-prefetch", daemon=True
            ).start()
            logging.info(
                "[rlinf-speed] background pinned-memory prefetch enabled (depth=%d)",
                depth,
            )

        kind, val, epoch, offset = self._prefetch_q.get()
        if kind == "err":
            raise val
        self._data_epoch = epoch
        self._data_iter_offset = offset
        return _to_device_tree(val, Worker.torch_platform.current_device())

    def _metrics_to_host_async(self, metrics: dict[str, list[Any]]) -> dict[str, Any]:
        """Pack GPU/scalar metrics into one 1D GPU vector, all-reduce, and async copy to pinned host."""
        keys = sorted(metrics)
        dev = Worker.torch_platform.current_device()

        # Batch all pure-CPU scalar keys into a single pinned H2D transfer (0 CUDA syncs).
        cpu_only_keys: list[str] = []
        cpu_only_vals: list[float] = []
        for k in keys:
            v = metrics[k]
            if not any(torch.is_tensor(x) for x in v):
                cpu_only_keys.append(k)
                cpu_only_vals.append(float(np.mean(v)))

        cpu_gpu_map: dict[str, torch.Tensor] = {}
        if cpu_only_vals:
            cpu_vec = (
                torch.tensor(cpu_only_vals, dtype=torch.float32)
                .pin_memory()
                .to(dev, non_blocking=True)
            )
            for idx, k in enumerate(cpu_only_keys):
                cpu_gpu_map[k] = cpu_vec[idx]

        vals: list[torch.Tensor] = []
        for k in keys:
            if k in cpu_gpu_map:
                vals.append(cpu_gpu_map[k])
                continue
            v = metrics[k]
            t_list = [
                x.detach().to(device=dev, dtype=torch.float64).reshape(())
                if torch.is_tensor(x)
                else torch.tensor(float(x), dtype=torch.float64)
                .pin_memory()
                .to(dev, non_blocking=True)
                for x in v
            ]
            t_mean = (
                t_list[0] if len(t_list) == 1 else torch.stack(t_list).mean()
            ).to(torch.float32)
            vals.append(t_mean)

        vec = torch.stack(vals)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.AVG)
        host = torch.empty(vec.shape, dtype=vec.dtype, pin_memory=True)
        host.copy_(vec, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return {
            "step": self.global_step,
            "keys": keys,
            "host": host,
            "event": ev,
            "vec": vec,
        }

    def _collect_pending_metrics(self, pending: dict[str, Any] | None) -> dict[str, Any]:
        if pending is None:
            return {}
        if not pending["event"].query():
            pending["event"].synchronize()
        out = dict(zip(pending["keys"], pending["host"].tolist()))
        gn = out.get("grad_norm")
        if gn is not None and not np.isfinite(gn):
            logging.warning(
                f"[FSDP] Non-finite grad norm {gn} detected at step {pending['step']}. "
                "Optimizer step was skipped."
            )
        out["_metrics_step"] = pending["step"]
        return out

    def flush_train_metrics(self) -> dict[str, Any]:
        """Synchronize and return the last pending 1-step-delayed async metrics."""
        pending = getattr(self, "_pending_metrics", None)
        self._pending_metrics = None
        return self._collect_pending_metrics(pending)

    def _gc_tick(self) -> None:
        if not _env_flag("RLINF_GC_FREEZE", default=True):
            return
        n = getattr(self, "_gc_n", 0)
        self._gc_n = n + 1
        if n == 2:
            gc.collect()
            gc.freeze()
            logging.info(
                "[rlinf-speed] gc.freeze() after warmup step 2: %d objects frozen",
                gc.get_freeze_count(),
            )

    def _should_mark_cudagraph_step(self) -> bool:
        if os.environ.get("RLINF_CG_MARK_STEP") == "1":
            return True
        inner = getattr(self.model, "_fsdp_wrapped_module", self.model)
        return bool(getattr(inner, "_rlinf_cudagraph_blocks", False))

    def run_training(self):
        self._gc_tick()
        sd_step = os.environ.get("RLINF_SYNC_DEBUG_STEP")
        sync_debug = (
            sd_step is not None
            and torch.cuda.is_available()
            and self._rank == 0
            and int(sd_step) == self.global_step
        )
        if sync_debug:
            import warnings

            warnings.simplefilter("default")
            torch.cuda.set_sync_debug_mode("warn")
            logging.info("[rlinf-speed] CUDA sync debug ON at step %d", self.global_step)
        try:
            return self._run_training_impl()
        finally:
            if sync_debug:
                torch.cuda.set_sync_debug_mode("default")
                logging.info(
                    "[rlinf-speed] CUDA sync debug OFF after step %d", self.global_step
                )

    def _run_training_impl(self):
        with self.worker_timer("run_training"):
            self.model.train()

            metrics = {}
            async_metrics = use_async_metrics()
            mark_cg = self._should_mark_cudagraph_step()

            for idx in range(self.gradient_accumulation):
                # set the gradient accumulation backward_ctx
                backward_ctx = self.before_micro_batch(
                    self.model,
                    is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                )

                batch = self._next_batch()
                if mark_cg and hasattr(torch, "compiler") and hasattr(
                    torch.compiler, "cudagraph_mark_step_begin"
                ):
                    torch.compiler.cudagraph_mark_step_begin()

                loss, step_metrics = self.get_train_model_output(batch)
                append_to_dict(metrics, step_metrics)

                loss = loss / self.gradient_accumulation
                with backward_ctx:
                    self.grad_scaler.scale(loss).backward()

            # in one step do the optimizer step
            grad_norm, lr_list = self.optimizer_step()
            self.optimizer.zero_grad(set_to_none=True)

            self.lr_scheduler.step()
            lr_value = self.optimizer.param_groups[0]["lr"]
            if async_metrics and isinstance(grad_norm, torch.Tensor):
                grad_norm_value = grad_norm.detach()
            elif isinstance(grad_norm, torch.Tensor):
                grad_norm_value = float(grad_norm.detach().item())
            else:
                grad_norm_value = float(grad_norm)
            append_to_dict(
                metrics,
                {
                    "learning_rate": lr_value,
                    "grad_norm": grad_norm_value,
                },
            )

            if self.global_step > 0 and self.global_step % 1000 == 0:
                clear_memory()

            if async_metrics:
                pending = self._metrics_to_host_async(metrics)
                prev = getattr(self, "_pending_metrics", None)
                self._pending_metrics = pending
                return self._collect_pending_metrics(prev)

            train_metrics = {
                key: float(
                    np.mean(
                        [
                            x.detach().item() if torch.is_tensor(x) else x
                            for x in value
                        ]
                    )
                )
                for key, value in metrics.items()
            }
            train_metrics = all_reduce_dict(
                train_metrics, op=torch.distributed.ReduceOp.AVG
            )

            return train_metrics

    @abstractmethod
    def build_dataloader(self):
        raise NotImplementedError

    @abstractmethod
    def get_train_model_output(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_eval_model_output(self, batch: dict[str, Any]):
        raise NotImplementedError
