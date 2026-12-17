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

"""FSDP1 + TorchInductor CUDA Graphs backward stream synchronization fix.

PyTorch FSDP1 (``use_orig_params=True``) slices parameter views inside the
FSDP ``unshard_stream`` context, which causes Autograd to schedule the backward
``cat`` that reassembles flat gradients onto ``unshard_stream``. Meanwhile,
TorchInductor's ``CUDAGraphTreeManager`` replays the next layer's backward
CUDA graph immediately on the compute stream and reuses its private memory pool
(where ``record_stream`` does not protect CUDA graph pool allocations), silently
corrupting gradients.

``install_cg_wait_unshard_fix`` inserts a stream dependency
``torch.cuda.current_stream(dev).wait_stream(unshard_stream)`` before
``CUDAGraphTreeManager.run`` executes any ``BACKWARD`` graph, eliminating the
race with zero extra memory overhead and identical numerical outputs.
"""

from __future__ import annotations

import logging
import threading

import torch


def install_fsdp_view_stream_fix(logger=None) -> None:
    """Slice FSDP1 unsharded parameter views on the caller's compute stream.

    Alternative fix (``RLINF_CG_FSDP_FIX=1``): switches to the compute stream
    during ``FlatParamHandle._use_unsharded_views`` (metadata-only views, no GPU
    kernels) so Autograd schedules the backward gradient ``cat`` on the compute
    stream in order with CUDA graph replay.
    """
    import torch.distributed.fsdp._runtime_utils as ru
    from torch.distributed.fsdp._flat_param import FlatParamHandle

    if getattr(FlatParamHandle, "_rlinf_cg_view_fix", False):
        return

    tls = threading.local()
    orig_unshard = ru._unshard
    orig_views = FlatParamHandle._use_unsharded_views
    state = {"logged": False}

    def _unshard(st, handle, unshard_stream, pre_unshard_stream):
        prev = getattr(tls, "comp", None)
        tls.comp = st._device_handle.current_stream()
        try:
            return orig_unshard(st, handle, unshard_stream, pre_unshard_stream)
        finally:
            tls.comp = prev

    def _use_unsharded_views(self, as_params):
        comp = getattr(tls, "comp", None)
        if comp is not None and self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            if not state["logged"]:
                state["logged"] = True
                logging.info(
                    "[cg_fsdp_fix] switching FSDP view creation stream %s -> compute stream %s",
                    cur,
                    comp,
                )
            if cur != comp:
                with torch.cuda.stream(comp):
                    return orig_views(self, as_params)
        return orig_views(self, as_params)

    ru._unshard = _unshard
    FlatParamHandle._use_unsharded_views = _use_unsharded_views
    FlatParamHandle._rlinf_cg_view_fix = True
    log_fn = logger.info if logger is not None else logging.info
    log_fn("[cg_fsdp_fix] installed FSDP1 view compute-stream fix (mode=view)")


def install_cg_wait_unshard_fix(logger=None) -> None:
    """Wait on FSDP's ``unshard_stream`` before replaying ``BACKWARD`` CUDA graphs.

    Preferred fix (``RLINF_CG_FSDP_FIX=wait``): keeps FSDP view slicing intact
    and ensures the previous layer's gradient ``cat`` on ``unshard_stream`` has
    finished reading before the next backward CUDA graph writes into the
    CUDAGraph tree memory pool. Zero extra memory footprint.
    """
    import torch._inductor.cudagraph_trees as ct
    import torch.distributed.fsdp._runtime_utils as ru

    if getattr(ct.CUDAGraphTreeManager, "_rlinf_cg_wait_fix", False):
        return

    streams: dict[int, torch.cuda.Stream] = {}
    orig_unshard = ru._unshard

    def _unshard(st, handle, unshard_stream, pre_unshard_stream):
        streams[unshard_stream.device_index] = unshard_stream
        return orig_unshard(st, handle, unshard_stream, pre_unshard_stream)

    orig_run = ct.CUDAGraphTreeManager.run

    def run(self, new_inputs, function_id):
        if self.id_to_mode.get(function_id) == ct.CompilationMode.BACKWARD:
            unshard_stream = streams.get(self.device_index)
            if unshard_stream is not None:
                torch.cuda.current_stream(unshard_stream.device).wait_stream(
                    unshard_stream
                )
        return orig_run(self, new_inputs, function_id)

    ru._unshard = _unshard
    ct.CUDAGraphTreeManager.run = run
    ct.CUDAGraphTreeManager._rlinf_cg_wait_fix = True
    log_fn = logger.info if logger is not None else logging.info
    log_fn(
        "[cg_fsdp_fix] installed BACKWARD CUDA graph wait_stream(unshard_stream) fix (mode=wait)"
    )
