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

from typing import Any


def _iter_wrapped_dataloaders(data_loader: Any):
    """Yield ``data_loader`` and any nested OpenPI / PyTorch loader wrappers."""
    seen: set[int] = set()
    stack = [data_loader]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attr in ("torch_loader", "_data_loader"):
            inner = getattr(current, attr, None)
            if inner is not None and id(inner) not in seen:
                stack.append(inner)


def _forward_dataset_set_epoch(dataset: Any, epoch: int) -> None:
    seen: set[int] = set()
    current = dataset
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "set_epoch"):
            current.set_epoch(epoch)
        current = getattr(current, "_dataset", None) or getattr(
            current, "dataset", None
        )


def forward_set_epoch(data_loader: Any, epoch: int) -> None:
    """Forward ``set_epoch`` to the wrapped loader, sampler, and dataset when present."""
    for loader in _iter_wrapped_dataloaders(data_loader):
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        sampler = getattr(loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        dataset = getattr(loader, "dataset", None)
        if dataset is not None:
            _forward_dataset_set_epoch(dataset, epoch)
