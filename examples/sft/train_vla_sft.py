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

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile


def _guard_small_container_rootfs() -> None:
    """Redirect mutable caches & TMPDIR off small (<100 GiB) container root disks (e.g. 59 GiB /dev/vdb) onto /dev/shm."""
    try:
        if shutil.disk_usage("/").total >= 100 * (1 << 30):
            return
        shm = Path("/dev/shm")
        if not (shm.is_dir() and os.access(shm, os.W_OK) and shutil.disk_usage(shm).free >= 16 * (1 << 30)):
            return
    except OSError:
        return

    def _on_small_overlay(p: str) -> bool:
        try:
            cur = Path(p).expanduser()
            while cur != cur.parent:
                try:
                    if cur.exists():
                        break
                except OSError:
                    pass
                cur = cur.parent
            return not str(cur).startswith(("/dev/shm", "/vePFS")) and shutil.disk_usage(cur).total < 100 * (1 << 30)
        except OSError:
            return False

    base = Path(os.environ.get("SHM_GARY_ROOT", "/dev/shm/gary_h100"))
    vepfs_cache = Path("/vePFS/gary/.cache") if Path("/vePFS/gary").is_dir() else None
    defaults = {
        "OPENPI_DATA_HOME": (vepfs_cache / "openpi") if vepfs_cache else (base / "openpi"),
        "HF_HOME": (vepfs_cache / "huggingface") if vepfs_cache else (base / "huggingface"),
        "PIP_CACHE_DIR": (vepfs_cache / "pip") if vepfs_cache else (base / "pip"),
        "TMPDIR": base / "tmp",
        "XDG_CACHE_HOME": base / "xdg_cache",
        "HF_DATASETS_CACHE": base / "hf_datasets",
        "RLINF_HF_PARQUET_CACHE_DIR": base / "hf_datasets",
        "TORCH_HOME": base / "torch",
        "TRITON_CACHE_DIR": base / "triton",
        "TORCHINDUCTOR_CACHE_DIR": base / "inductor",
        "JAX_COMPILATION_CACHE_DIR": base / "jax_cache",
        "WANDB_DIR": base / "wandb",
        "WANDB_CACHE_DIR": base / "wandb_cache",
        "RAY_TEMP_DIR": base / "ray",
        "RAY_SPILL_DIR": base / "ray_spill",
    }
    for k, dst in defaults.items():
        val = os.environ.get(k, "").strip()
        if not val or _on_small_overlay(val):
            dst.mkdir(parents=True, exist_ok=True)
            os.environ[k] = str(dst)
            if k == "TMPDIR":
                try:
                    os.chmod(dst, 0o700)
                except OSError:
                    pass
                tempfile.tempdir = None


_guard_small_container_rootfs()

import hydra
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

mp.set_start_method("spawn", force=True)


@hydra.main(
    version_base="1.1", config_path="config", config_name="maniskill_ppo_openvlaoft"
)
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    OmegaConf.resolve(cfg)
    logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    # Create actor worker group
    actor_placement = component_placement.get_strategy("actor")

    if cfg.actor.training_backend == "fsdp" or cfg.actor.training_backend == "fsdp2":
        actor_group = FSDPVlaSftWorker.create_group(cfg).launch(
            cluster, name=cfg.actor.group_name, placement_strategy=actor_placement
        )

    else:
        raise ValueError(f"{cfg.actor.training_backend} backend is not supported yet")

    runner = SFTRunner(
        cfg=cfg,
        actor=actor_group,
    )

    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
