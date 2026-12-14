# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.config import validate_sft_cfg
from rlinf.data.datasets.multi_source_lerobot_v3 import (
    CONTROL_SOURCE_HIL_TAKEOVER,
    CONTROL_SOURCE_INJECTED_MISTAKE,
    CONTROL_SOURCE_POLICY,
    CONTROL_SOURCE_RULE_TAKEOVER,
    CONTROL_SOURCE_SCRIPTED_EXPERT,
    MultiSourceLeRobotV3Dataset,
    RLinfWeightedMixtureSampler,
    compute_masked_pi0_sft_loss,
    compute_rlinf_mixture_norm_stats,
)
from rlinf.data.datasets.openpi import tianji_sft_data_loader as tianji_loader


def _build_synthetic_v3_shard(
    root: Path,
    *,
    horizon: int,
    prompts: list[str],
    num_frames: int,
    state_offset: float,
    valid_steps: list[int] | None = None,
    frame_sources: list[int] | None = None,
    use_column_tasks: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cams = (
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    )
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "action_horizon": horizon,
        "prompt_mode": "subtask",
        "subtask_scheme": "fine",
        "total_frames": num_frames,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"shape": [16]},
            "action": {"shape": [horizon * 16]},
        },
    }
    meta_dir = root / "meta" / "episodes" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    if use_column_tasks:
        pq.write_table(
            pa.table(
                {
                    "task_index": list(range(len(prompts))),
                    "task": prompts,
                }
            ),
            root / "meta" / "tasks.parquet",
        )
    else:
        pd.DataFrame(
            {"task_index": list(range(len(prompts)))},
            index=pd.Index(prompts, name="task"),
        ).to_parquet(root / "meta" / "tasks.parquet")

    ep_row = {
        "episode_index": 0,
        "length": num_frames,
        "dataset_from_index": 0,
        "dataset_to_index": num_frames,
        "data/chunk_index": 0,
        "data/file_index": 0,
    }
    for c in cams:
        ep_row[f"videos/{c}/chunk_index"] = 0
        ep_row[f"videos/{c}/file_index"] = 0
        ep_row[f"videos/{c}/from_timestamp"] = 0.0
    pq.write_table(pa.Table.from_pylist([ep_row]), meta_dir / "file-000.parquet")

    states = []
    actions = []
    t_indices = []
    for i in range(num_frames):
        st = np.full((16,), state_offset + float(i), dtype=np.float32)
        ac = np.zeros((horizon, 16), dtype=np.float32)
        for h in range(horizon):
            ac[h] = st + float(h + 1) * 0.1
        states.append(st.tolist())
        actions.append(ac.reshape(horizon * 16).tolist())
        t_indices.append(i % len(prompts))

    cols: dict[str, list] = {
        "observation.state": states,
        "action": actions,
        "task_index": t_indices,
        "frame_index": list(range(num_frames)),
        "timestamp": [i / 30.0 for i in range(num_frames)],
    }
    if valid_steps is not None:
        cols["action_valid_steps"] = valid_steps
    if frame_sources is not None:
        cols["frame_source"] = frame_sources

    pq_file = root / "data" / "chunk-000" / "file-000.parquet"
    pq_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), pq_file)
    return root


def test_per_shard_prompt_isolation_tail_clamping_and_filtering(tmp_path):
    horizon = 6
    l0_dir = _build_synthetic_v3_shard(
        tmp_path / "l0",
        horizon=horizon,
        prompts=["l0_pick_chassis", "l0_place_wheel"],
        num_frames=8,
        state_offset=10.0,
        use_column_tasks=False,
    )
    dagger_dir = _build_synthetic_v3_shard(
        tmp_path / "dagger",
        horizon=horizon,
        prompts=["dagger_recover_wheel", "dagger_align_screw"],
        num_frames=6,
        state_offset=100.0,
        valid_steps=[6, 3, 2, 6, 4, 1],
        frame_sources=[
            CONTROL_SOURCE_POLICY,
            CONTROL_SOURCE_RULE_TAKEOVER,
            CONTROL_SOURCE_HIL_TAKEOVER,
            CONTROL_SOURCE_POLICY,
            CONTROL_SOURCE_SCRIPTED_EXPERT,
            CONTROL_SOURCE_HIL_TAKEOVER,
        ],
        use_column_tasks=True,
    )

    ds = MultiSourceLeRobotV3Dataset(
        [l0_dir, dagger_dir],
        [0.65, 0.35],
        horizon=horizon,
        require_expert_only_flags=[False, True],
        decode_videos=False,
    )
    # 8 L0 frames + 4 expert-only DAgger frames (indices 1, 2, 4, 5)
    assert ds.dataset_sizes == (8, 4)
    assert len(ds) == 12

    s_l0 = ds[0]
    assert s_l0["prompt"] == "l0_pick_chassis"
    assert int(s_l0["action_valid_steps"]) == 6
    assert bool(s_l0["action_loss_mask"].all())

    # First kept DAgger frame is raw index 1 (task_index=1 -> dagger_align_screw, valid_steps=3)
    s_dag = ds[8]
    assert s_dag["prompt"] == "dagger_align_screw"
    assert int(s_dag["action_valid_steps"]) == 3
    np.testing.assert_array_equal(
        s_dag["action_loss_mask"], np.array([True, True, True, False, False, False])
    )
    # Tail steps [3:] must be clamped equal to step [2]
    for h in range(3, horizon):
        np.testing.assert_allclose(s_dag["actions"][h], s_dag["actions"][2])


def test_mistake_source_hard_rejection(tmp_path):
    contaminated = _build_synthetic_v3_shard(
        tmp_path / "contaminated",
        horizon=4,
        prompts=["pick"],
        num_frames=4,
        state_offset=0.0,
        frame_sources=[
            CONTROL_SOURCE_SCRIPTED_EXPERT,
            CONTROL_SOURCE_INJECTED_MISTAKE,
            CONTROL_SOURCE_RULE_TAKEOVER,
            CONTROL_SOURCE_HIL_TAKEOVER,
        ],
    )
    with pytest.raises(ValueError, match="INJECTED_MISTAKE|Mistake"):
        MultiSourceLeRobotV3Dataset(
            [contaminated], [1.0], horizon=4, decode_videos=False
        )


def test_masked_loss_bit_identical_and_valid_horizon():
    torch.manual_seed(7)
    sq_err = torch.rand(4, 60, 32, dtype=torch.float32)

    # None or full horizon == bit-identical .mean()
    ref = sq_err.mean()
    assert torch.equal(compute_masked_pi0_sft_loss(sq_err), ref)
    assert torch.equal(
        compute_masked_pi0_sft_loss(
            sq_err, action_valid_steps=torch.tensor([60, 60, 60, 60])
        ),
        ref,
    )
    assert torch.equal(
        compute_masked_pi0_sft_loss(
            sq_err, action_loss_mask=torch.ones(4, 60, dtype=torch.bool)
        ),
        ref,
    )

    # Partial horizon mask zeros out tail errors completely
    err_with_huge_tail = sq_err.clone()
    err_with_huge_tail[:, 25:, :] = 1e6
    vk = torch.tensor([25, 10, 25, 5], dtype=torch.long)
    loss_vk = compute_masked_pi0_sft_loss(err_with_huge_tail, action_valid_steps=vk)

    mask = torch.arange(60)[None, :] < vk[:, None]
    loss_mask = compute_masked_pi0_sft_loss(err_with_huge_tail, action_loss_mask=mask)
    expected = torch.cat([sq_err[b, : int(vk[b])].reshape(-1) for b in range(4)]).mean()
    torch.testing.assert_close(loss_vk, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(loss_mask, expected, rtol=1e-6, atol=1e-6)


def test_weighted_sampler_ratio_sharding_and_resume(tmp_path):
    d0 = _build_synthetic_v3_shard(
        tmp_path / "s0", horizon=4, prompts=["a"], num_frames=120, state_offset=0.0
    )
    d1 = _build_synthetic_v3_shard(
        tmp_path / "s1", horizon=4, prompts=["b"], num_frames=40, state_offset=200.0
    )
    ds = MultiSourceLeRobotV3Dataset(
        [d0, d1], [0.65, 0.35], horizon=4, decode_videos=False
    )

    all_ranks = []
    for r in range(8):
        s = RLinfWeightedMixtureSampler(
            ds,
            num_samples_per_epoch=800,
            num_replicas=8,
            rank=r,
            seed=42,
            drop_last_batch_size=10,
        )
        s.set_epoch(3)
        idx = list(s)
        assert len(idx) == 100
        all_ranks.extend(idx)

    frac_d0 = sum(1 for i in all_ranks if i < 120) / len(all_ranks)
    assert abs(frac_d0 - 0.65) < 0.02

    # Verify set_start_batch O(1) mid-epoch fast-forward matches uninterrupted tail
    s_full = RLinfWeightedMixtureSampler(
        ds,
        num_samples_per_epoch=800,
        num_replicas=8,
        rank=2,
        seed=42,
        drop_last_batch_size=10,
    )
    s_full.set_epoch(5)
    full_seq = list(s_full)

    s_res = RLinfWeightedMixtureSampler(
        ds,
        num_samples_per_epoch=800,
        num_replicas=8,
        rank=2,
        seed=42,
        drop_last_batch_size=10,
    )
    s_res.set_epoch(5)
    s_res.set_start_batch(batch_offset=4, batch_size=10)
    assert list(s_res) == full_seq[40:]


def test_mixture_norm_stats_and_hydra_dagger_config(tmp_path, monkeypatch):
    d0 = _build_synthetic_v3_shard(
        tmp_path / "l0",
        horizon=60,
        prompts=["p0", "p1"],
        num_frames=10,
        state_offset=1.0,
    )
    d1 = _build_synthetic_v3_shard(
        tmp_path / "dag",
        horizon=60,
        prompts=["p1", "p2"],
        num_frames=8,
        state_offset=2.0,
        valid_steps=[30] * 8,
    )
    ns_path = tmp_path / "run_out" / "norm_stats.json"
    pr_path = tmp_path / "run_out" / "prompts.json"
    payload = compute_rlinf_mixture_norm_stats(
        [d0, d1], [0.65, 0.35], ns_path, prompts_out_path=pr_path, horizon=60
    )
    assert ns_path.is_file() and pr_path.is_file()
    assert len(payload["norm_stats"]["state"]["q01"]) == 16
    assert len(payload["norm_stats"]["actions"]["q99"]) == 16
    p_doc = json.loads(pr_path.read_text(encoding="utf-8"))
    assert set(p_doc["prompts"]) == {"p0", "p1", "p2"}

    # Validate Hydra config composition + validate_sft_cfg + build_tianji_sft_dataloader
    cfg_dir = Path(__file__).resolve().parents[2] / "examples" / "sft" / "config"
    monkeypatch.setenv("EMBODIED_PATH", str(cfg_dir.parent))
    monkeypatch.setenv("TIANJI_L0_DATA_PATH", str(d0))
    monkeypatch.setenv("TIANJI_DAGGER_DATA_PATH", str(d1))
    monkeypatch.setenv("TIANJI_SFT_NORM_STATS_PATH", str(ns_path))

    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        cfg = hydra.compose(
            config_name="tianji_joint_dagger_sft_openpi_pi05",
            overrides=[
                "actor.micro_batch_size=2",
                "actor.global_batch_size=16",
                "data.num_workers=0",
            ],
        )
    OmegaConf.set_struct(cfg, True)
    cfg = validate_sft_cfg(cfg)
    assert cfg.data.multi_source_enabled is True
    assert list(cfg.data.dataset_weights) == [0.65, 0.35]

    class _DummyDecoder:
        metadata = SimpleNamespace(average_fps=30)

        def __init__(self, path):
            self.path = path

        def __getitem__(self, frame):
            return np.zeros((224, 224, 3), dtype=np.uint8)

    monkeypatch.setattr(tianji_loader, "_video_decoder", _DummyDecoder)
    loader, _ = tianji_loader.build_tianji_sft_dataloader(
        cfg,
        world_size=2,
        rank=0,
        data_paths=cfg.data.train_data_paths,
        eval_dataset=False,
    )
    first_batch = next(iter(loader))
    assert isinstance(first_batch, dict)
    assert first_batch["actions"].shape == (2, 60, 32)
    assert first_batch["action_loss_mask"].shape == (2, 60)
    assert first_batch["action_valid_steps"].shape == (2,)


def test_cross_world_size_data_checkpoint_resume_advances_epoch_cleanly(tmp_path):
    """Resuming an 8-GPU data checkpoint on 16 or 24 GPUs must not raise IndexError."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    # Simulate an 8-GPU saved data.pt + rng.pt
    all_states_8 = [
        {"_rlinf_data_epoch": 2, "_rlinf_data_iter_offset": 17} for _ in range(8)
    ]
    all_rng_8 = [{"torch": i} for i in range(8)]
    torch.save(all_states_8, tmp_path / "data.pt")
    torch.save(all_rng_8, tmp_path / "rng.pt")

    recorded_epochs: list[int] = []

    class _DummyResumableLoader:
        def state_dict(self):
            return {"_rlinf_data_iter_offset": 0}

        def load_state_dict(self, st):
            raise AssertionError("Should not restore mismatched world_size offset")

        def set_epoch(self, ep: int):
            recorded_epochs.append(ep)

        def __iter__(self):
            return iter(["b0", "b1"])

    dummy_worker = SimpleNamespace(
        data_loader=_DummyResumableLoader(),
        data_iter=None,
        _world_size=24,
        _rank=19,
        _data_epoch=0,
        _data_iter_offset=0,
        global_step=15000,
        cfg=SimpleNamespace(actor=SimpleNamespace(seed=42)),
    )

    seeded_vals: list[int] = []
    with (
        patch("torch.distributed.barrier"),
        patch(
            "rlinf.workers.sft.fsdp_vla_sft_worker.seed_everything",
            side_effect=lambda s: seeded_vals.append(s),
        ),
    ):
        FSDPVlaSftWorker._load_data_checkpoint(dummy_worker, str(tmp_path))

    assert dummy_worker._data_epoch == 3
    assert dummy_worker._data_iter_offset == 0
    assert recorded_epochs == [3]
    assert next(dummy_worker.data_iter) == "b0"
    assert seeded_vals == [42 + 19 + 15000]
