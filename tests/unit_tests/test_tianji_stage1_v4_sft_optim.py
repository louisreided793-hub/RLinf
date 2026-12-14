# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""CPU-only unit tests for Stage-1 v4 Pi0.5 SFT optimizations (docs/data_recipe.md §8.3)."""

from __future__ import annotations

import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import hydra
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf

from rlinf.config import validate_sft_cfg
from rlinf.data.datasets.multi_source_lerobot_v3 import (
    JOINT_ARM_DIMS,
    JOINT_GRIPPER_DIMS,
    build_tianji_16d_action_dim_weights,
    compute_masked_pi0_sft_loss,
    compute_rlinf_mixture_norm_stats,
)
from rlinf.data.datasets.openpi import tianji_sft_data_loader as tianji_loader
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi import get_model
from rlinf.models.embodiment.openpi.dataconfig import tianji_dataconfig as tianji_dc
from rlinf.models.embodiment.openpi.modules import (
    gemma,
    model as openpi_model_mod,
    siglip,
    utils,
)
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_v3_shard(
    root: Path,
    *,
    horizon: int = 60,
    num_frames: int = 8,
    valid_steps: list[int] | None = None,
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
        "subtask_scheme": "fine30",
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

    prompts = [
        "Pick up the toy bulldozer from the front-right bay of the car tray with the left arm and move it to the work area.",
        "Extract wheel 1 from the rightmost rod of the wheel tray with the right arm.",
    ]
    pd.DataFrame(
        {"task_index": list(range(len(prompts)))},
        index=pd.Index(prompts, name="task"),
    ).to_parquet(root / "meta" / "tasks.parquet")

    ep_row: dict[str, Any] = {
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
        st = np.linspace(-0.2, 0.2, 16, dtype=np.float32) + 0.01 * float(i)
        st[7] = 0.25 + 0.05 * float(i % 4)
        st[15] = 0.70 - 0.05 * float(i % 4)
        ac = np.repeat(st[None, :], horizon, axis=0)
        for h in range(horizon):
            ac[h, list(JOINT_ARM_DIMS)] += 0.002 * float(h + 1)
            ac[h, 7] = min(0.90, st[7] + 0.10)
            ac[h, 15] = max(0.15, st[15] - 0.10)
        states.append(st.tolist())
        actions.append(ac.reshape(horizon * 16).tolist())
        t_indices.append(i % len(prompts))

    cols: dict[str, Any] = {
        "observation.state": states,
        "action": actions,
        "task_index": t_indices,
        "frame_index": list(range(num_frames)),
        "timestamp": [i / 30.0 for i in range(num_frames)],
    }
    if valid_steps is not None:
        cols["action_valid_steps"] = valid_steps

    pq_file = root / "data" / "chunk-000" / "file-000.parquet"
    pq_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), pq_file)
    return root


def _patch_tiny_openpi_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(utils, "_torch_compile_enabled", False)
    monkeypatch.setattr(
        siglip,
        "_decode_variant",
        lambda variant: {
            "width": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_dim": 64,
            "patch_size": (14, 14),
        },
    )


def _build_tiny_sft_pi0(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    horizon: int = 12,
    max_token_len: int = 16,
    norm_stats_path: Path | None = None,
    openpi_overrides: dict[str, Any] | None = None,
) -> tuple[Pi0, Pi0Config]:
    _patch_tiny_openpi_backbone(monkeypatch)
    ckpt_dir = tmp_path / "tiny_pi05_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pi0_cfg = Pi0Config(
        dtype="float32",
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=horizon,
        action_dim=32,
        max_token_len=max_token_len,
        discrete_state_input=True,
    )
    weight_file = ckpt_dir / "full_weights.pt"
    if not weight_file.is_file():
        torch.manual_seed(11)
        src = Pi0(pi0_cfg, num_steps=2, action_env_dim=16, action_chunk=horizon)
        torch.save(src.state_dict(), weight_file)

    openpi_dict: dict[str, Any] = {
        "task": "sft",
        "torch_compile": False,
        "embed_dtype": "fp32",
        "model_action_dim": 32,
        "action_horizon": horizon,
        "action_chunk": horizon,
        "action_env_dim": 16,
        "paligemma_variant": "dummy",
        "action_expert_variant": "dummy",
        "max_token_len": max_token_len,
        "discrete_state_input": True,
        "use_action_loss_mask": True,
        "non_wrist_crop_scale": 1.0,
        "non_wrist_max_rot_deg": 0.0,
        "color_jitter_bcs": [0.0, 0.0, 0.0],
    }
    if openpi_overrides:
        openpi_dict.update(openpi_overrides)

    cfg_dict: dict[str, Any] = {
        "model_type": "openpi",
        "pi05": True,
        "model_path": str(ckpt_dir),
        "precision": "fp32",
        "is_lora": False,
        "action_dim": 16,
        "num_action_chunks": horizon,
        "num_steps": 2,
        "openpi": openpi_dict,
    }
    if norm_stats_path is not None:
        cfg_dict["openpi_data"] = {"norm_stats_path": str(norm_stats_path)}

    model = get_model(OmegaConf.create(cfg_dict)).train()
    return model, pi0_cfg


# ============================================================================
# 1. :16 vs :32 Slicing Eliminates Dummy-Dim Loss & Gradient Contamination
# ============================================================================


def test_sft_loss_slicing_16d_vs_32d_eliminates_dummy_dim_contamination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch.manual_seed(42)
    sq_clean = torch.rand(3, 60, 32, dtype=torch.float32)
    sq_contaminated = sq_clean.clone()
    sq_contaminated[:, :, 16:] = 1.0e6

    # Bit-identical fast path on :16 when weights/masks are inactive
    loss_16 = compute_masked_pi0_sft_loss(sq_contaminated, action_env_dim=16)
    assert torch.equal(loss_16, sq_clean[:, :, :16].mean())
    loss_32 = compute_masked_pi0_sft_loss(sq_contaminated)
    assert float(loss_32.item()) > 1.0e5

    # End-to-end Pi0.sft_forward & gradient isolation check
    model_16, pi0_cfg = _build_tiny_sft_pi0(
        monkeypatch,
        tmp_path,
        horizon=8,
        openpi_overrides={"slice_to_action_env_dim": True},
    )
    model_32, _ = _build_tiny_sft_pi0(
        monkeypatch,
        tmp_path,
        horizon=8,
        openpi_overrides={"slice_to_action_env_dim": False},
    )
    assert model_16.slice_to_action_env_dim is True
    assert model_32.slice_to_action_env_dim is False

    obs = pi0_cfg.fake_obs(batch_size=2)
    act_clean = torch.zeros(2, 8, 32, dtype=torch.float32)
    act_clean[:, :, :16] = 0.25
    act_dummy_corrupt = act_clean.clone()
    act_dummy_corrupt[:, :, 16:] = 500.0

    torch.manual_seed(999)
    loss16_clean = model_16(
        forward_type=ForwardType.SFT,
        data={"observation": obs, "actions": act_clean},
    )
    model_16.zero_grad(set_to_none=True)
    loss16_clean.backward()
    grad16_head_clean = model_16.action_out_proj.weight.grad[:16].detach().clone()
    assert float(model_16.action_out_proj.weight.grad[16:].abs().max().item()) == 0.0
    assert float(model_16.action_out_proj.bias.grad[16:].abs().max().item()) == 0.0

    torch.manual_seed(999)
    loss16_corrupt = model_16(
        forward_type=ForwardType.SFT,
        data={"observation": obs, "actions": act_dummy_corrupt},
    )
    # Wait: x_t = t * noise + (1 - t) * actions feeds noisy_actions into action_in_proj;
    # test _reduce_sft_loss directly on identical forward per_element_loss AND verify head grad[:16] 2x scale vs 32D!
    torch.manual_seed(999)
    per_elem = model_16.compute_loss(obs, act_clean, train=True)
    per_elem_corrupt = per_elem.clone()
    per_elem_corrupt[:, :, 16:] = per_elem_corrupt[:, :, 16:] + 1.0e5
    red_16_a = model_16._reduce_sft_loss(per_elem, use_action_chunk_loss=False)
    red_16_b = model_16._reduce_sft_loss(per_elem_corrupt, use_action_chunk_loss=False)
    torch.testing.assert_close(red_16_a, red_16_b, atol=0.0, rtol=0.0)

    torch.manual_seed(999)
    loss32_clean = model_32(
        forward_type=ForwardType.SFT,
        data={"observation": obs, "actions": act_clean},
    )
    model_32.zero_grad(set_to_none=True)
    loss32_clean.backward()
    grad32_head_clean = model_32.action_out_proj.weight.grad[:16].detach().clone()

    # Slicing :16 eliminates the 2x denominator dilution from dummy dims 16..31!
    torch.testing.assert_close(grad16_head_clean, 2.0 * grad32_head_clean, rtol=1e-5, atol=1e-6)
    assert float(loss16_corrupt.item()) < 1e4  # bounded vs 32D MSE blowup
    torch.manual_seed(999)
    loss32_corrupt = model_32(
        forward_type=ForwardType.SFT,
        data={"observation": obs, "actions": act_dummy_corrupt},
    )
    assert float(loss32_corrupt.item()) > 5.0e4


# ============================================================================
# 2. 16D Action Dim Weights (Span Power alpha=0.5 + Gripper 2.0x) & Anchored Quantiles
# ============================================================================


def test_build_tianji_16d_action_dim_weights_and_anchor_gripper_quantiles(
    tmp_path: Path,
) -> None:
    # Legacy zero-overhead fast path
    assert (
        build_tianji_16d_action_dim_weights(
            gripper_loss_weight=1.0, action_span_weight_power=0.0
        )
        is None
    )

    # Asymmetric left-arm (span=0.36) vs right-arm (span=1.44 -> 4x) action quantiles
    ns_file = tmp_path / "asymmetric_norm_stats.json"
    q01 = [-0.18] * 7 + [0.22] + [-0.72] * 7 + [0.05]
    q99 = [0.18] * 7 + [0.98] + [0.72] * 7 + [0.95]
    ns_file.write_text(
        json.dumps({"norm_stats": {"actions": {"q01": q01, "q99": q99}}}),
        encoding="utf-8",
    )

    w = build_tianji_16d_action_dim_weights(
        gripper_loss_weight=2.0,
        action_span_weight_power=0.5,
        norm_stats_path=ns_file,
        action_env_dim=16,
    )
    assert w is not None and w.shape == (16,) and w.dtype == torch.float32
    assert float(w.mean().item()) == pytest.approx(1.0, abs=1e-6)

    joint_idx = list(JOINT_ARM_DIMS)
    # Right arm span is 4x left arm span -> alpha=0.5 gives sqrt(4) = 2.0x joint weight
    for d_left, d_right in zip(range(0, 7), range(8, 15)):
        assert float((w[d_right] / w[d_left]).item()) == pytest.approx(2.0, rel=1e-5)

    # Gripper dims (7, 15) equal 2.0x the mean arm-joint weight
    mean_joint_w = float(w[joint_idx].mean().item())
    assert float(w[7].item()) == pytest.approx(2.0 * mean_joint_w, rel=1e-5)
    assert float(w[15].item()) == pytest.approx(2.0 * mean_joint_w, rel=1e-5)

    # Verify anchor_gripper_quantiles=True API & --anchor-gripper-quantiles CLI
    shard = _write_synthetic_v3_shard(tmp_path / "v3_shard", horizon=10, num_frames=6)
    raw_ns_out = tmp_path / "raw_ns.json"
    anc_ns_out = tmp_path / "anchored_ns.json"
    cli_ns_out = tmp_path / "cli_anchored_ns.json"

    raw_payload = compute_rlinf_mixture_norm_stats(
        [shard], [1.0], raw_ns_out, horizon=10, anchor_gripper_quantiles=False
    )
    assert raw_payload["norm_stats"]["state"]["q01"][7] > 0.10
    assert raw_payload["norm_stats"]["state"]["q99"][7] < 0.90

    anc_payload = compute_rlinf_mixture_norm_stats(
        [shard], [1.0], anc_ns_out, horizon=10, anchor_gripper_quantiles=True
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "rlinf/data/datasets/multi_source_lerobot_v3.py"),
            "--dataset-dirs",
            str(shard),
            "--dataset-weights",
            "1.0",
            "--horizon",
            "10",
            "--out-norm-stats",
            str(cli_ns_out),
            "--anchor-gripper-quantiles",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_payload = json.loads(cli_ns_out.read_text(encoding="utf-8"))
    for payload in (anc_payload, cli_payload):
        for sec in ("state", "actions"):
            for gd in JOINT_GRIPPER_DIMS:
                assert payload["norm_stats"][sec]["q01"][gd] == 0.0
                assert payload["norm_stats"][sec]["q99"][gd] == 1.0


# ============================================================================
# 3. Horizon Decay (tau=35.0) & Velocity Regularization Boundary-Safe pair_mask
# ============================================================================


def test_horizon_decay_and_velocity_loss_boundary_safe_pair_mask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Step 0 vs Step 35 exponential decay ratio == exp(1.0) & scale invariance on constant error
    step_probe = torch.zeros(1, 60, 16, dtype=torch.float32)
    step_probe[:, 0, :] = 1.0
    l_step0 = compute_masked_pi0_sft_loss(step_probe, horizon_decay_tau=35.0)

    step_probe_35 = torch.zeros(1, 60, 16, dtype=torch.float32)
    step_probe_35[:, 35, :] = 1.0
    l_step35 = compute_masked_pi0_sft_loss(step_probe_35, horizon_decay_tau=35.0)
    assert float((l_step0 / l_step35).item()) == pytest.approx(float(np.exp(1.0)), rel=1e-5)

    const_probe = torch.full((3, 60, 32), 0.42, dtype=torch.float32)
    const_probe[:, :, 16:] = 999.0
    l_const = compute_masked_pi0_sft_loss(
        const_probe,
        action_valid_steps=torch.tensor([60, 24, 5]),
        action_env_dim=16,
        horizon_decay_tau=35.0,
    )
    assert float(l_const.item()) == pytest.approx(0.42, abs=1e-6)

    # Full Pi0 velocity consistency test with clamped tail steps (valid_steps = [12, 5, 1])
    ns_file = tmp_path / "vel_ns.json"
    ns_file.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "actions": {
                        "q01": [-0.2] * 7 + [0.0] + [-0.6] * 7 + [0.0],
                        "q99": [0.2] * 7 + [1.0] + [0.6] * 7 + [1.0],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    model, pi0_cfg = _build_tiny_sft_pi0(
        monkeypatch,
        tmp_path,
        horizon=12,
        norm_stats_path=ns_file,
        openpi_overrides={
            "slice_to_action_env_dim": True,
            "gripper_loss_weight": 2.0,
            "action_span_weight_power": 0.5,
            "horizon_decay_tau": 35.0,
            "vel_loss_weight": 0.20,
        },
    )
    obs = pi0_cfg.fake_obs(batch_size=3)
    actions_base = torch.randn(3, 12, 32, generator=torch.Generator().manual_seed(77)) * 0.2
    valid_steps = torch.tensor([12, 5, 1], dtype=torch.long)
    loss_mask = torch.arange(12)[None, :] < valid_steps[:, None]

    # Verify compute_loss default return shape is unchanged [B, H, 32], while return_vel_sq_error=True
    # runs only ONE LLM forward pass and returns ([B, H, 32], [B, H-1, 32]).
    llm_calls = 0
    orig_llm_forward = model.llm.forward

    def _counted_llm(*args, **kwargs):
        nonlocal llm_calls
        llm_calls += 1
        return orig_llm_forward(*args, **kwargs)

    monkeypatch.setattr(model.llm, "forward", _counted_llm)
    default_sq = model.compute_loss(obs, actions_base, train=False)
    assert isinstance(default_sq, torch.Tensor) and default_sq.shape == (3, 12, 32)
    assert llm_calls == 1

    llm_calls = 0
    out_dict = model(
        forward_type=ForwardType.SFT,
        data={
            "observation": obs,
            "actions": actions_base,
            "action_valid_steps": valid_steps,
            "action_loss_mask": loss_mask,
        },
    )
    assert llm_calls == 1, "Velocity loss must reuse single forward pass (0 extra LLM calls)"
    assert isinstance(out_dict, dict)
    assert set(out_dict.keys()) == {"loss", "sft_pos_loss", "sft_vel_loss"}
    expected_total = float(out_dict["sft_pos_loss"].item()) + 0.20 * float(
        out_dict["sft_vel_loss"].item()
    )
    assert float(out_dict["loss"].item()) == pytest.approx(expected_total, rel=1e-6)

    # Verify boundary safety: test _reduce_sft_loss & _reduce_sft_vel_loss directly on identical
    # v_t / u_t where u_t[:, k, :] has huge step discontinuity at valid_steps - 1 -> valid_steps (k=4 -> k=5)
    # and across k >= valid_steps!
    gen = torch.Generator().manual_seed(314)
    v_pred = torch.randn(3, 12, 32, generator=gen)
    u_clean = torch.randn(3, 12, 32, generator=gen)
    u_tail_spike = u_clean.clone()
    # Sample 1 has valid_steps = 5 (valid indices 0..4); corrupt index 5..11 -> boundary pair (4, 5) MUST be masked out!
    u_tail_spike[1, 5:, :] = torch.tensor(
        [800.0 if (k % 2 == 0) else -800.0 for k in range(5, 12)], dtype=torch.float32
    )[:, None]
    # Sample 2 has valid_steps = 1 (valid index 0 only); corrupt index 1..11 -> boundary pair (0, 1) MUST be masked out!
    u_tail_spike[2, 1:, :] = 1200.0

    u_clean_req = u_clean.clone().requires_grad_(True)
    u_spike_req = u_tail_spike.clone().requires_grad_(True)

    def _pos_and_vel(u_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_err = torch.square(v_pred - u_tensor)
        v_err = torch.square(
            (v_pred[:, 1:] - v_pred[:, :-1]) - (u_tensor[:, 1:] - u_tensor[:, :-1])
        )
        p_loss = model._reduce_sft_loss(
            p_err,
            use_action_chunk_loss=False,
            action_valid_steps=valid_steps,
            action_loss_mask=loss_mask,
        )
        v_loss = model._reduce_sft_vel_loss(
            v_err,
            use_action_chunk_loss=False,
            action_valid_steps=valid_steps,
            action_loss_mask=loss_mask,
        )
        return p_loss, v_loss

    p_clean, v_clean = _pos_and_vel(u_clean_req)
    p_spike, v_spike = _pos_and_vel(u_spike_req)
    torch.testing.assert_close(p_clean, p_spike, atol=0.0, rtol=0.0)
    torch.testing.assert_close(v_clean, v_spike, atol=0.0, rtol=0.0)

    (p_spike + 0.20 * v_spike).backward()
    assert u_spike_req.grad is not None
    # Sample 1 valid prefix 0..4 has non-zero grad; clamped tail 5..11 has EXACTLY 0 grad!
    assert float(u_spike_req.grad[1, :5, :16].abs().max().item()) > 0.0
    assert float(u_spike_req.grad[1, 5:, :].abs().max().item()) == 0.0
    # Sample 2 valid prefix 0 has non-zero pos grad; tail 1..11 has EXACTLY 0 grad!
    assert float(u_spike_req.grad[2, :1, :16].abs().max().item()) > 0.0
    assert float(u_spike_req.grad[2, 1:, :].abs().max().item()) == 0.0
    # Padded dims 16..31 have EXACTLY 0 grad everywhere!
    assert float(u_spike_req.grad[:, :, 16:].abs().max().item()) == 0.0

    # When vel_loss_weight <= 0.0, sft_forward returns a plain Tensor for backward compatibility
    model.vel_loss_weight = 0.0
    plain_out = model(
        forward_type=ForwardType.SFT,
        data={"observation": obs, "actions": actions_base, "action_loss_mask": loss_mask},
    )
    assert isinstance(plain_out, torch.Tensor) and plain_out.ndim == 0


# ============================================================================
# 4. Calibrated Workstation Spatial Aug (0.985 / 1.0 deg) & ColorJitter (0.15, 0.20, 0.25)
# ============================================================================


def test_calibrated_non_wrist_spatial_aug_and_color_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen = torch.Generator().manual_seed(1234)
    obs = openpi_model_mod.Observation(
        images={
            k: torch.rand(4, 224, 224, 3, generator=gen) * 2.0 - 1.0
            for k in openpi_model_mod.IMAGE_KEYS
        },
        image_masks={},
        state=torch.zeros(4, 32),
    )

    # No-op fast returns when disabled
    img_01 = torch.rand(4, 224, 224, 3, generator=gen)
    assert (
        openpi_model_mod._apply_non_wrist_spatial_aug(
            img_01, crop_scale=1.0, max_rot_deg=0.0
        )
        is img_01
    )
    assert (
        openpi_model_mod._apply_batched_color_jitter(
            img_01, bcs=(0.0, 0.0, 0.0)
        )
        is img_01
    )

    crop_records: list[tuple[int, int, int, int]] = []
    rot_records: list[float] = []
    orig_crop = TF.crop
    orig_rotate = TF.rotate

    def _spy_crop(img, top, left, height, width):
        crop_records.append((int(top), int(left), int(height), int(width)))
        return orig_crop(img, top, left, height, width)

    def _spy_rotate(img, angle, *args, **kwargs):
        rot_records.append(float(angle))
        return orig_rotate(img, angle, *args, **kwargs)

    monkeypatch.setattr(TF, "crop", _spy_crop)
    monkeypatch.setattr(TF, "rotate", _spy_rotate)

    rng = torch.Generator().manual_seed(2026)
    for _ in range(6):
        out_obs = openpi_model_mod.preprocess_observation(
            obs,
            train=True,
            rng=rng,
            non_wrist_crop_scale=0.985,
            non_wrist_max_rot_deg=1.0,
            color_jitter_bcs=(0.15, 0.20, 0.25),
        )
        for k in openpi_model_mod.IMAGE_KEYS:
            assert out_obs.images[k].shape == (4, 224, 224, 3)

    # 6 calls * batch 4 * 1 non-wrist camera (base_0_rgb) = 24 spatial ops
    assert len(crop_records) == 24
    assert len(rot_records) == 24
    expected_crop_px = int(224 * 0.985)  # 220
    for top, left, ch, cw in crop_records:
        assert (ch, cw) == (expected_crop_px, expected_crop_px)
        assert 0 <= top <= 224 - expected_crop_px
        assert 0 <= left <= 224 - expected_crop_px
    assert all(-1.0 <= ang <= 1.0 for ang in rot_records)
    assert max(abs(ang) for ang in rot_records) > 0.1

    # Verify ColorJitter envelope on constant mid-gray 0.5 image (contrast & saturation preserve constant gray,
    # so output equals 0.5 * (1 + b) with b in [-0.15, +0.15] -> [0.425, 0.575])
    gray = torch.full((64, 16, 16, 3), 0.5, dtype=torch.float32)
    jittered = openpi_model_mod._apply_batched_color_jitter(
        gray,
        rng=torch.Generator().manual_seed(77),
        bcs=(0.15, 0.20, 0.25),
    )
    assert float(jittered.min().item()) >= 0.5 * (1.0 - 0.15) - 1e-6
    assert float(jittered.max().item()) <= 0.5 * (1.0 + 0.15) + 1e-6
    assert float(jittered.max().item() - jittered.min().item()) > 0.08


# ============================================================================
# 5. TianjiJointInputs Post-Delta Input State Micro-Jitter
# ============================================================================


def test_tianji_joint_inputs_post_delta_state_micro_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TIANJI_STATE_NOISE_STD", raising=False)
    monkeypatch.delenv("TIANJI_STATE_NOISE_PROB", raising=False)

    rng = np.random.default_rng(101)
    clean_state = np.linspace(-0.6, 0.6, 16, dtype=np.float32)
    clean_state[7] = 0.20
    clean_state[15] = 0.85
    clean_state_snapshot = clean_state.copy()

    abs_actions = (
        clean_state[None, :] + rng.normal(0.0, 0.03, size=(60, 16)).astype(np.float32)
    )
    abs_actions[:, 7] = np.linspace(0.2, 0.95, 60, dtype=np.float32)
    abs_actions[:, 15] = np.linspace(0.85, 0.10, 60, dtype=np.float32)

    base_img = np.zeros((16, 16, 3), dtype=np.uint8)
    wrist_l = np.ones((16, 16, 3), dtype=np.uint8)
    wrist_r = np.full((16, 16, 3), 2, dtype=np.uint8)

    model_type = tianji_dc._model.ModelType.PI05
    tf_clean = tianji_dc.TianjiJointInputs(
        model_type=model_type,
        model_action_dim=32,
        state_noise_std=0.0,
        state_noise_prob=0.5,
    )
    tf_noisy = tianji_dc.TianjiJointInputs(
        model_type=model_type,
        model_action_dim=32,
        state_noise_std=0.004,
        state_noise_prob=0.50,
    )

    sample = {
        "observation/image": base_img,
        "observation/extra_view_image-0": wrist_l,
        "observation/extra_view_image-1": wrist_r,
        "observation/state": clean_state,
        "actions": abs_actions,
        "prompt": "Install wheel 1 onto the front axle.",
    }
    ref_out = tf_clean(sample)

    np.random.seed(20261214)
    perturbed_count = 0
    for _ in range(80):
        out = tf_noisy(sample)
        # 1) Delta actions MUST remain 100% bit-identical to zero-noise reference!
        np.testing.assert_array_equal(out["actions"], ref_out["actions"])
        # 2) Input clean_state buffer MUST never be mutated in-place!
        np.testing.assert_array_equal(clean_state, clean_state_snapshot)
        # 3) Gripper dims (7, 15) MUST never be perturbed!
        np.testing.assert_array_equal(out["state"][[7, 15]], clean_state[[7, 15]])
        # 4) Arm joint perturbations MUST lie strictly within [-0.008, +0.008]!
        diff_j = np.abs(out["state"][tianji_dc.JOINT_DIMS] - clean_state[tianji_dc.JOINT_DIMS])
        assert bool(np.all(diff_j <= 0.008)), f"Exceeded 2*sigma clip: max={diff_j.max()}"
        if bool(np.any(diff_j > 0.0)):
            perturbed_count += 1

    # With prob=0.50 over 80 trials, ~40 trials are perturbed
    assert 20 <= perturbed_count <= 60, f"Unexpected perturbation frequency {perturbed_count}/80"

    # 5) Inference / eval ("actions" not in data): strict no-op even with prob=1.0 & env var set!
    monkeypatch.setenv("TIANJI_STATE_NOISE_STD", "0.05")
    tf_eval_probe = tianji_dc.TianjiJointInputs(
        model_type=model_type,
        model_action_dim=32,
        state_noise_std=0.004,
        state_noise_prob=1.0,
    )
    eval_sample = {
        "observation/image": base_img,
        "observation/extra_view_image-0": wrist_l,
        "observation/extra_view_image-1": wrist_r,
        "observation/state": clean_state,
        "prompt": "Install wheel 1 onto the front axle.",
    }
    for _ in range(32):
        eval_out = tf_eval_probe(eval_sample)
        assert "actions" not in eval_out
        np.testing.assert_array_equal(eval_out["state"], clean_state)


# ============================================================================
# 6. Hydra Parse, Validation & End-to-End Wiring of tianji_stage1_v4 YAML
# ============================================================================


def test_hydra_compose_and_validate_stage1_v4_sft_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_dir = REPO_ROOT / "examples" / "sft" / "config"
    monkeypatch.setenv("EMBODIED_PATH", str(cfg_dir.parent))
    monkeypatch.delenv("TIANJI_SFT_DATA_PATH", raising=False)
    monkeypatch.delenv("TIANJI_SFT_NORM_STATS_PATH", raising=False)

    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        default_cfg = hydra.compose(
            config_name="tianji_stage1_v4_fine30_120k_sft_openpi_pi05"
        )
    OmegaConf.set_struct(default_cfg, True)
    default_cfg = validate_sft_cfg(default_cfg)

    expected_v4_data = (
        "/vePFS/gary/data/toy_car_all4_stage1_v4_s_order_408_lerobot_v30/"
        "pi05_subtask_fine30_v30"
    )
    assert default_cfg.data.train_data_paths == expected_v4_data
    assert list(default_cfg.data.dataset_dirs) == [expected_v4_data]
    assert float(default_cfg.data.state_noise_std) == pytest.approx(0.004)
    assert float(default_cfg.data.state_noise_prob) == pytest.approx(0.50)

    op = default_cfg.actor.model.openpi
    assert op.slice_to_action_env_dim is True
    assert float(op.gripper_loss_weight) == pytest.approx(2.0)
    assert float(op.action_span_weight_power) == pytest.approx(0.5)
    assert float(op.horizon_decay_tau) == pytest.approx(35.0)
    assert float(op.vel_loss_weight) == pytest.approx(0.20)
    assert float(op.non_wrist_crop_scale) == pytest.approx(0.985)
    assert float(op.non_wrist_max_rot_deg) == pytest.approx(1.0)
    assert [float(x) for x in op.color_jitter_bcs] == pytest.approx([0.15, 0.20, 0.25])

    # End-to-end wiring check with synthetic Stage-1 v4 shard -> DataLoader + get_model + SFT step
    shard = _write_synthetic_v3_shard(
        tmp_path / "v4_shard", horizon=60, num_frames=8, valid_steps=[60, 45, 30, 15, 60, 20, 10, 60]
    )
    ns_path = shard / "norm_stats.json"
    compute_rlinf_mixture_norm_stats(
        [shard], [1.0], ns_path, horizon=60, anchor_gripper_quantiles=True
    )

    _patch_tiny_openpi_backbone(monkeypatch)
    ckpt_dir = tmp_path / "tiny_base_v4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tiny_src = Pi0(
        Pi0Config(
            dtype="float32",
            pi05=True,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            action_horizon=60,
            action_dim=32,
            max_token_len=200,
            discrete_state_input=True,
        ),
        num_steps=4,
        action_env_dim=16,
        action_chunk=60,
    )
    torch.save(tiny_src.state_dict(), ckpt_dir / "full_weights.pt")

    monkeypatch.setenv("TIANJI_SFT_DATA_PATH", str(shard))
    monkeypatch.setenv("TIANJI_SFT_NORM_STATS_PATH", str(ns_path))
    monkeypatch.setenv("TIANJI_PI05_BASE_PATH", str(ckpt_dir))

    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        live_cfg = hydra.compose(
            config_name="tianji_stage1_v4_fine30_120k_sft_openpi_pi05",
            overrides=[
                "actor.micro_batch_size=2",
                "actor.global_batch_size=4",
                "data.num_workers=0",
                "actor.model.openpi.paligemma_variant=dummy",
                "actor.model.openpi.action_expert_variant=dummy",
                "actor.model.openpi.embed_dtype=fp32",
            ],
        )
    OmegaConf.set_struct(live_cfg, True)
    live_cfg = validate_sft_cfg(live_cfg)

    class _DummyDecoder:
        metadata = SimpleNamespace(average_fps=30)

        def __init__(self, path):
            self.path = path

        def __getitem__(self, frame):
            return np.zeros((224, 224, 3), dtype=np.uint8)

    class _Mod32TokenTransform:
        def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
            if "tokenized_prompt" in sample:
                out = dict(sample)
                out["tokenized_prompt"] = np.mod(np.asarray(out["tokenized_prompt"]), 32)
                return out
            return sample

    monkeypatch.setattr(tianji_loader, "_video_decoder", _DummyDecoder)
    loader, data_cfg = tianji_loader.build_tianji_sft_dataloader(
        live_cfg,
        world_size=2,
        rank=0,
        data_paths=live_cfg.data.train_data_paths,
        eval_dataset=False,
    )
    joint_in_tf = data_cfg.data_transforms.inputs[0]
    assert isinstance(joint_in_tf, tianji_dc.TianjiJointInputs)
    assert joint_in_tf.state_noise_std == pytest.approx(0.004)
    assert joint_in_tf.state_noise_prob == pytest.approx(0.50)

    batch = next(iter(loader))
    # Clamp real PaliGemma token IDs into [0, 31] for the 32-vocab CPU dummy LLM
    batch["observation"].tokenized_prompt.remainder_(32)

    model = get_model(live_cfg.actor.model).train()
    assert model.slice_to_action_env_dim is True
    assert model.horizon_decay_tau == pytest.approx(35.0)
    assert model.vel_loss_weight == pytest.approx(0.20)
    assert model.non_wrist_crop_scale == pytest.approx(0.985)
    assert model.non_wrist_max_rot_deg == pytest.approx(1.0)
    assert model.color_jitter_bcs == pytest.approx((0.15, 0.20, 0.25))
    assert model.sft_action_dim_weights is not None
    assert model.sft_action_dim_weights.shape == (16,)

    out = model(forward_type=ForwardType.SFT, data=batch)
    assert isinstance(out, dict) and {"loss", "sft_pos_loss", "sft_vel_loss"} <= set(out)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert float(model.action_out_proj.weight.grad[16:].abs().max().item()) == 0.0
    assert float(model.action_out_proj.weight.grad[:16].abs().max().item()) > 0.0
