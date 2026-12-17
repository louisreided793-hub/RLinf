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

"""GPU unit tests for H100 Pi0.5 zero-sync & speed optimizations."""

from __future__ import annotations

import contextlib
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for zero-sync and speed optimization tests",
)


@contextlib.contextmanager
def _capture_cuda_sync_warnings():
    """Capture any PyTorch CUDA implicit synchronization warnings."""
    torch.cuda.synchronize()
    # Enable warn mode before capturing so PyTorch's one-time prototype banner is not recorded.
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield caught
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _sync_warnings_only(caught) -> list[str]:
    return [
        str(w.message)
        for w in caught
        if "synchroniz" in str(w.message).lower() or "sync" in str(w.message).lower()
    ]


def _build_small_pi0(device: torch.device, dtype: torch.dtype = torch.float32):
    """Build a compact Pi0.5 model on GPU for fast functional and sync testing."""
    from rlinf.models.embodiment.openpi.modules import siglip
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    cfg = Pi0Config(
        dtype="float32" if dtype == torch.float32 else "bfloat16",
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=16,
        action_horizon=10,
        max_token_len=16,
        pi05=True,
    )
    policy = Pi0(cfg, num_steps=4, action_env_dim=16, action_chunk=10)
    # Replace So400m/14 with compact mu/16 SigLIP so GPU tests run in <1s.
    policy.img = siglip.SigLIPViT(
        variant="mu/16",
        pool_type="none",
        num_classes=64,
        dtype_mm=cfg.dtype,
    )
    policy.to(device=device)
    if dtype == torch.bfloat16:
        policy.to_bfloat16_for_selected_params("bfloat16")
    return policy


# ---------------------------------------------------------------------------
# 1. Zero-sync image rotation parity & sync-debug tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [
        (8, 3, 224, 224),
        (4, 3, 128, 160),
        (3, 2, 3, 64, 64),  # 5D with leading history dim
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rotate_batch_nosync_bit_exact_and_zero_sync(shape, dtype):
    from rlinf.models.embodiment.openpi.modules.model import _rotate_batch_nosync

    device = torch.device("cuda", 0)
    torch.manual_seed(1234)
    resized = torch.rand(shape, device=device, dtype=dtype)
    angles = [(-15.0 + 30.0 * i / max(1, shape[0] - 1)) for i in range(shape[0])]
    if shape[0] >= 3:
        angles[1] = 0.0
        angles[2] = -4.375

    expected = torch.stack(
        [TF.rotate(resized[i], angles[i], fill=0) for i in range(shape[0])],
        dim=0,
    )

    # Warmup once (allocator / cuBLAS init), then assert 0 syncs and bit-exact parity.
    _ = _rotate_batch_nosync(resized, angles)
    with _capture_cuda_sync_warnings() as caught:
        actual = _rotate_batch_nosync(resized, angles)

    sync_warns = _sync_warnings_only(caught)
    assert sync_warns == [], f"Unexpected CUDA sync warnings: {sync_warns}"
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected), (
        f"Max abs diff: {(actual.float() - expected.float()).abs().max().item()}"
    )


def test_preprocess_observation_train_zero_sync():
    from rlinf.models.embodiment.openpi.modules.model import (
        IMAGE_KEYS,
        Observation,
        preprocess_observation,
    )

    device = torch.device("cuda", 0)
    B = 4
    obs = Observation(
        images={
            k: torch.rand(B, 224, 224, 3, device=device, dtype=torch.float32) * 2.0 - 1.0
            for k in IMAGE_KEYS
        },
        image_masks={
            k: torch.ones(B, device=device, dtype=torch.bool) for k in IMAGE_KEYS
        },
        state=torch.zeros(B, 16, device=device, dtype=torch.float32),
    )

    # Warmup caches (BT.601 luma weights, cuBLAS, allocator)
    _ = preprocess_observation(
        obs,
        train=True,
        non_wrist_crop_scale=0.95,
        non_wrist_max_rot_deg=5.0,
        color_jitter_bcs=(0.3, 0.4, 0.5),
    )
    with _capture_cuda_sync_warnings() as caught:
        out = preprocess_observation(
            obs,
            train=True,
            non_wrist_crop_scale=0.95,
            non_wrist_max_rot_deg=5.0,
            color_jitter_bcs=(0.3, 0.4, 0.5),
        )

    sync_warns = _sync_warnings_only(caught)
    assert sync_warns == [], f"Unexpected CUDA sync warnings in preprocess: {sync_warns}"
    for k in IMAGE_KEYS:
        assert out.images[k].shape == (B, 224, 224, 3)


# ---------------------------------------------------------------------------
# 2. Zero-sync OpenPI forward, Beta time sampling, SigLIP & Gemma constraints
# ---------------------------------------------------------------------------


def test_sample_beta_time_matches_baseline_and_zero_sync():
    from rlinf.models.embodiment.openpi.pi0 import _sample_beta_time

    device = torch.device("cuda", 0)
    torch.manual_seed(777)
    ref = (
        torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
        .sample((16,))
        .to(device=device, dtype=torch.float32)
        * 0.999
        + 0.001
    )

    # Warmup
    _ = _sample_beta_time(16, device=device, dtype=torch.float32)
    torch.manual_seed(777)
    with _capture_cuda_sync_warnings() as caught:
        actual = _sample_beta_time(16, device=device, dtype=torch.float32)

    sync_warns = _sync_warnings_only(caught)
    assert sync_warns == [], f"Unexpected CUDA sync warnings in Beta time: {sync_warns}"
    assert torch.equal(actual, ref)


def test_pi0_sft_forward_zero_sync_and_no_gemma_sdpa(monkeypatch):
    from rlinf.models.embodiment.openpi.modules import gemma
    from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, Observation
    from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile

    set_torch_compile(False)
    device = torch.device("cuda", 0)
    policy = _build_small_pi0(device, dtype=torch.float32)
    policy.train()
    policy.vel_loss_weight = 0.2
    policy.sft_action_dim_weights = torch.ones(16, device=device, dtype=torch.float32)

    # Confirm Gemma stays on explicit GQA einsum path (not F.scaled_dot_product_attention).
    assert not gemma.sdpa_attention_enabled()

    B = 4
    obs = Observation(
        images={
            k: torch.rand(B, 224, 224, 3, device=device, dtype=torch.float32) * 2.0 - 1.0
            for k in IMAGE_KEYS
        },
        image_masks={
            k: torch.ones(B, device=device, dtype=torch.bool) for k in IMAGE_KEYS
        },
        state=torch.zeros(B, 16, device=device, dtype=torch.float32),
        tokenized_prompt=torch.ones(B, 16, device=device, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(B, 16, device=device, dtype=torch.bool),
    )
    batch = {
        "observation": obs,
        "actions": torch.randn(B, 10, 16, device=device, dtype=torch.float32),
        "action_loss_mask": torch.ones(B, 10, device=device, dtype=torch.bool),
    }

    # Warmup step (allocator, cuDNN/cuBLAS kernels, caches)
    out0 = policy.sft_forward(batch)
    out0["loss"].backward()
    policy.zero_grad(set_to_none=True)

    # Steady-state forward + backward must trigger 0 CUDA sync warnings.
    with _capture_cuda_sync_warnings() as caught:
        out = policy.sft_forward(batch)
        out["loss"].backward()

    sync_warns = _sync_warnings_only(caught)
    assert sync_warns == [], f"Unexpected CUDA sync warnings in sft_forward: {sync_warns}"
    assert set(out.keys()) >= {"loss", "sft_pos_loss", "sft_vel_loss"}
    for key in ("loss", "sft_pos_loss", "sft_vel_loss"):
        assert torch.is_tensor(out[key]) and out[key].is_cuda


def test_siglip_keeps_need_weights_false_with_no_cudnn_sdp(monkeypatch):
    from rlinf.models.embodiment.openpi.modules.siglip import Encoder1DBlock

    monkeypatch.setenv("NO_CUDNN_SDP", "1")
    monkeypatch.setenv("RLINF_NO_CUDNN_SDP", "1")
    monkeypatch.setenv("RLINF_SDPA", "0")

    device = torch.device("cuda", 0)
    block = Encoder1DBlock(dim=64, num_heads=4, mlp_dim=128).to(device)
    seen_need_weights = []
    orig_attn_forward = block.attn.forward

    def spy_forward(*args, **kwargs):
        seen_need_weights.append(kwargs.get("need_weights", True))
        return orig_attn_forward(*args, **kwargs)

    block.attn.forward = spy_forward
    x = torch.randn(2, 16, 64, device=device)
    _ = block(x)
    assert seen_need_weights == [False]


# ---------------------------------------------------------------------------
# 3. 3-Camera SigLIP batch fusion numerical equivalence & toggleability
# ---------------------------------------------------------------------------


def test_fused_3cam_siglip_matches_sequential_and_toggles(monkeypatch):
    from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, Observation
    from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile

    set_torch_compile(False)
    device = torch.device("cuda", 0)
    policy = _build_small_pi0(device, dtype=torch.float32)
    policy.eval()

    B = 4
    torch.manual_seed(42)
    obs = Observation(
        images={
            k: torch.randn(B, 224, 224, 3, device=device, dtype=torch.float32)
            for k in IMAGE_KEYS
        },
        image_masks={
            k: torch.tensor([True, True, False, True], device=device, dtype=torch.bool)
            for k in IMAGE_KEYS
        },
        state=torch.zeros(B, 16, device=device, dtype=torch.float32),
        tokenized_prompt=torch.randint(0, 100, (B, 16), device=device, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(B, 16, device=device, dtype=torch.bool),
    )

    call_batches = []
    orig_img_forward = policy.img.forward

    def spy_img(image, **kwargs):
        call_batches.append(image.shape[0])
        return orig_img_forward(image, **kwargs)

    policy.img.forward = spy_img

    # Sequential path via env RLINF_FUSED_SIGLIP=0
    monkeypatch.setenv("RLINF_FUSED_SIGLIP", "0")
    call_batches.clear()
    tok_seq, mask_seq, ar_seq = policy.embed_prefix(obs)
    assert call_batches == [B, B, B]
    tok_seq.sum().backward()
    grad_seq = policy.img.stem.weight.grad.detach().clone()
    policy.zero_grad(set_to_none=True)

    # Fused 3-camera path via env RLINF_FUSED_SIGLIP=1
    monkeypatch.setenv("RLINF_FUSED_SIGLIP", "1")
    call_batches.clear()
    tok_fused, mask_fused, ar_fused = policy.embed_prefix(obs)
    assert call_batches == [3 * B]
    tok_fused.sum().backward()
    grad_fused = policy.img.stem.weight.grad.detach().clone()
    policy.zero_grad(set_to_none=True)

    torch.testing.assert_close(tok_fused, tok_seq, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grad_fused, grad_seq, rtol=1e-4, atol=1e-4)
    assert torch.equal(mask_fused, mask_seq)
    assert torch.equal(ar_fused, ar_seq)

    # Config-level toggle when env var is unset
    monkeypatch.delenv("RLINF_FUSED_SIGLIP", raising=False)
    policy.config.fused_siglip = False
    call_batches.clear()
    with torch.no_grad():
        _ = policy.embed_prefix(obs)
    assert call_batches == [B, B, B]


# ---------------------------------------------------------------------------
# 4. Per-block torch.compile gating & cg_fsdp_fix
# ---------------------------------------------------------------------------


def test_block_compile_gating_and_cg_fsdp_fix(monkeypatch):
    import torch._inductor.cudagraph_trees as ct

    from rlinf.models.embodiment.openpi import _configure_block_compile
    from rlinf.models.embodiment.openpi.cg_fsdp_fix import install_cg_wait_unshard_fix
    from rlinf.models.embodiment.openpi.modules.gemma import Block
    from rlinf.models.embodiment.openpi.modules.siglip import Encoder1DBlock

    for var in (
        "RLINF_BLOCK_COMPILE_MODE",
        "RLINF_COMPILE_MODE",
        "RLINF_COMPILE_BLOCKS",
        "RLINF_NO_CUDNN_SDP",
        "NO_CUDNN_SDP",
        "RLINF_CG_FSDP_FIX",
    ):
        monkeypatch.delenv(var, raising=False)

    device = torch.device("cuda", 0)
    prev_cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        # Phase 1 default (torch_compile=False): zero blocks compiled.
        policy_eager = _build_small_pi0(device, dtype=torch.float32)
        orig_forwards = {
            id(m): m.forward
            for m in policy_eager.modules()
            if isinstance(m, (Block, Encoder1DBlock))
        }
        _configure_block_compile(
            policy_eager,
            OmegaConf.create({"block_compile_mode": "reduce-overhead"}),
            compile_enabled=False,
        )
        for m in policy_eager.modules():
            if isinstance(m, (Block, Encoder1DBlock)):
                assert m.forward == orig_forwards[id(m)]
        assert not getattr(policy_eager, "_rlinf_cudagraph_blocks", False)

        # Phase 2 (torch_compile=True + block_compile_mode="reduce-overhead"):
        # disables cuDNN SDPA, installs cg_fsdp_fix, compiles every Block & Encoder1DBlock.
        policy_cg = _build_small_pi0(device, dtype=torch.float32)
        compile_calls = []

        def fake_compile(fn, mode=None):
            compile_calls.append(mode)

            def wrapped(*args, **kwargs):
                return fn(*args, **kwargs)

            wrapped._is_fake_compiled = True
            return wrapped

        monkeypatch.setattr(torch, "compile", fake_compile)
        _configure_block_compile(
            policy_cg,
            OmegaConf.create({"block_compile_mode": "reduce-overhead"}),
            compile_enabled=True,
        )
        expected_blocks = sum(
            1 for m in policy_cg.modules() if isinstance(m, (Block, Encoder1DBlock))
        )
        assert len(compile_calls) == expected_blocks
        assert all(m == "reduce-overhead" for m in compile_calls)
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        assert getattr(ct.CUDAGraphTreeManager, "_rlinf_cg_wait_fix", False)
        assert getattr(policy_cg, "_rlinf_cudagraph_blocks", False)

        # Verify install_cg_wait_unshard_fix is idempotent.
        run_fn_before = ct.CUDAGraphTreeManager.run
        install_cg_wait_unshard_fix()
        assert ct.CUDAGraphTreeManager.run is run_fn_before
    finally:
        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn_sdp)


# ---------------------------------------------------------------------------
# 5. Prefetch thread, 1-step delayed async metrics, Worker-1 grad_norm contract
#    & SFTRunner monotonic flushing
# ---------------------------------------------------------------------------


def test_prefetch_thread_pins_transfers_and_tracks_offsets(monkeypatch):
    from rlinf.models.embodiment.openpi.modules.model import Observation
    from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker

    monkeypatch.setenv("RLINF_PREFETCH", "1")
    monkeypatch.setenv("RLINF_PREFETCH_DEPTH", "2")

    class _EpochLoader:
        def __init__(self, n_batches=3):
            self.n_batches = n_batches
            self.epochs_seen = []

        def set_epoch(self, ep):
            self.epochs_seen.append(ep)

        def __iter__(self):
            for idx in range(self.n_batches):
                yield {
                    "observation": Observation(
                        images={"base_0_rgb": torch.full((2, 4, 4, 3), float(idx))},
                        image_masks={"base_0_rgb": torch.ones(2, dtype=torch.bool)},
                        state=torch.full((2, 4), float(idx)),
                    ),
                    "actions": torch.full((2, 3, 4), float(idx)),
                }

    worker = object.__new__(FSDPSftWorker)
    worker.data_loader = _EpochLoader(n_batches=3)
    worker.data_iter = iter(worker.data_loader)
    worker._data_epoch = 0
    worker._data_iter_offset = 0
    worker._prefetch_q = None
    worker._prefetch_stop = None

    try:
        seen = []
        for _ in range(5):
            b = worker._next_batch()
            assert b["actions"].is_cuda
            assert b["observation"].images["base_0_rgb"].is_cuda
            seen.append(
                (
                    int(b["actions"][0, 0, 0].item()),
                    worker._data_epoch,
                    worker._data_iter_offset,
                )
            )
        assert seen == [
            (0, 0, 1),
            (1, 0, 2),
            (2, 0, 3),
            (0, 1, 1),
            (1, 1, 2),
        ]
    finally:
        worker._stop_prefetch()


@pytest.mark.parametrize("grad_norm_as_tensor", [True, False])
def test_async_metrics_zero_sync_and_runner_flush(monkeypatch, grad_norm_as_tensor):
    from rlinf.runners.sft_runner import SFTRunner
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    monkeypatch.setenv("RLINF_ASYNC_METRICS", "1")
    monkeypatch.setenv("RLINF_PREFETCH", "0")
    monkeypatch.setenv("RLINF_GC_FREEZE", "0")

    device = torch.device("cuda", 0)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, device=device))

        def forward(self, forward_type=None, data=None):
            x = data["x"]
            pos = ((x * self.w).sum() - 1.0) ** 2
            vel = (self.w.mean()) ** 2
            return {
                "loss": pos + 0.2 * vel,
                "sft_pos_loss": pos.detach(),
                "sft_vel_loss": vel.detach(),
            }

    class _DummyScaler:
        def scale(self, t):
            return t

    worker = object.__new__(FSDPVlaSftWorker)
    worker.model = _DummyModel()
    worker.optimizer = torch.optim.SGD(worker.model.parameters(), lr=1e-3)
    worker.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        worker.optimizer, lambda step: 1.0
    )
    worker.grad_scaler = _DummyScaler()
    worker.amp_context = contextlib.nullcontext()
    worker.gradient_accumulation = 2
    worker.global_step = 0
    worker._rank = 0
    worker._data_epoch = 0
    worker._data_iter_offset = 0
    worker._pending_metrics = None
    worker._gc_n = 0
    worker.worker_timer = lambda *_args, **_kwargs: contextlib.nullcontext()
    worker.before_micro_batch = lambda model, is_last_micro_batch: contextlib.nullcontext()

    def _fake_opt_step():
        gn = (
            torch.full((), 0.75, device=device, dtype=torch.float32)
            if grad_norm_as_tensor
            else 0.75
        )
        worker.optimizer.step()
        return gn, [1e-3]

    worker.optimizer_step = _fake_opt_step

    class _InfiniteCUDALoader:
        def __iter__(self):
            while True:
                yield {"x": torch.ones(4, device=device)}

    worker.data_loader = _InfiniteCUDALoader()
    worker.data_iter = iter(worker.data_loader)

    # Step 0: returns empty dict (1-step delayed), leaves pending step 0.
    worker.global_step = 0
    m0 = worker.run_training()
    assert m0 == {}

    # Step 1: check steady-state 0 CUDA syncs during forward+backward+opt+metrics!
    # Note: _collect_pending_metrics waits on step 0's CUDA event (already complete).
    torch.cuda.synchronize()
    worker.global_step = 1
    with _capture_cuda_sync_warnings() as caught:
        m1 = worker.run_training()
    sync_warns = _sync_warnings_only(caught)
    assert sync_warns == [], f"Unexpected CUDA sync warnings in worker step: {sync_warns}"
    assert m1["_metrics_step"] == 0
    for key in ("loss", "sft_pos_loss", "sft_vel_loss", "grad_norm", "learning_rate"):
        assert key in m1 and isinstance(m1[key], float)
    assert abs(m1["grad_norm"] - 0.75) < 1e-6

    # Flush step 1 metrics cleanly.
    flushed = worker.flush_train_metrics()
    assert flushed["_metrics_step"] == 1
    for key in ("loss", "sft_pos_loss", "sft_vel_loss", "grad_norm", "learning_rate"):
        assert key in flushed and isinstance(flushed[key], float)
    assert worker.flush_train_metrics() == {}

    # Verify SFTRunner logs steps 0, 1, 2 monotonically (including final flush).
    class _FakeHandle:
        def __init__(self, res):
            self._res = res

        def wait(self):
            return self._res

        def consume_duration(self):
            return 0.01

    class _FakeActor:
        def set_global_step(self, step):
            worker.global_step = step

        def run_training(self):
            return _FakeHandle([worker.run_training()])

        def flush_train_metrics(self):
            return _FakeHandle([worker.flush_train_metrics()])

        def get_max_steps_per_epoch(self):
            return _FakeHandle([3])

    logged_train_steps = []

    class _FakeLogger:
        def log(self, metrics, step):
            if any(k.startswith("train/") for k in metrics):
                logged_train_steps.append((step, sorted(metrics.keys())))

        def finish(self):
            pass

    cfg = OmegaConf.create(
        {
            "runner": {
                "max_epochs": -1,
                "max_steps": 3,
                "val_check_interval": -1,
                "save_interval": -1,
                "logger": {"log_path": "/tmp", "experiment_name": "test"},
            }
        }
    )
    runner = object.__new__(SFTRunner)
    runner.cfg = cfg
    runner.actor = _FakeActor()
    runner.run_timer = None
    runner.consumed_samples = 0
    runner.global_step = 0
    runner.early_stop = None
    runner.max_steps = 3
    runner.timer = __import__(
        "rlinf.utils.distributed", fromlist=["ScopedTimer"]
    ).ScopedTimer(reduction="max", sync_cuda=False)
    runner.metric_logger = _FakeLogger()

    runner.run()
    assert [step for step, _ in logged_train_steps] == [0, 1, 2]
    for _, keys in logged_train_steps:
        assert "train/loss" in keys
        assert "train/sft_pos_loss" in keys
        assert "train/sft_vel_loss" in keys
        assert "train/grad_norm" in keys
