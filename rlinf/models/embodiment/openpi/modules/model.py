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

"""Base model classes for PyTorch models, aligned with JAX models/model.py."""

from __future__ import annotations

import abc
import dataclasses
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

logger = logging.getLogger("openpi")

# Image keys expected by the model
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)

IMAGE_RESOLUTION = (224, 224)


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resize images to target size with padding to preserve aspect ratio.

    Args:
        images: (..., H, W, C) float32 tensor in [-1, 1] or uint8 in [0, 255]
        height: target height
        width: target width
        mode: interpolation mode

    Returns:
        Resized and padded tensor
    """
    if images.dim() == 3:
        images = images.unsqueeze(0)
        squeeze_batch = True
    else:
        squeeze_batch = False

    # (B, H, W, C) -> (B, C, H, W)
    images = images.permute(0, 3, 1, 2)
    B, C, cur_h, cur_w = images.shape

    ratio = max(cur_w / width, cur_h / height)
    resized_h = int(cur_h / ratio)
    resized_w = int(cur_w / ratio)

    resized = tF.interpolate(
        images, size=(resized_h, resized_w), mode=mode, align_corners=False
    )

    if images.dtype == torch.uint8:
        resized = torch.round(resized).clamp(0, 255).to(torch.uint8)
    elif images.dtype in (torch.float32, torch.float16, torch.bfloat16):
        resized = resized.clamp(-1.0, 1.0)

    pad_h0, rem_h = divmod(height - resized_h, 2)
    pad_h1 = pad_h0 + rem_h
    pad_w0, rem_w = divmod(width - resized_w, 2)
    pad_w1 = pad_w0 + rem_w

    fill_val = 0 if images.dtype == torch.uint8 else -1.0
    padded = tF.pad(
        resized, (pad_w0, pad_w1, pad_h0, pad_h1), mode="constant", value=fill_val
    )

    # (B, C, H, W) -> (B, H, W, C)
    padded = padded.permute(0, 2, 3, 1)

    if squeeze_batch:
        padded = padded.squeeze(0)
    return padded


@dataclasses.dataclass
class Observation:
    """Holds observations, i.e., inputs to the model. PyTorch-compatible version."""

    images: dict[str, torch.Tensor]
    image_masks: dict[str, torch.Tensor]
    state: torch.Tensor
    tokenized_prompt: torch.Tensor | None = None
    tokenized_prompt_mask: torch.Tensor | None = None
    token_ar_mask: torch.Tensor | None = None
    token_loss_mask: torch.Tensor | None = None
    pcd_xyz: torch.Tensor | None = None
    # Short-memory cameras are [B, K, H, W, C], with [B, K] image masks.
    history_time_offsets: torch.Tensor | None = None

    @classmethod
    def from_observation_like(cls, observation: Any) -> Observation:
        """Convert a local mapping or official OpenPI Observation to this type.

        The official ``openpi.models.model.Observation`` exposes ``to_dict()``,
        whose keys match the local ``from_dict`` boundary. Its loader has already
        applied all data transforms, so this only changes the Python container.
        """
        if isinstance(observation, cls):
            return observation
        if isinstance(observation, Mapping):
            return cls.from_dict(dict(observation))

        to_dict = getattr(observation, "to_dict", None)
        if callable(to_dict):
            return cls.from_dict(to_dict())
        raise TypeError(
            "SFT observation must be a local Observation, mapping, or an "
            f"OpenPI Observation with to_dict(); got {type(observation)!r}."
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Observation:
        """Convert a nested dict to an Observation."""
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError(
                "tokenized_prompt and tokenized_prompt_mask must be provided together."
            )

        images = data["image"]
        image_masks = data["image_mask"]

        # Convert uint8 images to [-1, 1] float32
        for key in images:
            if images[key].dtype == torch.uint8:
                images[key] = images[key].to(torch.float32) / 255.0 * 2.0 - 1.0
            elif images[key].dtype == np.uint8:
                images[key] = (
                    torch.from_numpy(images[key].astype(np.float32)) / 255.0 * 2.0 - 1.0
                )

        return cls(
            images=images,
            image_masks=image_masks,
            state=data["state"],
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
            pcd_xyz=data.get("pcd_xyz"),
            history_time_offsets=data.get("history_time_offsets"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the Observation to a nested dict."""
        result = dataclasses.asdict(self)
        result["image"] = result.pop("images")
        result["image_mask"] = result.pop("image_masks")
        if "actions" in result:
            del result["actions"]
        return result


def _tensor_to_dtype(t: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    """Cast a tensor to dtype, but skip integer tensors (e.g. token indices)."""
    if t is None:
        return None
    if t.dtype in (torch.long, torch.int, torch.int32, torch.int64, torch.bool):
        return t
    return t.to(dtype=dtype)


def _observation_to_dtype(obs: Observation, dtype: torch.dtype) -> Observation:
    """Cast all float tensors in an Observation to the target dtype.

    Used to ensure inputs match FSDP2 MixedPrecisionPolicy parameter dtype,
    since cast_forward_inputs cannot reach tensors nested inside dataclasses.

    Images are kept in float32 — SigLIPViT runs stem in float32 internally (matching JAX).
    """
    return Observation(
        images=obs.images,  # Leave images in float32 for SigLIPViT stem
        image_masks={k: _tensor_to_dtype(v, dtype) for k, v in obs.image_masks.items()},
        state=obs.state.to(dtype=dtype),
        tokenized_prompt=_tensor_to_dtype(obs.tokenized_prompt, dtype),
        tokenized_prompt_mask=_tensor_to_dtype(obs.tokenized_prompt_mask, dtype),
        token_ar_mask=_tensor_to_dtype(obs.token_ar_mask, dtype),
        token_loss_mask=_tensor_to_dtype(obs.token_loss_mask, dtype),
        pcd_xyz=_tensor_to_dtype(obs.pcd_xyz, dtype),
        history_time_offsets=obs.history_time_offsets,
    )


_BT601_LUMA_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_bt601_luma_weights(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    weights = _BT601_LUMA_CACHE.get(key)
    if weights is None:
        # Matches torchvision.transforms.functional.rgb_to_grayscale (BT.601).
        cpu_w = torch.tensor([0.2989, 0.5870, 0.1140], dtype=dtype)
        if device.type == "cuda":
            weights = cpu_w.pin_memory().to(device=device, non_blocking=True)
        else:
            weights = cpu_w.to(device=device)
        _BT601_LUMA_CACHE[key] = weights
    return weights


def _rotate_batch_nosync(resized: torch.Tensor, angles: Sequence[float]) -> torch.Tensor:
    """Zero-sync batched rotation bit-identical to per-image ``TF.rotate(img, angle, fill=0)``.

    Matches ``torchvision.transforms.functional.rotate`` with nearest-neighbor
    interpolation, ``expand=False``, center rotation, and ``fill=0`` without
    torchvision's per-image synchronous small-tensor H2D copies and boolean-mask
    ``nonzero`` readbacks (which trigger 4 CUDA syncs per image).
    """
    from torchvision.transforms.functional import _get_inverse_affine_matrix

    batch_size = resized.shape[0]
    dev = resized.device
    dtype = resized.dtype if torch.is_floating_point(resized) else torch.float32
    h, w = resized.shape[-2], resized.shape[-1]

    mats = [
        _get_inverse_affine_matrix([0.0, 0.0], -float(a), [0.0, 0.0], 1.0, [0.0, 0.0])
        for a in angles
    ]
    theta_all = torch.tensor(mats, dtype=dtype).reshape(batch_size, 1, 2, 3)
    scale = torch.tensor([0.5 * w, 0.5 * h], dtype=dtype)
    if dev.type == "cuda":
        theta_all = theta_all.pin_memory().to(dev, non_blocking=True)
        scale = scale.pin_memory().to(dev, non_blocking=True)

    # Identical base grid to torchvision._gen_affine_grid
    d = 0.5
    base_grid = torch.empty(1, h, w, 3, dtype=dtype, device=dev)
    x_grid = torch.linspace(-w * 0.5 + d, w * 0.5 + d - 1, steps=w, device=dev)
    base_grid[..., 0].copy_(x_grid)
    y_grid = torch.linspace(
        -h * 0.5 + d, h * 0.5 + d - 1, steps=h, device=dev
    ).unsqueeze_(-1)
    base_grid[..., 1].copy_(y_grid)
    base_grid[..., 2].fill_(1)
    bg = base_grid.view(1, h * w, 3)

    # Compute each image's grid with the same (1, H*W, 3) @ (1, 3, 2) bmm for bit-exact rounding
    grids = []
    for i in range(batch_size):
        rescaled_theta = theta_all[i].transpose(1, 2) / scale
        grids.append(bg.bmm(rescaled_theta).view(1, h, w, 2))

    # Leading dims between batch and (C, H, W) (e.g., short-memory history frames) share the grid
    lead = resized.shape[1:-3]
    n_lead = 1
    for k in lead:
        n_lead *= int(k)
    imgs = resized.reshape(batch_size * n_lead, resized.shape[-3], h, w)
    grid = torch.cat(grids, dim=0)
    if n_lead > 1:
        grid = grid.repeat_interleave(n_lead, dim=0)

    out_dtype = imgs.dtype
    if imgs.dtype != grid.dtype:
        imgs = imgs.to(grid.dtype)
    mask = torch.ones((imgs.shape[0], 1, h, w), dtype=imgs.dtype, device=dev)
    x = torch.cat((imgs, mask), dim=1)
    x = tF.grid_sample(
        x, grid, mode="nearest", padding_mode="zeros", align_corners=False
    )
    m = x[:, -1:, :, :]
    x = x[:, :-1, :, :]
    x = torch.where(
        m.expand_as(x) < 0.5,
        torch.zeros((), dtype=x.dtype, device=dev),
        x,
    )
    if x.dtype != out_dtype:
        x = x.to(out_dtype)
    return x.reshape(resized.shape)


def _apply_non_wrist_spatial_aug(
    image: torch.Tensor,
    *,
    rng: torch.Generator | None = None,
    crop_scale: float = 0.95,
    max_rot_deg: float = 5.0,
) -> torch.Tensor:
    """Apply random crop, resize, and ``[-max_rot_deg, max_rot_deg]`` rotation on ``(..., H, W, C)``."""
    import torchvision.transforms.functional as TF

    batch_size = image.shape[0]
    scale = float(crop_scale)
    rot_lim = max(0.0, float(max_rot_deg))
    if batch_size == 0 or (scale >= 1.0 and rot_lim <= 0.0):
        return image

    chw_images = image.movedim(-1, -3)
    h, w = chw_images.shape[-2:]
    crop_h = max(1, min(h, int(h * scale)))
    crop_w = max(1, min(w, int(w * scale)))

    rng_device = rng.device if rng is not None else "cpu"
    do_crop = scale < 1.0 and (crop_h < h or crop_w < w)
    if do_crop:
        tops = torch.randint(
            0, h - crop_h + 1, (batch_size,), generator=rng, device=rng_device
        ).tolist()
        lefts = torch.randint(
            0, w - crop_w + 1, (batch_size,), generator=rng, device=rng_device
        ).tolist()

    angles = (
        (
            torch.rand(
                (batch_size,), dtype=torch.float32, generator=rng, device=rng_device
            )
            * (2.0 * rot_lim)
            - rot_lim
        ).tolist()
        if rot_lim > 0.0
        else None
    )

    if do_crop:
        cropped = torch.stack(
            [
                TF.crop(chw_images[i], tops[i], lefts[i], crop_h, crop_w)
                for i in range(batch_size)
            ],
            dim=0,
        )
        if cropped.ndim > 4:
            lead_shape = cropped.shape[:-3]
            resized = TF.resize(
                cropped.flatten(0, -4), [h, w], antialias=True
            ).reshape(*lead_shape, cropped.shape[-3], h, w)
        else:
            resized = TF.resize(cropped, [h, w], antialias=True)
    else:
        resized = chw_images

    if angles is not None:
        nosync_env = os.environ.get("RLINF_AUG_NOSYNC")
        use_nosync = (
            resized.is_cuda
            if (nosync_env is None or nosync_env == "")
            else nosync_env.strip().lower() not in ("0", "false", "no", "off")
        )
        if use_nosync:
            rotated = _rotate_batch_nosync(resized, angles)
        else:
            rotated = torch.stack(
                [TF.rotate(resized[i], angles[i], fill=0) for i in range(batch_size)],
                dim=0,
            )
    else:
        rotated = resized
    return rotated.movedim(-3, -1)


def _apply_batched_color_jitter(
    image: torch.Tensor,
    *,
    rng: torch.Generator | None = None,
    factors: torch.Tensor | None = None,
    bcs: tuple[float, float, float] = (0.3, 0.4, 0.5),
) -> torch.Tensor:
    """Apply batched torchvision-equivalent ColorJitter on ``(..., H, W, C)`` in ``[0, 1]``.

    Simulates ``ColorJitter(brightness=bcs[0], contrast=bcs[1], saturation=bcs[2])`` in
    brightness -> contrast -> saturation order using batched GPU tensor ops.
    When ``rng is None``, random factors are sampled on CPU and transferred
    non-blockingly to avoid GPU-CPU synchronization.
    """
    batch_size = image.shape[0]
    if batch_size == 0:
        return image
    b_max, c_max, s_max = float(bcs[0]), float(bcs[1]), float(bcs[2])
    if factors is None and b_max <= 0.0 and c_max <= 0.0 and s_max <= 0.0:
        return image

    dtype = image.dtype
    if factors is None:
        rng_device = rng.device if rng is not None else "cpu"
        u = torch.rand(
            (batch_size, 3), dtype=torch.float32, generator=rng, device=rng_device
        )
        if u.device != image.device:
            if u.device.type == "cpu" and image.device.type == "cuda":
                u = u.pin_memory()
            u = u.to(device=image.device, non_blocking=True)
        b = (u[:, 0] * 2.0 - 1.0) * max(0.0, b_max)
        c = (u[:, 1] * 2.0 - 1.0) * max(0.0, c_max)
        s = (u[:, 2] * 2.0 - 1.0) * max(0.0, s_max)
    else:
        f = factors
        if f.device.type == "cpu" and image.device.type == "cuda":
            f = f.to(dtype=torch.float32).pin_memory().to(
                device=image.device, non_blocking=True
            )
        else:
            f = f.to(device=image.device, dtype=torch.float32, non_blocking=True)
        b, c, s = f[:, 0], f[:, 1], f[:, 2]

    bcast_shape = (batch_size,) + (1,) * (image.ndim - 1)
    fb = (1.0 + b).reshape(bcast_shape)
    fc = (1.0 + c).reshape(bcast_shape)
    fs = (1.0 + s).reshape(bcast_shape)
    channels = image.shape[-1]

    if dtype in (torch.float32, torch.float64):
        if dtype != fb.dtype:
            fb = fb.to(dtype)
            fc = fc.to(dtype)
            fs = fs.to(dtype)
        # 1. Brightness
        image = (image * fb).clamp(0.0, 1.0)
        # 2. Contrast
        if channels == 3:
            luma_w = _get_bt601_luma_weights(image.device, dtype)
            gray_c = (image * luma_w).sum(dim=-1, keepdim=True)
        else:
            gray_c = image
        mean_c = gray_c.mean(dim=(-3, -2), keepdim=True)
        image = (image * fc + mean_c * (1.0 - fc)).clamp(0.0, 1.0)
        # 3. Saturation
        if channels == 3:
            gray_s = (image * luma_w).sum(dim=-1, keepdim=True)
            image = (image * fs + gray_s * (1.0 - fs)).clamp(0.0, 1.0)
        return image

    # Low-precision float path (bfloat16 / float16): match torchvision._blend and
    # rgb_to_grayscale stage-by-stage opmath rounding for bit-exact parity.
    om_fc = 1.0 - fc
    om_fs = 1.0 - fs
    image = (image * fb).to(dtype).clamp(0.0, 1.0)
    if channels == 3:
        r, g, bl = image.unbind(dim=-1)
        gray_c = (0.2989 * r + 0.5870 * g + 0.1140 * bl).to(dtype).unsqueeze(-1)
    else:
        gray_c = image
    mean_c = gray_c.mean(dim=(-3, -2), keepdim=True)
    image = ((image * fc).to(dtype) + (mean_c * om_fc).to(dtype)).clamp(0.0, 1.0)
    if channels == 3:
        r, g, bl = image.unbind(dim=-1)
        gray_s = (0.2989 * r + 0.5870 * g + 0.1140 * bl).to(dtype).unsqueeze(-1)
        image = ((image * fs).to(dtype) + (gray_s * om_fs).to(dtype)).clamp(0.0, 1.0)
    return image


def preprocess_observation(
    observation: Observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
    rng: torch.Generator | None = None,
    non_wrist_crop_scale: float = 0.95,
    non_wrist_max_rot_deg: float = 5.0,
    color_jitter_bcs: tuple[float, float, float] = (0.3, 0.4, 0.5),
) -> Observation:
    """Preprocess observations with optional image augmentations.

    For training, applies random crop, rotate, and color jitter augmentations.
    Resizes images to the target resolution with padding.

    Random draws use ``rng`` when provided; when ``rng`` is ``None`` (the
    default for every training caller) they fall back to the global CPU torch
    RNG with non-blocking device transfer, avoiding GPU-CPU synchronization.
    The eval path (``train=False``) applies no augmentation and is unaffected.
    """
    if not set(image_keys).issubset(observation.images):
        raise ValueError(
            f"images dict missing keys: expected {image_keys}, got {list(observation.images)}"
        )

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]
        history_shape = image.shape[:2] if image.ndim == 5 else None
        if history_shape is not None:
            image = image.flatten(0, 1)

        # Standardize to (B, H, W, C) format if input is (B, C, H, W)
        if image.shape[-1] <= 4 and image.shape[1] > 4:
            pass  # already (B, H, W, C)
        elif image.shape[1] <= 4:
            image = image.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)

        if image.shape[1:3] != image_resolution:
            image = resize_with_pad_torch(image, *image_resolution)

        if train:
            spatial_active = ("wrist" not in key) and (
                float(non_wrist_crop_scale) < 1.0 or float(non_wrist_max_rot_deg) > 0.0
            )
            jitter_active = any(float(v) > 0.0 for v in color_jitter_bcs)
            if spatial_active or jitter_active:
                # Convert from [-1, 1] to [0, 1] for augmentations
                image = image / 2.0 + 0.5
                # Keep matching patches aligned by sharing augmentation across time.
                augmentation_images = (
                    image.reshape(*history_shape, *image.shape[1:])
                    if history_shape is not None
                    else image
                )
                if "wrist" not in key:
                    augmentation_images = _apply_non_wrist_spatial_aug(
                        augmentation_images,
                        rng=rng,
                        crop_scale=non_wrist_crop_scale,
                        max_rot_deg=non_wrist_max_rot_deg,
                    )
                augmentation_images = _apply_batched_color_jitter(
                    augmentation_images,
                    rng=rng,
                    bcs=color_jitter_bcs,
                )
                image = (
                    augmentation_images.flatten(0, 1)
                    if history_shape is not None
                    else augmentation_images
                )

                # Back to [-1, 1]
                image = image * 2.0 - 1.0

        out_images[key] = (
            image.reshape(*history_shape, *image.shape[1:])
            if history_shape is not None
            else image
        )

    # Build masks
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            mask_shape = (
                out_images[key].shape[:2] if out_images[key].ndim == 5 else batch_shape
            )
            out_masks[key] = torch.ones(
                mask_shape, dtype=torch.bool, device=out_images[key].device
            )
        else:
            mask = observation.image_masks[key]
            if not isinstance(mask, torch.Tensor):
                mask = torch.as_tensor(mask)
            out_masks[key] = mask.bool()

    return Observation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
        pcd_xyz=observation.pcd_xyz,
        history_time_offsets=observation.history_time_offsets,
    )


@dataclasses.dataclass
class BaseModelConfig(abc.ABC):
    """Configuration shared by all models."""

    # Action space dimension.
    action_dim: int
    # Action sequence length.
    action_horizon: int
    # Tokenized prompt maximum length.
    max_token_len: int

    @abc.abstractmethod
    def create(self, **kwargs) -> BaseModel:
        """Create a new model, initializing parameters."""

    def fake_obs(self, batch_size: int = 1) -> Observation:
        """Create fake observations for testing."""
        return Observation(
            images={
                k: torch.ones(batch_size, *IMAGE_RESOLUTION, 3) for k in IMAGE_KEYS
            },
            image_masks={
                k: torch.ones(batch_size, dtype=torch.bool) for k in IMAGE_KEYS
            },
            state=torch.ones(batch_size, self.action_dim),
            tokenized_prompt=torch.ones(
                batch_size, self.max_token_len, dtype=torch.long
            ),
            tokenized_prompt_mask=torch.ones(
                batch_size, self.max_token_len, dtype=torch.bool
            ),
        )

    def fake_act(self, batch_size: int = 1) -> torch.Tensor:
        """Create fake actions for testing."""
        return torch.ones(batch_size, self.action_horizon, self.action_dim)


class BaseModel(nn.Module, abc.ABC):
    """Base class for all model implementations."""

    def __init__(self, action_dim: int, action_horizon: int, max_token_len: int):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.max_token_len = max_token_len

    @abc.abstractmethod
    def compute_loss(
        self,
        observation: Observation,
        actions: torch.Tensor,
        *,
        train: bool = False,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Compute the loss for a batch of observations and actions."""

    @abc.abstractmethod
    def sample_actions(
        self,
        observation: Observation,
        *,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample actions given an observation."""

    def forward(
        self,
        observation: Observation,
        actions: torch.Tensor,
        *,
        train: bool = True,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Default forward pass computes the loss."""
        return self.compute_loss(observation, actions, train=train, rng=rng)
