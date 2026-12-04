"""Pinned PP-OCRv6 visual backbones with width-safe, differentiable batching.

The classifier, LightSVTR neck, and train-only NRTR decoder are deliberately not
part of this module.  Official weights are loaded from local safetensors only;
constructing this adapter never downloads or executes remote model code.

Verified dependency: transformers==5.25.0.  Its official PPLCNetV4 implementation
is Apache-2.0, copyright 2026 The PaddlePaddle Team and HuggingFace Inc. team.
See SOURCE_NOTICES.md and the preserved upstream license/model cards.

This adapter's true-width preprocessing is an intentional research policy.  It
does not reproduce the publisher's minimum-width-320 padding for short crops.
Use the unmodified publisher processor/model for a publisher-product baseline.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


SOURCE_COMMIT = "2036246671d5b6ef627385f31a2d7f6477eb5d50"
SOURCE_URL = (
    "https://github.com/huggingface/transformers/blob/" + SOURCE_COMMIT
    + "/src/transformers/models/pp_lcnet_v4/modeling_pp_lcnet_v4.py"
)
PROCESSOR_SOURCE_URL = (
    "https://github.com/huggingface/transformers/blob/" + SOURCE_COMMIT
    + "/src/transformers/models/pp_ocrv6_small_rec/image_processing_pp_ocrv6_small_rec.py"
)
CHECKPOINTS: dict[str, dict[str, Any]] = {
    "tiny": {
        "repo_id": "PaddlePaddle/PP-OCRv6_tiny_rec_safetensors",
        "revision": "6f2d2d51b4b4226d7a2329a02f416f4994106f3a",
        "weight_sha256": "cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7",
        "weight_bytes": 4474264,
        "config_sha256": "d8a130cc18e1833aa5f352e057b5cd0e254c46efc5709823f73d53a8b5a42969",
        "output_channels": 160,
        "backbone_parameters": 507396,
    },
    "small": {
        "repo_id": "PaddlePaddle/PP-OCRv6_small_rec_safetensors",
        "revision": "fe049fb103f57443fe8840c54ed06b702f3c1de5",
        "weight_sha256": "f65a332afe5aa663f0b9d5706f4ae8457b5b4058a842d5c1eb22df505c27d642",
        "weight_bytes": 21204736,
        "config_sha256": "8693fd8485e8543e13d0f6dde3891a3f4af9a47fc4e3a391fbed71f8015c899e",
        "output_channels": 384,
        "backbone_parameters": 2684328,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _asset_path(assets_dir: Path, kind: str, filename: str) -> Path:
    """Accept the audited flat folder or a conventional per-kind HF folder."""
    candidates = (
        assets_dir / f"{kind}_{filename}",
        assets_dir / kind / filename,
        assets_dir / filename,
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing local {kind} {filename}; checked {candidates}")


def _check_file(path: Path, expected_sha: str, expected_bytes: int | None = None) -> None:
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"Unexpected byte size for pinned asset {path}")
    if _sha256(path) != expected_sha:
        raise ValueError(f"SHA-256 mismatch for pinned asset {path}")


class PretrainedPaddleFrontEnd(nn.Module):
    """LCNetV4 only, accepting normalized BGR tensors of shape B,3,48,W.

    ``widths`` contains each crop's true resized pixel width before batch padding.
    The adapter removes image padding *before* any convolution or SE channel gate.
    Crops are batched only when their true widths match.  The returned sequence
    padding is zero; downstream mixers/CTC must honor the returned lengths.

    BatchNorm affine parameters remain trainable.  Running statistics stay frozen
    in both training and evaluation, so no crop depends on unrelated batch mates.
    ``load_pretrained=False`` uses the same pinned architecture with random weights
    and requires the local pinned config, but not the checkpoint binary.
    """

    input_height = 48

    def __init__(
        self,
        kind: str,
        assets_dir: str | Path,
        load_pretrained: bool = True,
        horizontal_pool: int = 2,
    ):
        super().__init__()
        if kind not in CHECKPOINTS:
            raise ValueError(f"kind must be one of {tuple(CHECKPOINTS)}, got {kind!r}")
        if isinstance(horizontal_pool, bool) or horizontal_pool not in (1, 2):
            raise ValueError("horizontal_pool must be 1 or 2")
        try:
            from transformers.models.pp_lcnet_v4.configuration_pp_lcnet_v4 import PPLCNetV4Config
            from transformers.models.pp_lcnet_v4.modeling_pp_lcnet_v4 import PPLCNetV4Backbone
        except ImportError as exc:
            raise ImportError(
                "Native PP-OCRv6 support is required; tested with transformers==5.25.0. "
                "The 5.8.0 wheel does not contain these model classes."
            ) from exc

        self.kind = kind
        self.horizontal_pool = int(horizontal_pool)
        self.assets_dir = Path(assets_dir)
        self.provenance = dict(CHECKPOINTS[kind])
        self.output_channels = self.provenance["output_channels"]
        config_path = _asset_path(self.assets_dir, kind, "config.json")
        _check_file(config_path, self.provenance["config_sha256"])
        self.recognition_config = json.loads(config_path.read_text())
        backbone_config = PPLCNetV4Config.from_dict(self.recognition_config["backbone_config"])
        self.backbone = PPLCNetV4Backbone(backbone_config)
        self.loaded_pretrained = False
        self.missing_tracking_buffers: list[str] = []

        if load_pretrained:
            from safetensors import safe_open

            checkpoint_path = _asset_path(self.assets_dir, kind, "model.safetensors")
            _check_file(
                checkpoint_path,
                self.provenance["weight_sha256"],
                self.provenance["weight_bytes"],
            )
            prefix = "model.backbone."
            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as checkpoint:
                state = {
                    key.removeprefix(prefix): checkpoint.get_tensor(key)
                    for key in checkpoint.keys() if key.startswith(prefix)
                }
            if not state:
                raise ValueError("Pinned checkpoint has no model.backbone tensors")
            incompatible = self.backbone.load_state_dict(state, strict=False)
            unexpected = list(incompatible.unexpected_keys)
            missing = [
                key for key in incompatible.missing_keys
                if not key.endswith(".num_batches_tracked")
            ]
            if unexpected or missing:
                raise RuntimeError(f"Backbone checkpoint mismatch: missing={missing}, unexpected={unexpected}")
            self.missing_tracking_buffers = list(incompatible.missing_keys)
            self.loaded_pretrained = True

        count = sum(parameter.numel() for parameter in self.backbone.parameters())
        if count != self.provenance["backbone_parameters"]:
            raise RuntimeError(f"Native backbone parameter count changed: {count}")
        self.train(True)

    def _freeze_bn_statistics(self) -> None:
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def train(self, mode: bool = True) -> "PretrainedPaddleFrontEnd":
        super().train(mode)
        self._freeze_bn_statistics()
        return self

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def engineering_receipt(self) -> dict[str, Any]:
        """Explicit geometry/provenance accounting for an experiment manifest."""
        return {
            "kind": self.kind,
            "input_height": self.input_height,
            "input_color_normalization": "BGR; (uint8_value-127.5)/127.5",
            "vertical_pool": 3,
            "horizontal_pool": self.horizontal_pool,
            "publisher_pooling_preserved": self.horizontal_pool == 2,
            "output_channels": self.output_channels,
            "output_lengths": "observed after true-width backbone and fixed pooling",
            "output_capacity": "maximum observed valid length in this batch",
            "image_batching": "identical true widths only; no image padding enters SE",
            "batchnorm_running_statistics": "frozen; affine parameters remain trainable",
            "backbone_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": self.trainable_parameter_count,
            "loaded_pretrained": self.loaded_pretrained,
            "checkpoint_repo_id": self.provenance["repo_id"],
            "checkpoint_revision": self.provenance["revision"],
            "checkpoint_sha256": self.provenance["weight_sha256"],
            "official_source": SOURCE_URL,
        }

    def forward(self, images: Tensor, widths: Tensor | Sequence[int]) -> tuple[Tensor, Tensor]:
        if images.ndim != 4 or images.shape[1:3] != (3, self.input_height):
            raise ValueError(f"Expected B,3,48,W normalized BGR input, got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError("Expected floating-point normalized BGR images")
        batch = images.shape[0]
        if batch == 0:
            raise ValueError("At least one crop is required")
        width_tensor = torch.as_tensor(widths)
        if width_tensor.ndim != 1 or width_tensor.numel() != batch:
            raise ValueError("widths must contain one integer per input crop")
        if width_tensor.dtype == torch.bool or width_tensor.is_floating_point() or width_tensor.is_complex():
            raise TypeError("widths must be integers, not rounded floating-point values")
        true_widths = width_tensor.detach().cpu().tolist()
        if any(width < 1 or width > images.shape[-1] for width in true_widths):
            raise ValueError("Each true width must be positive and no larger than the padded tensor width")

        # Enforce the invariant even if a caller manually changed a child BN mode.
        self._freeze_bn_statistics()
        buckets: dict[int, list[int]] = defaultdict(list)
        for index, width in enumerate(true_widths):
            buckets[width].append(index)
        rows: list[Tensor | None] = [None] * batch
        observed_lengths = [0] * batch
        for width, indices in buckets.items():
            # Never send batch image padding through spatial convolutions or SE.
            index_tensor = torch.tensor(indices, dtype=torch.long, device=images.device)
            crops = images.index_select(0, index_tensor)[..., :width]
            features = self.backbone(crops).feature_maps[-1]
            if features.shape[-2] < 3 or features.shape[-1] < self.horizontal_pool:
                raise ValueError("Crop is too narrow for the configured pooling; increase resized width")
            pooled = F.avg_pool2d(features, kernel_size=(3, self.horizontal_pool))
            if pooled.shape[2] != 1:
                raise RuntimeError(f"Expected one pooled feature row, got {tuple(pooled.shape)}")
            sequences = pooled.squeeze(2).transpose(1, 2)
            length = sequences.shape[1]  # Observed output, never an assumed W/stride formula.
            for local_index, original_index in enumerate(indices):
                rows[original_index] = sequences[local_index]
                observed_lengths[original_index] = length

        assert all(row is not None for row in rows)
        output = pad_sequence(rows, batch_first=True, padding_value=0.0)
        lengths = torch.tensor(observed_lengths, dtype=torch.long, device=images.device)
        return output, lengths


def preprocess_rgb_crops(
    crops: Sequence[Any],
    *,
    max_width: int = 3200,
    min_width: int = 8,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Individually resize raw RGB uint8 crops, then produce normalized BGR.

    Inputs: PIL images, NumPy H,W,3 uint8 arrays, or Torch 3,H,W uint8 tensors.
    CPU bilinear resize uses antialias=False, matching the publisher's tensor
    processor operations. The returned batch alone has zero right padding;
    ``PretrainedPaddleFrontEnd`` removes it before the backbone. Tiny widths are
    stretched to at least eight pixels, and widths above max_width are compressed.
    Float inputs are rejected to prevent ambiguous/double normalization.
    """
    if not crops:
        raise ValueError("At least one crop is required")
    if not isinstance(min_width, int) or not isinstance(max_width, int) or not 8 <= min_width <= max_width:
        raise ValueError("Require integer widths with 8 <= min_width <= max_width")
    import numpy as np
    from PIL import Image

    resized: list[Tensor] = []
    widths: list[int] = []
    for crop in crops:
        if isinstance(crop, Image.Image):
            array = np.array(crop.convert("RGB"), dtype=np.uint8, copy=True)
            image = torch.from_numpy(array).permute(2, 0, 1)
        elif isinstance(crop, np.ndarray):
            if crop.ndim != 3 or crop.shape[2] != 3:
                raise ValueError("NumPy crops must have H,W,3 RGB shape")
            image = torch.from_numpy(np.array(crop, copy=True)).permute(2, 0, 1)
        elif isinstance(crop, Tensor):
            image = crop.detach().cpu()
        else:
            raise TypeError(f"Unsupported crop type: {type(crop).__name__}")
        if image.ndim != 3 or image.shape[0] != 3 or min(image.shape[1:]) < 1:
            raise ValueError("Each crop must contain three RGB channels and positive spatial dimensions")
        if image.dtype != torch.uint8:
            raise TypeError("Raw crops must use uint8 RGB; normalized BGR tensors belong in forward()")
        width = min(max_width, max(min_width, math.ceil(48 * image.shape[2] / image.shape[1])))
        image = F.interpolate(
            image.unsqueeze(0), size=(48, width), mode="bilinear",
            align_corners=False, antialias=False,
        ).squeeze(0)
        image = (image[[2, 1, 0]].to(torch.float32) - 127.5) / 127.5
        resized.append(image)
        widths.append(width)
    maximum = max(widths)
    images = torch.stack([F.pad(image, (0, maximum - width)) for image, width in zip(resized, widths)])
    return images.to(device=device), torch.tensor(widths, dtype=torch.long, device=device)


__all__ = [
    "PretrainedPaddleFrontEnd", "preprocess_rgb_crops", "CHECKPOINTS",
    "SOURCE_COMMIT", "SOURCE_URL", "PROCESSOR_SOURCE_URL",
]
