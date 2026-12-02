"""Shared visual stem and matched causal controls for a crop-only CTC study.

No detector, page parser, pretrained weights, or language-model decoder is hidden
in this parameter count. Causality refers to the feature mixer; the shared 2-D
convolutions have a bounded horizontal receptive field around each feature.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

D = 128
VOCAB = 257  # 0 is CTC blank; raw UTF-8 byte b is b+1.
FAMILIES = ("hh_visual", "u_visual", "gru", "attention", "conv_ctc")


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class PixelLayerNorm(nn.Module):
    """Normalize channels at one pixel, never across padded image columns."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def mask_columns(x, widths):
    keep = torch.arange(x.shape[-1], device=x.device)[None, :] < widths[:, None]
    return x.masked_fill(~keep[:, None, None, :], 0)


class CompactStem(nn.Module):
    """RGB, fixed height32; horizontal stride4; width-aware zero boundaries."""

    strides = ((2, 2), (2, 2), (2, 1), (2, 1))

    def __init__(self):
        super().__init__()
        channels = (3, 32, 64, 128, D)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels[i], channels[i + 1], 3, stride=s, padding=1),
                PixelLayerNorm(channels[i + 1]),
                nn.GELU(),
            )
            for i, s in enumerate(self.strides)
        ])

    @staticmethod
    def output_lengths(widths):
        return (widths + 3) // 4

    def forward(self, images, widths):
        if images.ndim != 4 or images.shape[1:3] != (3, 32):
            raise ValueError("Expected B,3,32,W images")
        widths = torch.as_tensor(widths, dtype=torch.long, device=images.device)
        if widths.shape != (images.shape[0],) or not bool(
            ((widths > 0) & (widths <= images.shape[-1])).all()
        ):
            raise ValueError("Invalid image widths")
        x = mask_columns(images, widths)
        lengths = widths
        for layer, stride in zip(self.layers, self.strides):
            x = layer(x)
            lengths = (lengths + stride[1] - 1) // stride[1]
            # This mask is essential: conv bias/LN could otherwise introduce
            # padding-dependent values that leak into valid columns next layer.
            x = mask_columns(x, lengths)
        return x.mean(dim=2).transpose(1, 2), lengths


class ControlBlock(nn.Module):
    def __init__(self, family: str, ff: int):
        super().__init__()
        self.family = family
        self.norm = nn.LayerNorm(D)
        self.norm2 = nn.LayerNorm(D)
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, ff), nn.GELU(), nn.Linear(ff, D))
        if family == "gru":
            self.operator = nn.GRU(D, D, batch_first=True)
        elif family == "attention":
            self.qkv = nn.Linear(D, 3 * D)
            self.register_buffer(
                "freq", torch.exp(-math.log(10000) * torch.arange(16) / 16),
                persistent=False,
            )
        elif family == "conv_ctc":
            self.operator = nn.Conv1d(D, D, kernel_size=3)
        else:
            raise ValueError(f"Unknown control family: {family}")

    def _rotary(self, x, position):
        theta = position[:, None] * self.freq.to(x.dtype)
        a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((a * theta.cos() - b * theta.sin(),
                            a * theta.sin() + b * theta.cos()), -1).flatten(-2)

    def forward(self, x, state=None):
        u = self.norm(x)
        if self.family == "gru":
            z, new_state = self.operator(u, state)
        elif self.family == "conv_ctc":
            previous = u.new_zeros(u.shape[0], 2, D) if state is None else state
            joined = torch.cat((previous, u), dim=1)
            z = self.operator(joined.transpose(1, 2)).transpose(1, 2)
            new_state = joined[:, -2:].clone()
        else:
            b, t, _ = u.shape
            q, k, v = [a.reshape(b, t, 4, 32).transpose(1, 2)
                       for a in self.qkv(u).chunk(3, dim=-1)]
            past = 0 if state is None else state[0].shape[2]
            position = torch.arange(past, past + t, device=u.device)
            q, k = self._rotary(q, position), self._rotary(k, position)
            if state is not None:
                k, v = torch.cat((state[0], k), 2), torch.cat((state[1], v), 2)
            # SDPA Boolean True means allowed. Explicit offset avoids the
            # upper-left non-square is_causal mask when a cache is present.
            allowed = torch.arange(past + t, device=u.device)[None, :] <= position[:, None]
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
            z = z.transpose(1, 2).reshape(b, t, D)
            new_state = (k, v)
        h = x + self.out(z)
        return h + self.ff(self.norm2(h)), new_state


class ControlMixer(nn.Module):
    def __init__(self, family: str, ff: tuple[int, int]):
        super().__init__()
        self.blocks = nn.ModuleList([ControlBlock(family, f) for f in ff])
        self.norm = nn.LayerNorm(D)

    def forward(self, x, state=None):
        states = []
        for i, block in enumerate(self.blocks):
            x, s = block(x, None if state is None else state[i])
            states.append(s)
        return self.norm(x), states

    def step(self, x, state=None):
        squeeze = x.ndim == 2
        if squeeze:
            x = x[:, None]
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("step expects B,128 or B,1,128")
        output, next_state = self(x, state)
        return (output[:, 0] if squeeze else output), next_state


@dataclass(frozen=True)
class ModelConfig:
    family: str
    target_parameters: int
    ff: tuple[int, int]
    seed: int = 6101

    def to_dict(self):
        return asdict(self)


def component_seed(seed: int, component: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{component}".encode()).digest()[:8], "big") % (2**63)


class CompactOCR(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        if config.family not in FAMILIES or len(config.ff) != 2 or min(config.ff) < 1:
            raise ValueError("Invalid compact OCR configuration")
        # Shared modules have identical initialization within a seed even when
        # mixer construction consumes a different number of RNG draws.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(component_seed(config.seed, "stem"))
            self.stem = CompactStem()
            torch.default_generator.manual_seed(component_seed(config.seed, "mixer"))
            if config.family in ("hh_visual", "u_visual"):
                from .cog_visual_mixer import HistoricalCogVisualMixer
                self.mixer = HistoricalCogVisualMixer(
                    kind="HH" if config.family == "hh_visual" else "U", ff=config.ff)
            else:
                self.mixer = ControlMixer(config.family, config.ff)
            torch.default_generator.manual_seed(component_seed(config.seed, "readout"))
            self.readout = nn.Linear(D, VOCAB)

    def forward(self, images, widths):
        features, lengths = self.stem(images, widths)
        # Each crop is independent. Never carry state through padded batches or
        # into the next crop/document. Streaming is a separate mixer API.
        hidden, _ = self.mixer(features)
        logits = self.readout(hidden)
        return logits.log_softmax(-1).transpose(0, 1), lengths

    def count_receipt(self):
        total = parameter_count(self)
        return {
            "family": self.config.family,
            "target_parameters": self.config.target_parameters,
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "deployed_recognizer_parameters": total,
            "stem_parameters": parameter_count(self.stem),
            "mixer_parameters": parameter_count(self.mixer),
            "readout_parameters": parameter_count(self.readout),
            "parameter_bytes_fp32": sum(p.numel() * p.element_size() for p in self.parameters()),
            "buffer_bytes": sum(b.numel() * b.element_size() for b in self.buffers()),
            "ff_parameters": sum(p.numel() for n, p in self.mixer.named_parameters() if ".ff." in n),
            "ff": list(self.config.ff),
            "relative_target_gap": (total - self.config.target_parameters) / self.config.target_parameters,
            "detector_included": False,
            "document_parser_included": False,
            "source_intrinsic_dormant_parameters": 4128 if self.config.family in ("hh_visual", "u_visual") else 0,
            "structurally_active_parameters": total - (4128 if self.config.family in ("hh_visual", "u_visual") else 0),
        }


def choose_config(family: str, target: int, seed: int = 6101) -> ModelConfig:
    # Every added parameter participates in a declared FF layer, not padding.
    # The original HH/U source has fixed D128; this budget sweep changes FF
    # width, not memory-state width. Report that limitation alongside results.
    base = parameter_count(CompactOCR(ModelConfig(family, target, (1, 1), seed)))
    ff_sum = max(2, round((target - base) / 257) + 2)
    ff = (ff_sum // 2, ff_sum - ff_sum // 2)
    config = ModelConfig(family, target, ff, seed)
    actual = parameter_count(CompactOCR(config))
    if abs(actual - target) / target > 0.01:
        raise ValueError(f"Cannot match {family} to {target}: {actual}")
    return config
