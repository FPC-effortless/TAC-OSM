"""Explicit neck candidates; constructs/counts real modules, never fits a budget."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from torch import Tensor, nn

from .scaled_cog import ScaledCogConfig, ScaledCogVisualMixer, _validated_lengths, mask_features


@dataclass(frozen=True)
class CogNeckConfig:
    input_width: int
    output_width: int
    mixer: ScaledCogConfig
    bridge_bias: bool = False


class ProjectedCogNeck(nn.Module):
    """Project visual channels to COG and back to the existing classifier width.

    Preserving the output width permits retaining the original alphabet/head,
    but the D-wide mixer may still reduce representational rank. This is a new
    neck; it is neither numerically equivalent to an original neck nor a trained
    replacement. Causal state ownership belongs to the caller.
    """
    def __init__(self, config: CogNeckConfig):
        super().__init__()
        if min(config.input_width, config.output_width) < 1:
            raise ValueError("bridge widths must be positive")
        self.config = config
        d = config.mixer.width
        self.input_projection = nn.Linear(config.input_width, d, bias=config.bridge_bias)
        self.mixer = ScaledCogVisualMixer(config.mixer)
        self.output_projection = nn.Linear(d, config.output_width, bias=config.bridge_bias)

    def forward(self, features: Tensor, lengths=None, state=None):
        if features.ndim != 3 or features.size(-1) != self.config.input_width:
            raise ValueError("features must have the configured [batch,time,input_width] shape")
        lengths = _validated_lengths(features, lengths)
        # Mask before the bridge: otherwise 0 * NaN can poison its weight gradient.
        features = mask_features(features, lengths)
        hidden, state = self.mixer(self.input_projection(features), lengths, state)
        output = self.output_projection(hidden)
        # A biased output bridge otherwise makes padded positions nonzero.
        return mask_features(output, lengths), state

    def count_receipt(self):
        mixer = self.mixer.count_receipt()
        bridges = sum(p.numel() for p in self.input_projection.parameters()) + sum(
            p.numel() for p in self.output_projection.parameters())
        return {"config": asdict(self.config), "parameters": sum(p.numel() for p in self.parameters()),
                "mixer_parameters": mixer["parameters"], "bridge_parameters": bridges,
                "full_classifier_included": False, "alphabet_or_head_changed": False,
                "quality_claim": False, "mixer_receipt": mixer}


def tiny_neck_config():
    return CogNeckConfig(160, 80, ScaledCogConfig(
        width=32, layers=2, ff_ratio=3, background_key_dim=8,
        payload_dim=8, payload_categories=8, direction="bidirectional"))


def small_neck_config():
    return CogNeckConfig(384, 120, ScaledCogConfig(
        width=96, layers=2, ff_ratio=3, background_key_dim=24,
        payload_dim=16, payload_categories=16, direction="bidirectional"))
