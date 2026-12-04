"""Complete size-counted recognizers, with pretrained vision and new necks.

Publisher-alphabet and UTF-8 byte output are distinct study tracks. Keeping a
publisher alphabet or classifier does not demonstrate preserved multilingual
recognition after replacing its neck. All new necks require training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from .controls import ControlConfig, ControlMixer, masked

FAMILIES = ("cog", "cog_unified", "tac", "bigru", "attention", "conv")
TARGETS = {"tiny": 1106702, "small": 5275238}
BACKBONES = {"tiny": 507396, "small": 2684328}
CHANNELS = {"tiny": 160, "small": 384}
NATIVE_HIDDEN = {"tiny": 80, "small": 120}
NATIVE_CLASSES = {"tiny": 6906, "small": 18710}
WEIGHT_SHA256 = {
    "tiny": "cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7",
    "small": "f65a332afe5aa663f0b9d5706f4ae8457b5b4058a842d5c1eb22df505c27d642",
}


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def component_seed(seed: int, component: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{component}".encode()).digest()[:8], "big") % (2**63)


@dataclass(frozen=True)
class RecognizerConfig:
    size: str
    family: str
    track: str
    width: int
    layers: int
    ff_width: int
    key_dim: int
    value_dim: int
    seed: int = 6201
    side_dim: int = 8
    slots: int = 8
    heads: int = 4
    horizontal_pool: int = 1

    def __post_init__(self):
        if self.size not in TARGETS or self.family not in FAMILIES:
            raise ValueError("Unknown model size or family")
        if self.track not in ("publisher_alphabet", "byte_ctc"):
            raise ValueError("Track must be explicit")
        if self.horizontal_pool not in (1, 2):
            raise ValueError("Horizontal pooling must be1(new high-resolution study) or2(native)")
        if min(self.width, self.layers, self.ff_width, self.key_dim, self.value_dim) < 1:
            raise ValueError("Positive dimensions required")

    def to_dict(self):
        return asdict(self)


def make_mixer(c: RecognizerConfig) -> nn.Module:
    if c.family in ("cog", "cog_unified"):
        from .cog.scaled_cog import ScaledCogConfig, ScaledCogVisualMixer
        return ScaledCogVisualMixer(ScaledCogConfig(
            width=c.width, layers=c.layers, ff_widths=(c.ff_width,) * c.layers,
            slots=c.slots, background_key_dim=c.key_dim, payload_dim=c.value_dim,
            payload_categories=c.value_dim, unified_side=c.family == "cog_unified",
            side_dim=c.side_dim, direction="bidirectional", retain_legacy_unused_prefix=False))
    if c.family == "tac":
        from .tac.tac_visual_mixer import TacVisualConfig, TacVisualMixer
        return TacVisualMixer(TacVisualConfig(
            d_model=c.width, n_layers=c.layers, n_heads=c.heads,
            key_dim=c.key_dim, value_dim=c.value_dim, ffn_dim=c.ff_width,
            direction="bidirectional", fusion="concat", window=16, chunk_size=16))
    return ControlMixer(ControlConfig(c.family, c.width, c.layers, c.ff_width, heads=c.heads))


class RecognitionNeck(nn.Module):
    def __init__(self, config: RecognizerConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(CHANNELS[config.size], config.width, bias=False)
        self.mixer = make_mixer(config)
        self.output_projection = nn.Linear(config.width, NATIVE_HIDDEN[config.size], bias=False)

    def forward(self, features, lengths):
        # Mask before Linear too: a zero downstream gradient times NaN input
        # otherwise contaminates the projection weight gradient.
        x = masked(self.input_projection(masked(features, lengths)), lengths)
        x, state = self.mixer(x, lengths=lengths)
        if state is not None:
            raise RuntimeError("A full-crop recognizer must not emit reusable state")
        return masked(self.output_projection(x), lengths)


class CompactOCRv2(nn.Module):
    def __init__(self, config: RecognizerConfig, assets_dir: str | Path, *, load_pretrained=True):
        super().__init__()
        from .frontend import PretrainedPaddleFrontEnd
        self.config = config
        assets_dir = Path(assets_dir)
        # Fork only CPU RNG. Shared visual/head initialization does not depend
        # on how many random draws a competing mixer consumes.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(component_seed(config.seed, "vision"))
            self.frontend = PretrainedPaddleFrontEnd(config.size, assets_dir, load_pretrained=load_pretrained,
                                                    horizontal_pool=config.horizontal_pool)
            torch.default_generator.manual_seed(component_seed(config.seed, "neck"))
            self.neck = RecognitionNeck(config)
            torch.default_generator.manual_seed(component_seed(config.seed, "ctc"))
            classes = 257 if config.track == "byte_ctc" else NATIVE_CLASSES[config.size]
            self.classifier = nn.Linear(NATIVE_HIDDEN[config.size], classes)
        self.classifier_initialization = ("shared_random_byte_head" if config.track == "byte_ctc"
                                          else "shared_random_publisher_alphabet_head")
        if config.track == "publisher_alphabet" and load_pretrained:
            path = assets_dir / f"{config.size}_model.safetensors"
            if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT_SHA256[config.size]:
                raise ValueError("Publisher classifier checkpoint digest mismatch")
            weights = load_file(str(path), device="cpu")
            # Resolve from the exact observed unique native classifier shape;
            # ambiguity or a changed checkpoint fails before copying.
            shape = tuple(self.classifier.weight.shape)
            keys = [k for k, v in weights.items() if tuple(v.shape) == shape and k.endswith("weight")]
            if len(keys) != 1:
                raise ValueError(f"Expected one native classifier, found {keys}")
            key = keys[0]
            bias_key = key[:-6] + "bias"
            self.classifier.load_state_dict({"weight": weights[key], "bias": weights[bias_key]}, strict=True)
            self.classifier_initialization = "unchanged_publisher_final_linear_new_neck_untrained"

    def forward(self, images, widths):
        features, lengths = self.frontend(images, widths)
        hidden = self.neck(features, lengths)
        logits = self.classifier(hidden)
        # CTC requires log probabilities, not a second softmax of probabilities.
        return logits.log_softmax(-1).transpose(0, 1), lengths

    def count_receipt(self):
        total = count(self)
        ff_parameters = sum(p.numel() for name, p in self.neck.mixer.named_parameters()
                            if ".ff." in name or ".ffn_" in name)
        return {"config": self.config.to_dict(), "target_parameters": TARGETS[self.config.size],
                "deployed_recognizer_parameters": total,
                "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "visual_backbone_parameters": count(self.frontend),
                "neck_parameters": count(self.neck), "mixer_parameters": count(self.neck.mixer),
                "classifier_parameters": count(self.classifier),
                "parameter_bytes_fp32": sum(p.numel() * p.element_size() for p in self.parameters()),
                "buffer_bytes": sum(b.numel() * b.element_size() for b in self.buffers()),
                "ff_parameters_name_inventory": ff_parameters,
                "ff_ratio": self.config.ff_width / self.config.width,
                "relative_target_gap": (total - TARGETS[self.config.size]) / TARGETS[self.config.size],
                "classifier_initialization": self.classifier_initialization,
                "training_status": "NEW_NECK_UNTRAINED", "detector_included": False,
                "padding_parameters": 0, "new_optimizer_steps": 0}


def structural_count(config: RecognizerConfig):
    """Count the actual neck graph plus separately verified fixed components."""
    with torch.device("meta"):
        neck = RecognitionNeck(config)
    head = (NATIVE_HIDDEN[config.size] + 1) * (
        257 if config.track == "byte_ctc" else NATIVE_CLASSES[config.size])
    return BACKBONES[config.size] + count(neck) + head

