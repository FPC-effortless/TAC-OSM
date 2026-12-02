"""Compact visual TAC hybrid, with the pinned source operators unchanged.

The module accepts a trainable frontend's visual feature sequence and returns
features for a CTC head. It registers no byte embedding, byte output head,
cross-attention bridge, pretrained visual encoder, or autoregressive decoder.

Each source block includes two normalized associative banks, a rotary field,
bounded local scaled-dot-product attention, comparison projections, and a
gated feed-forward path. This is a TAC hybrid, not attention-free COG.

Full-crop context uses two whole-stack passes with shared weights and a
counted learned concatenation projection by default. It uses about twice the
mixer computation of a forward pass; it does not double the shared weights.
Only the forward mode with unpadded observations returns reusable state.
This module supplies source/math checks, not trained OCR capability evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Literal

import torch
from torch import Tensor, nn


SOURCE_COMMIT = "d2700f9b3864dab0d71a59a96643bbb72635f144"
SOURCE_DIR = Path(__file__).resolve().parent / "upstream" / "langcache104"
SOURCE_HASHES = {
    "model.py": "84507fd17ace7eb2e880d5f15ee7a3a80c41543041eee103ca926966bcd1e882",
    "kernels.py": "1c2782bbaaac7aa54722f420bbbad8c5215f260ed591a6cef154c0540f41b8d1",
}


def load_verified_upstream(source_dir: str | Path = SOURCE_DIR):
    """Verify both operator files before importing their exact bytes."""
    root = Path(source_dir).resolve()
    for filename, expected in SOURCE_HASHES.items():
        actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned TAC source hash mismatch for {filename}: {actual}")
    package_name = "_ocr_tac104_" + SOURCE_HASHES["model.py"][:16]
    model_name = package_name + ".model"
    if model_name in sys.modules:
        return sys.modules[model_name]
    package = types.ModuleType(package_name)
    package.__path__ = [str(root)]
    package.__package__ = package_name
    sys.modules[package_name] = package
    spec = importlib.util.spec_from_file_location(model_name, root / "model.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import the pinned TAC module at {root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[model_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(model_name, None)
        sys.modules.pop(package_name + ".kernels", None)
        sys.modules.pop(package_name, None)
        raise
    return module


_UPSTREAM = load_verified_upstream()


@dataclass(frozen=True)
class TacVisualConfig:
    """Native TAC dimensions plus declared visual direction/fusion wiring.

    D/H divisibility is a visual-study restriction, not an upstream claim.
    Native key/value dimensions are per head and need not equal D/H.
    """

    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    key_dim: int = 16
    value_dim: int = 16
    write_rank: int = 1
    ffn_dim: int = 256
    window: int = 16
    chunk_size: int = 16
    rotary: bool = True
    local_rope: bool = True
    direction: Literal["forward", "bidirectional"] = "bidirectional"
    fusion: Literal["concat", "mean"] = "concat"

    def __post_init__(self):
        # Run the exact source's dimension/parity checks as well as the new
        # adapter restrictions. A changed native source fails hash validation.
        self.native_config()
        if self.d_model % self.n_heads:
            raise ValueError("Visual TAC requires d_model divisible by n_heads")
        if self.direction not in ("forward", "bidirectional"):
            raise ValueError("direction must be forward or bidirectional")
        if self.fusion not in ("concat", "mean"):
            raise ValueError("fusion must be concat or mean")

    def native_config(self):
        source = _UPSTREAM
        names = (
            "d_model", "n_layers", "n_heads", "key_dim", "value_dim",
            "write_rank", "ffn_dim", "window", "chunk_size", "rotary", "local_rope",
        )
        return source.Config104(**{name: getattr(self, name) for name in names})

    @classmethod
    def scaled(cls, width: int, depth: int, **kwargs):
        """Scale banks, rotary field, local attention and FF together.

        Supported study widths are 96/128/192/256; custom explicit dimensions
        remain available through the ordinary constructor.
        """
        if width not in (96, 128, 192, 256):
            raise ValueError("scaled widths are 96, 128, 192, or 256")
        values = dict(d_model=width, n_layers=depth, n_heads=4,
                      key_dim=width // 8, value_dim=width // 8,
                      ffn_dim=2 * width)
        values.update(kwargs)
        return cls(**values)


def clone_state(state):
    """Own compact state storage without cutting its gradient graph."""
    source = _UPSTREAM
    if not isinstance(state, source.State104):
        raise ValueError("State104 required")
    layers = tuple(source.LayerState104(**{
        name: tensor.clone(memory_format=torch.contiguous_format)
        for name, tensor in layer.tensors().items()
    }) for layer in state.layers)
    return source.State104(state.owners, state.clock, layers, state.config_signature)


def state_nbytes(state) -> int:
    """Logical state tensor bytes; excludes allocator and autograd memory."""
    return 0 if state is None else state.state_bytes()


def state_storage_nbytes(state) -> int:
    """Unique backing-storage bytes, excluding saved gradient intermediates."""
    if state is None:
        return 0
    storages = {}
    for layer in state.layers:
        for tensor in layer.tensors().values():
            storage = tensor.untyped_storage()
            storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def reverse_valid_prefix(x: Tensor, lengths: Tensor) -> Tensor:
    """Reverse each valid prefix without moving suffix padding into evidence."""
    positions = torch.arange(x.shape[1], device=x.device)[None, :]
    indices = torch.where(positions < lengths[:, None],
                          lengths[:, None] - 1 - positions, positions)
    return x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))


class TacVisualMixer(nn.Module):
    arm = "visual-tac104-hybrid"

    def __init__(self, config: TacVisualConfig | None = None):
        super().__init__()
        self.config = config if config is not None else TacVisualConfig()
        if not isinstance(self.config, TacVisualConfig):
            raise ValueError("TacVisualConfig required")
        source = load_verified_upstream()
        native = self.config.native_config()
        self.blocks = nn.ModuleList(source.Block104(native)
                                    for _ in range(native.n_layers))
        self.output_norm = source.RMSNorm104(native.d_model)
        self.fusion = (nn.Linear(2 * native.d_model, native.d_model, bias=False)
                       if self.config.direction == "bidirectional"
                       and self.config.fusion == "concat" else None)
        if self.fusion is not None:
            # Begin at the transparent mean of the two exact source passes;
            # all 2D^2 entries remain active, trainable, counted parameters.
            with torch.no_grad():
                identity = torch.eye(native.d_model, dtype=self.fusion.weight.dtype,
                                     device=self.fusion.weight.device) * 0.5
                self.fusion.weight.copy_(torch.cat((identity, identity), dim=1))
        binding = {"adapter": "visual-tac104-hybrid.v1",
                   "config": asdict(self.config), "source_sha256": SOURCE_HASHES}
        self.config_signature = hashlib.sha256(json.dumps(
            binding, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()

    @property
    def width(self) -> int:
        return self.config.d_model

    @property
    def source(self):
        return _UPSTREAM

    @staticmethod
    def _owners(owners):
        return _UPSTREAM.DeepCacheTAC104._owners(owners)

    def start(self, owners):
        """Empty state for a causal feature stream with explicit ownership."""
        owners = self._owners(owners)
        c, b = self.config, len(owners)
        new = self.output_norm.weight.new_zeros
        layers = tuple(self.source.LayerState104(
            new((b, c.n_heads, c.value_dim, c.key_dim)),
            new((b, c.n_heads, c.key_dim)),
            new((b, c.n_heads, c.value_dim, c.key_dim)),
            new((b, c.n_heads, c.key_dim)),
            new((b, c.n_heads, c.value_dim)),
            new((b, c.n_heads, 0, c.key_dim)),
            new((b, c.n_heads, 0, c.value_dim)),
        ) for _ in range(c.n_layers))
        return self.source.State104(owners, 0, layers, self.config_signature)

    def _validate_features(self, features, lengths):
        c, weight = self.config, self.output_norm.weight
        if (not isinstance(features, Tensor) or features.ndim != 3
                or min(features.shape) < 1 or features.shape[-1] != c.d_model):
            raise ValueError("Nonempty visual features [B,T,d_model] required")
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise ValueError("Pinned TAC supports FP32/FP64 without autocast")
        if weight.dtype not in (torch.float32, torch.float64):
            raise ValueError("Pinned TAC supports FP32/FP64 only")
        if features.dtype != weight.dtype or features.device != weight.device:
            raise ValueError("Visual features and model must share dtype and device")
        b, t, _ = features.shape
        if lengths is None:
            lengths = torch.full((b,), t, dtype=torch.long, device=features.device)
        if (not isinstance(lengths, Tensor) or lengths.dtype != torch.long
                or lengths.shape != (b,)):
            raise ValueError("lengths must be Long[B]")
        lengths = lengths.to(device=features.device)
        if bool(((lengths < 1) | (lengths > t)).any()):
            raise ValueError("Every valid prefix length must lie in [1,T]")
        mask = torch.arange(t, device=features.device)[None, :] < lengths[:, None]
        # masked_fill removes even nonfinite suffix padding; multiplication by
        # zero would leave NaNs and contaminate bank or attention arithmetic.
        features = features.masked_fill(~mask[..., None], 0)
        if not bool(torch.isfinite(features).all()):
            raise ValueError("Valid visual observations must be finite")
        return features, lengths, mask

    def _validate_state(self, state, owners, features):
        c, weight = self.config, self.output_norm.weight
        if (not isinstance(state, self.source.State104) or state.owners != owners
                or type(state.clock) is not int or state.clock < 0
                or features.shape[0] != len(owners) or len(state.layers) != c.n_layers):
            raise ValueError("Complete same-owner source layer state and legal clock required")
        if state.config_signature != self.config_signature:
            raise ValueError("Carried state configuration does not match this visual mixer")
        if c.local_rope and state.clock + features.shape[1] > 2 ** 53:
            raise ValueError("RoPE clocks must remain in the exact float64 integer range")
        b, tail = len(owners), min(state.clock, c.window - 1)
        shapes = {
            "fast_memory": (b, c.n_heads, c.value_dim, c.key_dim),
            "slow_memory": (b, c.n_heads, c.value_dim, c.key_dim),
            "fast_mass": (b, c.n_heads, c.key_dim),
            "slow_mass": (b, c.n_heads, c.key_dim),
            "rotary": (b, c.n_heads, c.value_dim),
            "recent_key": (b, c.n_heads, tail, c.key_dim),
            "recent_value": (b, c.n_heads, tail, c.value_dim),
        }
        for layer in state.layers:
            if not isinstance(layer, self.source.LayerState104):
                raise ValueError("Source LayerState104 required")
            for name, shape in shapes.items():
                value = getattr(layer, name)
                if (not isinstance(value, Tensor) or tuple(value.shape) != shape
                        or value.dtype != weight.dtype or value.device != weight.device
                        or not bool(torch.isfinite(value).all())):
                    raise ValueError("State shape/precision/device/finite mismatch: " + name)

    def _pass(self, features, mask, state, mode):
        x, layers = features, []
        for block, layer in zip(self.blocks, state.layers):
            x, final = block(x, layer, mask, mode, state.clock)
            layers.append(final)
        x = self.output_norm(x).masked_fill(~mask[..., None], 0)
        final = self.source.State104(state.owners, state.clock + features.shape[1],
                                     tuple(layers), self.config_signature)
        # All paths own their returned state; never retain a long-chunk view.
        return x, clone_state(final)

    def forward(self, features: Tensor, *, lengths: Tensor | None = None,
                state=None, owners=None, mode: str = "chunk"):
        """Return ``(hidden[B,T,D], reusable_state_or_None)``.

        Padded inputs are whole crops: reusable state is intentionally absent
        because source local KV observes suffix positions. Carried input plus
        padding is rejected. Bidirectional mode always starts two fresh passes
        and never accepts/returns carried state. No detach occurs implicitly.
        """
        if mode not in ("chunk", "recurrent"):
            raise ValueError("mode must be chunk or recurrent")
        features, lengths, mask = self._validate_features(features, lengths)
        padded = not bool(mask.all())
        bidirectional = self.config.direction == "bidirectional"
        if state is not None and (padded or bidirectional):
            raise ValueError("Carried state requires an unpadded forward stream")
        if owners is None:
            if state is not None:
                raise ValueError("Continuing a carried state requires explicit owners")
            owners = tuple(f"fresh-{i}" for i in range(features.shape[0]))
        owners = self._owners(owners)
        if len(owners) != features.shape[0]:
            raise ValueError("There must be one explicit owner per batch member")
        state = self.start(owners) if state is None else state
        self._validate_state(state, owners, features)
        forward, final = self._pass(features, mask, state, mode)
        if bidirectional:
            reverse, _ = self._pass(reverse_valid_prefix(features, lengths), mask,
                                    self.start(owners), mode)
            reverse = reverse_valid_prefix(reverse, lengths)
            if self.fusion is None:
                output = (forward + reverse) * 0.5
            else:
                output = self.fusion(torch.cat((forward, reverse), dim=-1))
            return output.masked_fill(~mask[..., None], 0), None
        return forward, None if padded else final

    def step(self, feature: Tensor, *, state, owners):
        """One causal visual observation; image frontend streaming is separate."""
        if self.config.direction != "forward":
            raise ValueError("step requires a forward mixer")
        if not isinstance(feature, Tensor) or feature.ndim not in (2, 3):
            raise ValueError("step expects [B,D] or [B,1,D]")
        squeezed = feature.ndim == 2
        if squeezed:
            feature = feature[:, None, :]
        if feature.shape[1] != 1:
            raise ValueError("step accepts exactly one observation")
        output, state = self(feature, state=state, owners=owners, mode="recurrent")
        return (output[:, 0] if squeezed else output), state

    def parameter_breakdown(self):
        result = {name: 0 for name in (
            "associative_banks", "rotary_field", "local_attention",
            "comparison_projection", "feed_forward", "normalization", "fusion",
        )}
        for name, parameter in self.named_parameters():
            if ".fast." in name or ".slow." in name:
                group = "associative_banks"
            elif ".rotary_" in name:
                group = "rotary_field"
            elif ".local_" in name:
                group = "local_attention"
            elif ".perspective_out." in name:
                group = "comparison_projection"
            elif any(part in name for part in (".ffn_value.", ".ffn_gate.", ".ffn_out.")):
                group = "feed_forward"
            elif name.startswith("fusion."):
                group = "fusion"
            else:
                group = "normalization"
            result[group] += parameter.numel()
        return result

    def counts(self):
        count = sum(parameter.numel() for parameter in self.parameters())
        return {
            "trainable": sum(parameter.numel() for parameter in self.parameters()
                             if parameter.requires_grad),
            "deployed": count,
            "fixed_buffer_bytes": sum(buffer.numel() * buffer.element_size()
                                      for buffer in self.buffers()),
            "shared_stack_passes": 2 if self.config.direction == "bidirectional" else 1,
            "parameter_breakdown": self.parameter_breakdown(),
        }

    def maximum_state_nbytes(self, batch_size: int = 1):
        """Logical bounded causal state payload, excluding autograd history."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Positive integer batch_size required")
        c = self.config
        scalars = c.n_layers * batch_size * (
            2 * c.n_heads * (c.value_dim * c.key_dim + c.key_dim)
            + c.n_heads * c.value_dim
            + c.n_heads * (c.window - 1) * (c.key_dim + c.value_dim))
        return scalars * self.output_norm.weight.element_size()
