"""COMPACT-OCR-002: scalable visual derivative of the pinned REPAIR-009 COG.

This is not the historical graph. It reuses its unmodified scan/delta kernels,
parameterizes visual/core dimensions, prunes dead address rows, and optionally
combines two tied causal passes for an entire text crop. No attention is used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

SOURCE_COMMIT = "832230478f5a2a59ca171ea5985b645e676f353f"
SOURCE_SHA256 = "eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8"
SOURCE_PATH = Path(__file__).parent / "upstream" / "repair009_model.py"
DERIVATIVE_ID = "COMPACT-OCR-002/COG-SCALED"


def verified_source(path: Path = SOURCE_PATH):
    path = Path(path)
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != SOURCE_SHA256:
        raise ValueError(f"Historical COG source hash mismatch: {observed}")
    name = "_ocr_v2_repair009_" + SOURCE_SHA256[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


_KERNELS = verified_source()


@dataclass(frozen=True)
class ScaledCogConfig:
    width: int = 128
    layers: int = 4
    ff_ratio: float = 3.0
    ff_widths: tuple[int, ...] | None = None
    slots: int = 8
    background_key_dim: int = 24
    payload_dim: int = 8
    payload_categories: int = 8
    local_hidden: int | None = None
    local_latent: int | None = None
    unified_side: bool = False
    side_dim: int = 8
    direction: str = "causal"
    retain_legacy_unused_prefix: bool = False
    residual_init_scale: bool = True

    def __post_init__(self):
        for name in ("width", "layers", "slots", "background_key_dim",
                     "payload_dim", "payload_categories", "side_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width < 4 or self.width % 2:
            raise ValueError("width must be even and at least 4")
        if self.side_dim < 2:
            raise ValueError("side_dim must be at least 2")
        if not math.isfinite(self.ff_ratio) or self.ff_ratio <= 0:
            raise ValueError("ff_ratio must be finite and positive")
        for name in ("local_hidden", "local_latent"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.ff_widths is not None:
            if len(self.ff_widths) != self.layers or any(
                not isinstance(f, int) or isinstance(f, bool) or f < 1 for f in self.ff_widths
            ):
                raise ValueError("ff_widths must contain one positive integer per layer")
        if min(self.ff) < 1:
            raise ValueError("ff_ratio produces an empty feed-forward layer")
        if self.direction not in ("causal", "bidirectional", "bidirectional_tied"):
            raise ValueError("direction must be causal or bidirectional")

    @property
    def local_h(self):
        return self.local_hidden if self.local_hidden is not None else self.width * 3 // 4

    @property
    def local_kv(self):
        return self.local_latent if self.local_latent is not None else self.width // 4

    @property
    def ff(self):
        return self.ff_widths if self.ff_widths is not None else (round(self.width * self.ff_ratio),) * self.layers

    def to_dict(self):
        return asdict(self)


class ScaledCogState(NamedTuple):
    layers: tuple[tuple[Tensor, Tensor], ...]
    visual_tail: Tensor
    sides: tuple[tuple[Tensor, Tensor], ...] | None


def _map_state(state, function):
    if isinstance(state, Tensor):
        return function(state)
    if isinstance(state, ScaledCogState):
        return ScaledCogState(*(_map_state(value, function) for value in state))
    if isinstance(state, tuple):
        return tuple(_map_state(value, function) for value in state)
    return None


def detach_state(state: ScaledCogState):
    """Explicit truncated-backprop boundary; forward never detaches implicitly."""
    return _map_state(state, lambda x: x.detach().clone())


def state_bytes(state: ScaledCogState, *, backing_storage: bool = False):
    tensors = []
    _map_state(state, lambda x: tensors.append(x))
    if not backing_storage:
        return sum(x.numel() * x.element_size() for x in tensors)
    unique = {(str(x.device), x.untyped_storage().data_ptr()): x.untyped_storage().nbytes() for x in tensors}
    return sum(unique.values())


def _validated_lengths(features: Tensor, lengths: Tensor | None):
    if features.ndim != 3 or min(features.shape[:2]) < 1 or not features.is_floating_point():
        raise ValueError("features must be nonempty floating [batch,time,width]")
    if lengths is None:
        return torch.full((len(features),), features.size(1), dtype=torch.long, device=features.device)
    if lengths.shape != (len(features),) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("lengths must be an integer tensor of shape [batch]")
    lengths = lengths.to(features.device)
    if bool(((lengths < 1) | (lengths > features.size(1))).any()):
        raise ValueError("lengths must lie in [1,time]")
    return lengths


def mask_features(features: Tensor, lengths: Tensor):
    valid = torch.arange(features.size(1), device=features.device)[None] < lengths[:, None]
    return features.masked_fill(~valid[..., None], 0)


def reverse_valid_prefix(features: Tensor, lengths: Tensor):
    """Reverse each valid crop prefix; padding is zeroed, never moved into it."""
    positions = torch.arange(features.size(1), device=features.device)[None].expand(len(features), -1)
    indices = torch.where(positions < lengths[:, None], lengths[:, None] - 1 - positions, positions)
    return mask_features(features.gather(1, indices[..., None].expand_as(features)), lengths)


class ScaledVisualLocal(nn.Module):
    def __init__(self, config: ScaledCogConfig):
        super().__init__()
        d, h, c = config.width, config.local_h, config.local_kv
        self.width = d
        self.trunk = nn.Sequential(nn.Linear(5 * d, h), nn.GELU(), nn.LayerNorm(h))
        self.key, self.val = nn.Linear(h, c), nn.Linear(h, c)
        self.typ = nn.Linear(h, 4)
        self.keyhead = nn.Linear(c, config.slots)
        self.valhead = nn.Linear(c, config.payload_categories)
        self.out = nn.Linear(2 * c, d, bias=False)
        nn.init.normal_(self.out.weight, std=.01)

    def forward(self, features: Tensor, tail: Tensor | None = None):
        if tail is None:
            tail = features.new_zeros(len(features), 4, self.width)
        if tail.shape != (len(features), 4, self.width):
            raise ValueError("visual_tail shape does not match batch and width")
        joined = torch.cat((tail, features), 1)
        local = self.trunk(torch.cat([joined[:, i:i + features.size(1)] for i in range(5)], -1))
        key, value, role = self.key(local), self.val(local), self.typ(local)
        probabilities = role.softmax(-1)
        correction = self.out(torch.cat((key * probabilities[..., 1:].sum(-1, keepdim=True),
                                          value * probabilities[..., 1:2]), -1))
        axes = role, self.keyhead(key), self.valhead(value)
        return features + correction, joined[:, -4:].clone(), axes


class ScaledCogLayer(nn.Module):
    def __init__(self, config: ScaledCogConfig, ff_width: int):
        super().__init__()
        self.config = config
        d, v = config.width, config.payload_dim
        addr = config.background_key_dim + (config.slots if config.retain_legacy_unused_prefix else 0)
        self.norm = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * d)
        self.address, self.readaddr = nn.Linear(d, addr), nn.Linear(d, addr)
        self.payload, self.write = nn.Linear(d, v), nn.Linear(d, 1)
        self.direct = nn.Linear(v, d)
        self.combine, self.out = nn.Linear(d, d), nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff_width), nn.GELU(), nn.Linear(ff_width, d))
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    module.weight.normal_(0, 1 / math.sqrt(module.in_features))
                    if module.bias is not None:
                        module.bias.zero_()
            if config.residual_init_scale:
                self.out.weight.div_(math.sqrt(2 * config.layers))
                self.ff[-1].weight.div_(math.sqrt(2 * config.layers))

    def forward(self, h: Tensor, axes, payload_map: nn.Module, state=None, side=None):
        source, cfg = _KERNELS, self.config
        typ, key, value_logits = axes
        address = source.hard(key.softmax(-1))
        roles = source.hard(typ.softmax(-1))
        write_or_erase, read = roles[..., 1:2] + roles[..., 3:4], roles[..., 2:3]
        gate = write_or_erase * address
        u = self.norm(h)
        proposal, retention = self.inp(u).chunk(2, -1)
        retention = .5 + .49 * retention.sigmoid()
        retention = retention.unflatten(-1, (cfg.width // 2, 2)).mean(-1, keepdim=True).expand(
            *retention.shape[:-1], cfg.width // 2, 2).flatten(-2)
        temporal, temporal_state = source.scan(proposal.tanh(), retention, None if state is None else state[0])
        memory = h.new_zeros(len(h), cfg.slots + cfg.background_key_dim, cfg.payload_dim) if state is None else state[1]
        slot, background = memory[:, :cfg.slots], memory[:, cfg.slots:]
        payload = payload_map(value_logits.softmax(-1)).tanh()
        writes = (payload * roles[..., 1:2]).unsqueeze(-2).expand(-1, -1, cfg.slots, -1)
        keep = (1 - gate).unsqueeze(-1).expand_as(writes)
        if not self.training:
            times = torch.arange(h.size(1), device=h.device)[None, :, None] + 1
            indices = (times * gate.long()).cummax(1).values
            candidates = torch.cat((slot[:, None], writes), 1)
            sequence = candidates.gather(1, indices[..., None].expand(-1, -1, -1, cfg.payload_dim))
            next_slots = sequence[:, -1].clone()
        else:
            sequence, next_slots = source.scan(writes.flatten(-2), keep.flatten(-2), slot.flatten(-2))
            sequence = sequence.unflatten(-1, (cfg.slots, cfg.payload_dim))
            next_slots = next_slots.unflatten(-1, (cfg.slots, cfg.payload_dim))
        message = (address.unsqueeze(-1) * sequence).sum(-2)
        skip = cfg.slots if cfg.retain_legacy_unused_prefix else 0
        k = F.normalize(self.address(u)[..., skip:], dim=-1)
        q = F.normalize(self.readaddr(u)[..., skip:], dim=-1)
        background_value = self.payload(u).tanh()
        background_gate = self.write(u).squeeze(-1).sigmoid().square() * roles[..., 0]
        background_message, next_background = source.delta(k, background_value, q, background_gate, background)
        message = message * (read + write_or_erase) + background_message * roles[..., 0:1]
        mixed = temporal + self.combine(u + temporal).sigmoid() * self.direct(message)
        if side is not None:
            mixed = mixed + side
        h = h + self.out(mixed)
        h = h + self.ff(self.norm2(h))
        return h, (temporal_state, torch.cat((next_slots, next_background), 1))


class ScaledSide(nn.Module):
    def __init__(self, config: ScaledCogConfig):
        super().__init__()
        d, r = config.width, config.side_dim
        self.width = r
        self.norm, self.inp, self.action = nn.LayerNorm(d), nn.Linear(d, 2 * r), nn.Linear(d, 3)
        self.axes = nn.Parameter(torch.randn(2, r))
        self.initial = nn.Parameter(torch.randn(r) * .02)
        self.proj = nn.Linear(2 * r, d, bias=False)
        bands = torch.tensor([.75, .97, .997, .9999])
        schedule = bands[torch.arange(r) * 4 // r]
        self.register_buffer("retention", torch.logit(schedule))
        nn.init.zeros_(self.proj.weight)

    def forward(self, h, state=None):
        source = _KERNELS
        u = self.norm(h)
        proposal, retention = self.inp(u).chunk(2, -1)
        slow, slow_state = source.scan(proposal.tanh(), (retention + self.retention).sigmoid(),
                                       None if state is None else state[0])
        first = F.normalize(self.axes[0], dim=-1)
        orthogonal = F.normalize(self.axes[1] - (self.axes[1] @ first) * first, dim=-1)
        second = .5 * first + math.sqrt(.75) * orthogonal
        axes = torch.stack((first, second))
        identity = torch.eye(self.width, device=h.device, dtype=h.dtype)
        reflections = identity[None] - 2 * axes[:, :, None] * axes[:, None, :]
        actions = source.hard(self.action(u).softmax(-1))
        matrices = torch.einsum("bti,ijk->btjk", actions, torch.cat((identity[None], reflections), 0))
        carry = self.initial[None].expand(len(h), -1) if state is None else state[1]
        pieces = []
        for block in matrices.split(64, 1):
            stride = 1
            while stride < block.size(1):
                block = torch.cat((block[:, :stride], block[:, stride:] @ block[:, :-stride]), 1)
                stride *= 2
            output = (block @ carry[:, None, :, None]).squeeze(-1)
            carry = output[:, -1]
            pieces.append(output)
        reflection = torch.cat(pieces, 1)
        return self.proj(torch.cat((slow, reflection), -1)), (slow_state, carry)


class ScaledCogVisualMixer(nn.Module):
    """Feature mixer only: image frontend, normalization and CTC head are external."""

    def __init__(self, config: ScaledCogConfig = ScaledCogConfig()):
        super().__init__()
        verified_source()
        self.config = config
        self.local = ScaledVisualLocal(config)
        self.blocks = nn.ModuleList(ScaledCogLayer(config, f) for f in config.ff)
        self.payload_map = nn.ModuleList(nn.Linear(config.payload_categories, config.payload_dim)
                                         for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.sides = nn.ModuleList(ScaledSide(config) for _ in range(config.layers)) if config.unified_side else None
        self.fusion = nn.Linear(2 * config.width, config.width, bias=False) if config.direction != "causal" else None
        with torch.no_grad():
            for mapping in self.payload_map:
                if config.payload_categories == config.payload_dim:
                    nn.init.eye_(mapping.weight)
                else:
                    nn.init.xavier_uniform_(mapping.weight)
                mapping.bias.zero_()
            if self.fusion is not None:
                identity = torch.eye(config.width)
                self.fusion.weight.copy_(torch.cat((identity, identity), 1) * .5)

    def _validate_state(self, state: ScaledCogState, features: Tensor):
        cfg = self.config
        if not isinstance(state, ScaledCogState) or len(state.layers) != cfg.layers:
            raise ValueError("state must match this mixer's ScaledCogState and layer count")
        if (state.sides is None) != (self.sides is None):
            raise ValueError("state side-channel mode does not match this mixer")
        if state.sides is not None and len(state.sides) != cfg.layers:
            raise ValueError("state side-channel layer count does not match")
        expected = [(len(features), cfg.width), (len(features), cfg.slots + cfg.background_key_dim, cfg.payload_dim)]
        for layer in state.layers:
            if len(layer) != 2 or any(x.shape != shape for x, shape in zip(layer, expected)):
                raise ValueError("layer state shape does not match this mixer")
        if state.visual_tail.shape != (len(features), 4, cfg.width):
            raise ValueError("visual tail shape does not match this mixer")
        if state.sides is not None:
            if any(x.shape != (len(features), cfg.side_dim) for pair in state.sides for x in pair):
                raise ValueError("side state shape does not match this mixer")
        tensors = []
        _map_state(state, lambda x: tensors.append(x))
        if any(x.device != features.device or x.dtype != features.dtype for x in tensors):
            raise ValueError("state dtype/device must match features")

    def _causal(self, features: Tensor, state: ScaledCogState | None = None, initial_tail=None):
        if state is not None:
            self._validate_state(state, features)
        h, tail, axes = self.local(features, initial_tail if state is None else state.visual_tail)
        layers, sides = [], []
        for index, block in enumerate(self.blocks):
            side = None
            if self.sides is not None:
                side, side_state = self.sides[index](h, None if state is None else state.sides[index])
                sides.append(side_state)
            h, carry = block(h, axes, self.payload_map[index], None if state is None else state.layers[index], side)
            layers.append(carry)
        # Clone views into time histories so inference cache storage is truly bounded.
        carry = ScaledCogState(tuple(layers), tail, tuple(sides) if self.sides is not None else None)
        return self.norm(h), _map_state(carry, lambda x: x.clone())

    def forward(self, features: Tensor, lengths: Tensor | None = None,
                state: ScaledCogState | None = None, *, initial_tail: Tensor | None = None):
        lengths = _validated_lengths(features, lengths)
        if features.size(-1) != self.config.width:
            raise ValueError("feature width does not match this mixer")
        full = bool((lengths == features.size(1)).all())
        if state is not None and (not full or self.fusion is not None):
            raise ValueError("carry requires causal unpadded input")
        if initial_tail is not None and (state is not None or self.fusion is not None):
            raise ValueError("initial_tail is only for a fresh causal input")
        features = mask_features(features, lengths)
        forward, carry = self._causal(features, state, initial_tail)
        if self.fusion is None:
            return mask_features(forward, lengths), carry if full else None
        backward, _ = self._causal(reverse_valid_prefix(features, lengths))
        backward = reverse_valid_prefix(backward, lengths)
        return mask_features(self.fusion(torch.cat((forward, backward), -1)), lengths), None

    def step(self, token: Tensor, state: ScaledCogState | None = None):
        if self.fusion is not None:
            raise ValueError("bidirectional crop mixing cannot stream one token at a time")
        squeezed = token.ndim == 2
        if squeezed:
            token = token[:, None]
        if token.ndim != 3 or token.size(1) != 1:
            raise ValueError("step expects [batch,width] or [batch,1,width]")
        hidden, state = self(token, state=state)
        return hidden[:, 0] if squeezed else hidden, state

    @torch.no_grad()
    def routing_summary(self, features: Tensor, lengths: Tensor | None = None):
        lengths = _validated_lengths(features, lengths)
        if features.size(-1) != self.config.width:
            raise ValueError("feature width does not match this mixer")
        _, _, axes = self.local(mask_features(features, lengths))
        valid = torch.arange(features.size(1), device=features.device)[None] < lengths[:, None]
        counts, entropies = {}, {}
        for label, logits in zip(("roles", "slots", "payload"), axes):
            selected = logits[valid]
            p = selected.softmax(-1)
            counts[label] = torch.bincount(selected.argmax(-1), minlength=selected.size(-1)).cpu().tolist()
            entropies[label] = float(-(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1).mean())
        return {"scope": "input router, forward direction only; not OCR quality",
                "role_order": ["background", "write", "read", "erase"],
                "valid_feature_tokens": int(lengths.sum()), "counts": counts,
                "mean_entropy_nats": entropies,
                "roles_used": sum(c > 0 for c in counts["roles"]),
                "slots_used": sum(c > 0 for c in counts["slots"])}

    def count_receipt(self):
        cfg = self.config
        total = sum(p.numel() for p in self.parameters())
        ff = sum(p.numel() for n, p in self.named_parameters() if ".ff." in n)
        unused = cfg.layers * 2 * cfg.slots * (cfg.width + 1) if cfg.retain_legacy_unused_prefix else 0
        state_elements = 4 * cfg.width + cfg.layers * (
            cfg.width + (cfg.slots + cfg.background_key_dim) * cfg.payload_dim + (2 * cfg.side_dim if cfg.unified_side else 0))
        return {"identity": DERIVATIVE_ID, "config": cfg.to_dict(), "parameters": total,
                "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "feed_forward_parameters": ff, "feed_forward_fraction": ff / total,
                "known_unused_parameters": unused, "structurally_active_parameters": total - unused,
                "core_passes": 2 if self.fusion is not None else 1,
                "causal_state_elements_per_sample": state_elements,
                "causal_state_fp32_bytes_per_sample": state_elements * 4,
                "persistent_state_supported": self.fusion is None,
                "includes_image_frontend_or_readout": False,
                "quality_or_measured_speed_claim": False}

    @torch.no_grad()
    def load_historical_reference_(self, native):
        """Copy historical HH/U weights; prune demonstrably unused address rows."""
        cfg = self.config
        shape = (cfg.width, cfg.layers, cfg.slots, cfg.background_key_dim, cfg.payload_dim,
                 cfg.payload_categories, cfg.local_h, cfg.local_kv, cfg.side_dim)
        if shape != (128, 2, 8, 24, 8, 8, 96, 32, 8) or self.fusion is not None:
            raise ValueError("historical conversion requires the exact D128 reference dimensions")
        if native.kind != ("U" if cfg.unified_side else "HH") or tuple(native.ff) != tuple(cfg.ff):
            raise ValueError("native kind/feed-forward widths do not match")
        self.local.load_state_dict(native.local.state_dict())
        self.norm.load_state_dict(native.core.norm.state_dict())
        self.payload_map.load_state_dict(native.payload_map.state_dict())
        for block, old in zip(self.blocks, native.core.blocks):
            weights = dict(old.state_dict())
            if not cfg.retain_legacy_unused_prefix:
                for name in ("address", "readaddr"):
                    weights[name + ".weight"] = weights[name + ".weight"][cfg.slots:].clone()
                    weights[name + ".bias"] = weights[name + ".bias"][cfg.slots:].clone()
            block.load_state_dict(weights)
        if self.sides is not None:
            self.sides.load_state_dict(native.sides.state_dict())
        return self
