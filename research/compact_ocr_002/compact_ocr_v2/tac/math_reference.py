"""Independent functional reference for the visual TAC mixer's full graph.

This is deliberately slow, literal mathematics for small synthetic fixtures.
It calls no Block104, AssociativeBank104, native scan, SDPA, mixer forward,
norm module forward, or native reverse-prefix helper. It reads the candidate's
configuration and parameters so identical weights define the comparison.
It is neither a second trained model nor a formal Lean proof. The image
frontend, CTC head/loss, data protocol, and optimizer are outside this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class ReferenceState:
    clock: int
    layers: tuple[dict[str, Tensor], ...]


def _linear(x, layer):
    return F.linear(x, layer.weight, layer.bias)


def _rms(x, layer):
    return layer.weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.epsilon)


def _empty(model, features):
    c, b = model.config, features.shape[0]
    shapes = {
        "fast_memory": (b, c.n_heads, c.value_dim, c.key_dim),
        "fast_mass": (b, c.n_heads, c.key_dim),
        "slow_memory": (b, c.n_heads, c.value_dim, c.key_dim),
        "slow_mass": (b, c.n_heads, c.key_dim),
        "rotary": (b, c.n_heads, c.value_dim),
        "recent_key": (b, c.n_heads, 0, c.key_dim),
        "recent_value": (b, c.n_heads, 0, c.value_dim),
    }
    return ReferenceState(0, tuple({key: features.new_zeros(shape)
        for key, shape in shapes.items()} for _ in range(c.n_layers)))


def _bank(x, parameters, memory, mass, mask, c):
    b, length, _ = x.shape
    queries = _linear(x, parameters.query).reshape(b, length, c.n_heads, c.key_dim).softmax(-1)
    keys = _linear(x, parameters.key).reshape(
        b, length, c.n_heads, c.write_rank, c.key_dim).softmax(-1)
    values = _linear(x, parameters.value).reshape(
        b, length, c.n_heads, c.write_rank, c.value_dim).tanh()
    retention = _linear(x, parameters.retention).sigmoid()
    eligibility = _linear(x, parameters.eligibility).sigmoid()
    results, evidences = [], []
    for t in range(length):
        a = torch.where(mask[:, t, None], retention[:, t], torch.ones_like(retention[:, t]))
        write = (1 - a) * eligibility[:, t] / c.write_rank
        # Literal rank sum and normalized inclusive read, independently of the
        # native chunk decomposition and the native bank time-loop code.
        update = sum(values[:, t, :, r, :, None] * keys[:, t, :, r, None, :]
                     for r in range(c.write_rank))
        key_mass = sum(keys[:, t, :, r] for r in range(c.write_rank))
        memory = a[..., None, None] * memory + write[..., None, None] * update
        mass = a[..., None] * mass + write[..., None] * key_mass
        evidence = (mass * queries[:, t]).sum(-1)
        numerator = (memory * queries[:, t, :, None, :]).sum(-1)
        results.append(numerator / (evidence[..., None] + 1e-4))
        evidences.append(evidence)
    return torch.stack(results, 1), memory, mass, torch.stack(evidences, 1)


def _local(x, block, initial, clock, c):
    b, length, _ = x.shape
    query = _linear(x, block.local_query).reshape(b, length, c.n_heads, c.key_dim).transpose(1, 2)
    key = _linear(x, block.local_key).reshape(b, length, c.n_heads, c.key_dim).transpose(1, 2)
    value = _linear(x, block.local_value).reshape(b, length, c.n_heads, c.value_dim).transpose(1, 2)
    if c.local_rope:
        positions = torch.arange(clock, clock + length, dtype=torch.long,
                                 device=x.device).to(torch.float64)
        phase = positions[:, None] * block.local_frequencies.to(torch.float64)[None, :]
        cos, sin = phase.cos().to(x.dtype)[None, None], phase.sin().to(x.dtype)[None, None]

        def rotate(z):
            # Explicit even/odd coordinates instead of the source reshape path.
            even, odd = z[..., 0::2], z[..., 1::2]
            return torch.stack((cos * even - sin * odd, sin * even + cos * odd), -1).flatten(-2)

        query, key = rotate(query), rotate(key)
    past = initial["recent_key"].shape[2]
    key = torch.cat((initial["recent_key"], key), dim=2)
    value = torch.cat((initial["recent_value"], value), dim=2)
    outputs = []
    for t in range(length):
        end = past + t + 1
        start = max(0, end - c.window)
        score = (query[:, :, t, None, :] * key[:, :, start:end]).sum(-1) / math.sqrt(c.key_dim)
        weights = score.softmax(-1)
        outputs.append((weights[..., None] * value[:, :, start:end]).sum(-2))
    keep = min(c.window - 1, key.shape[2])
    final_key = key[:, :, key.shape[2] - keep:].clone()
    final_value = value[:, :, value.shape[2] - keep:].clone()
    return torch.stack(outputs, dim=1), final_key, final_value


def _rotary(x, block, initial, mask, c):
    b, length, _ = x.shape
    retention = _linear(x, block.rotary_retention).sigmoid()
    angle = math.pi * _linear(x, block.rotary_angle).tanh().reshape(
        b, length, c.n_heads, c.value_dim // 2)
    offers = _linear(x, block.rotary_offer).tanh().reshape(b, length, c.n_heads, c.value_dim)
    state, trajectory = initial, []
    for t in range(length):
        a = torch.where(mask[:, t, None], retention[:, t], torch.ones_like(retention[:, t]))
        theta = torch.where(mask[:, t, None, None], angle[:, t], torch.zeros_like(angle[:, t]))
        even, odd = state[..., 0::2], state[..., 1::2]
        cos, sin = theta.cos(), theta.sin()
        rotated = torch.stack((cos * even - sin * odd, sin * even + cos * odd), -1).flatten(-2)
        state = a[..., None] * rotated + (1 - a[..., None]) * offers[:, t]
        trajectory.append(state)
    return torch.stack(trajectory, 1), state


def _stack(model, features, mask, state):
    c, x, final = model.config, features, []
    for block, previous in zip(model.blocks, state.layers, strict=True):
        u = _rms(x, block.memory_norm)
        fast, fm, fz, fe = _bank(u, block.fast, previous["fast_memory"], previous["fast_mass"], mask, c)
        slow, sm, sz, se = _bank(u, block.slow, previous["slow_memory"], previous["slow_mass"], mask, c)
        local, lk, lv = _local(u, block, previous, state.clock, c)
        pieces = [fast, slow, fast - slow, fast * slow]
        rotary = previous["rotary"]
        if c.rotary:
            trajectory, rotary = _rotary(u, block, rotary, mask, c)
            pieces.append(trajectory)
        pieces.extend((local, fe[..., None], se[..., None]))
        compared = torch.cat(pieces, -1).flatten(-2)
        scale = 1 / math.sqrt(2 * c.n_layers)
        x = x + scale * _linear(compared, block.perspective_out)
        u = _rms(x, block.ffn_norm)
        gated = _linear(u, block.ffn_value) * F.silu(_linear(u, block.ffn_gate))
        x = x + scale * _linear(gated, block.ffn_out)
        final.append(dict(fast_memory=fm, fast_mass=fz, slow_memory=sm, slow_mass=sz,
                          rotary=rotary, recent_key=lk, recent_value=lv))
    return _rms(x, model.output_norm).masked_fill(~mask[..., None], 0), ReferenceState(
        state.clock + features.shape[1], tuple(final))


def _reverse(x, lengths):
    # Deliberately different from the production gather formulation.
    return torch.cat([torch.cat((x[b:b + 1, :length].flip(1), x[b:b + 1, length:]), 1)
                      for b, length in enumerate(lengths.tolist())], 0)


def reference_forward(model, features, *, lengths=None, state=None):
    """Full valid-input visual-mixer mathematics; no production guard claims."""
    b, length, _ = features.shape
    if lengths is None:
        lengths = torch.full((b,), length, dtype=torch.long, device=features.device)
    mask = torch.arange(length, device=features.device)[None] < lengths[:, None]
    x = features.masked_fill(~mask[..., None], 0)
    initial = _empty(model, x) if state is None else state
    forward, final = _stack(model, x, mask, initial)
    if model.config.direction == "bidirectional":
        if state is not None:
            raise ValueError("Bidirectional reference does not accept carried state")
        reverse, _ = _stack(model, _reverse(x, lengths), mask, _empty(model, x))
        reverse = _reverse(reverse, lengths)
        if model.config.fusion == "concat":
            forward = _linear(torch.cat((forward, reverse), -1), model.fusion)
        else:
            forward = (forward + reverse) * 0.5
        return forward.masked_fill(~mask[..., None], 0), None
    return forward, final if bool(mask.all()) else None
