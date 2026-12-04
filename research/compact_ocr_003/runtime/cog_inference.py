"""Opt-in execution backend for the unchanged COMPACT-OCR-002 COG graph.

This module owns no learned tensors and never changes the training graph.
It prepares crop-constant routing once, gathers only the queried slot history,
and omits returned carry allocations that bidirectional OCR discards. The safe
default preserves separate direction batches and all Linear input shapes.
Only finite-precision engineering equivalence is claimed, not OCR quality.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from compact_ocr_v2.cog.scaled_cog import (
    ScaledCogVisualMixer, _KERNELS, _validated_lengths,
    mask_features, reverse_valid_prefix,
)


class _Routes(NamedTuple):
    address: Tensor
    roles: Tensor
    write_or_erase: Tensor
    read: Tensor
    value_probabilities: Tensor
    latest_event: Tensor


def _prepare_routes(axes) -> _Routes:
    typ, key, value_logits = axes
    address = _KERNELS.hard(key.softmax(-1))
    roles = _KERNELS.hard(typ.softmax(-1))
    write_or_erase = roles[..., 1:2] + roles[..., 3:4]
    gate = write_or_erase * address
    times = torch.arange(typ.size(1), device=typ.device)[None, :, None] + 1
    latest_event = (times * gate.long()).cummax(1).values
    return _Routes(address, roles, write_or_erase, roles[..., 2:3],
                   value_logits.softmax(-1), latest_event)


def _dense_slot_message(payload: Tensor, routes: _Routes, slots: int) -> Tensor:
    """Literal source inference expression, including write/erase semantics."""
    values = payload * routes.roles[..., 1:2]
    writes = values.unsqueeze(-2).expand(-1, -1, slots, -1)
    initial = payload.new_zeros(len(payload), 1, slots, payload.size(-1))
    candidates = torch.cat((initial, writes), 1)
    sequence = candidates.gather(
        1, routes.latest_event[..., None].expand(-1, -1, -1, payload.size(-1)))
    return (routes.address.unsqueeze(-1) * sequence).sum(-2)


def _compact_slot_message(payload: Tensor, routes: _Routes) -> Tensor:
    """Same fresh-crop hard routing without materializing every slot history.

    A write stores its payload; an erase stores zero. For each read address,
    the latest event is selected from exactly the source's cummax indices.
    The initial slot contents are zero because this API rejects carried state.
    This expression is inference-only: argmax would discard surrogate gradients.
    """
    slot = routes.address.argmax(-1, keepdim=True)
    time = routes.latest_event.gather(-1, slot)
    events = payload * routes.roles[..., 1:2]
    values = torch.cat((payload.new_zeros(len(payload), 1, payload.size(-1)), events), 1)
    return values.gather(1, time.expand(-1, -1, payload.size(-1)))


def _layer_inference(block, h: Tensor, routes: _Routes, payload_map, side,
                     *, compact_slots: bool) -> Tensor:
    cfg = block.config
    u = block.norm(h)
    proposal, retention = block.inp(u).chunk(2, -1)
    retention = .5 + .49 * retention.sigmoid()
    retention = retention.unflatten(-1, (cfg.width // 2, 2)).mean(-1, keepdim=True).expand(
        *retention.shape[:-1], cfg.width // 2, 2).flatten(-2)
    temporal, _ = _KERNELS.scan(proposal.tanh(), retention)
    payload = payload_map(routes.value_probabilities).tanh()
    message = (_compact_slot_message(payload, routes) if compact_slots else
               _dense_slot_message(payload, routes, cfg.slots))
    skip = cfg.slots if cfg.retain_legacy_unused_prefix else 0
    k = F.normalize(block.address(u)[..., skip:], dim=-1)
    q = F.normalize(block.readaddr(u)[..., skip:], dim=-1)
    background_value = block.payload(u).tanh()
    background_gate = block.write(u).squeeze(-1).sigmoid().square() * routes.roles[..., 0]
    background = h.new_zeros(len(h), cfg.background_key_dim, cfg.payload_dim)
    background_message, _ = _KERNELS.delta(k, background_value, q, background_gate, background)
    message = message * (routes.read + routes.write_or_erase) + background_message * routes.roles[..., 0:1]
    mixed = temporal + block.combine(u + temporal).sigmoid() * block.direct(message)
    if side is not None:
        mixed = mixed + side
    h = h + block.out(mixed)
    return h + block.ff(block.norm2(h))


def _causal_inference(mixer, features: Tensor, *, compact_slots: bool) -> Tensor:
    h, _, axes = mixer.local(features)
    routes = _prepare_routes(axes)
    for i, block in enumerate(mixer.blocks):
        side = None if mixer.sides is None else mixer.sides[i](h)[0]
        h = _layer_inference(block, h, routes, mixer.payload_map[i], side,
                             compact_slots=compact_slots)
    return mixer.norm(h)


def forward_inference(mixer: ScaledCogVisualMixer, features: Tensor,
                      lengths: Tensor | None = None, *,
                      batch_directions: bool = False,
                      compact_slots: bool = True) -> tuple[Tensor, None]:
    """Execute the existing stateless bidirectional crop graph without gradients.

    Required usage: ``mixer.eval(); with torch.inference_mode(): ...``.
    The baseline forward and all its backward behavior remain available unchanged.
    The default preserves the source's Linear input shapes around hard routing.
    Explicit ``batch_directions=True`` is experimental: its different GEMM
    shapes can change finite-precision rounding and potentially near-tie hard
    routing. Fixture closeness does not exclude such changes on unseen inputs.
    Both modes hoist identical per-crop routing across layers. No state or extra
    parameters are created or registered on the original module.
    """
    if type(mixer) is not ScaledCogVisualMixer:
        raise TypeError("backend requires the source ScaledCogVisualMixer")
    if any(module.training for module in mixer.modules()):
        raise RuntimeError("COG inference backend requires every module in eval mode")
    if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
        raise RuntimeError("COG inference backend requires torch.inference_mode(); training is unchanged")
    if mixer.fusion is None:
        raise ValueError("COG inference backend supports stateless bidirectional crops only")
    if not isinstance(batch_directions, bool) or not isinstance(compact_slots, bool):
        raise TypeError("backend options must be bool")
    lengths = _validated_lengths(features, lengths)
    if features.device.type != "cpu" or features.dtype not in (torch.float32, torch.float64):
        raise ValueError("COG inference backend is qualified only for CPU float32/float64")
    if torch.is_autocast_enabled("cpu"):
        raise RuntimeError("COG inference backend does not support autocast")
    if features.size(-1) != mixer.config.width:
        raise ValueError("feature width does not match this mixer")
    features = mask_features(features, lengths)
    reversed_features = reverse_valid_prefix(features, lengths)
    if batch_directions:
        together = torch.cat((features, reversed_features), 0)
        together = _causal_inference(mixer, together, compact_slots=compact_slots)
        forward, backward = together.split(len(features), 0)
    else:
        forward = _causal_inference(mixer, features, compact_slots=compact_slots)
        backward = _causal_inference(mixer, reversed_features, compact_slots=compact_slots)
    backward = reverse_valid_prefix(backward, lengths)
    hidden = mixer.fusion(torch.cat((forward, backward), -1))
    return mask_features(hidden, lengths), None
