"""COMPACT-OCR-002 functional mathematical reference, normalized image to CTC.

This reference reads parameters/configuration from a candidate but calls none
of its model, frontend, neck, COG, control, convolution or normalization
module forwards. COG scans/delta updates and GRU recurrence are literal serial
equations; attention uses explicit scores/softmax. TAC reuses the separately
reviewed functional reference (not the production TAC operators).

Shared PyTorch tensor primitives are not independently verified arithmetic.
This is a valid-input reference, not a replacement for production validation,
an OCR quality evaluation, a full formal proof, or authorization to train.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from independent_batch_norm import frozen_batch_norm as source_frozen_batch_norm


def linear(x, p):
    return x @ p.weight.transpose(-1, -2) + (0 if p.bias is None else p.bias)


def layer_norm(x, p):
    mean = x.mean(-1, keepdim=True)
    centered = x - mean
    result = centered * (centered.square().mean(-1, keepdim=True) + p.eps).rsqrt()
    return result * p.weight + p.bias


def conv2d(x, p):
    return F.conv2d(x, p.weight, p.bias, p.stride, p.padding, p.dilation, p.groups)


def relu(x):
    # Source ReLU selects derivative0 at zero; clamp_min selects1 there.
    return torch.where(x > 0, x, torch.zeros_like(x))


class _PinnedCPUHardSigmoid(torch.autograd.Function):
    """Explicit PyTorch2.9.1 CPU finite-source AD contract.

    The kernel backward's scalar coefficient is the float32-rounded1/6 even
    when input/gradients areFP64. This is an observed source arithmetic detail,
    not the exact-real derivative1/6. No claim is made for CUDA/other versions.
    """
    @staticmethod
    def forward(ctx, x):
        if x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64):
            raise ValueError("Hard-sigmoid finite derivative is qualified only on CPUFP32/FP64")
        ctx.save_for_backward((x > -3) & (x < 3))
        return torch.where(x <= -3, torch.zeros_like(x),
                           torch.where(x >= 3, torch.ones_like(x), (x + 3) / 6))

    @staticmethod
    def backward(ctx, gradient):
        (interior,) = ctx.saved_tensors
        coefficient = gradient.new_tensor(0.1666666716337204)
        return torch.where(interior, gradient * coefficient, torch.zeros_like(gradient))


def hard_sigmoid(x):
    return _PinnedCPUHardSigmoid.apply(x)


def literal_frozen_batch_norm(x, p):
    """Preserved centered equation for historical replay and diagnosis only."""
    shape = (1, -1, 1, 1)
    centered = x - p.running_mean.reshape(shape)
    scaled = centered * (p.running_var.reshape(shape) + p.eps).rsqrt()
    return scaled * p.weight.reshape(shape) + p.bias.reshape(shape)


def frozen_batch_norm(x, p):
    """Pinned CPU finite-source forward and first-order backward equations.

    The original centered expression remains available above. This independent
    helper models affine/FMA evaluation and source-ordered AD without calling
    native BatchNorm. Qualification and reduction-tree limits are documented
    in independent_batch_norm.py and fp32_resolution/README.md.
    """
    return source_frozen_batch_norm(x, p)


def conv_bn(x, p, activation=None):
    x = frozen_batch_norm(conv2d(x, p.convolution), p.normalization)
    if activation is not None:
        if activation == "relu":
            x = relu(x)
        elif activation in ("hardswish", "hard_swish"):
            x = x * (x + 3).clamp(0, 6) / 6
        elif activation == "gelu":
            x = F.gelu(x)
        else:
            raise ValueError("Unreviewed LCNet activation: " + activation)
    if not isinstance(p.lab, nn.Identity):
        x = p.lab.scale * x + p.lab.bias
    return x


def lcnet_backbone(x, backbone):
    """Literal pinned LCNetV4 graph, retaining the post-token residual location."""
    encoder, config = backbone.encoder, backbone.config
    stem = encoder.convolution
    if config.stem_type == "large":
        x = conv_bn(x, stem.stem1, config.hidden_act)
        x = F.pad(x, (0, 1, 0, 1))
        other = conv_bn(x, stem.stem2a, config.hidden_act)
        other = conv_bn(F.pad(other, (0, 1, 0, 1)), stem.stem2b, config.hidden_act)
        pooled = F.max_pool2d(x, 2, stride=1, ceil_mode=True)
        x = conv_bn(torch.cat((pooled, other), 1), stem.stem3, config.hidden_act)
        x = conv_bn(x, stem.stem4, config.hidden_act)
    else:
        x = conv_bn(F.gelu(conv_bn(x, stem.conv1)), stem.conv2)
    stages = [x]
    for stage in encoder.blocks:
        for block in stage.blocks:
            if block.use_rep_dw:
                x = conv2d(x, block.token_conv)
            else:
                x = conv_bn(x, block.token_conv)
            se = block.token_squeeze_excitation
            if not isinstance(se, nn.Identity):
                gate = x.mean((-2, -1), keepdim=True)
                gate = relu(conv2d(gate, se.convolutions[0]))
                gate = hard_sigmoid(conv2d(gate, se.convolutions[2]))
                x = x * gate
            residual = x
            x = conv_bn(F.gelu(conv_bn(x, block.channel_conv1)), block.channel_conv2)
            if block.has_residual:
                x = residual + x
        stages.append(x)
    selected = [v for name, v in zip(backbone.stage_names, stages, strict=True)
                if name in backbone.out_features]
    return selected[-1]


def image_features(images, widths, frontend):
    """Each crop is computed alone; no bucket or production frontend is called."""
    rows = []
    for index, width in enumerate(widths.detach().cpu().tolist()):
        features = lcnet_backbone(images[index:index + 1, :, :, :width], frontend.backbone)
        pooled = F.avg_pool2d(features, (3, frontend.horizontal_pool))
        if pooled.shape[-2] != 1:
            raise ValueError("Reference requires the pinned height-48 geometry")
        rows.append(pooled[0, :, 0].transpose(0, 1))
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.long, device=images.device)
    maximum = int(lengths.max())
    return torch.stack([F.pad(row, (0, 0, 0, maximum - len(row))) for row in rows]), lengths


def mask(x, lengths):
    valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    return torch.where(valid[..., None], x, torch.zeros_like(x))


def reverse(x, lengths):
    rows = []
    for row, length in zip(x, lengths.detach().cpu().tolist(), strict=True):
        rows.append(torch.cat((row[:length].flip(0), row[length:] * 0), 0))
    return torch.stack(rows)


def straight_through(logits):
    p = logits.softmax(-1)
    discrete = torch.zeros_like(p).scatter(-1, p.argmax(-1, keepdim=True), 1)
    return discrete + (p - p.detach())


def affine_serial(proposal, retention, initial=None):
    state = torch.zeros_like(proposal[:, 0]) if initial is None else initial
    history = []
    for t in range(proposal.shape[1]):
        state = retention[:, t] * state + (1 - retention[:, t]) * proposal[:, t]
        history.append(state)
    return torch.stack(history, 1), state


def cog_side(x, side):
    u = layer_norm(x, side.norm)
    proposal, retention = linear(u, side.inp).chunk(2, -1)
    slow, _ = affine_serial(proposal.tanh(), (retention + side.retention).sigmoid())
    first = F.normalize(side.axes[0], dim=-1)
    second_raw = side.axes[1] - (side.axes[1] * first).sum() * first
    second = .5 * first + math.sqrt(.75) * F.normalize(second_raw, dim=-1)
    eye = torch.eye(side.width, dtype=x.dtype, device=x.device)
    operators = torch.stack((eye, eye - 2 * first[:, None] * first[None, :],
                             eye - 2 * second[:, None] * second[None, :]))
    choices = straight_through(linear(u, side.action))
    state = side.initial.expand(len(x), -1)
    history = []
    for t in range(x.shape[1]):
        operator = (choices[:, t, :, None, None] * operators).sum(1)
        state = (operator * state[:, None, :]).sum(-1)
        history.append(state)
    return linear(torch.cat((slow, torch.stack(history, 1)), -1), side.proj)


def cog_pass(x, mixer):
    c, local = mixer.config, mixer.local
    padded = F.pad(x, (0, 0, 4, 0))
    windows = torch.stack([padded[:, t:t + 5].flatten(-2) for t in range(x.shape[1])], 1)
    local_hidden = layer_norm(F.gelu(linear(windows, local.trunk[0])), local.trunk[2])
    key, value = linear(local_hidden, local.key), linear(local_hidden, local.val)
    role_logits = linear(local_hidden, local.typ)
    soft_role = role_logits.softmax(-1)
    correction = linear(torch.cat((key * soft_role[..., 1:].sum(-1, keepdim=True),
                                   value * soft_role[..., 1:2]), -1), local.out)
    x = x + correction
    address = straight_through(linear(key, local.keyhead))
    roles = straight_through(role_logits)
    value_probabilities = linear(value, local.valhead).softmax(-1)
    gate = (roles[..., 1:2] + roles[..., 3:4]) * address
    for index, block in enumerate(mixer.blocks):
        side = None if mixer.sides is None else cog_side(x, mixer.sides[index])
        u = layer_norm(x, block.norm)
        proposal, retention = linear(u, block.inp).chunk(2, -1)
        retention = .5 + .49 * retention.sigmoid()
        pair_average = (retention[..., 0::2] + retention[..., 1::2]) / 2
        retention = torch.stack((pair_average, pair_average), -1).flatten(-2)
        temporal, _ = affine_serial(proposal.tanh(), retention)
        payload = linear(value_probabilities, mixer.payload_map[index]).tanh()
        slot_state = x.new_zeros(len(x), c.slots, c.payload_dim)
        slot_messages = []
        for t in range(x.shape[1]):
            offer = (payload[:, t] * roles[:, t, 1:2])[:, None].expand(-1, c.slots, -1)
            if mixer.training:
                slot_state = (1 - gate[:, t, :, None]) * slot_state + gate[:, t, :, None] * offer
            else:
                # Production inference uses integer last-write selection, not
                # differentiable retention. Preserve this branch's AD semantics.
                slot_state = torch.where(gate[:, t, :, None].to(torch.long).bool(), offer, slot_state)
            slot_messages.append((address[:, t, :, None] * slot_state).sum(1))
        skip = c.slots if c.retain_legacy_unused_prefix else 0
        k = F.normalize(linear(u, block.address)[..., skip:], dim=-1)
        q = F.normalize(linear(u, block.readaddr)[..., skip:], dim=-1)
        v = linear(u, block.payload).tanh()
        write = linear(u, block.write).squeeze(-1).sigmoid().square() * roles[..., 0]
        memory = x.new_zeros(len(x), c.background_key_dim, c.payload_dim)
        background_messages = []
        for t in range(x.shape[1]):
            prediction = (k[:, t, :, None] * memory).sum(1)
            innovation = write[:, t, None] * (v[:, t] - prediction)
            memory = memory + k[:, t, :, None] * innovation[:, None, :]
            background_messages.append((q[:, t, :, None] * memory).sum(1))
        message = torch.stack(slot_messages, 1) * roles[..., 1:].sum(-1, keepdim=True)
        message = message + torch.stack(background_messages, 1) * roles[..., 0:1]
        mixed = temporal + linear(u + temporal, block.combine).sigmoid() * linear(message, block.direct)
        if side is not None:
            mixed = mixed + side
        x = x + linear(mixed, block.out)
        x = x + linear(F.gelu(linear(layer_norm(x, block.norm2), block.ff[0])), block.ff[2])
    return layer_norm(x, mixer.norm)


def cog_reference(features, lengths, mixer):
    x = mask(features, lengths)
    forward = cog_pass(x, mixer)
    if mixer.fusion is None:
        return mask(forward, lengths)
    backward = reverse(cog_pass(reverse(x, lengths), mixer), lengths)
    return mask(linear(torch.cat((forward, backward), -1), mixer.fusion), lengths)


def gru_direction(x, p, reverse_direction=False):
    suffix = "_reverse" if reverse_direction else ""
    ih, hh = getattr(p, "weight_ih_l0" + suffix), getattr(p, "weight_hh_l0" + suffix)
    bi, bh = getattr(p, "bias_ih_l0" + suffix), getattr(p, "bias_hh_l0" + suffix)
    state = x.new_zeros(x.shape[0], p.hidden_size)
    outputs = []
    positions = range(x.shape[1] - 1, -1, -1) if reverse_direction else range(x.shape[1])
    for t in positions:
        ir, iz, inn = (x[:, t] @ ih.T + bi).chunk(3, -1)
        hr, hz, hn = (state @ hh.T + bh).chunk(3, -1)
        reset, retain = (ir + hr).sigmoid(), (iz + hz).sigmoid()
        proposal = (inn + reset * hn).tanh()
        state = (1 - retain) * proposal + retain * state
        outputs.append(state)
    if reverse_direction:
        outputs.reverse()
    return torch.stack(outputs, 1)


def controls_reference(features, lengths, mixer):
    x = mask(features, lengths)
    for block in mixer.blocks:
        c = block.config
        u = mask(layer_norm(x, block.norm), lengths)
        if c.family == "bigru":
            rows = []
            for row, length in zip(u, lengths.detach().cpu().tolist(), strict=True):
                valid = row[None, :length]
                result = torch.cat((gru_direction(valid, block.operator),
                                    gru_direction(valid, block.operator, True)), -1)
                rows.append(F.pad(result[0], (0, 0, 0, u.shape[1] - length)))
            mixed = torch.stack(rows)
        elif c.family == "attention":
            b, t, d = u.shape
            q, k, v = [z.reshape(b, t, c.heads, d // c.heads).transpose(1, 2)
                       for z in linear(u, block.qkv).chunk(3, -1)]
            phase = torch.arange(t, device=x.device, dtype=x.dtype)[:, None] * block.frequency.to(x.dtype)
            def rotary(z):
                even, odd = z[..., 0::2], z[..., 1::2]
                return torch.stack((even * phase.cos() - odd * phase.sin(),
                                    even * phase.sin() + odd * phase.cos()), -1).flatten(-2)
            q, k = rotary(q), rotary(k)
            scores = q @ k.transpose(-1, -2) / math.sqrt(d // c.heads)
            valid = torch.arange(t, device=x.device)[None, :] < lengths[:, None]
            scores = scores.masked_fill(~valid[:, None, None], -torch.inf)
            mixed = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d)
        else:
            p = block.depthwise
            mixed = F.gelu(F.conv1d(u.transpose(1, 2), p.weight, p.bias,
                                    p.stride, p.padding, p.dilation, p.groups)).transpose(1, 2)
        x = mask(x + linear(mixed, block.out), lengths)
        x = mask(x + linear(F.gelu(linear(layer_norm(x, block.norm2), block.ff[0])), block.ff[2]), lengths)
    return mask(layer_norm(x, mixer.norm), lengths)


def recognizer_reference(model, images, widths):
    """Return log probabilities [time,batch,class], lengths; no production forward."""
    features, lengths = image_features(images, widths, model.frontend)
    neck = model.neck
    x = mask(linear(mask(features, lengths), neck.input_projection), lengths)
    if model.config.family in ("cog", "cog_unified"):
        x = cog_reference(x, lengths, neck.mixer)
    elif model.config.family == "tac":
        from compact_ocr_v2.tac.math_reference import reference_forward
        x, _ = reference_forward(neck.mixer, x, lengths=lengths)
    else:
        x = controls_reference(x, lengths, neck.mixer)
    x = mask(linear(x, neck.output_projection), lengths)
    logits = linear(x, model.classifier)
    # Explicit log-normalizer; no model log_softmax is called.
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return log_probs.transpose(0, 1), lengths


def ctc_reference(log_probs: Tensor, lengths: Tensor, targets: list[list[int]]):
    """Log-semiring CTC recurrence with blank0 and PyTorch mean reduction.

    Targets must be nonempty and in-range, as enforced by this study's codec.
    This reference exposes true infinite loss for impossible alignments.
    """
    losses = []
    for b, target in enumerate(targets):
        if not target:
            raise ValueError("This study registers nonempty crop transcriptions")
        states = [0]
        for token in target:
            states.extend((token, 0))
        negative_inf = log_probs.new_tensor(-torch.inf)
        alpha = [log_probs[0, b, s] if j < 2 else negative_inf for j, s in enumerate(states)]
        for t in range(1, int(lengths[b])):
            next_alpha = []
            for j, symbol in enumerate(states):
                allowed = [alpha[j]]
                if j > 0:
                    allowed.append(alpha[j - 1])
                if j > 1 and symbol != 0 and symbol != states[j - 2]:
                    allowed.append(alpha[j - 2])
                finite = [a for a in allowed if bool(torch.isfinite(a.detach()))]
                value = torch.logsumexp(torch.stack(finite), 0) if finite else negative_inf
                next_alpha.append(value + log_probs[t, b, symbol])
            alpha = next_alpha
        total = torch.logaddexp(alpha[-1], alpha[-2])
        losses.append(-total / len(target))
    return torch.stack(losses).mean()
