"""Full-crop GRU, attention and local-convolution controls.

Every block masks invalid positions before temporal mixing and after each
residual. GRU operates on packed valid sequences. Attention is explicitly
noncausal and uses rotary positions. CNN is depthwise temporal plus pointwise
channel mixing. These are research controls, not reproduced vendor models.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def valid_mask(x: Tensor, lengths: Tensor) -> Tensor:
    return torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]


def masked(x: Tensor, lengths: Tensor) -> Tensor:
    return x.masked_fill(~valid_mask(x, lengths)[..., None], 0)


@dataclass(frozen=True)
class ControlConfig:
    family: str
    width: int
    layers: int
    ff_width: int
    heads: int = 4
    kernel: int = 7

    def __post_init__(self):
        if self.family not in ("bigru", "attention", "conv"):
            raise ValueError("Unknown control family")
        if min(self.width, self.layers, self.ff_width, self.heads, self.kernel) < 1:
            raise ValueError("Positive dimensions required")
        if self.width % 2:
            raise ValueError("Even width required")
        if self.family == "attention" and (self.width % self.heads or (self.width // self.heads) % 2):
            raise ValueError("Rotary attention needs an even dimension per head")
        if self.kernel % 2 != 1:
            raise ValueError("Odd convolution kernel required")


class ControlBlock(nn.Module):
    def __init__(self, c: ControlConfig):
        super().__init__()
        self.config = c
        self.norm = nn.LayerNorm(c.width)
        self.norm2 = nn.LayerNorm(c.width)
        self.ff = nn.Sequential(nn.Linear(c.width, c.ff_width), nn.GELU(),
                                nn.Linear(c.ff_width, c.width))
        if c.family == "bigru":
            self.operator = nn.GRU(c.width, c.width // 2, batch_first=True,
                                   bidirectional=True)
            self.out = nn.Linear(c.width, c.width)
        elif c.family == "attention":
            self.qkv = nn.Linear(c.width, 3 * c.width)
            self.out = nn.Linear(c.width, c.width)
            d = c.width // c.heads
            self.register_buffer("frequency", torch.exp(
                -math.log(10000.0) * torch.arange(d // 2, dtype=torch.float32) / (d // 2)),
                persistent=False)
        else:
            self.depthwise = nn.Conv1d(c.width, c.width, c.kernel,
                                       padding=c.kernel // 2, groups=c.width)
            self.out = nn.Linear(c.width, c.width)

    def _rotary(self, x: Tensor) -> Tensor:
        phase = torch.arange(x.size(2), device=x.device, dtype=x.dtype)[:, None] * self.frequency.to(x.dtype)
        a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((a * phase.cos() - b * phase.sin(),
                            a * phase.sin() + b * phase.cos()), -1).flatten(-2)

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        c = self.config
        u = masked(self.norm(x), lengths)
        if c.family == "bigru":
            packed = pack_padded_sequence(u, lengths.detach().cpu(), batch_first=True,
                                           enforce_sorted=False)
            z, _ = self.operator(packed)
            z, _ = pad_packed_sequence(z, batch_first=True, total_length=x.size(1))
        elif c.family == "attention":
            b, t, d = u.shape
            q, k, v = (a.reshape(b, t, c.heads, d // c.heads).transpose(1, 2)
                       for a in self.qkv(u).chunk(3, -1))
            q, k = self._rotary(q), self._rotary(k)
            # SDPA True means this key is visible. Every valid query sees the
            # entire crop, matching the full-context OCR task.
            allowed = valid_mask(u, lengths)[:, None, None, :]
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
            z = z.transpose(1, 2).reshape(b, t, d)
        else:
            z = F.gelu(self.depthwise(u.transpose(1, 2))).transpose(1, 2)
        h = masked(x + self.out(z), lengths)
        return masked(h + self.ff(self.norm2(h)), lengths)


class ControlMixer(nn.Module):
    def __init__(self, config: ControlConfig):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList(ControlBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)

    def forward(self, features: Tensor, lengths: Tensor | None = None, state=None):
        if state is not None:
            raise ValueError("Full-crop controls do not accept cross-crop state")
        if features.ndim != 3 or features.size(-1) != self.config.width:
            raise ValueError("Expected B,T,D features")
        if lengths is None:
            lengths = torch.full((len(features),), features.size(1), device=features.device, dtype=torch.long)
        if lengths.shape != (len(features),) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("Integer crop lengths required")
        lengths = lengths.to(features.device)
        if not bool(((lengths > 0) & (lengths <= features.size(1))).all()):
            raise ValueError("Crop length outside sequence")
        x = masked(features, lengths)
        for block in self.blocks:
            x = block(x, lengths)
        return masked(self.norm(x), lengths), None

