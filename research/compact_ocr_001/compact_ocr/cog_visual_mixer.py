"""Engineering-only visual derivatives of historical REPAIR-009 HH and U.

This file does not designate a current COG release or provide trained OCR weights.
The exact upstream source is hash checked and left unchanged. CogLayer, Side,
scan and delta execute as defined in that source. VisualLocal replaces byte
embedding with supplied 128-dimensional visual features and caches four such
features. The obsolete embedding and unused payload_probe are not registered.

Mixer streaming is causal; a caller's image frontend needs its own boundary
handling before the complete OCR system can be described as streaming.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SOURCE_COMMIT = "832230478f5a2a59ca171ea5985b645e676f353f"
SOURCE_SHA256 = "eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8"
SOURCE_PATH = Path(__file__).resolve().parents[1] / "upstream/repair009_8322304/model.py"
FEATURE_DIM = 128
DEFAULT_FF = {"HH": (1581, 1581), "U": (1560, 1560)}
DERIVATIVE_NAMES = {
    "HH": "historical_hh_visual_derivative",
    "U": "historical_u_visual_derivative",
}


def load_verified_upstream(source_path: str | Path = SOURCE_PATH):
    """Import the exact pinned source, refusing altered source bytes."""
    path = Path(source_path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Upstream source hash mismatch at {path}: {digest}")
    name = "_historical_cog_repair009_" + SOURCE_SHA256[:16]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load pinned source from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    if module.D != FEATURE_DIM:
        raise ValueError("Pinned source no longer has the expected width128")
    return module


class CogVisualState(NamedTuple):
    layers: tuple[tuple[Tensor, Tensor], ...]
    visual_tail: Tensor
    sides: tuple[tuple[Tensor, Tensor], ...] | None


def clone_state(state: CogVisualState) -> CogVisualState:
    """Compact inference-state storage while preserving autograd connections.

    Upstream scan returns last-position views. Without this copy those views
    retain their entire last-chunk backing storage. clone is deliberately not
    detach: a training caller can still differentiate across feature chunks.
    """
    def clone(value):
        if isinstance(value, Tensor):
            return value.clone()
        if value is None:
            return None
        return tuple(clone(v) for v in value)
    return CogVisualState(*(clone(value) for value in state))


def detach_state(state: CogVisualState) -> CogVisualState:
    """Explicit truncated-backpropagation boundary; never applied implicitly."""
    return CogVisualState(
        tuple(tuple(x.detach() for x in layer) for layer in state.layers),
        state.visual_tail.detach(),
        None if state.sides is None else tuple(
            tuple(x.detach() for x in side) for side in state.sides
        ),
    )


def state_nbytes(state: CogVisualState) -> int:
    """Logical tensor payload bytes, excluding saved autograd intermediates."""
    def size(value):
        if isinstance(value, Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, (tuple, list)):
            return sum(size(v) for v in value)
        return 0
    return size(state)


def state_storage_nbytes(state: CogVisualState) -> int:
    """Unique state backing-storage bytes; excludes allocator/autograd memory."""
    seen = {}
    def collect(value):
        if isinstance(value, Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            seen[key] = storage.nbytes()
        elif isinstance(value, (tuple, list)):
            for child in value:
                collect(child)
    collect(state)
    return sum(seen.values())


class VisualLocal(nn.Module):
    """Upstream Local computations after embedding, over visual features.

    The upstream Local module and all its parameters are retained. A zero
    feature cache starts a new crop. For byte-reference parity, callers can
    supply four copies of upstream emb(0) as the initial cache.
    """

    def __init__(self, upstream_local: nn.Module):
        super().__init__()
        self.source_local = upstream_local

    def forward(
        self, tokens: Tensor, tail: Tensor | None = None
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor]]:
        if tokens.ndim != 3 or tokens.shape[-1] != FEATURE_DIM:
            raise ValueError("tokens must have shape [batch, time,128]")
        if tokens.shape[1] < 1 or not tokens.is_floating_point():
            raise ValueError("tokens must be a nonempty floating-point sequence")
        if tail is None:
            tail = tokens.new_zeros(tokens.shape[0], 4, FEATURE_DIM)
        if tail.shape != (tokens.shape[0], 4, FEATURE_DIM):
            raise ValueError("visual cache must have shape [batch,4,128]")
        if tail.device != tokens.device or tail.dtype != tokens.dtype:
            raise ValueError("visual cache and tokens must share device and dtype")
        a = torch.cat((tail, tokens), dim=1)
        local = self.source_local
        windows = (a[:, :-4], a[:, 1:-3], a[:, 2:-2], a[:, 3:-1], a[:, 4:])
        h = local.trunk(torch.cat(windows, dim=-1))
        k, v, typ = local.key(h), local.val(h), local.typ(h)
        p = typ.softmax(-1)
        correction = local.out(torch.cat((
            k * p[..., 1:].sum(-1, keepdim=True),
            v * p[..., 1:2],
        ), dim=-1))
        ax = typ, local.keyhead(k), local.valhead(v)
        return a[:, 4:] + correction, a[:, -4:].clone(), ax


class HistoricalCogVisualMixer(nn.Module):
    """Attention-free HH/U source modules with an explicitly new visual input.

    forward(tokens,state) returns (hidden,state); all supplied tokens are valid.
    Padded suffixes cannot alter earlier outputs, but their final state is not
    the state at a sample's true length. Never carry that padded final state.
    Width remains128; FF widths are the upstream constructor's supported knob.
    """

    def __init__(
        self,
        kind: str = "HH",
        ff: tuple[int, int] | None = None,
        *,
        source_path: str | Path = SOURCE_PATH,
    ):
        super().__init__()
        if kind not in DEFAULT_FF:
            raise ValueError("kind must be 'HH' or 'U'; attention hybrids are excluded")
        ff = DEFAULT_FF[kind] if ff is None else tuple(ff)
        if len(ff) != 2 or any(isinstance(f, bool) or not isinstance(f, int) or f < 1 for f in ff):
            raise ValueError("ff must contain two positive integer widths")
        upstream = load_verified_upstream(source_path)
        native = upstream.NativeLM(kind, ff=ff)
        self._attach(native, upstream)

    @classmethod
    def from_native(cls, native: nn.Module) -> "HistoricalCogVisualMixer":
        """Reuse an exact pinned NativeLM's modules, for explicit parity checks.

        Pass a deepcopy when the reference must be independently mutable.
        Modules are shared with the supplied native object, not copied here.
        """
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result._attach(native, load_verified_upstream())
        return result

    def _attach(self, native: nn.Module, upstream) -> None:
        if not isinstance(native, upstream.NativeLM) or native.kind not in DEFAULT_FF:
            raise TypeError("Expected HH or U from the verified pinned NativeLM")
        if native.kinds != "HH" or any(type(x) is not upstream.CogLayer for x in native.core.blocks):
            raise TypeError("Both retained blocks must be exact upstream CogLayer")
        self.kind = native.kind
        self.derivative_name = DERIVATIVE_NAMES[self.kind]
        self.ff_widths = tuple(native.ff)
        self.feature_dim = FEATURE_DIM
        self.local = VisualLocal(native.local)
        self.blocks = native.core.blocks
        self.payload_map = native.payload_map
        self.norm = native.core.norm
        self.sides = native.sides if native.with_side else None
        self.source_identity = {
            "repository": "FPC-effortless/cdl-attention-experiment",
            "commit": SOURCE_COMMIT,
            "path": "research/hh-u-search-001/model.py",
            "sha256": SOURCE_SHA256,
        }

    def forward(
        self,
        tokens: Tensor,
        state: CogVisualState | None = None,
        *,
        initial_tail: Tensor | None = None,
    ) -> tuple[Tensor, CogVisualState]:
        if state is not None and initial_tail is not None:
            raise ValueError("initial_tail is only for a new sequence")
        if state is not None:
            if len(state.layers) != 2:
                raise ValueError("Expected two layer states")
            if self.kind == "U" and (state.sides is None or len(state.sides) != 2):
                raise ValueError("U requires two Side states")
            if self.kind == "HH" and state.sides is not None:
                raise ValueError("HH must not receive Side state")
        h, tail, ax = self.local(tokens, initial_tail if state is None else state.visual_tail)
        layers, sides = [], []
        for i, layer in enumerate(self.blocks):
            layer_state = None if state is None else state.layers[i]
            extra = None
            if self.sides is not None:
                side_state = None if state is None else state.sides[i]
                extra, new_side = self.sides[i](h, side_state)
                sides.append(new_side)
            h, new_layer = layer(h, ax, self.payload_map[i], layer_state, extra)
            layers.append(new_layer)
        output = self.norm(h)
        next_state = CogVisualState(tuple(layers), tail, tuple(sides) if self.sides is not None else None)
        return output, clone_state(next_state)

    def step(
        self, token: Tensor, state: CogVisualState | None = None
    ) -> tuple[Tensor, CogVisualState]:
        squeeze = token.ndim == 2
        if squeeze:
            token = token.unsqueeze(1)
        if token.ndim != 3 or token.shape[1] != 1:
            raise ValueError("step expects [batch,128] or [batch,1,128]")
        output, next_state = self.forward(token, state)
        return (output[:, 0] if squeeze else output), next_state


class CTCOutput(NamedTuple):
    log_probs: Tensor
    output_lengths: Tensor
    carry_state: CogVisualState | None


class HistoricalCogCTC(nn.Module):
    """Thin CTC head with an injected shared convolution frontend.

    frontend(images,widths) must return tokens[B,T,128], lengths[B]. This class
    imposes no image resizing or normalization policy. Image forward starts a
    new sequence; only forward_features exposes the mixer's carry path.
    """

    def __init__(
        self,
        frontend: nn.Module,
        vocabulary_size: int,
        kind: str = "HH",
        ff: tuple[int, int] | None = None,
        *,
        blank_id: int = 0,
    ):
        super().__init__()
        if vocabulary_size < 2 or not 0 <= blank_id < vocabulary_size:
            raise ValueError("vocabulary_size must include a valid CTC blank")
        self.frontend = frontend
        self.mixer = HistoricalCogVisualMixer(kind, ff)
        self.ctc_head = nn.Linear(FEATURE_DIM, vocabulary_size)
        self.blank_id = blank_id

    def forward(self, images: Tensor, widths: Tensor | None = None) -> CTCOutput:
        tokens, lengths = self.frontend(images, widths)
        return self.forward_features(tokens, lengths)

    def forward_features(
        self,
        tokens: Tensor,
        lengths: Tensor | None = None,
        state: CogVisualState | None = None,
    ) -> CTCOutput:
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape [batch,time,128]")
        if lengths is None:
            lengths = torch.full((tokens.shape[0],), tokens.shape[1], dtype=torch.long, device=tokens.device)
        if lengths.shape != (tokens.shape[0],) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("lengths must contain one integer per sample")
        if bool(((lengths < 1) | (lengths > tokens.shape[1])).any()):
            raise ValueError("lengths must be within the supplied sequence")
        complete = bool((lengths == tokens.shape[1]).all())
        if state is not None and not complete:
            raise ValueError("Stateful feature chunks must contain no padding")
        hidden, next_state = self.mixer(tokens, state)
        log_probs = F.log_softmax(self.ctc_head(hidden), dim=-1).transpose(0, 1)
        return CTCOutput(log_probs, lengths, next_state if complete else None)


def visual_mixer_parameter_count(kind: str, ff: tuple[int, int] | None = None) -> int:
    """Algebraic allocated count; checked against real instantiation separately."""
    if kind not in DEFAULT_FF:
        raise ValueError("kind must be HH or U")
    ff = DEFAULT_FF[kind] if ff is None else tuple(ff)
    if len(ff) != 2 or any(f < 1 for f in ff):
        raise ValueError("Two positive FF widths are required")
    return 231958 + 257 * sum(ff) + (9558 if kind == "U" else 0)


def ff_for_total_budget(
    kind: str, target_total: int, frontend_parameters: int, vocabulary_size: int
) -> dict:
    """Nearest symmetric source-supported FF widths for a full OCR budget.

    This is a count-matching helper, not an optimized architecture or evidence
    that an FF-heavy8M design is preferable to a wider recurrence.
    """
    constant = visual_mixer_parameter_count(kind, (1, 1)) - 514
    head = (FEATURE_DIM + 1) * vocabulary_size
    available = target_total - frontend_parameters - head - constant
    width = max(1, round(available / 514))
    ff = (width, width)
    actual = frontend_parameters + head + visual_mixer_parameter_count(kind, ff)
    return {
        "ff": list(ff),
        "target_total": target_total,
        "frontend_parameters": frontend_parameters,
        "head_parameters": head,
        "mixer_parameters": visual_mixer_parameter_count(kind, ff),
        "total_parameters": actual,
        "relative_difference": (actual - target_total) / target_total,
    }
