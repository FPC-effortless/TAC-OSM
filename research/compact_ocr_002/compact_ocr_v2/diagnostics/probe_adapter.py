"""Actual OCR IO adapter for the pinned source-owned ResearchProbeAdapter.

The public recognizer is a stateless full-crop function. No native TAC memories,
candidate actions, or head dimensions are invented. Source diagnostics are
loaded unchanged with verified digests; missing evidence stays INCONCLUSIVE.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import hashlib
import importlib
import inspect
from pathlib import Path
import sys
import types
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PROBE_SOURCE_COMMIT = "5f288776f87be1423ec607f5077b96400654ffdc"
PROBE_SOURCE_ROOT = Path(__file__).parent / "upstream" / "tac_osm_probe_5f288776"
PROBE_SOURCE_HASHES = {
    "research_probe.py": "ff37643ec203373266667dfa4cbdefa0c5f5c6d60cea455807d82253721d42ac",
    "research_torch_basics.py": "28f25c2a247520b7143cae152f699b37faf460b2a702217fbd23b8a7430a583a",
    "research_interpretation.py": "b374e78488f6699cc9e20e007012885e0af1adb5fea7d128e1f21e5b910234ed",
}


class ProbeSourceUnavailable(RuntimeError):
    """Required source-owned contract/dependency bytes could not be verified."""


def load_probe_contract():
    for name, expected in PROBE_SOURCE_HASHES.items():
        path = PROBE_SOURCE_ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ProbeSourceUnavailable(f"Missing or unverified pinned probe source: {name}")
    package_name = "_compact_ocr_source_probe_5f288776"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(PROBE_SOURCE_ROOT)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    return importlib.import_module(package_name + ".research_probe")


@dataclass(frozen=True)
class OCRImageSample:
    images: Tensor
    widths: Tensor
    owners: tuple[str, ...]
    time_capacity: int


@dataclass(frozen=True)
class OCRNeckSample:
    features: Tensor
    lengths: Tensor
    owners: tuple[str, ...]
    time_capacity: int


@dataclass(frozen=True)
class CropProbeState:
    """Ownership metadata only; the public full-crop model has no carry state."""
    owners: tuple[str, ...]
    time_capacity: int
    scope: str


class NeckProbeFixture(nn.Module):
    """Actual neck and actual-shaped classifier; deliberately no fake frontend."""
    def __init__(self, neck: nn.Module, classifier: nn.Module):
        super().__init__()
        self.neck, self.classifier = neck, classifier

    def forward(self, features, lengths):
        hidden = self.neck(features, lengths)
        return self.classifier(hidden).log_softmax(-1).transpose(0, 1), lengths


def _scope(sample):
    if isinstance(sample, OCRImageSample):
        return "full_image_recognizer"
    if isinstance(sample, OCRNeckSample):
        return "neck_fixture_only"
    raise ValueError("Explicit OCRImageSample or OCRNeckSample required")


def _input(sample):
    return sample.images if isinstance(sample, OCRImageSample) else sample.features


def _lengths(sample):
    return sample.widths if isinstance(sample, OCRImageSample) else sample.lengths


def _validate(model: nn.Module, sample):
    scope = _scope(sample)
    if model.training:
        raise ValueError("Research forecasts require an explicitly eval-mode recognizer")
    if not isinstance(getattr(model, "neck", None), nn.Module) or not isinstance(getattr(model, "classifier", None), nn.Module):
        raise ValueError("Recognizer must expose the actual neck and classifier modules")
    if scope == "full_image_recognizer" and not isinstance(getattr(model, "frontend", None), nn.Module):
        raise ValueError("Full image probes require the actual frontend module")
    value, lengths = _input(sample), _lengths(sample)
    ndim = 4 if scope == "full_image_recognizer" else 3
    if value.ndim != ndim or min(value.shape) < 1 or not value.is_floating_point():
        raise ValueError("Invalid floating OCR input shape")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("Diagnostic input tensors must be finite, including declared padding")
    if lengths.shape != (len(value),) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("Widths/lengths must be batch-shaped integer tensors")
    extent = value.size(-1) if scope == "full_image_recognizer" else value.size(1)
    if not bool(((lengths >= 1) & (lengths <= extent)).all()):
        raise ValueError("Invalid valid image width/feature length")
    if type(sample.time_capacity) is not int or sample.time_capacity < 1:
        raise ValueError("An observed positive integer time capacity is required")
    if not isinstance(sample.owners, tuple) or len(sample.owners) != len(value):
        raise ValueError("One explicit crop owner string per batch item is required")
    if any(not isinstance(owner, str) or not owner for owner in sample.owners) or len(set(sample.owners)) != len(sample.owners):
        raise ValueError("Crop owners must be nonempty, unique strings")
    parameter = next(model.parameters(), None)
    if parameter is not None and (parameter.device != value.device or parameter.dtype != value.dtype):
        raise ValueError("Input dtype/device must match the inspected model")


def image_sample_from_forward(model, images, widths, owners):
    """Read capacity from a real replica forward, without a guessed stride."""
    replica = copy.deepcopy(model).eval()
    with torch.no_grad():
        log_probs, _ = replica(images, widths)
    sample = OCRImageSample(images, widths, tuple(owners), int(log_probs.size(0)))
    _validate(replica, sample)
    return sample


def neck_sample(features, lengths, owners):
    return OCRNeckSample(features, lengths, tuple(owners), int(features.size(1)))


def _start(model, sample):
    _validate(model, sample)
    return CropProbeState(sample.owners, sample.time_capacity, _scope(sample))


def _owned(state, sample):
    if state != CropProbeState(sample.owners, sample.time_capacity, _scope(sample)):
        raise ValueError("Probe metadata belongs to different crops, order, or time capacity")


def _advance(_model, _state, _sample, _index):
    raise ValueError("Full-crop OCR has no public history-advance step")


def _state_views(state):
    if not isinstance(state, CropProbeState):
        raise ValueError("Expected crop-owned stateless probe metadata")
    return {}


def _patch_state(_state, _name, _replacement):
    raise KeyError("No public persistent state component exists to patch")


def _pad_valid(sequence, lengths, capacity):
    if sequence.ndim != 3 or lengths.shape != (len(sequence),) or sequence.size(1) > capacity:
        raise ValueError("Observed sequence cannot fit the declared batch time capacity")
    if not bool(((lengths > 0) & (lengths <= sequence.size(1))).all()):
        raise ValueError("Model returned invalid feature lengths")
    valid = torch.arange(sequence.size(1), device=sequence.device)[None] < lengths.to(sequence.device)[:, None]
    sequence = sequence.masked_fill(~valid[..., None], 0)
    return F.pad(sequence, (0, 0, 0, capacity - sequence.size(1)))


def _observed_forward(model, sample):
    """Call the actual model.forward once and observe its actual module outputs."""
    observed, handles = {}, []
    def capture(name):
        def hook(_module, _args, result):
            if name in observed:
                raise ValueError(f"The declared public OCR path called {name} more than once")
            observed[name] = result
        return hook
    handles.append(model.neck.register_forward_hook(capture("neck")))
    if isinstance(sample, OCRImageSample):
        handles.append(model.frontend.register_forward_hook(capture("frontend")))
    try:
        log_probs, lengths = model(_input(sample), _lengths(sample))
    finally:
        for handle in handles:
            handle.remove()
    if log_probs.ndim != 3 or log_probs.size(1) != len(_input(sample)):
        raise ValueError("Expected actual CTC log probabilities in [time,batch,class] order")
    if lengths.dtype not in (torch.int32, torch.int64) or lengths.shape != (log_probs.size(1),):
        raise ValueError("Expected actual integer CTC lengths")
    hidden = observed["neck"]
    if not isinstance(hidden, Tensor) or hidden.shape[:2] != (log_probs.size(1), log_probs.size(0)):
        raise ValueError("Observed neck features do not align with the real CTC output")
    outputs = {
        "neck_features": _pad_valid(hidden, lengths, sample.time_capacity),
        "ctc_log_probs": _pad_valid(log_probs.transpose(0, 1), lengths, sample.time_capacity),
        "metadata.feature_lengths": lengths.to(device=hidden.device, dtype=hidden.dtype)[:, None],
    }
    if "frontend" in observed:
        features, frontend_lengths = observed["frontend"]
        if not torch.equal(frontend_lengths.to(lengths.device), lengths):
            raise ValueError("Frontend and CTC lengths differ; this adapter contract must be extended")
        outputs["frontend_features"] = _pad_valid(features, lengths, sample.time_capacity)
    else:
        features = sample.features
    return outputs, features, lengths, hidden


def _forecast(model, state, sample):
    _validate(model, sample)
    _owned(state, sample)
    return _observed_forward(model, sample)[0]


def _batch_item(sample, index):
    if type(index) is not int or not 0 <= index < len(_input(sample)):
        raise ValueError("Invalid crop index")
    common = {"owners": (sample.owners[index],), "time_capacity": sample.time_capacity}
    if isinstance(sample, OCRImageSample):
        return OCRImageSample(sample.images[index:index + 1].clone(), sample.widths[index:index + 1].clone(), **common)
    return OCRNeckSample(sample.features[index:index + 1].clone(), sample.lengths[index:index + 1].clone(), **common)


def _gradient_graph(model, state, sample):
    """Real input path plus explicit local feature/head replays, all leaf inputs.

    The replay branches are separately named; a detached frontend-feature leaf
    is not falsely presented as part of the image-to-frontend path. Widths are
    integer shape metadata and are not claimed to have continuous gradients.
    """
    _validate(model, sample)
    _owned(state, sample)
    leaf = _input(sample).detach().clone().requires_grad_(True)
    leaf_name = "images" if isinstance(sample, OCRImageSample) else "input_features"
    changed = replace(sample, **({"images": leaf} if isinstance(sample, OCRImageSample) else {"features": leaf}))
    actual, features, lengths, hidden = _observed_forward(model, changed)
    outputs = {"actual." + name: value for name, value in actual.items()}
    inputs = {leaf_name: leaf}

    # A local neck dependency probe on the actual frontend feature values.
    if isinstance(sample, OCRImageSample):
        frontend_leaf = features.detach().clone().requires_grad_(True)
        neck_replay = model.neck(frontend_leaf, lengths)
        logits = model.classifier(neck_replay).log_softmax(-1)
        outputs["neck_replay.neck_features"] = _pad_valid(neck_replay, lengths, sample.time_capacity)
        outputs["neck_replay.ctc_log_probs"] = _pad_valid(logits, lengths, sample.time_capacity)
        inputs["frontend_feature_leaf"] = frontend_leaf

    # The actual classifier, with its actual input dimension/alphabet size.
    neck_leaf = hidden.detach().clone().requires_grad_(True)
    classifier_replay = model.classifier(neck_leaf).log_softmax(-1)
    outputs["classifier_replay.ctc_log_probs"] = _pad_valid(classifier_replay, lengths, sample.time_capacity)
    inputs["neck_feature_leaf"] = neck_leaf
    return outputs, inputs


def make_ocr_probe_adapter(scope: str = "images"):
    """Return the actual dataclass from the verified TAC-OSM source module."""
    if scope not in ("images", "neck_fixture"):
        raise ValueError("scope must be images or neck_fixture")
    source = load_probe_contract()
    expected = OCRImageSample if scope == "images" else OCRNeckSample
    def validate(model, sample):
        if not isinstance(sample, expected):
            raise ValueError("Sample kind does not match this explicitly scoped adapter")
        _validate(model, sample)
    return source.ResearchProbeAdapter(
        name=f"COMPACT-OCR-002/{scope}/stateless-valid-crop-v1",
        validate=validate,
        steps=lambda _sample: 0,
        start=_start,
        advance=_advance,
        forecast=_forecast,
        state_views=_state_views,
        patch_state=_patch_state,
        batch_size=lambda sample: len(_input(sample)),
        batch_item=_batch_item,
        gradient_graph=_gradient_graph,
        permute_candidates=None,
    )


def _observed_model_sources(model):
    observed, missing = {}, []
    for _name, module in model.named_modules():
        if type(module).__module__.startswith("torch."):
            continue
        identity = type(module).__module__ + "." + type(module).__qualname__
        try:
            filename = inspect.getsourcefile(type(module))
            path = Path(filename) if filename else None
            if path is None or not path.is_file():
                missing.append(identity)
            elif str(path) not in observed:
                observed[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        except (TypeError, OSError):
            missing.append(identity)
    return {"status": "INCONCLUSIVE_COMPLETE_SOURCE_NOT_ATTESTED",
            "observed_local_module_source_sha256": observed,
            "classes_without_local_source": sorted(set(missing)),
            "reason": "Local module files do not establish complete functional dependency, checkpoint, data, or formal evidence closure."}


def run_ocr_probes(model, sample, *, isolation_tolerance=1e-4, profile=False):
    """Execute the owner's diagnostics and preserve its unmodified report.

    Entity isolation is a separate source-owned call because the owner's
    inspect_variant fixes its default tolerance at 1e-5. The actual requested
    tolerance is always in the result. No failed result is rewritten as PASS.
    """
    try:
        source = load_probe_contract()
    except ProbeSourceUnavailable as error:
        return {"status": "INCONCLUSIVE_MISSING_SOURCE", "reason": str(error),
                "optimizer_steps": 0, "ocr_quality_scoring": False}
    scope = "images" if isinstance(sample, OCRImageSample) else "neck_fixture"
    adapter = make_ocr_probe_adapter(scope)
    # Keep the actual source-owned report intact: candidate order and this
    # top-level invocation's isolation slot remain explicitly unrequested.
    owner_report = source.inspect_variant(model, sample, adapter, isolation=False, profile=profile)
    isolation = source.probe_entity_isolation(model, sample, adapter, tolerance=isolation_tolerance)
    failed = owner_report["integrity_status"] == "FAIL" or isolation.get("status") == "FAIL"
    return {
        "schema": "compact-ocr-002/source-owned-probe-integration-v1",
        "status": "FAIL" if failed else "INCONCLUSIVE",
        "scope": _scope(sample),
        "source_owned_report": owner_report,
        "source_owned_entity_isolation": isolation,
        "source_contract": {"repository": "FPC-effortless/TAC-OSM", "commit": PROBE_SOURCE_COMMIT,
                            "verified_files_sha256": PROBE_SOURCE_HASHES},
        "model_source_evidence": _observed_model_sources(model),
        "ownership": {"owners": list(sample.owners), "duplicate_owners_rejected": True,
                      "owner_order_checked_before_forecast": True,
                      "not_source_identity_authentication": True},
        "public_state_contract": "stateless full-crop API; transient internal states are not exposed or lesioned",
        "unsupported": {"candidate_permutation": "INCONCLUSIVE_NOT_DECLARED",
                        "internal_memory_interventions": "INCONCLUSIVE_NOT_EXPOSED_BY_PUBLIC_FULL_CROP_API",
                        "complete_image_path": "MEASURED" if scope == "images" else "INCONCLUSIVE_NECK_FIXTURE_ONLY"},
        "input_metadata": {"time_capacity": sample.time_capacity, "widths_or_lengths": _lengths(sample).detach().cpu().tolist(),
                           "integer_width_gradients": "NOT_DEFINED_DISCRETE_SHAPE_METADATA"},
        "optimizer_steps": 0, "ocr_quality_scoring": False,
        "qualification": "synthetic/local engineering observations do not establish training, general causal dependence, formal closure, or OCR quality",
    }
