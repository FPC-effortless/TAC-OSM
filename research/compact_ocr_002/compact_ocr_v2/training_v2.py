"""Guarded COMPACT-OCR-002 shard worker; this file never authorizes a fit.

Use only inside the owning repository's existing qualified launcher and
protected two-T4 execution route. CLI inputs are GPU shard, canonical manifest
and genuine signed prefit evidence. All paths/configurations come from that
reviewed manifest. Draft/missing source, mathematics, runtime or compute
evidence fails before opening training data or constructing a model.

No optimizer step was executed while engineering this source. This worker
does not evaluate DEV/TEST, sign evidence, dispatch compute, retry or resume.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from safetensors.torch import save_file

import compact_ocr_v2
from compact_ocr_v2.data import (
    ARCHIVE_SHA256, MANIFEST_HASHES, CTCCodec, RegisteredCrops,
    collate_crops, minimum_ctc_steps,
)
from compact_ocr_v2.models import CompactOCRv2, RecognizerConfig, FAMILIES, TARGETS, WEIGHT_SHA256


EPOCHS, BATCH_SIZE = 15, 64
SEEDS = (6201, 6202, 6203)
RUNTIME_PACKAGES = ("torch", "numpy", "Pillow", "safetensors", "transformers")
MATH_RECEIPTS = ("lean_formulation", "lean_build_and_axiom_audit", "python_formulation",
                 "source_forward_backward_correspondence", "source_owner_review")
WORKER_CONTRACT = {
    "schema": "compact-ocr-worker-contract.v2",
    "epochs": EPOCHS, "batch_size": BATCH_SIZE, "drop_last": False,
    "optimizer": {"name": "AdamW", "peak_lr": 0.0003, "betas": [0.9, 0.999], "weight_decay": 0.01},
    "schedule": {"warmup_steps": 100, "post_warmup": "cosine_to_0.1_peak", "gradient_clip_norm": 1.0},
    "precision": "FP32_no_TF32_no_AMP", "deterministic_algorithms": True,
    "ctc": {"blank": 0, "zero_infinity": False, "reduction": "mean", "device": "CPU_FP32",
            "gradient_bridge": "differentiable_copy_from_model_device", "observed_lengths_rechecked": True},
    "preprocess": {"input": "RGB_uint8", "model_color": "BGR", "height": 48,
                   "min_width": 16, "max_width": 3200, "horizontal_pool": 1,
                   "width": "clamp(ceil(48*source_width/source_height),16,3200)",
                   "resize": "torch_uint8_bilinear_align_corners_false_antialias_false",
                   "pixels": "(BGR_uint8-127.5)/127.5", "target_dependent_resize": False,
                   "batchnorm": "frozen_running_statistics_trainable_affine",
                   "image_batching": "same_true_width_before_backbone"},
    "target_tracks": {
        "byte_ctc": "UTF8_byte_plus1_no_normalization_no_BOS_or_EOS_257_classes",
        "publisher_alphabet": "exact_pinned_ordered_publisher_alphabet_unknown_is_error_blank0",
    },
    "primary_campaign": {"track": "byte_ctc", "sizes": ["tiny", "small"],
                         "families": list(FAMILIES), "seeds": list(SEEDS), "fits": 36},
    "publisher_alphabet": "separate_secondary_study_not_in_primary36",
    "selection": "final_epoch15_no_early_stopping_no_DEV_selection",
    "resume": "unsupported_no_automatic_retry", "validation_in_worker": False,
    "wall_ceiling": "registered_soft_batch_boundary_plus_external_executor_hard_limit",
}


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_root():
    return Path(compact_ocr_v2.__file__).resolve().parent


def source_inventory():
    root = package_root()
    result = {"compact_ocr_v2/" + p.relative_to(root).as_posix(): file_digest(p)
              for p in sorted(root.rglob("*.py"))}
    # Same logical name before/after integration into the owning package.
    result["compact_ocr_v2/training_v2.py"] = file_digest(Path(__file__))
    for name in ("transformers.models.pp_lcnet_v4.modeling_pp_lcnet_v4",
                 "transformers.models.pp_lcnet_v4.configuration_pp_lcnet_v4"):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError("Pinned native frontend implementation unavailable: " + name)
        result["runtime_source/" + name.replace(".", "/") + ".py"] = file_digest(spec.origin)
    return result


def source_digest():
    return canonical_digest(source_inventory())


def runtime_versions():
    return {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}


def _hex(value, length=64):
    return type(value) is str and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _positive(value, name, *, integer=False):
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not math.isfinite(value) or value <= 0:
        raise RuntimeError("Positive finite reviewed value required: " + name)
    return value


def _read_json(path):
    return json.loads(Path(path).read_text())


def _path(value, base, name):
    if type(value) is not str or not value.strip() or "<" in value or ">" in value:
        raise RuntimeError("Explicit reviewed runtime path required: " + name)
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def epoch_order(seed, epoch, size):
    generator = torch.Generator(device="cpu").manual_seed(seed * 1000 + epoch)
    return torch.randperm(size, generator=generator).tolist()


def order_digest(rows, seed):
    digest = hashlib.sha256()
    for epoch in range(EPOCHS):
        for index in epoch_order(seed, epoch, len(rows)):
            digest.update((rows[index]["sample_id"] + "\n").encode())
    return digest.hexdigest()


def find_owning_repository():
    """Trust the installed source location, never a manifest-selected validator."""
    for candidate in Path(__file__).resolve().parents:
        if ((candidate / "scripts/validate_research_parity.py").is_file()
                and (candidate / "src/tac_osm/research_reward_runner.py").is_file()
                and (candidate / "AGENTS.md").is_file()):
            return candidate
    raise RuntimeError("Install worker in the owning TAC-OSM checkout; canonical validator unavailable")


def canonical_preflight(manifest, evidence_path):
    repository = find_owning_repository()
    validator = repository / "scripts/validate_research_parity.py"
    for module_name, expected in (
        ("tac_osm.research_reward_runner", repository / "src/tac_osm/research_reward_runner.py"),
        ("scripts.validate_research_parity", validator),
    ):
        cached = sys.modules.get(module_name)
        if cached is not None and Path(cached.__file__).resolve() != expected.resolve():
            raise RuntimeError("Conflicting canonical validator import: " + module_name)
    sys.path.insert(0, str(repository))
    sys.path.insert(0, str(repository / "src"))
    spec = importlib.util.spec_from_file_location("_compact_v2_canonical_" + file_digest(validator), validator)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import canonical signed validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    receipt = module.check_manifest(
        manifest, "preflight", reward_attestation=_read_json(evidence_path),
        trusted_reward_public_key_hex=os.environ.get("TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX"))
    if (receipt.get("status") != "PASS" or receipt.get("reward_integrity", {}).get("status")
            != "PASS_SIGNED_EXTERNAL_AUDIT"):
        raise RuntimeError("Canonical signed preflight did not qualify this study")
    return receipt


def validate_arm_config(arm, size, track):
    """Exact typed configuration binding, independent of admission decisions."""
    values = arm.get("config")
    if not isinstance(values, dict) or set(values) != {f.name for f in fields(RecognizerConfig)}:
        raise RuntimeError("Exact complete RecognizerConfig required per arm")
    config = RecognizerConfig(**values)
    dimensions = ("width", "layers", "ff_width", "key_dim", "value_dim", "side_dim", "slots", "heads")
    if any(type(getattr(config, name)) is not int or getattr(config, name) < 1 for name in dimensions):
        raise RuntimeError("Exact positive integer model dimensions required")
    if (config.size != size or config.track != track
            or type(config.horizontal_pool) is not int or config.horizontal_pool != 1):
        raise RuntimeError("All new arms must use the same size/track and horizontal_pool1")
    if (type(config.seed) is not int or type(arm.get("seed")) is not int
            or config.seed not in SEEDS):
        raise RuntimeError("Seed must be exact integer6201,6202 or6203")
    if config.family != arm.get("architecture") or config.seed != arm["seed"]:
        raise RuntimeError("Registered architecture/seed disagrees with model config")
    return config


def validate_registration(manifest, gpu):
    """Extra concrete worker bindings; never a replacement for canonical preflight."""
    if type(gpu) is not int or gpu not in (0, 1):
        raise RuntimeError("GPU shard must be integer0 or1")
    if (manifest.get("study_type") != "architecture_comparison"
            or manifest.get("execution_status") != "REVIEWED_READY_FOR_SIGNED_PREFLIGHT"
            or manifest.get("registered_before_first_fit") is not True):
        raise RuntimeError("Draft/unregistered study cannot execute")
    size, track = manifest.get("size"), manifest.get("track")
    if size not in TARGETS or track not in WORKER_CONTRACT["target_tracks"]:
        raise RuntimeError("Explicit supported size and CTC track required")
    if manifest.get("study_id") != f"COMPACT-OCR-002-{track}-{size}":
        raise RuntimeError("Manifest does not identify this exact size/track study")
    if manifest.get("worker_source_sha256") != source_digest():
        raise RuntimeError("Worker/package source differs from reviewed registration")
    if manifest.get("worker_contract_sha256") != canonical_digest(WORKER_CONTRACT):
        raise RuntimeError("Training/preprocessing contract differs from registration")
    if not _hex(manifest.get("implementation_commit"), 40):
        raise RuntimeError("Exact reviewed implementation commit is missing")
    if manifest.get("runtime_versions") != runtime_versions():
        raise RuntimeError("Reviewed exact runtime versions are missing or differ")
    _positive(manifest.get("per_run_wall_seconds"), "per_run_wall_seconds")
    mathematics = manifest.get("source_math_receipts")
    if not isinstance(mathematics, dict) or set(mathematics) != set(MATH_RECEIPTS):
        raise RuntimeError("Complete reviewed source/mathematical receipt bindings required")
    for name, record in mathematics.items():
        if not isinstance(record, dict) or not _hex(record.get("sha256")) or not record.get("path"):
            raise RuntimeError("Source/mathematical receipt remains open: " + name)
    arms = manifest.get("arms")
    if not isinstance(arms, list) or len(arms) != len(FAMILIES) * len(SEEDS):
        raise RuntimeError("This size/track requires the frozen six-family three-seed matrix")
    expected = {(family, seed) for family in FAMILIES for seed in SEEDS}
    observed, run_ids = set(), []
    for arm in arms:
        if not isinstance(arm, dict) or not re.fullmatch(r"[a-z0-9_-]+", arm.get("run_id", "")):
            raise RuntimeError("Safe unique registered run IDs required")
        config = validate_arm_config(arm, size, track)
        observed.add((config.family, config.seed))
        run_ids.append(arm["run_id"])
        expected_contracts = {
            "feature_contract_sha256": canonical_digest(WORKER_CONTRACT["preprocess"]),
            "target_contract_sha256": canonical_digest(WORKER_CONTRACT["target_tracks"][track]),
            "optimizer_schedule_sha256": canonical_digest({name: WORKER_CONTRACT[name]
                                                           for name in ("optimizer", "schedule")}),
            "selection_policy_sha256": canonical_digest(WORKER_CONTRACT["selection"]),
        }
        if any(arm.get(name) != digest for name, digest in expected_contracts.items()):
            raise RuntimeError("Per-arm contracts differ from actual worker behavior")
        if not isinstance(arm.get("budget"), dict):
            raise RuntimeError("Missing reviewed resource budget")
        for key in ("planned_training_flops", "max_training_flops", "prefit_profile_training_flops"):
            _positive(arm["budget"].get(key), arm["run_id"] + "." + key)
        if arm["budget"]["max_training_flops"] < arm["budget"]["planned_training_flops"]:
            raise RuntimeError("Maximum training FLOPs below planned exposure")
        if (not _hex(arm.get("whole_graph_profile_receipt_sha256"))
                or not arm.get("whole_graph_profile_receipt_path")):
            raise RuntimeError("Whole-graph compute profile is unverified")
    if observed != expected or len(set(run_ids)) != len(run_ids):
        raise RuntimeError("Missing/duplicated family-seed or run-ID registration")
    assignments = manifest.get("gpu_shards")
    if (not isinstance(assignments, dict) or set(assignments) != {"0", "1"}
            or any(not isinstance(values, list) or not values for values in assignments.values())):
        raise RuntimeError("Two nonempty frozen GPU shard assignments required")
    assigned = assignments["0"] + assignments["1"]
    if len(assigned) != len(run_ids) or set(assigned) != set(run_ids):
        raise RuntimeError("GPU shards must cover each registered arm exactly once")
    return {arm["run_id"]: arm for arm in arms}, assignments[str(gpu)]


def official_asset_pins(assets_dir, size):
    """Immutable observed publisher assets; no remote download or remote code."""
    from compact_ocr_v2.frontend import CHECKPOINTS
    root = Path(assets_dir)
    names = ("model.safetensors", "config.json", "character_list.json", "preprocessor_config.json")
    result = {f"{size}_{name}": file_digest(root / f"{size}_{name}") for name in names}
    if (result[f"{size}_model.safetensors"] != WEIGHT_SHA256[size]
            or result[f"{size}_config.json"] != CHECKPOINTS[size]["config_sha256"]):
        raise RuntimeError("Official immutable model/config checkpoint differs")
    return result


def bind_runtime_inputs(manifest, manifest_path):
    """Called only after genuine canonical preflight and worker registrations."""
    base = Path(manifest_path).resolve().parent
    values = manifest.get("worker_paths")
    names = ("archive", "train_manifest", "assets_dir", "output_root")
    if not isinstance(values, dict) or set(values) != set(names):
        raise RuntimeError("Complete explicit worker_paths required")
    paths = {name: _path(values[name], base, name) for name in names}
    for name, record in manifest["source_math_receipts"].items():
        if file_digest(_path(record["path"], base, name)) != record["sha256"]:
            raise RuntimeError("Reviewed source/mathematical receipt changed: " + name)
    for arm in manifest["arms"]:
        profile = _path(arm["whole_graph_profile_receipt_path"], base, "whole_graph_profile")
        if file_digest(profile) != arm["whole_graph_profile_receipt_sha256"]:
            raise RuntimeError("Whole-graph training compute receipt changed: " + arm["run_id"])
    assets = official_asset_pins(paths["assets_dir"], manifest["size"])
    if assets != manifest.get("official_asset_sha256"):
        raise RuntimeError("Official asset inventory differs from frozen registration")
    if (manifest.get("real_world_source", {}).get("sha256") != ARCHIVE_SHA256
            or file_digest(paths["archive"]) != ARCHIVE_SHA256):
        raise RuntimeError("Original source archive changed")
    if file_digest(paths["train_manifest"]) != MANIFEST_HASHES["train"]:
        raise RuntimeError("Original TRAIN manifest changed")
    codec = CTCCodec.from_assets(manifest["track"], manifest["size"], paths["assets_dir"])
    dataset = RegisteredCrops(paths["archive"], paths["train_manifest"], "train", codec)
    # Authenticate every crop/transcript once before optimizer creation. Actual
    # __getitem__ rechecks bytes each time it supplies a training observation.
    for index in range(len(dataset)):
        dataset[index]
    return paths, dataset, codec


def ctc_training_loss(log_probs, lengths, batch):
    """Deterministic CPU FP32 CTC with a differentiable GPU-to-CPU copy."""
    if not isinstance(log_probs, torch.Tensor) or log_probs.ndim != 3 or log_probs.dtype != torch.float32:
        raise ValueError("FP32 T,B,C log probabilities required")
    if not bool(torch.isfinite(log_probs).all()):
        raise ValueError("Nonfinite model output")
    lengths = lengths.to(device="cpu")
    targets, target_lengths = batch["targets"], batch["target_lengths"]
    if (lengths.dtype != torch.long or lengths.shape != (log_probs.shape[1],)
            or targets.dtype != torch.long or targets.ndim != 1 or targets.device.type != "cpu"
            or target_lengths.dtype != torch.long or target_lengths.device.type != "cpu"
            or target_lengths.shape != lengths.shape):
        raise ValueError("Exact CPU integer CTC targets and observed lengths required")
    if (bool(((lengths < 1) | (lengths > log_probs.shape[0])).any())
            or bool((target_lengths < 0).any()) or int(target_lengths.sum()) != targets.numel()
            or bool(((targets < 1) | (targets >= log_probs.shape[2])).any())):
        raise ValueError("Invalid CTC lengths or blank/out-of-alphabet targets")
    offset = 0
    for available, target_length in zip(lengths.tolist(), target_lengths.tolist()):
        token_ids = targets[offset:offset + target_length].tolist()
        if available < minimum_ctc_steps(token_ids):
            raise ValueError("Impossible observed CTC alignment; no zeroing, exclusion or target resize")
        offset += target_length
    loss = F.ctc_loss(log_probs.to(device="cpu"), targets, lengths, target_lengths,
                      blank=0, reduction="mean", zero_infinity=False)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite CTC loss; fitting stopped")
    return loss


def _hardware(gpu):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Registered deterministic CUBLAS workspace is missing")
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Exactly two physically observed CUDA devices are required")
    devices = [torch.cuda.get_device_name(i) for i in range(2)]
    if any(re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", name) is None for name in devices):
        raise RuntimeError("Registered hardware is exactly two T4 devices")
    torch.cuda.set_device(gpu)
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError("Default FP32 initialization required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda", gpu), devices


def _write_new(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _rate(step, total):
    if step < 100:
        return 3e-4 * (step + 1) / 100
    progress = (step - 100) / max(1, total - 101)
    return 3e-4 * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def _fit_registered_arm(manifest, arm, paths, dataset, codec, gpu, device, devices, preflight):
    """Internal execution body reached only by run_shard's actual gates."""
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    limit = manifest["per_run_wall_seconds"]
    config = RecognizerConfig(**arm["config"])
    tokens_per_pass = sum(len(codec.encode(row["text"])) for row in dataset.rows)
    expected = {"steps": EPOCHS * math.ceil(len(dataset) / BATCH_SIZE),
                "examples_seen": EPOCHS * len(dataset), "tokens_seen": EPOCHS * tokens_per_pass,
                "batch_size": BATCH_SIZE, "history_events": 1}
    if any(type(arm["budget"].get(k)) is not int or arm["budget"][k] != value
           for k, value in expected.items()):
        raise RuntimeError("Actual TRAIN exposure disagrees with the reviewed budget")
    if (arm.get("dataset_sha256") != ARCHIVE_SHA256
            or arm.get("train_split_sha256") != MANIFEST_HASHES["train"]):
        raise RuntimeError("This arm is not bound to the loaded original data")
    planned_order = order_digest(dataset.rows, config.seed)
    if arm.get("training_sample_order_sha256") != planned_order:
        raise RuntimeError("Frozen sample-order identity differs")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.random.default_generator.manual_seed(config.seed)
    torch.cuda.manual_seed(config.seed)  # Current shard only, not every GPU.
    model = CompactOCRv2(config, paths["assets_dir"], load_pretrained=True).to(device=device, dtype=torch.float32)
    initial_counts = model.count_receipt()
    if (initial_counts["trainable_parameters"] != arm["trainable_parameters"]
            or initial_counts["deployed_recognizer_parameters"] != arm["deployed_parameters"]):
        raise RuntimeError("Complete instantiated model counts differ from registration")
    output = paths["output_root"] / arm["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    steps = examples = token_count = attempted_updates = 0
    actual_order = hashlib.sha256()
    try:
        _write_new(output / "prefit.json", preflight)
        _write_new(output / "config.json", config.to_dict())
        _write_new(output / "initial_count_receipt.json", initial_counts)
        if time.perf_counter() - start_wall >= limit:
            raise RuntimeError("Reviewed wall ceiling reached during arm preparation")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999), weight_decay=0.01)
        torch.cuda.reset_peak_memory_stats(device)
        with (output / "training.jsonl").open("x") as log:
            for epoch in range(EPOCHS):
                model.train()
                loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                    sampler=epoch_order(config.seed, epoch, len(dataset)), collate_fn=collate_crops,
                    num_workers=0, drop_last=False)
                for batch in loader:
                    if time.perf_counter() - start_wall >= limit or steps >= expected["steps"]:
                        raise RuntimeError("Reviewed wall/exposure ceiling reached; no retry")
                    rate = _rate(steps, expected["steps"])
                    for group in optimizer.param_groups:
                        group["lr"] = rate
                    optimizer.zero_grad(set_to_none=True)
                    log_probs, observed_lengths = model(batch["images"].to(device), batch["widths"].to(device))
                    loss = ctc_training_loss(log_probs, observed_lengths, batch)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    if time.perf_counter() - start_wall >= limit:
                        raise RuntimeError("Reviewed wall ceiling reached before optimizer update")
                    attempted_updates += 1
                    optimizer.step()
                    steps += 1
                    examples += len(batch["rows"])
                    token_count += int(batch["target_lengths"].sum())
                    for row in batch["rows"]:
                        actual_order.update((row["sample_id"] + "\n").encode())
                    log.write(json.dumps({"epoch": epoch + 1, "step": steps, "loss": float(loss.detach()),
                        "gradient_norm_before_clip": float(norm), "lr": rate,
                        "examples_seen": examples, "ctc_tokens_seen": token_count}) + "\n")
                    if time.perf_counter() - start_wall >= limit:
                        raise RuntimeError("Reviewed wall ceiling exceeded at batch boundary")
                log.flush()
        torch.cuda.synchronize(device)
        if (steps != expected["steps"] or examples != expected["examples_seen"]
                or token_count != expected["tokens_seen"] or actual_order.hexdigest() != planned_order):
            raise RuntimeError("Consumed exposure/order differs from frozen registration")
        if source_digest() != manifest["worker_source_sha256"]:
            raise RuntimeError("Worker source changed during fitting")
        if (file_digest(paths["archive"]) != ARCHIVE_SHA256
                or file_digest(paths["train_manifest"]) != MANIFEST_HASHES["train"]
                or official_asset_pins(paths["assets_dir"], config.size) != manifest["official_asset_sha256"]):
            raise RuntimeError("Source/data/assets changed during fitting")
        if time.perf_counter() - start_wall >= limit:
            raise RuntimeError("Reviewed wall ceiling reached before checkpoint completion")
        checkpoint = output / "final.safetensors"
        partial = output / "final.safetensors.partial"
        save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, str(partial))
        partial.replace(checkpoint)
        receipt = {"status": "FIT_COMPLETE_UNQUALIFIED_PENDING_EXTERNAL_FINAL_GATE",
            "run_id": arm["run_id"], "study_id": manifest["study_id"], "config": config.to_dict(),
            "actual_steps": steps, "optimizer_step_attempts": attempted_updates,
            "actual_examples": examples, "actual_tokens": token_count,
            "actual_sample_order_sha256": actual_order.hexdigest(), "checkpoint_sha256": file_digest(checkpoint),
            "arm_wall_seconds_including_preparation": time.perf_counter() - start_wall,
            "arm_process_cpu_seconds_including_preparation": time.process_time() - start_cpu,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "observed_devices": devices, "active_gpu": gpu,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "deployed_parameters": sum(p.numel() for p in model.parameters()),
            "training_flops": None, "flops_status": "ACTUAL_EXTERNAL_WHOLE_GRAPH_PROFILER_RECEIPT_REQUIRED",
            "evaluation_performed": False, "both_gpu_shards_execution_proven": False,
            "automatic_resume_or_retry": False}
        _write_new(output / "fit_receipt.json", receipt)
        return receipt
    except BaseException as error:
        marker = output / "incomplete.json"
        if not marker.exists():
            _write_new(marker, {"status": "INCOMPLETE_UNQUALIFIED", "run_id": arm["run_id"],
                "error_type": type(error).__name__, "completed_optimizer_steps": steps,
                "optimizer_step_attempts": attempted_updates, "automatic_resume_or_retry": False})
        raise


def run_shard(args):
    shard_start = time.perf_counter()
    manifest_path = Path(args.manifest).resolve()
    raw_hash = file_digest(manifest_path)
    manifest = _read_json(manifest_path)
    # This must precede training-data/asset access, model construction, CUDA
    # setup, output writes and every optimizer operation.
    preflight = canonical_preflight(manifest, args.evidence)
    arms, assigned = validate_registration(manifest, args.gpu)
    device, devices = _hardware(args.gpu)
    paths, dataset, codec = bind_runtime_inputs(manifest, manifest_path)
    results = []
    for run_id in assigned:
        if file_digest(manifest_path) != raw_hash:
            raise RuntimeError("Frozen study manifest changed")
        results.append(_fit_registered_arm(manifest, arms[run_id], paths, dataset, codec,
                                           args.gpu, device, devices, preflight))
    if file_digest(manifest_path) != raw_hash:
        raise RuntimeError("Frozen study manifest changed")
    return {"status": "SHARD_COMPLETE_UNQUALIFIED", "gpu": args.gpu,
            "run_ids": [row["run_id"] for row in results], "evaluation_performed": False,
            "shard_wall_seconds_including_preflight_and_data_audit": time.perf_counter() - shard_start,
            "whole_campaign_complete": False, "independent_final_gate_required": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run_shard(args)
    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as error:
        print(json.dumps({"status": "BLOCKED_OR_INCOMPLETE_UNQUALIFIED",
                          "reason": type(error).__name__, "detail": str(error),
                          "automatic_resume_or_retry": False}))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
