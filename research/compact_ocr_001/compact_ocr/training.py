"""Draft fit worker, usable only after the owning repository's signed preflight.

This worker is NOT a campaign launcher or an authorization mechanism. The
repository's reviewed phone-queue/protected compute workflow must launch both
registered GPU shards. Current draft manifests intentionally do not pass.
No optimizer step has been executed during preparation of this package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import importlib.metadata

import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from .data import CordCrops, collate_crops
from .models import CompactOCR, ModelConfig

EPOCHS, BATCH_SIZE = 15, 64
WORKER_CONTRACT = {
    "epochs": EPOCHS, "batch_size": BATCH_SIZE, "drop_last": False,
    "optimizer": {"name": "AdamW", "peak_lr": 0.0003, "betas": [0.9, 0.999], "weight_decay": 0.01},
    "schedule": {"warmup_steps": 100, "post_warmup": "cosine_to_0.1_peak", "gradient_clip_norm": 1.0},
    "precision": "FP32_no_TF32_no_AMP", "deterministic_algorithms": True,
    "ctc": {"blank": 0, "zero_infinity": False, "reduction": "mean", "device": "CPU_FP32",
            "gradient_bridge": "differentiable_copy_from_model_device"},
    "targets": "UTF8_byte_plus1_no_normalization_no_BOS_or_EOS",
    "preprocess": {"mode": "RGB", "height": 32, "min_width": 16, "max_width": 1024,
                   "width": "ceil(32*original_width/original_height)_then_clamp",
                   "resize": "Pillow_BILINEAR", "pixels": "float32_div127.5_minus1"},
    "selection": "final_epoch15_no_early_stopping_no_DEV_selection",
    "resume": "unsupported_no_automatic_retry", "validation_in_worker": False,
}


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_digest():
    root = Path(__file__).resolve().parents[1]
    paths = sorted(list((root / "compact_ocr").glob("*.py")) + list((root / "upstream").rglob("*.py")))
    return canonical_digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def epoch_order(seed, epoch, size):
    generator = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.randperm(size, generator=generator).tolist()


def order_digest(rows, seed):
    digest = hashlib.sha256()
    for epoch in range(EPOCHS):
        for index in epoch_order(seed, epoch, len(rows)):
            digest.update((rows[index]["sample_id"] + "\n").encode())
    return digest.hexdigest()


def validate_owner_prefit(repository, manifest_path, evidence_path, config, run_id):
    """Call the canonical validator; no local pass flag or invented signature."""
    repository = Path(repository).resolve()
    if not (repository / "scripts/validate_research_parity.py").is_file():
        raise RuntimeError("Owning TAC-OSM checkout and canonical validator are required")
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("study_type") != "architecture_comparison":
        raise RuntimeError("A new fit cannot use the no-fit diagnostic exception")
    if manifest.get("study_id") != f"COMPACT-OCR-001-{config.target_parameters}":
        raise RuntimeError("Manifest does not identify this budgeted study")
    if manifest.get("execution_status") != "REVIEWED_READY_FOR_SIGNED_PREFLIGHT":
        raise RuntimeError("Draft protocol is not a reviewed training registration")
    if manifest.get("worker_source_sha256") != source_digest():
        raise RuntimeError("Worker source bytes differ from the reviewed manifest")
    if manifest.get("worker_contract_sha256") != canonical_digest(WORKER_CONTRACT):
        raise RuntimeError("Optimizer/preprocess/precision contract differs from registration")
    runtime = manifest.get("runtime_versions")
    if not isinstance(runtime, dict):
        raise RuntimeError("Exact reviewed runtime versions are required")
    for package in ("torch", "numpy", "Pillow", "safetensors"):
        if runtime.get(package) != importlib.metadata.version(package):
            raise RuntimeError(f"Runtime package differs from registered {package}")
    sys.path.insert(0, str(repository))
    sys.path.insert(0, str(repository / "src"))
    from scripts.validate_research_parity import check_manifest
    receipt = check_manifest(
        manifest, "preflight", reward_attestation=json.loads(Path(evidence_path).read_text()),
        trusted_reward_public_key_hex=os.environ.get("TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX"),
    )
    if receipt.get("status") != "PASS":
        raise RuntimeError("Canonical signed architecture-comparison preflight did not pass")
    matches = [arm for arm in manifest["arms"] if arm.get("run_id") == run_id]
    if len(matches) != 1:
        raise RuntimeError("Run must occur exactly once in the reviewed manifest")
    arm = matches[0]
    if arm["architecture"] != config.family or arm["seed"] != config.seed:
        raise RuntimeError("Registered family or seed differs from requested run")
    if tuple(arm["ff"]) != config.ff:
        raise RuntimeError("FF dimensions differ from reviewed registration")
    return manifest, arm, receipt


def run_arm(args):
    inventory = json.loads(args.inventory.read_text())
    matches = [row for row in inventory["configs"] if row["run_id"] == args.run_id]
    if len(matches) != 1:
        raise ValueError("Unknown or duplicated registered run ID")
    config_values = dict(matches[0])
    config_values.pop("run_id")
    config_values["ff"] = tuple(config_values["ff"])
    config = ModelConfig(**config_values)
    manifest, arm, preflight = validate_owner_prefit(
        args.repository, args.manifest, args.reward_evidence, config, args.run_id)
    wall_limit = manifest.get("per_run_wall_seconds")
    if (isinstance(wall_limit, bool) or not isinstance(wall_limit, (int, float))
            or not math.isfinite(wall_limit) or wall_limit <= 0):
        raise RuntimeError("Reviewed positive per-run wall ceiling is required")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Deterministic CUDA requires a registered CUBLAS_WORKSPACE_CONFIG")
    # This worker belongs in the approved two-T4 campaign. It cannot silently
    # spend local CPU time or change hardware to fit an unregistered arm.
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Exactly two physically observed CUDA devices are required")
    devices = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name for name in devices):
        raise RuntimeError(f"Registered hardware is two T4 devices; observed {devices}")
    if args.gpu not in (0, 1):
        raise ValueError("GPU shard index must be0 or1")
    assignments = manifest.get("gpu_shards", {})
    if args.run_id not in assignments.get(str(args.gpu), []):
        raise RuntimeError("Run is not assigned to this registered GPU shard")
    torch.cuda.set_device(args.gpu)
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError("Registered initialization requires FP32 default dtype")
    torch.set_num_threads(1)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", args.gpu)
    dataset = CordCrops(args.archive, args.train_manifest, "train")
    if file_digest(args.archive) != manifest["real_world_source"]["sha256"]:
        raise RuntimeError("Whole source archive differs from registration")
    # Validate all original crop and target bytes before any optimizer step.
    for row in dataset.rows:
        dataset._bytes(row)
    planned_order = order_digest(dataset.rows, config.seed)
    if planned_order != arm["training_sample_order_sha256"]:
        raise ValueError("Training sample order differs from the frozen registration")
    if dataset.manifest_sha256 != arm["train_split_sha256"]:
        raise ValueError("Training split differs from registered source")
    model = CompactOCR(config).to(device=device, dtype=torch.float32)
    counts = model.count_receipt()
    if (counts["trainable_parameters"] != arm["trainable_parameters"] or
            counts["deployed_recognizer_parameters"] != arm["deployed_parameters"]):
        raise ValueError("Instantiated counts differ from reviewed registration")
    steps = EPOCHS * math.ceil(len(dataset) / BATCH_SIZE)
    expected_budget = {"steps": steps, "batch_size": BATCH_SIZE,
                       "examples_seen": EPOCHS * len(dataset),
                       "tokens_seen": EPOCHS * sum(len(r["text"].encode()) for r in dataset.rows)}
    for key, value in expected_budget.items():
        if arm["budget"][key] != value:
            raise ValueError(f"Worker budget differs from reviewed {key}")
    # These local bindings do not substitute for independent evidence or
    # source-review authorization. The canonical attestation currently binds
    # source/study/variant-seeds, not this entire code tree; the approved
    # launcher must also bind the reviewed commit. That integration is OPEN.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    (args.output / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999),
                                  weight_decay=0.01)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=False)
    step = examples = target_bytes = 0
    actual_order = hashlib.sha256()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    with (args.output / "training.jsonl").open("w") as log:
        for epoch in range(EPOCHS):
            model.train()
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=epoch_order(config.seed, epoch, len(dataset)),
                                collate_fn=collate_crops, num_workers=0, drop_last=False)
            for batch in loader:
                if time.perf_counter() - start > wall_limit:
                    (args.output / "incomplete.json").write_text(json.dumps({
                        "status": "STOPPED_WALL_CEILING_UNQUALIFIED", "actual_steps": step,
                        "automatic_resume_or_retry": False}, indent=2) + "\n")
                    raise RuntimeError("Registered wall ceiling reached; no automatic retry")
                if step < 100:
                    lr = 3e-4 * (step + 1) / 100
                else:
                    progress = (step - 100) / max(1, steps - 101)
                    lr = 3e-4 * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                log_probs, lengths = model(batch["images"].to(device), batch["widths"].to(device))
                # Regular CUDA CTC backward is nondeterministic in PyTorch2.9.
                # Keep the identical FP32 loss on CPU for every arm. The copy
                # remains in autograd; no logits or gradients are detached.
                loss = criterion(log_probs.to("cpu"), batch["targets"], lengths.cpu(), batch["target_lengths"])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite CTC loss; no silent zeroing or row dropping")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                examples += len(batch["rows"])
                target_bytes += int(batch["target_lengths"].sum())
                for row in batch["rows"]:
                    actual_order.update((row["sample_id"] + "\n").encode())
                log.write(json.dumps({"epoch": epoch + 1, "step": step, "loss": float(loss.detach()),
                                      "gradient_norm_before_clip": float(norm), "lr": lr,
                                      "examples_seen": examples, "target_bytes_seen": target_bytes}) + "\n")
            log.flush()
    torch.cuda.synchronize(device)
    checkpoint = args.output / "final.safetensors"
    temporary_checkpoint = checkpoint.with_suffix(".safetensors.partial")
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, str(temporary_checkpoint))
    temporary_checkpoint.replace(checkpoint)
    receipt = {"status": "FIT_COMPLETE_UNQUALIFIED_PENDING_FINAL_GATE", "run_id": args.run_id,
               "actual_steps": step, "actual_examples": examples, "actual_tokens": target_bytes,
               "actual_sample_order_sha256": actual_order.hexdigest(),
               "training_wall_seconds": time.perf_counter() - start,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               "observed_devices": devices, "active_gpu": args.gpu, "counts": counts,
               "training_flops": None, "flops_status": "EXTERNAL_PROFILER_RECEIPT_REQUIRED",
               "evaluation_performed": False, "optimizer_steps_executed": step}
    if actual_order.hexdigest() != planned_order:
        raise RuntimeError("Actual sample order differs from preregistration")
    (args.output / "fit_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    # No DEV/TEST reads or scientific result promotion here. An independent
    # evaluator and canonical final evidence gate own that boundary.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repository", "inventory", "manifest", "reward-evidence", "archive", "train-manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    existed_before = args.output.exists()
    try:
        run_arm(args)
    except BaseException as error:
        # Never overwrite a prior run or label a partial run complete. This is
        # a status marker, not a fabricated training/evaluation receipt.
        if not existed_before and args.output.is_dir():
            marker = args.output / "incomplete.json"
            if not marker.exists():
                marker.write_text(json.dumps({"status": "INCOMPLETE_UNQUALIFIED", "error_type": type(error).__name__,
                                              "automatic_resume_or_retry": False}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
