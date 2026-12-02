"""Isolated CPU forward profile of actual OCR research configs and native controls.

Only constructed normalized pixels are used. This measures eager PyTorch
recognizer forwards, not OCR accuracy, preprocessing, text decoding, page OCR,
startup, training throughput, or an optimized ONNX/Paddle deployment.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
import traceback


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def optional_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def host_receipt() -> dict:
    cpuinfo = optional_text("/proc/cpuinfo") or ""
    cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                      if line.startswith("model name")), None)
    return {
        "system": platform.system(), "kernel": platform.release(),
        "machine": platform.machine(), "python": platform.python_version(),
        "cpu_model": cpu_model, "logical_cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cgroup_cpu_max": optional_text("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max": optional_text("/sys/fs/cgroup/memory.max"),
        "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }


def quantile_linear(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def source_manifest(source_dir: Path) -> dict[str, str]:
    # Forward dependencies plus the configuration generator; unrelated packaging
    # checks, probe utilities, data loaders and documentation are out of scope.
    relative_paths = (
        "compact_ocr_v2/__init__.py", "compact_ocr_v2/models.py",
        "compact_ocr_v2/controls.py", "compact_ocr_v2/frontend.py",
        "compact_ocr_v2/inventory.py", "compact_ocr_v2/cog/__init__.py",
        "compact_ocr_v2/cog/scaled_cog.py", "compact_ocr_v2/cog/upstream/repair009_model.py",
        "compact_ocr_v2/tac/__init__.py", "compact_ocr_v2/tac/tac_visual_mixer.py",
        "compact_ocr_v2/tac/upstream/langcache104/model.py",
        "compact_ocr_v2/tac/upstream/langcache104/kernels.py",
    )
    return {relative: sha256(source_dir / relative) for relative in relative_paths}


def run_worker(job: dict) -> dict:
    # Environment limits are also set before this subprocess starts.
    if hasattr(os, "sched_setaffinity") and job.get("pin_cpu") is not None:
        os.sched_setaffinity(0, {job["pin_cpu"]})
    source_dir = Path(job["source_dir"])
    sys.path.insert(0, str(source_dir))
    import torch
    import transformers
    from safetensors import safe_open
    from torch.utils.flop_counter import FlopCounterMode
    from transformers.models.pp_ocrv6_tiny_rec.configuration_pp_ocrv6_tiny_rec import PPOCRV6TinyRecConfig
    from transformers.models.pp_ocrv6_tiny_rec.modeling_pp_ocrv6_tiny_rec import PPOCRV6TinyRecForTextRecognition
    from transformers.models.pp_ocrv6_small_rec.configuration_pp_ocrv6_small_rec import PPOCRV6SmallRecConfig
    from transformers.models.pp_ocrv6_small_rec.modeling_pp_ocrv6_small_rec import PPOCRV6SmallRecForTextRecognition
    from compact_ocr_v2.models import CompactOCRv2, RecognizerConfig
    from compact_ocr_v2.frontend import CHECKPOINTS

    torch.set_num_threads(job["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(job["pixel_seed"])
    assets = Path(job["assets_dir"])
    gc.collect()
    baseline = {
        "runtime_imported_current_rss_bytes": current_rss_bytes(),
        "runtime_imported_peak_rss_bytes": peak_rss_bytes(),
    }
    source_before = source_manifest(source_dir)
    if source_before != job["source_manifest"]:
        raise RuntimeError("Research source changed after profile jobs were registered")
    if job["kind"] == "research":
        config = RecognizerConfig(**job["config"])
        model = CompactOCRv2(config, assets, load_pretrained=True).cpu().float().eval()
        model_receipt = model.count_receipt()
        if model_receipt["deployed_recognizer_parameters"] != job["expected_parameters"]:
            raise RuntimeError("Actual parameter count differs from registered inventory")
        geometry = model.frontend.engineering_receipt()
        output_semantics = "log probabilities from log_softmax; returned [T,B,classes] plus lengths"
        native_load_receipt = None
    else:
        size = job["size"]
        meta = CHECKPOINTS[size]
        config_path, checkpoint_path = assets / f"{size}_config.json", assets / f"{size}_model.safetensors"
        if sha256(config_path) != meta["config_sha256"] or sha256(checkpoint_path) != meta["weight_sha256"]:
            raise RuntimeError("Native checkpoint/config does not match pinned official digest")
        config_cls, model_cls = {
            "tiny": (PPOCRV6TinyRecConfig, PPOCRV6TinyRecForTextRecognition),
            "small": (PPOCRV6SmallRecConfig, PPOCRV6SmallRecForTextRecognition),
        }[size]
        config = config_cls.from_dict(json.loads(config_path.read_text()))
        model = model_cls(config).cpu().float()
        with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
            state = {key: f.get_tensor(key) for key in f.keys()}
        expected = model.state_dict()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        if unexpected or any(not key.endswith(".num_batches_tracked") for key in missing):
            raise RuntimeError(f"Native strict state mismatch: missing={missing}, unexpected={unexpected}")
        for key in missing:
            state[key] = torch.zeros_like(expected[key])
        model.load_state_dict(state, strict=True)
        del state, expected
        model.eval()
        native_load_receipt = {
            "strict_state_load": True,
            "only_missing_tracking_buffers_filled_with_zero": missing,
            "repo_id": meta["repo_id"], "revision": meta["revision"],
            "weight_sha256_verified": meta["weight_sha256"],
            "attention_implementation": getattr(config, "_attn_implementation", None),
        }
        model_receipt = {
            "deployed_recognizer_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameter_bytes_fp32": sum(p.numel() * p.element_size() for p in model.parameters()),
            "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers()),
            "training_status": "UNCHANGED_OFFICIAL_PRETRAINED_RECOGNIZER",
            "detector_included": False, "new_optimizer_steps": 0,
        }
        expected_counts = {"tiny": 1106702, "small": 5275238}
        if model_receipt["deployed_recognizer_parameters"] != expected_counts[size]:
            raise RuntimeError("Native full recognition parameter count changed")
        geometry = {
            "input_height": 48, "vertical_pool": 3, "horizontal_pool": 2,
            "publisher_pooling_preserved": True,
            "head": "unchanged native guide+CTC" if size == "tiny" else "unchanged native LightSVTR+CTC",
        }
        output_semantics = "probabilities from native softmax; returned [B,T,classes]"

    gc.collect()
    memory_after_load = {
        "model_loaded_current_rss_bytes": current_rss_bytes(),
        "model_loaded_peak_rss_bytes": peak_rss_bytes(),
    }
    width = job["pixel_width"]
    generator = torch.Generator(device="cpu").manual_seed(job["pixel_seed"])
    images = torch.rand(1, 3, 48, width, generator=generator, dtype=torch.float32).mul_(2).sub_(1)
    widths = torch.tensor([width], dtype=torch.long)

    def forward():
        return model(images, widths) if job["kind"] == "research" else model(images)

    before_timing_host = host_receipt()
    elapsed_ms = []
    with torch.inference_mode():
        for _ in range(job["warmups"]):
            warm = forward()
            del warm
        for _ in range(job["repeats"]):
            start = time.perf_counter_ns()
            result = forward()
            elapsed_ms.append((time.perf_counter_ns() - start) / 1_000_000)
            del result
        # A separate untimed forward captures output metadata. Its allocation
        # behavior matches the timed calls and is included in the memory label.
        result = forward()
        output = result[0] if job["kind"] == "research" else result.last_hidden_state
        valid_lengths = result[1].tolist() if job["kind"] == "research" else [output.shape[1]]
        output_shape = list(output.shape)
        memory_after_forward = {
            "after_warm_timed_and_metadata_forward_current_rss_bytes": current_rss_bytes(),
            "process_peak_through_load_and_forward_bytes": peak_rss_bytes(),
        }
        output_finite = bool(torch.isfinite(output).all())
        if not output_finite:
            raise RuntimeError("Constructed-input forward produced nonfinite output")
        del result, output
    after_timing_host = host_receipt()

    class CoverageFlopCounter(FlopCounterMode):
        def __init__(self):
            super().__init__(display=False)
            self.terminal_calls = Counter()
            self.registered_calls = Counter()
            self.unregistered_calls = Counter()

        def _count_flops(self, packet, out, args, kwargs):
            name = str(packet)
            self.terminal_calls[name] += 1
            (self.registered_calls if packet in self.flop_registry else self.unregistered_calls)[name] += 1
            return super()._count_flops(packet, out, args, kwargs)

    flop_profile = {
        "status": "NOT_RUN", "scope": "forward only; inference/eval graph",
        "completeness": "PARTIAL; unregistered arithmetic/normalization/softmax and other operators are not priced",
        "operator_call_fraction_is_not_flop_coverage": True,
        "used_for_compute_parity_claim": False,
        "training_or_backward_cost_measured": False,
        "timing_and_reported_peak_rss_exclude_flop_instrumentation": True,
    }
    try:
        with torch.inference_mode(), CoverageFlopCounter() as counter:
            counted_result = forward()
        del counted_result
        flop_profile.update({
            "status": "PARTIAL_COUNT_SUCCEEDED",
            "pytorch_counted_flops": counter.get_total_flops(),
            "counted_flops_by_operator": {str(k): v for k, v in counter.get_flop_counts().get("Global", {}).items()},
            "terminal_operator_call_counts": dict(counter.terminal_calls),
            "registered_operator_call_counts": dict(counter.registered_calls),
            "unregistered_operator_call_counts": dict(counter.unregistered_calls),
            "unregistered_operator_kinds": len(counter.unregistered_calls),
        })
    except Exception as exc:
        flop_profile.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})

    if source_manifest(source_dir) != source_before:
        raise RuntimeError("Research source changed during worker measurement")
    return {
        "job_id": job["job_id"], "model_id": job["model_id"], "kind": job["kind"],
        "size": job["size"], "track": job.get("track", "publisher_alphabet"),
        "family": job.get("family", "native_ppocrv6"), "config": job.get("config"),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu", "dtype": "float32", "batch_size": 1,
        "pixel_input_shape": [1, 3, 48, width], "pixel_seed": job["pixel_seed"],
        "input_scope": "constructed uniform[-1,1] already-normalized BGR pixels; no OCR samples",
        "output_shape": output_shape, "observed_valid_lengths": valid_lengths,
        "output_semantics": output_semantics, "output_finite": output_finite,
        "geometry": geometry, "model_receipt": model_receipt, "native_load": native_load_receipt,
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                    "mkldnn_enabled": torch.backends.mkldnn.enabled, "torch_compile": False,
                    "execution": "eager; model.eval(); torch.inference_mode()"},
        "host_before_timing": before_timing_host, "host_after_timing": after_timing_host,
        "timing": {"scope": "model forward only; includes native softmax or research log_softmax and Python API overhead",
                   "excluded": ["load/startup", "image decoding", "resizing/normalization", "CTC text decoding", "detection", "layout", "page processing", "FLOP instrumentation"],
                   "warmups": job["warmups"], "repeats": job["repeats"],
                   "samples_ms": elapsed_ms, "p50_ms": quantile_linear(elapsed_ms, .5),
                   "p95_ms": quantile_linear(elapsed_ms, .95), "percentile_method": "linear interpolation of sorted samples",
                   "mean_ms": statistics.mean(elapsed_ms), "stdev_ms": statistics.stdev(elapsed_ms),
                   "min_ms": min(elapsed_ms), "max_ms": max(elapsed_ms)},
        "memory": {**baseline, **memory_after_load, **memory_after_forward,
                   "method": "Linux /proc/self/status VmRSS and resource.ru_maxrss; independent process per model/width",
                   "scope": "whole Python process including runtime, model loading, allocator/cache, weights, buffers and forward workspaces",
                   "activation_memory_estimate": False,
                   "peak_rss_includes_loading_high_water_mark": True},
        "forward_flops": flop_profile,
        "source_manifest": source_before,
        "no_quality_claim": True, "new_optimizer_steps": 0,
    }


def orchestrate(args) -> int:
    source_dir, assets_dir, output = args.source_dir.resolve(), args.assets_dir.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs_dir, rows_dir = output / "jobs", output / "rows"
    jobs_dir.mkdir(exist_ok=True)
    rows_dir.mkdir(exist_ok=True)
    inventory = json.loads(args.config_file.read_text())
    if len(inventory["rows"]) != 24:
        raise ValueError("Expected the registered 24 actual research configurations")
    sources = source_manifest(source_dir)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    cpu = args.cpu if args.cpu is not None else (affinity[0] if affinity else None)
    jobs = []
    models = []
    for row in inventory["rows"]:
        config = row["config"]
        if config["horizontal_pool"] != 1:
            raise ValueError("New study arms must explicitly use pool1")
        model_id = "__".join((config["track"], config["size"], config["family"]))
        models.append({"model_id": model_id, "kind": "research", "config": config,
                       "expected_parameters": row["deployed_recognizer_parameters"],
                       "size": config["size"], "track": config["track"], "family": config["family"]})
    for size in ("tiny", "small"):
        models.append({"model_id": f"native__{size}", "kind": "native", "size": size})
    for model in models:
        if args.only and model["model_id"] not in args.only:
            continue
        for width in args.widths:
            jobs.append({**model, "job_id": f"{model['model_id']}__w{width}",
                         "source_dir": str(source_dir), "assets_dir": str(assets_dir),
                         "source_manifest": sources, "pixel_width": width,
                         "threads": args.threads, "warmups": args.warmups, "repeats": args.repeats,
                         "pin_cpu": cpu, "pixel_seed": 20261202})
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
                        "OPENBLAS_NUM_THREADS": str(args.threads), "NUMEXPR_NUM_THREADS": str(args.threads),
                        "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "TOKENIZERS_PARALLELISM": "false"})
    started = datetime.now(timezone.utc).isoformat()
    rows, errors = [], []
    for index, job in enumerate(jobs, 1):
        job_path, row_path = jobs_dir / f"{job['job_id']}.json", rows_dir / f"{job['job_id']}.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")
        if args.resume and row_path.exists():
            row = json.loads(row_path.read_text())
            if row.get("source_manifest") != sources or row.get("timing", {}).get("repeats") != args.repeats:
                raise ValueError(f"Cannot resume incompatible row {row_path}")
        else:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(job_path)],
                                       env=environment, capture_output=True, text=True, timeout=args.worker_timeout)
            if completed.returncode:
                error = {"job_id": job["job_id"], "returncode": completed.returncode,
                         "stdout": completed.stdout, "stderr": completed.stderr}
                errors.append(error)
                (output / f"ERROR_{job['job_id']}.json").write_text(json.dumps(error, indent=2) + "\n")
                print(json.dumps({"progress": [index, len(jobs)], "job": job["job_id"], "status": "FAILED"}), flush=True)
                continue
            row = json.loads(completed.stdout)
            row_path.write_text(json.dumps(row, indent=2) + "\n")
            if completed.stderr:
                (rows_dir / f"{job['job_id']}.stderr.txt").write_text(completed.stderr)
        rows.append(row)
        print(json.dumps({"progress": [index, len(jobs)], "job": job["job_id"],
                          "p50_ms": row["timing"]["p50_ms"], "p95_ms": row["timing"]["p95_ms"],
                          "peak_rss_mib": row["memory"]["process_peak_through_load_and_forward_bytes"] / 2**20,
                          "flops_status": row["forward_flops"]["status"]}), flush=True)
    final_sources = source_manifest(source_dir)
    payload = {
        "study": "COMPACT-OCR-002", "profile": "CPU_ENGINEERING_CONSTRUCTED_PIXELS",
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_jobs": len(jobs), "completed_jobs": len(rows), "errors": errors,
        "source_stable": sources == final_sources, "source_manifest": sources,
        "source_snapshot": json.loads((source_dir / "SNAPSHOT_MANIFEST.json").read_text())
                           if (source_dir / "SNAPSHOT_MANIFEST.json").exists() else None,
        "config_inventory_sha256": sha256(args.config_file),
        "harness_sha256": sha256(Path(__file__)), "harness": Path(__file__).name,
        "settings": {"widths": args.widths, "threads": args.threads, "pin_cpu": cpu,
                     "warmups": args.warmups, "repeats": args.repeats, "precision": "FP32", "batch_size": 1},
        "interpretation": [
            "Random constructed normalized pixels only; all new necks remain untrained.",
            "Native controls retain their complete official head and pool2 geometry; research arms use pool1 and twice as many time steps at widths320/1024.",
            "Native softmax probabilities and research log_softmax probabilities are each included in their forward timing.",
            "These are eager PyTorch measurements on this shared host, not the publisher's optimized ONNX/Paddle CPU results.",
            "Whole-process peak RSS includes Python/runtime/model-load high-water memory; it is not activation memory.",
            "FLOP counts are partial operator-registry observations, with unsupported terminal operators reported. No compute-parity claim is supported.",
            "No image preprocessing, text decoding, startup timing, full-page throughput, quality score, optimizer step, or training benchmark is included.",
        ],
        "rows": rows,
    }
    (output / "CPU_ENGINEERING_PROFILE.json").write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if len(rows) == len(jobs) and not errors and sources == final_sources else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--config-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", default=[320, 1024])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--worker-timeout", type=int, default=300)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_worker(json.loads(args.worker.read_text()))))
        return 0
    if not all((args.source_dir, args.assets_dir, args.config_file, args.output_dir)):
        parser.error("source-dir, assets-dir, config-file, and output-dir are required")
    if args.threads != 1 or args.warmups < 3 or args.repeats < 25:
        parser.error("This profile requires one thread, at least3 warmups, and at least25 measured forwards")
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
