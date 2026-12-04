"""Paired CPU engineering measurements, using constructed pixels only.

The selected sidecar preserves original separate-direction computation.
All baselines are measured afresh. Each case runs in a new, one-thread process.
No dataset, optimizer, OCR score, provider credential or remote job is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "compact_ocr_002"
V2_COMMIT = "0c52d9e5a968ef304a59f4fb4996a47e063771c6"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    files = list((V2 / "compact_ocr_v2").rglob("*.py"))
    files += list((HERE / "runtime").glob("*.py")) + [Path(__file__).resolve()]
    return {str(p.relative_to(HERE.parent)): digest(p) for p in sorted(files)}


def state_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def summary(values):
    ordered = sorted(values)
    index = .95 * (len(ordered) - 1)
    lo = int(index); hi = min(lo + 1, len(ordered) - 1)
    return {"n": len(values), "p50_ms": statistics.median(values),
            "p95_ms": ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo),
            "minimum_ms": min(values), "maximum_ms": max(values)}


def worker(job):
    os.sched_setaffinity(0, {job["cpu"]})
    sys.path.insert(0, str(V2))
    import torch
    import transformers
    from compact_ocr_v2.models import CompactOCRv2, RecognizerConfig
    from runtime.recognizer import recognize_inference
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    if sources() != job["sources"]:
        raise RuntimeError("Source changed after protocol was frozen")
    model = CompactOCRv2(RecognizerConfig(**job["config"]), job["assets"]).float().eval()
    receipt = model.count_receipt()
    if receipt["deployed_recognizer_parameters"] != job["parameters"]:
        raise RuntimeError("Parameter inventory mismatch")
    state_before = state_digest(model)
    generator = torch.Generator().manual_seed(6812)
    images = torch.rand(1, 3, 48, job["width"], generator=generator).mul_(2).sub_(1)
    widths = torch.tensor([job["width"]], dtype=torch.long)
    paired = job["config"]["family"] in ("cog", "cog_unified")
    functions = {"reference": lambda: model(images, widths)}
    if paired:
        functions["optimized"] = lambda: recognize_inference(model, images, widths)
    records = {name: [] for name in functions}; blocks = []; parity = None
    with torch.inference_mode():
        reference, lengths = functions["reference"]()
        if not bool(torch.isfinite(reference).all()):
            raise RuntimeError("Nonfinite reference output")
        if paired:
            optimized, other_lengths = functions["optimized"]()
            parity = {"lengths_equal": torch.equal(lengths, other_lengths),
                      "bitwise_equal": torch.equal(reference, optimized),
                      "max_absolute_error": float((reference - optimized).abs().max()),
                      "argmax_equal": torch.equal(reference.argmax(-1), optimized.argmax(-1))}
            if not all(parity[k] for k in ("lengths_equal", "bitwise_equal", "argmax_equal")):
                raise RuntimeError("Safe backend failed complete-model exact output comparison: " + repr(parity))
            del optimized
        output_shape = list(reference.shape); valid_lengths = lengths.tolist()
        del reference
        for name, fn in functions.items():
            for _ in range(job["warmups"]):
                fn()
        for block in range(job["blocks"]):
            order = list(functions) if block % 2 == 0 else list(reversed(functions))
            result = {"block": block, "order": order, "measurements": {}}
            for name in order:
                elapsed = []
                for _ in range(job["repeats"]):
                    begin = time.perf_counter_ns(); value = functions[name]()
                    elapsed.append((time.perf_counter_ns() - begin) / 1e6)
                    del value
                records[name].extend(elapsed)
                result["measurements"][name] = {"raw_ms": elapsed, **summary(elapsed)}
            if paired:
                result["paired_speedup"] = (result["measurements"]["reference"]["p50_ms"] /
                                             result["measurements"]["optimized"]["p50_ms"])
            blocks.append(result)
    if state_digest(model) != state_before:
        raise RuntimeError("Inference mutated model parameters or buffers")
    if sources() != job["sources"]:
        raise RuntimeError("Source changed during profiling")
    cpu_model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), None)
    output = {"case": job["case"], "config": job["config"], "width": job["width"],
              "parameters": job["parameters"], "state_sha256_before_after": state_before,
              "input_tensor_sha256": hashlib.sha256(images.numpy().tobytes()).hexdigest(),
              "output_shape": output_shape, "valid_lengths": valid_lengths,
              "parity": parity, "measurements": {k: summary(v) for k, v in records.items()},
              "blocks": blocks, "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                          "transformers": transformers.__version__, "cpu_model": cpu_model,
                          "affinity": sorted(os.sched_getaffinity(0)), "intra_threads": torch.get_num_threads(),
                          "interop_threads": torch.get_num_interop_threads()},
              "optimizer_steps": 0, "real_ocr_quality_evaluations": 0}
    if paired:
        output["paired_speedup"] = output["measurements"]["reference"]["p50_ms"] / output["measurements"]["optimized"]["p50_ms"]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--assets", type=Path, default=V2 / "assets")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--families", nargs="+", default=["cog", "cog_unified", "tac", "bigru", "attention", "conv"])
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin)))); return
    if args.output is None:
        parser.error("--output is required")
    sys.path.insert(0, str(V2))
    from compact_ocr_v2.inventory import candidate_configs
    from compact_ocr_v2.models import structural_count, FAMILIES
    if not set(args.families).issubset(FAMILIES) or len(set(args.families)) != len(args.families):
        raise ValueError("Unknown or duplicate family")
    if args.output.exists() or args.output.with_suffix(".protocol.json").exists():
        raise FileExistsError("Do not overwrite a prior profiling attempt")
    cpu = sorted(os.sched_getaffinity(0))[-1]
    source_snapshot = sources()
    configs = [c for c in candidate_configs() if c.track == "byte_ctc" and c.family in args.families]
    jobs = [{"case": f"{c.size}/{c.family}/w{width}", "config": c.to_dict(), "width": width,
             "parameters": structural_count(c), "cpu": cpu, "assets": str(args.assets.resolve()),
             "sources": source_snapshot, "warmups": 4, "blocks": 4, "repeats": 8}
            for c in configs for width in (320, 1024)]
    protocol = {"study": "COMPACT-OCR-003", "scope": "CONSTRUCTED_PIXEL_CPU_ENGINEERING_ONLY",
                "created_at": datetime.now(timezone.utc).isoformat(), "source_parent_commit": V2_COMMIT,
                "jobs": jobs, "claims": {"quality": False, "trained_weights": False,
                "gpu_performance": False, "deployment_memory": False},
                "timing_excludes": ["loading", "preprocessing", "CTC text decode", "detection", "layout"],
                "default_backend": "separate_directions_route_reuse_compact_slots",
                "memory_scope": "whole process high water including load/runtime/both paths; not activation-only",
                "paired_order": "reference/optimized, optimized/reference, reference/optimized, optimized/reference",
                "shared_host_limit": "one host/session; block variation is descriptive, not cross-host confidence"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    results = {"protocol": protocol, "status": "IN_PROGRESS", "rows": [], "failures": []}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for job in jobs:
        try:
            child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"],
                                   input=json.dumps(job), text=True, capture_output=True, env=env, timeout=150)
            if child.returncode:
                raise RuntimeError(child.stderr[-6000:])
            results["rows"].append(json.loads(child.stdout))
            row = results["rows"][-1]
            print(json.dumps({"case": job["case"], "measurements": row["measurements"],
                              "paired_speedup": row.get("paired_speedup"), "parity": row["parity"]}), flush=True)
        except Exception as exc:
            results["failures"].append({"case": job["case"], "error": str(exc)})
            results["status"] = "FAILED_PRESERVED"
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            raise
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    results["status"] = "COMPLETE_ENGINEERING_ONLY"
    results["finished_at"] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
