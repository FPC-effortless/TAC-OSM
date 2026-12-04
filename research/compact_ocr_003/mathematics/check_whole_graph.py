"""Actual-source whole-recognizer reference comparison; constructed pixels only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import torch
from torch.nn import functional as F

from whole_graph_reference import recognizer_reference, ctc_reference
import whole_graph_reference as reference


def error(a, b):
    a, b = a.detach(), b.detach()
    delta = (a - b).abs()
    return {"max_absolute": float(delta.max()),
            "l2_relative": float((a - b).norm() / b.norm().clamp_min(1e-30))}


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def state_digest(model):
    entries = [{"name": name, "dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": tensor_digest(value)} for name, value in model.state_dict().items()]
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("cog", "cog_unified", "tac", "bigru", "attention", "conv"))
    parser.add_argument("--size", choices=("tiny", "small"))
    parser.add_argument("--dtype", choices=("float32", "float64", "both"), default="both")
    parser.add_argument("--batchnorm-reference", choices=("source_cpu", "literal"), default="source_cpu")
    parser.add_argument("--disable-mkldnn", action="store_true",
                        help="Explicit convolution-backend diagnostic; does not alter the fixture or tolerances")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite evidence; select a new --output path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled = False
    if args.batchnorm_reference == "literal":
        reference.frozen_batch_norm = reference.literal_frozen_batch_norm
    sys.path.insert(0, str(args.source.resolve()))
    from compact_ocr_v2.inventory import candidate_configs
    from compact_ocr_v2.models import CompactOCRv2
    import transformers
    source_manifest = json.loads((args.source / "SOURCE_REVIEW_MANIFEST.json").read_text())
    entries = source_manifest.get("files", source_manifest.get("entries"))
    if entries is None:
        raise ValueError("Unrecognized source manifest")
    declared = {e["path"]: e for e in entries}
    for path in sorted((args.source / "compact_ocr_v2").rglob("*.py")):
        relative = "research/compact_ocr_002/" + str(path.relative_to(args.source))
        raw = path.read_bytes()
        expected = declared[relative]
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError("Pinned source mismatch: " + relative)
    from transformers.models.pp_lcnet_v4 import modeling_pp_lcnet_v4
    lcnet_digest = hashlib.sha256(Path(modeling_pp_lcnet_v4.__file__).read_bytes()).hexdigest()
    if lcnet_digest != "dae2a29e240035df885a6b8516f8b4078931920b92246634974571701acb2e02":
        raise ValueError("Pinned LCNet source differs from reviewed upstream: " + lcnet_digest)
    configs = [c for c in candidate_configs() if
               (args.family is None or c.family == args.family) and
               (args.size is None or c.size == args.size)]
    dtypes = [torch.float32, torch.float64] if args.dtype == "both" else [getattr(torch, args.dtype)]
    rows = []
    # Tolerances chosen before any run; FP64 assesses composition equivalence,
    # FP32 measures numerical variation from different legal accumulation order.
    tolerances = {"float64": {"atol": 1e-7, "rtol": 1e-5},
                  "float32": {"atol": 2e-4, "rtol": 2e-3}}
    started = time.monotonic()
    source_files = {}
    for path in sorted((args.source / "compact_ocr_v2").rglob("*.py")):
        source_files[str(path.relative_to(args.source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {"study": "COMPACT-OCR-003", "status": "RUNNING",
              "scope": "constructed-pixel actual-source image-to-CTC numerical and gradient equations",
              "source_commit": "0c52d9e5a968ef304a59f4fb4996a47e063771c6",
              "investigation_base_commit": "5ccb2e85875196415bb806a91a2f27fdb0733469",
              "source_sha256": source_files, "python": sys.version,
              "pinned_lcnet_source_sha256": lcnet_digest,
              "reference_sha256": hashlib.sha256(Path(__file__).with_name("whole_graph_reference.py").read_bytes()).hexdigest(),
              "normalization_reference_sha256": hashlib.sha256(Path(__file__).with_name("independent_batch_norm.py").read_bytes()).hexdigest(),
              "batchnorm_reference": args.batchnorm_reference,
              "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "torch": torch.__version__, "transformers": transformers.__version__,
              "torch_git_version": torch.version.git_version,
              "torch_build": torch.__config__.show(),
              "cpu_capability": torch.backends.cpu.get_cpu_capability(),
              "mkldnn_enabled": torch.backends.mkldnn.enabled,
              "dispatch_environment": {name: os.environ.get(name) for name in
                  ("ATEN_CPU_CAPABILITY", "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")},
              "platform": platform.platform(), "threads": 1,
              "tolerances_registered_before_execution": tolerances,
              "image_widths": [25, 37], "allocated_width": 41,
              "constructed_target_ids": [[2, 2], [3, 4]],
              "optimizer_steps": 0, "real_ocr_samples_scored": 0,
              "whole_model_lean_proof": "OPEN", "cuda_correspondence": "OPEN",
              "production_guard_equivalence": "OUT_OF_SCOPE",
              "shared_arithmetic_primitives": "PyTorch tensor operations, convolutions and elementary functions",
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def persist():
        report["elapsed_seconds"] = time.monotonic() - started
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for config in configs:
        for dtype in dtypes:
            dtype_name = str(dtype).split(".")[-1]
            row = {"config": config.to_dict(), "dtype": dtype_name, "status": "RUNNING"}
            rows.append(row)
            persist()
            try:
                model = CompactOCRv2(config, args.assets).to(dtype=dtype).train()
                g = torch.Generator().manual_seed(9350)
                x = (torch.rand(2, 3, 48, 41, generator=g, dtype=dtype) * 2 - 1)
                widths = torch.tensor([25, 37])
                x[0, :, :, 25:] = float("nan")
                x[1, :, :, 37:] = float("inf")
                x.requires_grad_()
                row["input_sha256"] = tensor_digest(x)
                row["model_state_sha256"] = state_digest(model)
                parameters = tuple(model.parameters())
                names = [name for name, _ in model.named_parameters()]
                y, lengths = model(x, widths)
                yr, lr = recognizer_reference(model, x, widths)
                assert torch.equal(lengths, lr)
                assert torch.isfinite(y).all() and torch.isfinite(yr).all()
                tol = tolerances[dtype_name]
                torch.testing.assert_close(y, yr, **tol)
                row["forward_error"] = error(y, yr)
                targets = [[2, 2], [3, 4]]
                actual_loss = F.ctc_loss(y, torch.tensor([2, 2, 3, 4]), lengths,
                                         torch.tensor([2, 2]), blank=0,
                                         reduction="mean", zero_infinity=False)
                reference_loss = ctc_reference(yr, lr, targets)
                torch.testing.assert_close(actual_loss, reference_loss, **tol)
                row["ctc_loss_absolute_error"] = float((actual_loss - reference_loss).abs().detach())
                ga = torch.autograd.grad(actual_loss, (x,) + parameters, allow_unused=True)
                gr = torch.autograd.grad(reference_loss, (x,) + parameters, allow_unused=True)
                assert all(a is not None and b is not None for a, b in zip(ga, gr, strict=True))
                largest = (0.0, "")
                max_tolerance_fraction = 0.0
                gradient_failures = []
                for name, a, b in zip(["input_pixels"] + names, ga, gr, strict=True):
                    assert torch.isfinite(a).all() and torch.isfinite(b).all(), name
                    try:
                        torch.testing.assert_close(a, b, **tol)
                    except AssertionError as exc:
                        gradient_failures.append({"tensor": name, "error": str(exc), **error(a, b)})
                    maximum = float((a - b).abs().max())
                    max_tolerance_fraction = max(max_tolerance_fraction,
                        float(((a - b).abs() / (tol["atol"] + tol["rtol"] * b.abs())).max()))
                    if maximum > largest[0]:
                        largest = (maximum, name)
                row["gradient_max_absolute_error"] = largest[0]
                row["gradient_max_error_tensor"] = largest[1]
                row["gradient_max_tolerance_fraction"] = max_tolerance_fraction
                row["gradient_tolerance_failures"] = gradient_failures
                row["parameter_gradient_tensors_compared"] = len(parameters)
                row["parameter_gradient_elements_compared"] = sum(p.numel() for p in parameters)
                row["zero_gradient_tensors"] = [n for n, a in zip(names, ga[1:], strict=True) if not a.count_nonzero()]
                row["padding_gradient_max"] = max(float(ga[0][0, :, :, 25:].abs().max()),
                                                    float(ga[0][1, :, :, 37:].abs().max()),
                                                    float(gr[0][0, :, :, 25:].abs().max()),
                                                    float(gr[0][1, :, :, 37:].abs().max()))
                assert row["padding_gradient_max"] == 0.0
                with torch.no_grad():
                    model.eval()
                    ye, le = model(x, widths)
                    yre, lre = recognizer_reference(model, x, widths)
                    assert torch.equal(le, lre)
                    torch.testing.assert_close(ye, yre, **tol)
                    row["eval_forward_error"] = error(ye, yre)
                row["status"] = "FAIL_NUMERICAL_TOLERANCE" if gradient_failures else "PASS_CONSTRUCTED_SOURCE_CORRESPONDENCE"
                del ga, gr, model, parameters, actual_loss, reference_loss, y, yr, ye, yre, x
            except Exception as exc:
                row["status"] = "FAIL"
                row["error"] = str(exc)
                report["status"] = "FAIL"
                persist()
                print(json.dumps({"family": config.family, "size": config.size, "track": config.track,
                                  "dtype": dtype_name, "status": row["status"], "error": str(exc)}), flush=True)
                continue
            persist()
            print(json.dumps({"family": config.family, "size": config.size, "track": config.track,
                              "dtype": dtype_name, "status": row["status"],
                              "forward_max": row["forward_error"]["max_absolute"],
                              "gradient_max": row["gradient_max_absolute_error"]}), flush=True)
    report["status"] = ("PASS_CONSTRUCTED_SOURCE_CORRESPONDENCE"
        if all(r["status"] == "PASS_CONSTRUCTED_SOURCE_CORRESPONDENCE" for r in rows)
        else "FAIL_NUMERICAL_TOLERANCE")
    persist()
    print(json.dumps({"status": report["status"], "cases": len(rows),
                      "seconds": report["elapsed_seconds"], "quality_claim": False}), flush=True)
    if report["status"] != "PASS_CONSTRUCTED_SOURCE_CORRESPONDENCE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
