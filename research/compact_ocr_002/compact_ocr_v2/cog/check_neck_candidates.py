"""Synthetic cardinality/neck checks, without fitting or OCR scoring."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compact_ocr_v2.cog import (
    CogNeckConfig, ProjectedCogNeck, ScaledCogConfig, ScaledCogVisualMixer,
    small_neck_config, state_bytes, tiny_neck_config,
)


def difference(x, y):
    return float((x.detach() - y.detach()).abs().max())


def assert_close(x, y):
    torch.testing.assert_close(x, y, atol=3e-5, rtol=3e-5)
    return difference(x, y)


def gradient_receipt(parameter):
    gradient = parameter.grad
    return {"shape": list(parameter.shape), "gradient_present": gradient is not None,
            "gradient_finite": gradient is not None and bool(torch.isfinite(gradient).all()),
            "gradient_l2": None if gradient is None else float(gradient.norm()),
            "gradient_nonzero_fraction": None if gradient is None else float(gradient.ne(0).float().mean())}


def payload_checks():
    records = []
    cases = [(d, v, v) for d in (32, 48, 64) for v in (8, 16, 32)]
    cases += [(64, 16, 8), (64, 16, 32)]
    for index, (width, payload, categories) in enumerate(cases):
        torch.manual_seed(701 + index)
        config = ScaledCogConfig(width=width, layers=2, ff_ratio=3,
                                 background_key_dim=max(8, width // 4),
                                 payload_dim=payload, payload_categories=categories)
        model = ScaledCogVisualMixer(config).train()
        features = torch.randn(3, 37, width, requires_grad=True)
        hidden, state = model(features)
        (hidden * torch.randn_like(hidden)).mean().backward()
        assert torch.isfinite(hidden).all() and torch.isfinite(features.grad).all()
        zero_tensors = []
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            if not parameter.grad.ne(0).any():
                zero_tensors.append(name)
        payload_gradients = {"local.valhead.weight": gradient_receipt(model.local.valhead.weight)}
        for layer, mapping in enumerate(model.payload_map):
            payload_gradients[f"payload_map.{layer}.weight"] = gradient_receipt(mapping.weight)
        assert all(row["gradient_l2"] > 0 for row in payload_gradients.values())
        routes = model.routing_summary(features.detach())
        with torch.inference_mode():
            model.eval()
            full, carry = model(features.detach())
            first, streamed = model(features.detach()[:, :9])
            last, streamed = model(features.detach()[:, 9:], state=streamed)
            chunk_error = assert_close(full, torch.cat((first, last), 1))
            assert state_bytes(carry) == state_bytes(carry, backing_storage=True)
        records.append({"width": width, "payload_dim": payload, "payload_categories": categories,
                        "parameters": model.count_receipt()["parameters"],
                        "payload_gradient_diagnostics": payload_gradients,
                        "all_parameter_tensor_gradients_present_finite": True,
                        "zero_gradient_tensors_on_probe": zero_tensors,
                        "routing_summary": routes, "chunk_max_error": chunk_error,
                        "state_logical_bytes_batch3": state_bytes(carry),
                        "state_backing_bytes_batch3": state_bytes(carry, backing_storage=True),
                        "optimizer_steps": 0})
    return records


def neck_checks():
    records = []
    for index, (name, cfg, budget) in enumerate((
        ("tiny", tiny_neck_config(), 39920), ("small", small_neck_config(), 327000)
    )):
        torch.manual_seed(811 + index)
        model = ProjectedCogNeck(cfg).eval()
        features = torch.randn(3, 23, cfg.input_width)
        lengths = torch.tensor([23, 13, 4])
        features[1, 13:] = float("nan")
        features[2, 4:] = float("inf")
        with torch.inference_mode():
            output, state = model(features, lengths)
            assert state is None and torch.isfinite(output).all()
            errors = []
            for row, length in enumerate(lengths.tolist()):
                alone, _ = model(features[row:row + 1, :length])
                errors.append(assert_close(output[row:row + 1, :length], alone))
                assert output[row, length:].eq(0).all()
        model.train().zero_grad(set_to_none=True)
        features.requires_grad_()
        output, _ = model(features, lengths)
        (output * torch.randn_like(output)).mean().backward()
        assert torch.isfinite(output).all() and torch.isfinite(features.grad).all()
        gradient_checks = {parameter_name: gradient_receipt(parameter) for parameter_name, parameter in model.named_parameters()}
        assert all(g["gradient_finite"] for g in gradient_checks.values())
        assert features.grad[1, 13:].eq(0).all() and features.grad[2, 4:].eq(0).all()
        count = model.count_receipt()
        assert count["parameters"] <= budget
        records.append({"name": name, "budget": budget, "headroom": budget - count["parameters"],
                        "count": count, "padded_vs_single_max_error": max(errors),
                        "nan_inf_padding_forward_and_backward_isolated": True,
                        "all_parameter_tensor_gradients_present_finite": True,
                        "zero_gradient_tensors_on_probe": [n for n, g in gradient_checks.items() if g["gradient_l2"] == 0],
                        "input_projection_gradient": gradient_checks["input_projection.weight"],
                        "output_projection_gradient": gradient_checks["output_projection.weight"],
                        "optimizer_steps": 0})
    return records


def count_table():
    rows = []
    architectures = ((32, 1, 2), (32, 2, 2), (32, 2, 3), (32, 2, 4),
                     (48, 1, 2), (48, 2, 2), (64, 1, 2), (64, 2, 2),
                     (64, 4, 3), (64, 4, 4), (80, 3, 3), (80, 4, 2),
                     (96, 2, 2), (96, 2, 3), (128, 1, 2))
    for width, layers, ratio in architectures:
        payload = 8 if width <= 64 else 16
        config = ScaledCogConfig(width=width, layers=layers, ff_ratio=ratio,
                                 background_key_dim=max(8, width // 4),
                                 payload_dim=payload, payload_categories=payload,
                                 direction="bidirectional")
        for name, inputs, outputs, budget in (("tiny", 160, 80, 39920), ("small", 384, 120, 327000)):
            neck = ProjectedCogNeck(CogNeckConfig(inputs, outputs, config))
            receipt = neck.count_receipt()
            rows.append({"scope": name, "budget": budget, "width": width, "layers": layers,
                         "ff_ratio": ratio, "key_dim": config.background_key_dim,
                         "payload_dim": payload, "payload_categories": payload,
                         "mixer_parameters": receipt["mixer_parameters"],
                         "bridge_parameters": receipt["bridge_parameters"],
                         "total_parameters": receipt["parameters"],
                         "headroom": budget - receipt["parameters"],
                         "within_budget": receipt["parameters"] <= budget,
                         "bridge_bias": False, "bias_enabled_extra_parameters": width + outputs,
                         "core_passes": 2, "full_classifier_parameters_included": False})
    return rows


def main():
    torch.set_num_threads(1)
    result = {"status": "PASS", "scope": "synthetic source-derived neck/payload checks; no fitting or OCR scoring",
              "python": platform.python_version(), "torch": torch.__version__, "device": "cpu",
              "payload_checks": payload_checks(), "neck_checks": neck_checks(), "count_table": count_table()}
    folder = Path(__file__).resolve().parent
    files = ("scaled_cog.py", "neck_candidates.py", "check_neck_candidates.py", "__init__.py")
    result["artifact_sha256"] = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files}
    target = folder / "neck_checks.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "receipt": str(target),
                      "payload_cases": len(result["payload_checks"]),
                      "necks": [{"name": row["name"], "parameters": row["count"]["parameters"],
                                 "headroom": row["headroom"], "pad_max_error": row["padded_vs_single_max_error"]}
                                for row in result["neck_checks"]]}, indent=2))


if __name__ == "__main__":
    main()
