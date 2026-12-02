"""Independent functional correspondence; synthetic CPU fixtures, zero fits."""
from __future__ import annotations

import ast
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from compact_ocr_v2.tac.math_reference import reference_forward  # noqa: E402
from compact_ocr_v2.tac.tac_visual_mixer import TacVisualConfig, TacVisualMixer  # noqa: E402

torch.set_num_threads(1)
torch.random.default_generator.manual_seed(1908)
checks, errors = [], {}


def compare(name, left, right):
    torch.testing.assert_close(left, right, atol=3e-10, rtol=3e-9)
    errors[name] = float((left - right).abs().max().detach()) if left.numel() else 0.0
    checks.append(name)


def states(name, left, right):
    assert left.clock == right.clock
    maximum = 0.0
    for layer, ref in zip(left.layers, right.layers, strict=True):
        for key, tensor in layer.tensors().items():
            torch.testing.assert_close(tensor, ref[key], atol=3e-10, rtol=3e-9)
            maximum = max(maximum, float((tensor - ref[key]).abs().max()) if tensor.numel() else 0.0)
    errors[name] = maximum
    checks.append(name)


base = TacVisualConfig(d_model=12, n_layers=2, n_heads=2, key_dim=4, value_dim=6,
                      write_rank=2, ffn_dim=20, window=4, chunk_size=3, direction="forward")
for label, config in (
    ("rotary_rope", base), ("no_rotary", replace(base, rotary=False)),
    ("no_local_rope", replace(base, local_rope=False)),
    ("one_token_window", replace(base, window=1)),
):
    model = TacVisualMixer(config).double()
    x = torch.randn(2, 9, config.d_model, dtype=torch.float64)
    with torch.no_grad():
        actual, state = model(x, owners=("A", "B"))
        expected, ref = reference_forward(model, x)
        compare(label + "_values", actual, expected)
        states(label + "_states", state, ref)
        a1, s1 = model(x[:, :4], owners=("A", "B"))
        a2, s2 = model(x[:, 4:], state=s1, owners=("A", "B"))
        b1, r1 = reference_forward(model, x[:, :4])
        b2, r2 = reference_forward(model, x[:, 4:], state=r1)
        compare(label + "_carried_values", torch.cat((a1, a2), 1), torch.cat((b1, b2), 1))
        states(label + "_carried_states", s2, r2)

for direction, fusion in (("forward", "mean"), ("bidirectional", "mean"),
                           ("bidirectional", "concat")):
    config = replace(base, direction=direction, fusion=fusion)
    model = TacVisualMixer(config).double()
    # Test a learned, asymmetric fusion, not just the symmetric initializer.
    if model.fusion is not None:
        with torch.no_grad():
            model.fusion.weight.normal_(0, 0.1)
    independent = copy.deepcopy(model)
    features = torch.randn(2, 7, config.d_model, dtype=torch.float64, requires_grad=True)
    reference_features = features.detach().clone().requires_grad_()
    lengths = torch.tensor([4, 7])
    output, _ = model(features, lengths=lengths)
    expected, _ = reference_forward(independent, reference_features, lengths=lengths)
    label = direction + "_" + fusion
    compare(label + "_padded_values", output, expected)
    probe = torch.randn_like(output)
    (output * probe).sum().backward()
    (expected * probe).sum().backward()
    compare(label + "_input_gradient", features.grad, reference_features.grad)
    maximum = 0.0
    for (name, parameter), (ref_name, ref_parameter) in zip(
            model.named_parameters(), independent.named_parameters(), strict=True):
        assert name == ref_name and parameter.grad is not None and ref_parameter.grad is not None
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, atol=3e-10, rtol=3e-9)
        assert torch.isfinite(parameter.grad).all()
        maximum = max(maximum, float((parameter.grad - ref_parameter.grad).abs().max()))
    errors[label + "_all_parameter_gradients"] = maximum
    checks.append(label + "_all_parameter_gradients")

# Reference independence is a code-level check, not institutional independence.
reference_path = ROOT / "math_reference.py"
tree = ast.parse(reference_path.read_text())
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        called = ast.unparse(node.func)
        assert called not in ("model", "block", "model.forward", "model._pass",
                               "model.start", "F.scaled_dot_product_attention")
        assert not any(name in called for name in ("associative_read", "rotary_scan",
                                                   "Block104", "reverse_valid_prefix"))
checks.append("independent_literal_reference_avoids_candidate_operator_calls")
report = {
    "status": "PASS_INDEPENDENT_FUNCTIONAL_REFERENCE_ON_SYNTHETIC_FIXTURES",
    "checks_passed": len(checks), "checks": checks, "maximum_absolute_errors": errors,
    "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    "device": "cpu", "dtype": "float64", "optimizer_steps": 0,
    "training_fits": 0, "ocr_evaluations": 0, "lean_compilation": "NOT_PERFORMED",
    "whole_recognizer_correspondence": "OPEN_FRONTEND_CTC_DATA_AND_OPTIMIZER_OUTSIDE_THIS_REFERENCE",
    "independence_scope": "separate mathematical implementation by the same engineering agent; not an independent signed evaluator",
}
(ROOT / "FUNCTIONAL_REFERENCE_CHECKS.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in ("status", "checks_passed", "optimizer_steps", "ocr_evaluations")}, indent=2))
