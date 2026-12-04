"""Count and differentiate the complete proposed bias-free necks, no fitting."""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from compact_ocr_v2.tac import TacVisualConfig, TacVisualMixer  # noqa: E402
from compact_ocr_v2.tac.math_reference import reference_forward  # noqa: E402


class NeckFixture(nn.Module):
    """Only the stated neck, without the parent recognizer's stem/classifier."""
    def __init__(self, input_width, output_width, config):
        super().__init__()
        self.input_projection = nn.Linear(input_width, config.d_model, bias=False)
        self.mixer = TacVisualMixer(config)
        self.output_projection = nn.Linear(config.d_model, output_width, bias=False)

    def forward(self, x, lengths):
        hidden, state = self.mixer(self.input_projection(x), lengths=lengths)
        assert state is None
        return self.output_projection(hidden)


torch.set_num_threads(1)
torch.random.default_generator.manual_seed(1909)
proposals = [
    ("tiny_tac104_visual_neck", 160, 80, 39920,
     TacVisualConfig(d_model=48, n_layers=1, n_heads=2, key_dim=4, value_dim=6,
                     write_rank=1, ffn_dim=96, window=16, chunk_size=16,
                     direction="bidirectional", fusion="concat")),
    ("small_tac104_visual_neck", 384, 120, 327000,
     TacVisualConfig(d_model=64, n_layers=3, n_heads=4, key_dim=16, value_dim=16,
                     write_rank=1, ffn_dim=128, window=16, chunk_size=16,
                     direction="bidirectional", fusion="concat")),
]
rows = []
for name, input_width, output_width, budget, config in proposals:
    model = NeckFixture(input_width, output_width, config)
    count = sum(p.numel() for p in model.parameters())
    groups = {name: sum(p.numel() for p in submodule.parameters())
              for name, submodule in model.named_children()}
    assert count == sum(groups.values()) and count <= budget
    assert config.d_model % config.n_heads == 0
    assert config.key_dim % 2 == 0 and config.value_dim % 2 == 0
    assert 2 * config.d_model <= config.ffn_dim <= 4 * config.d_model
    features = torch.randn(2, 33, input_width, requires_grad=True)
    output = model(features, torch.tensor([23, 33]))
    assert output.shape == (2, 33, output_width) and not output[0, 23:].any()
    (output * torch.randn_like(output)).sum().backward()
    assert torch.isfinite(features.grad).all() and not features.grad[0, 23:].any()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    # Exact intended narrow widths, memory sizes and depths get independent
    # functional correspondence, not just a count or a reduced toy geometry.
    source_neck = copy.deepcopy(model).double()
    reference_neck = copy.deepcopy(model).double()
    source_neck.zero_grad(set_to_none=True)
    reference_neck.zero_grad(set_to_none=True)
    sx = torch.randn(2, 19, input_width, dtype=torch.float64, requires_grad=True)
    rx = sx.detach().clone().requires_grad_()
    lengths = torch.tensor([13, 19])
    actual = source_neck(sx, lengths)
    expected_hidden, _ = reference_forward(reference_neck.mixer,
        F.linear(rx, reference_neck.input_projection.weight), lengths=lengths)
    expected = F.linear(expected_hidden, reference_neck.output_projection.weight)
    torch.testing.assert_close(actual, expected, atol=3e-10, rtol=3e-9)
    reference_errors = {"values": float((actual - expected).abs().max().detach())}
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    torch.testing.assert_close(sx.grad, rx.grad, atol=3e-10, rtol=3e-9)
    reference_errors["input_gradient"] = float((sx.grad - rx.grad).abs().max())
    maximum = 0.0
    for (key, parameter), (ref_key, ref_parameter) in zip(
            source_neck.named_parameters(), reference_neck.named_parameters(), strict=True):
        assert key == ref_key and parameter.grad is not None and ref_parameter.grad is not None
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, atol=3e-10, rtol=3e-9)
        maximum = max(maximum, float((parameter.grad - ref_parameter.grad).abs().max()))
    reference_errors["all_parameter_gradients"] = maximum
    causal = TacVisualMixer(replace(config, direction="forward", fusion="mean")).double()
    causal.blocks.load_state_dict(source_neck.mixer.blocks.state_dict())
    causal.output_norm.load_state_dict(source_neck.mixer.output_norm.state_dict())
    with torch.no_grad():
        x = F.linear(sx.detach(), source_neck.input_projection.weight)
        a1, s1 = causal(x[:, :9], owners=("narrow-A", "narrow-B"))
        a2, s2 = causal(x[:, 9:], owners=("narrow-A", "narrow-B"), state=s1)
        b1, r1 = reference_forward(causal, x[:, :9])
        b2, r2 = reference_forward(causal, x[:, 9:], state=r1)
        av, bv = torch.cat((a1, a2), 1), torch.cat((b1, b2), 1)
        torch.testing.assert_close(av, bv, atol=3e-10, rtol=3e-9)
        reference_errors["causal_carried_values"] = float((av - bv).abs().max())
        maximum = 0.0
        for layer, reference in zip(s2.layers, r2.layers, strict=True):
            for key, tensor in layer.tensors().items():
                torch.testing.assert_close(tensor, reference[key], atol=3e-10, rtol=3e-9)
                maximum = max(maximum, float((tensor - reference[key]).abs().max()) if tensor.numel() else 0)
        reference_errors["causal_carried_states"] = maximum
    rows.append({
        "name": name, "scope": "replacement_neck_only_stem_and_original_classifier_excluded",
        "input_projection": {"in_features": input_width, "out_features": config.d_model,
                             "bias": False, "parameters": groups["input_projection"]},
        "mixer_config": asdict(config), "mixer_counts": model.mixer.counts(),
        "output_projection": {"in_features": config.d_model, "out_features": output_width,
                              "bias": False, "parameters": groups["output_projection"]},
        "neck_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "neck_deployed_parameters": count, "neck_budget_parameters": budget,
        "under_budget_parameters": budget - count,
        "under_budget_fraction": (budget - count) / budget,
        "ffn_width_ratio": config.ffn_dim / config.d_model,
        "shared_stack_passes": 2,
        "forward_state_maximum_bytes_fp32_batch1": model.mixer.maximum_state_nbytes(),
        "bidirectional_reusable_state": None,
        "synthetic_shape_and_backward": "PASS_NO_OPTIMIZER",
        "independent_literal_reference": "PASS_VALUES_CARRY_AND_ALL_INPUT_PARAMETER_GRADIENTS",
        "reference_maximum_absolute_errors_fp64": reference_errors,
    })

optional = []
for (name, input_width, output_width, budget, config), alternate_ff in zip(proposals, (101, 134), strict=True):
    alternate = replace(config, ffn_dim=alternate_ff)
    model = NeckFixture(input_width, output_width, alternate)
    count = sum(p.numel() for p in model.parameters())
    optional.append({"name": name + "_near_budget_count_option", "primary": False,
                     "mixer_config": asdict(alternate), "neck_deployed_parameters": count,
                     "scope": "count_only_option_not_selected_primary_no_quality_or_speed_claim"})

grid = []
for width in (48, 64):
    for depth in (1, 2, 3):
        config = TacVisualConfig.scaled(width, depth)
        model = TacVisualMixer(config)
        grid.append({"config": asdict(config), "mixer_parameters": model.counts()["deployed"],
                     "with_tiny_160_to_width_to_80_bridges": model.counts()["deployed"] + 240 * width,
                     "with_small_384_to_width_to_120_bridges": model.counts()["deployed"] + 504 * width})

report = {
    "status": "PASS_INSTANTIATED_COMPLETE_NECK_COUNTS_AND_SYNTHETIC_BACKWARD",
    "proposals": rows, "optional_near_budget_count_options": optional,
    "ordinary_2D_ffn_default_grid": grid,
    "optimizer_steps": 0, "training_fits": 0, "ocr_evaluations": 0,
    "whole_recognizer_counts": "PARENT_MUST_ADD_STEM_ORIGINAL_CLASSIFIER_AND_ANY_BYPASS_PARAMETERS",
    "note": "Every reported neck includes both bias-free bridge projections and learned 2D-to-D fusion; no head biases or auxiliary heads added.",
}
(ROOT / "NARROW_NECK_CONFIGS.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"status": report["status"], "necks": [
    {"name": row["name"], "parameters": row["neck_deployed_parameters"],
     "budget": row["neck_budget_parameters"], "mixer_parameters": row["mixer_counts"]["deployed"]}
    for row in rows], "optimizer_steps": 0}, indent=2))
