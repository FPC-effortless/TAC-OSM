"""Locate one observed FP32 correspondence failure; does not waive that gate."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
import whole_graph_reference as reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite evidence; select a new --output path")
    sys.path.insert(0, str(args.source.resolve()))
    from compact_ocr_v2.inventory import candidate_configs
    from compact_ocr_v2.models import CompactOCRv2
    torch.set_num_threads(1)
    config = next(c for c in candidate_configs() if c.size == "tiny" and
                  c.family == "cog_unified" and c.track == "publisher_alphabet")
    model = CompactOCRv2(config, args.assets).train()
    generator = torch.Generator().manual_seed(9350)
    x = torch.rand(2, 3, 48, 41, generator=generator) * 2 - 1
    x[0, :, :, 25:] = float("nan")
    x[1, :, :, 37:] = float("inf")
    x.requires_grad_()
    widths = torch.tensor([25, 37])
    named = list(model.named_parameters())
    parameters = tuple(p for _, p in named)
    y, lengths = model(x, widths)
    loss = F.ctc_loss(y, torch.tensor([2, 2, 3, 4]), lengths,
                      torch.tensor([2, 2]), blank=0, reduction="mean", zero_infinity=False)
    gradients = torch.autograd.grad(loss, (x,) + parameters)
    target_name = "frontend.backbone.encoder.blocks.0.blocks.0.token_squeeze_excitation.convolutions.0.weight"
    location = (6, 11, 0, 0)
    target_index = ["input"] + [name for name, _ in named]
    target_index = target_index.index(target_name)
    original_bn, original_ln = reference.frozen_batch_norm, reference.layer_norm
    literal_bn = reference.literal_frozen_batch_norm
    def native_bn(x, p):
        return F.batch_norm(x, p.running_mean, p.running_var, p.weight, p.bias,
                            training=False, momentum=p.momentum, eps=p.eps)
    def native_ln(x, p):
        return F.layer_norm(x, p.normalized_shape, p.weight, p.bias, p.eps)
    rows = []
    try:
        for mode in ("literal_equations", "source_cpu_equations", "native_bn_primitive", "native_ln_primitive", "native_bn_and_ln_primitives"):
            reference.frozen_batch_norm = (original_bn if mode == "source_cpu_equations" else
                                          native_bn if "bn" in mode else literal_bn)
            reference.layer_norm = native_ln if "ln" in mode else original_ln
            xr = x.detach().clone().requires_grad_()
            yr, lr = reference.recognizer_reference(model, xr, widths)
            refloss = reference.ctc_reference(yr, lr, [[2, 2], [3, 4]])
            refgradients = torch.autograd.grad(refloss, (xr,) + parameters)
            failed = []
            for (name, a, b) in zip(["input"] + [n for n, _ in named], gradients, refgradients, strict=True):
                try:
                    torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-3)
                except AssertionError:
                    failed.append(name)
            a, b = gradients[target_index], refgradients[target_index]
            rows.append({"mode": mode, "forward_max_absolute_error": float((y.detach() - yr.detach()).abs().max()),
                         "original_failing_coordinate": list(location),
                         "native_gradient_at_coordinate": float(a[location]),
                         "reference_gradient_at_coordinate": float(b[location]),
                         "coordinate_absolute_error": float((a[location] - b[location]).abs()),
                         "target_tensor_relative_l2_error": float((a - b).norm() / a.norm()),
                         "gradient_tensors_outside_unchanged_tolerance": failed})
    finally:
        reference.frozen_batch_norm, reference.layer_norm = original_bn, original_ln
    payload = {"status": "DIAGNOSTIC_ONLY_DOES_NOT_UPGRADE_LITERAL_REFERENCE_GATE",
               "config": config.to_dict(), "torch": torch.__version__,
               "reference_sha256": hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest(),
               "normalization_reference_sha256": hashlib.sha256(Path(reference.__file__).with_name("independent_batch_norm.py").read_bytes()).hexdigest(),
               "target_tensor": target_name, "rows": rows,
               "optimizer_steps": 0, "real_ocr_samples_scored": 0,
               "scope": "Additional primitive sharing diagnoses arithmetic sensitivity; it is weaker independence than the literal reference."}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
