"""Reproduce the pinned CPU activation AD convention without a model or data."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from whole_graph_reference import hard_sigmoid, relu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([-4., -3., -2., 0., 2., 3., 4.], dtype=dtype, requires_grad=True)
        for name, native, reference in (("hardsigmoid", torch.nn.functional.hardsigmoid, hard_sigmoid),
                                         ("relu", torch.relu, relu)):
            actual, expected = native(x), reference(x)
            ga = torch.autograd.grad(actual.sum(), x)[0]
            ge = torch.autograd.grad(expected.sum(), x)[0]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(ga, ge, atol=0, rtol=0)
            rows.append({"operator": name, "dtype": str(dtype), "inputs": x.detach().tolist(),
                         "native_outputs": actual.detach().tolist(),
                         "native_gradients": ga.tolist(), "reference_gradients": ge.tolist(),
                         "exact_match": True})
    payload = {"status": "PASS_PINNED_CPU_PRIMITIVE_FORWARD_AND_AD", "torch": torch.__version__,
               "cpu_only": True, "rows": rows,
               "pytorch_source_commit": "d38164a545b4a4e4e0cf73ce67173f70574890b6",
               "pytorch_source_path": "aten/src/ATen/native/cpu/Activation.cpp",
               "source_function": "hardsigmoid_backward_kernel",
               "source_ad_coefficient": 0.1666666716337204,
               "ideal_binary64_derivative": 1 / 6,
               "explanation": "The C++ source evaluates1.0f/6.0f infloat32 before converting to scalar_t.",
               "cuda_correspondence": "OPEN", "training_authorized": False}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"status": payload["status"], "cases": len(rows)}))


if __name__ == "__main__":
    main()
