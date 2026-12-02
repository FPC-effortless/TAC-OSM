"""Synthetic-only engineering checks: never trains or scores OCR images."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compact_ocr_v2.cog.scaled_cog import (
    SOURCE_COMMIT, SOURCE_SHA256, ScaledCogConfig, ScaledCogVisualMixer,
    detach_state, reverse_valid_prefix, state_bytes, verified_source,
)


def error(left, right):
    return float((left.detach() - right.detach()).abs().max())


def close(left, right, atol=2e-5, rtol=2e-5):
    torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
    return error(left, right)


def historical_checks():
    source = verified_source()
    records = []
    for kind in ("HH", "U"):
        torch.manual_seed(101)
        native = source.NativeLM(kind)
        if kind == "U":
            # Exercise the optional path despite its intentionally zero output init.
            with torch.no_grad():
                for side in native.sides:
                    side.proj.weight.normal_(std=.02)
        for legacy in (True, False):
            cfg = ScaledCogConfig(layers=2, ff_widths=native.ff, unified_side=kind == "U",
                                  retain_legacy_unused_prefix=legacy, residual_init_scale=False)
            mixer = ScaledCogVisualMixer(cfg).load_historical_reference_(native)
            ids = torch.randint(0, 256, (2, 73))
            for training in (True, False):
                native.train(training)
                mixer.train(training)
                with torch.no_grad():
                    _, original_state, expected = native(ids, features=True)
                    inputs = native.core.emb(ids)
                    initial = native.core.emb(torch.zeros(2, 4, dtype=torch.long))
                    actual, state = mixer(inputs, initial_tail=initial)
                errors = [close(expected, actual)]
                for first, second in zip(original_state[0], state.layers):
                    errors.extend(close(a, b) for a, b in zip(first, second))
                errors.append(close(native.core.emb(original_state[1]), state.visual_tail))
                if kind == "U":
                    for first, second in zip(original_state[2], state.sides):
                        errors.extend(close(a, b) for a, b in zip(first, second))
                records.append({"kind": kind, "legacy_prefix": legacy, "training": training,
                                "max_output_and_state_error": max(errors),
                                "parameters": mixer.count_receipt()["parameters"]})
            # Compare actual surrogate backward against the historical graph.
            native.train().zero_grad(set_to_none=True)
            mixer.train().zero_grad(set_to_none=True)
            captures = []
            def capture(_module, _arguments, output):
                output.retain_grad()
                captures.append(output)
            hook = native.core.emb.register_forward_hook(capture)
            _, _, expected = native(ids[:, :13], features=True)
            hook.remove()
            inputs = native.core.emb(ids[:, :13]).detach().requires_grad_()
            initial = native.core.emb(torch.zeros(2, 4, dtype=torch.long)).detach().requires_grad_()
            actual, _ = mixer(inputs, initial_tail=initial)
            probe = torch.randn_like(actual)
            (expected * probe).mean().backward()
            (actual * probe).mean().backward()
            gradient_errors = [close(captures[0].grad[:, 4:], inputs.grad),
                               close(captures[0].grad[:, :4], initial.grad)]
            originals = {}
            originals.update({"local." + n: p for n, p in native.local.named_parameters()})
            originals.update({"norm." + n: p for n, p in native.core.norm.named_parameters()})
            originals.update({"blocks." + n: p for n, p in native.core.blocks.named_parameters()})
            originals.update({"payload_map." + n: p for n, p in native.payload_map.named_parameters()})
            if kind == "U":
                originals.update({"sides." + n: p for n, p in native.sides.named_parameters()})
            for name, p in mixer.named_parameters():
                reference = originals[name].grad
                assert (reference is None) == (p.grad is None), name
                if reference is None:
                    continue
                if not legacy and (".address." in name or ".readaddr." in name):
                    reference = reference[8:]
                gradient_errors.append(close(reference, p.grad))
            records.append({"kind": kind, "legacy_prefix": legacy, "training": True,
                            "surrogate_backward_max_error": max(gradient_errors)})
    return records


def serial_scan(z, a, state):
    outputs = []
    for index in range(z.size(1)):
        state = a[:, index] * state + (1 - a[:, index]) * z[:, index]
        outputs.append(state)
    return torch.stack(outputs, 1), state


def serial_delta(k, v, q, g, state):
    outputs = []
    for index in range(k.size(1)):
        key, value, query, gate = k[:, index], v[:, index], q[:, index], g[:, index]
        prediction = torch.einsum("bk,bkv->bv", key, state)
        state = state + gate[:, None, None] * key[:, :, None] * (value - prediction)[:, None]
        outputs.append(torch.einsum("bk,bkv->bv", query, state))
    return torch.stack(outputs, 1), state


def primitive_checks():
    torch.manual_seed(113)
    source, records = verified_source(), []
    for width, keydim, payload in ((12, 3, 2), (96, 24, 8), (192, 32, 16)):
        batch, time = 2, 69
        z = torch.randn(batch, time, width, dtype=torch.float64, requires_grad=True)
        a = torch.rand(batch, time, width, dtype=torch.float64, requires_grad=True)
        s = torch.randn(batch, width, dtype=torch.float64, requires_grad=True)
        expected, expected_state = serial_scan(z, a, s)
        actual, actual_state = source.scan(z, a, s)
        scan_error = max(close(actual, expected, 1e-11, 1e-11), close(actual_state, expected_state, 1e-11, 1e-11))
        probe = torch.randn_like(actual)
        g1 = torch.autograd.grad((actual * probe).sum() + actual_state.square().sum(), (z, a, s))
        g2 = torch.autograd.grad((expected * probe).sum() + expected_state.square().sum(), (z, a, s))
        scan_grad = max(close(x, y, 1e-10, 1e-10) for x, y in zip(g1, g2))
        k = F.normalize(torch.randn(batch, time, keydim, dtype=torch.float64), dim=-1).requires_grad_()
        q = F.normalize(torch.randn_like(k), dim=-1).requires_grad_()
        v = torch.randn(batch, time, payload, dtype=torch.float64).tanh().requires_grad_()
        gate = torch.rand(batch, time, dtype=torch.float64, requires_grad=True)
        memory = torch.randn(batch, keydim, payload, dtype=torch.float64, requires_grad=True)
        expected, expected_state = serial_delta(k, v, q, gate, memory)
        actual, actual_state = source.delta(k, v, q, gate, memory)
        delta_error = max(close(actual, expected, 1e-11, 1e-11), close(actual_state, expected_state, 1e-11, 1e-11))
        probe = torch.randn_like(actual)
        args = (k, v, q, gate, memory)
        g1 = torch.autograd.grad((actual * probe).sum() + actual_state.square().sum(), args)
        g2 = torch.autograd.grad((expected * probe).sum() + expected_state.square().sum(), args)
        delta_grad = max(close(x, y, 1e-10, 1e-10) for x, y in zip(g1, g2))
        records.append({"width": width, "key_dim": keydim, "payload_dim": payload,
                        "scan_output_state_error": scan_error, "scan_gradient_error": scan_grad,
                        "delta_output_state_error": delta_error, "delta_gradient_error": delta_grad})
    return records


def scaled_checks():
    cases = (
        ScaledCogConfig(width=96, layers=2, ff_ratio=2, background_key_dim=24, payload_dim=8),
        ScaledCogConfig(width=128, layers=4, ff_ratio=2, background_key_dim=32, payload_dim=16),
        ScaledCogConfig(width=192, layers=4, ff_ratio=3, background_key_dim=32, payload_dim=16,
                        slots=12, payload_categories=12, unified_side=True, side_dim=12),
        ScaledCogConfig(width=256, layers=6, ff_ratio=4, background_key_dim=48, payload_dim=32),
    )
    records = []
    for index, config in enumerate(cases):
        torch.manual_seed(200 + index)
        model = ScaledCogVisualMixer(config).eval()
        features = torch.randn(2, 137, config.width)
        with torch.inference_mode():
            full, state = model(features)
            first, cache = model(features[:, :11])
            second, cache = model(features[:, 11:70], state=cache)
            third, cache = model(features[:, 70:], state=cache)
            chunk_error = close(full, torch.cat((first, second, third), 1), 6e-5, 6e-5)
            future = features.clone()
            future[:, 71:] = torch.randn_like(future[:, 71:]) * 3
            changed, _ = model(future)
            prefix_error = close(full[:, :71], changed[:, :71])
            _, short = model(features[:, :17])
            logical, backing = state_bytes(state), state_bytes(state, backing_storage=True)
            assert logical == backing == state_bytes(short) == state_bytes(short, backing_storage=True)
            assert logical == 2 * model.count_receipt()["causal_state_fp32_bytes_per_sample"]
            parts, step_state = [], None
            for token in features[:, :9].unbind(1):
                output, step_state = model.step(token, step_state)
                parts.append(output)
            short_output, _ = model(features[:, :9])
            step_error = close(short_output, torch.stack(parts, 1), 6e-5, 6e-5)
        model.train().zero_grad(set_to_none=True)
        if model.sides is not None:
            with torch.no_grad():
                for side in model.sides:
                    side.proj.weight.normal_(std=.01)
        probe_features = torch.randn(2, 11, config.width, requires_grad=True)
        hidden, live = model(probe_features)
        (hidden * torch.randn_like(hidden)).mean().backward()
        assert torch.isfinite(hidden).all() and torch.isfinite(probe_features.grad).all()
        missing, nonzero, zero = [], [], []
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                missing.append(name)
            else:
                assert torch.isfinite(parameter.grad).all(), name
                (nonzero if bool(parameter.grad.ne(0).any()) else zero).append(name)
        assert not missing, missing
        detached = detach_state(live)
        assert detached.visual_tail.grad_fn is None
        records.append({"config": config.to_dict(), "chunk_max_error": chunk_error,
                        "causal_prefix_max_error": prefix_error, "step_max_error": step_error,
                        "state_logical_bytes_batch2": logical, "state_backing_bytes_batch2": backing,
                        "finite_forward_backward": True, "gradient_nonzero_tensors": len(nonzero),
                        "gradient_zero_tensors_on_probe": zero,
                        "routing_summary": model.routing_summary(probe_features.detach())})
    return records


def bidirectional_checks():
    torch.manual_seed(313)
    config = ScaledCogConfig(width=96, layers=3, ff_ratio=2, payload_dim=16,
                             direction="bidirectional", unified_side=True, side_dim=12)
    model = ScaledCogVisualMixer(config).eval()
    features, lengths = torch.randn(3, 19, 96), torch.tensor([19, 11, 3])
    features[1, 11:] = float("nan")
    features[2, 3:] = float("inf")
    errors = []
    with torch.inference_mode():
        output, state = model(features, lengths)
        assert state is None and torch.isfinite(output).all()
        reversed_twice = reverse_valid_prefix(reverse_valid_prefix(features, lengths), lengths)
        for index, length in enumerate(lengths.tolist()):
            alone, _ = model(features[index:index + 1, :length])
            errors.append(close(output[index:index + 1, :length], alone, 6e-5, 6e-5))
            close(reversed_twice[index, :length], features[index, :length])
            assert output[index, length:].eq(0).all()
    causal = ScaledCogVisualMixer(replace(config, direction="causal"))
    _, carry = causal(torch.randn(3, 3, 96))
    rejection_cases = (
        lambda: model.step(torch.randn(3, 96)),
        lambda: model(torch.randn(3, 3, 96), state=carry),
        lambda: causal(torch.randn(3, 3, 96), torch.tensor([3, 2, 1]), state=carry),
        lambda: model(features, torch.tensor([19., 11., 3.])),
        lambda: model(features, torch.tensor([19, 0, 3])),
        lambda: model(features, initial_tail=torch.zeros(3, 4, 96)),
    )
    for check in rejection_cases:
        try:
            check()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid state/input was not rejected")
    model.train()
    fresh = torch.randn(2, 13, 96, requires_grad=True)
    hidden, _ = model(fresh, torch.tensor([13, 5]))
    (hidden * torch.randn_like(hidden)).mean().backward()
    assert torch.isfinite(fresh.grad).all() and fresh.grad[1, 5:].eq(0).all()
    assert model.fusion.weight.grad is not None and torch.isfinite(model.fusion.weight.grad).all()
    return {"valid_crop_vs_padded_batch_max_error": max(errors), "padding_nan_inf_isolated": True,
            "padded_input_gradients_zero": True, "invalid_cases_rejected": len(rejection_cases),
            "bidirectional_state": None, "fusion_parameters": model.fusion.weight.numel(),
            "core_passes": 2, "finite_forward_backward": True}


def count_grid():
    rows = []
    cases = ((96, 2, 2, 24, 8), (96, 4, 3, 24, 8), (128, 4, 2, 32, 16),
             (128, 4, 3, 32, 16), (192, 4, 3, 32, 16), (192, 6, 3, 32, 16),
             (256, 4, 3, 48, 32), (256, 6, 3, 48, 32))
    for width, layers, ratio, keys, payload in cases:
        for side in (False, True):
            config = ScaledCogConfig(width=width, layers=layers, ff_ratio=ratio,
                                     background_key_dim=keys, payload_dim=payload,
                                     unified_side=side, side_dim=8 if width <= 128 else 16,
                                     direction="bidirectional")
            rows.append(ScaledCogVisualMixer(config).count_receipt())
    return rows


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    result = {"status": "PASS", "scope": "synthetic engineering checks only; no optimizer steps or OCR scoring",
              "source_commit": SOURCE_COMMIT, "source_sha256": SOURCE_SHA256,
              "python": platform.python_version(), "torch": torch.__version__, "device": "cpu",
              "threads": torch.get_num_threads(), "historical": historical_checks(),
              "primitive_math": primitive_checks(), "scaled": scaled_checks(),
              "bidirectional": bidirectional_checks(), "count_grid": count_grid()}
    directory = Path(__file__).resolve().parent
    result["artifact_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                  for name in ("scaled_cog.py", "check_scaled_cog.py", "upstream/repair009_model.py")}
    target = directory / "synthetic_checks.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "receipt": str(target),
                      "historical_cases": len(result["historical"]),
                      "scaled_cases": len(result["scaled"]),
                      "max_historical_backward_error": max(row.get("surrogate_backward_max_error", 0) for row in result["historical"]),
                      "bidirectional": result["bidirectional"]}, indent=2))


if __name__ == "__main__":
    main()
