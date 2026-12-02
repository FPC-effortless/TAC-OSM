"""CPU synthetic source/math checks; no data, optimizer, fitting or scoring."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from compact_ocr_v2.tac.tac_visual_mixer import (  # noqa: E402
    SOURCE_HASHES, TacVisualConfig, TacVisualMixer, load_verified_upstream,
    reverse_valid_prefix, state_nbytes, state_storage_nbytes,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "SYNTHETIC_CHECKS.json")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(1)
    # CPU-only initialization; do not reset CUDA generator state implicitly.
    torch.random.default_generator.manual_seed(1907)
    checks, errors = [], {}
    c = TacVisualConfig(d_model=16, n_layers=2, n_heads=2, key_dim=4,
                        value_dim=4, ffn_dim=24, window=5, chunk_size=3,
                        direction="forward")

    def record(name):
        checks.append(name)

    def close(name, a, b, atol=2e-10, rtol=2e-9):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
        errors[name] = float((a - b).abs().max()) if a.numel() else 0.0
        record(name)

    def same_states(name, a, b):
        assert a.owners == b.owners and a.clock == b.clock
        error = 0.0
        for left, right in zip(a.layers, b.layers, strict=True):
            for key in left.tensors():
                av, bv = getattr(left, key), getattr(right, key)
                torch.testing.assert_close(av, bv, atol=2e-10, rtol=2e-9)
                error = max(error, float((av - bv).abs().max()) if av.numel() else 0.0)
        errors[name] = error
        record(name)

    def refuses(name, call):
        try:
            call()
        except (ValueError, TypeError):
            record(name)
        else:
            raise AssertionError("Did not reject: " + name)

    source = load_verified_upstream()
    for filename, expected in SOURCE_HASHES.items():
        assert hashlib.sha256((ROOT / "upstream/langcache104" / filename).read_bytes()).hexdigest() == expected
    record("source_operator_file_hashes")
    native = source.DeepCacheTAC104(c.native_config()).double()
    mixer = TacVisualMixer(c).double()
    mixer.blocks.load_state_dict(native.blocks.state_dict())
    mixer.output_norm.load_state_dict(native.output_norm.state_dict())
    owners = ("crop-a", "crop-b")
    tokens = torch.randint(0, 256, (2, 13))
    x = native.embedding(tokens).detach()
    with torch.no_grad():
        expected, native_state = native(tokens, owners=owners)
        hidden, carried = mixer(x, owners=owners)
        close("unchanged_native_logits", F.linear(hidden, native.embedding.weight), expected)
        same_states("unchanged_native_states", carried, native_state)
        recurrent, recurrent_state = mixer(x, owners=owners, mode="recurrent")
        close("chunk_recurrent_hidden", hidden, recurrent)
        same_states("chunk_recurrent_states", carried, recurrent_state)
        segments, state, position = [], None, 0
        for length in (1, 4, 2, 6):
            output, state = mixer(x[:, position:position + length], state=state, owners=owners)
            segments.append(output)
            position += length
        close("irregular_carried_chunks", hidden, torch.cat(segments, dim=1))
        same_states("irregular_carried_states", carried, state)
        state, steps = mixer.start(owners), []
        for i in range(x.shape[1]):
            out, state = mixer.step(x[:, i], state=state, owners=owners)
            steps.append(out[:, None])
        close("one_step_hidden", hidden, torch.cat(steps, dim=1))
        same_states("one_step_states", carried, state)
        prefix, _ = mixer(x[:, :7], owners=owners)
        close("causal_prefix_invariance", hidden[:, :7], prefix)
        assert set(mixer.state_dict()) == {
            **{"blocks." + k: v for k, v in native.blocks.state_dict().items()},
            **{"output_norm." + k: v for k, v in native.output_norm.state_dict().items()},
        }.keys()
        record("no_byte_embedding_or_decoder_parameters")

    bi = TacVisualMixer(replace(c, direction="bidirectional", fusion="concat")).double()
    bi.blocks.load_state_dict(mixer.blocks.state_dict())
    bi.output_norm.load_state_dict(mixer.output_norm.state_dict())
    lengths = torch.tensor([7, 13])
    dirty = x.clone()
    dirty[0, 7::2] = float("nan")
    dirty[0, 8::2] = float("inf")
    with torch.no_grad():
        full, state = bi(dirty, lengths=lengths, owners=owners)
        assert state is None and torch.isfinite(full).all() and not full[0, 7:].any()
        record("bidirectional_padding_nonfinite_sanitization_and_no_carry")
        clean = dirty.masked_fill(~(torch.arange(13)[None, :] < lengths[:, None])[..., None], 0)
        fwd, _ = mixer(clean, lengths=lengths, owners=owners)
        rev, _ = mixer(reverse_valid_prefix(clean, lengths), lengths=lengths, owners=owners)
        rev = reverse_valid_prefix(rev, lengths)
        close("shared_stack_bidirectional_mean_initialization", full, (fwd + rev) * 0.5)
        for b, length in enumerate(lengths.tolist()):
            cropped, state = bi(x[b:b + 1, :length], owners=(owners[b],))
            close(f"separate_crop_padding_invariance_{b}", full[b:b + 1, :length], cropped)
        causal_padded, state = mixer(dirty, lengths=lengths, owners=owners)
        assert state is None
        close("forward_padding_prefix", causal_padded[0:1, :7], hidden[0:1, :7])
        record("forward_padded_batch_discards_state")
        bm = TacVisualMixer(replace(c, direction="bidirectional", fusion="mean")).double()
        bm.blocks.load_state_dict(bi.blocks.state_dict())
        bm.output_norm.load_state_dict(bi.output_norm.state_dict())
        mean, _ = bm(dirty, lengths=lengths)
        close("explicit_mean_fusion", full, mean)
        assert bi.counts()["deployed"] - bm.counts()["deployed"] == 2 * c.d_model ** 2
        record("fusion_parameters_actually_counted")
        modified = x.clone()
        modified[:, 8:] += torch.randn_like(modified[:, 8:])
        changed, _ = bi(modified)
        plain, _ = bi(x)
        assert not torch.allclose(plain[:, :3], changed[:, :3], atol=1e-10, rtol=1e-9)
        record("bidirectional_context_reaches_earlier_positions")

    gradient_full = copy.deepcopy(mixer)
    gradient_parts = copy.deepcopy(mixer)
    gx = torch.randn(2, 13, c.d_model, dtype=torch.float64, requires_grad=True)
    gy = gx.detach().clone().requires_grad_()
    upstream = torch.randn_like(gx)
    full, final = gradient_full(gx, owners=owners)
    loss = (full * upstream).sum() + sum(v.square().sum() * 0.01
             for layer in final.layers for v in layer.tensors().values())
    loss.backward()
    left, state = gradient_parts(gy[:, :5], owners=owners)
    right, state = gradient_parts(gy[:, 5:], state=state, owners=owners)
    loss_parts = (torch.cat((left, right), dim=1) * upstream).sum() + sum(
        v.square().sum() * 0.01 for layer in state.layers for v in layer.tensors().values())
    loss_parts.backward()
    close("carried_state_keeps_input_gradient", gx.grad, gy.grad, atol=2e-9, rtol=2e-8)
    parameter_error = 0.0
    for (name, p), (other, q) in zip(gradient_full.named_parameters(),
                                    gradient_parts.named_parameters(), strict=True):
        assert name == other and p.grad is not None and q.grad is not None
        assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()
        torch.testing.assert_close(p.grad, q.grad, atol=2e-9, rtol=2e-8)
        parameter_error = max(parameter_error, float((p.grad - q.grad).abs().max()))
    errors["carried_parameter_gradients"] = parameter_error
    record("carried_parameter_gradients")
    grad_bi = torch.randn(2, 9, c.d_model, dtype=torch.float64, requires_grad=True)
    output, _ = bi(grad_bi, lengths=torch.tensor([5, 9]))
    (output * torch.randn_like(output)).sum().backward()
    assert bi.fusion.weight.grad is not None and bool(bi.fusion.weight.grad.abs().sum() > 0)
    assert torch.isfinite(grad_bi.grad).all() and not grad_bi.grad[0, 5:].any()
    record("fusion_and_visual_gradients_finite_padding_gradient_zero")

    with torch.inference_mode():
        storage_records = []
        for length in (1, 13, 77):
            features = torch.randn(1, length, c.d_model, dtype=torch.float64)
            _, state = mixer(features, owners=("long-line",))
            logical, backing = state_nbytes(state), state_storage_nbytes(state)
            assert logical == backing and logical <= mixer.maximum_state_nbytes()
            assert all(tensor.storage_offset() == 0 for layer in state.layers
                       for tensor in layer.tensors().values())
            storage_records.append({"feature_steps": length, "logical_bytes": logical,
                                    "backing_storage_bytes": backing})
        assert storage_records[-1]["logical_bytes"] == storage_records[-2]["logical_bytes"]
        record("bounded_inference_state_and_compact_backing_storage")
    state = mixer.start(owners)
    refuses("reject_wrong_owner", lambda: mixer(x, state=state, owners=("other", "crop-b")))
    refuses("reject_implicit_carried_owners", lambda: mixer(x, state=state))
    refuses("reject_carried_padding", lambda: mixer(x, state=state, owners=owners, lengths=lengths))
    refuses("reject_bidirectional_carry", lambda: bi(x, state=state, owners=owners))
    refuses("reject_bidirectional_step", lambda: bi.step(x[:, 0], state=state, owners=owners))
    other = TacVisualMixer(replace(c, ffn_dim=32)).double()
    refuses("reject_other_configuration_state", lambda: other(x, state=state, owners=owners))
    refuses("reject_nonfinite_live_feature", lambda: mixer(torch.full_like(x, float("nan"))))
    refuses("reject_feature_dtype", lambda: mixer(x.float()))
    refuses("reject_feature_width", lambda: mixer(x[..., :-1]))
    refuses("reject_float_lengths", lambda: mixer(x, lengths=lengths.float()))
    refuses("reject_empty_length", lambda: mixer(x, lengths=torch.tensor([0, 13])))
    refuses("reject_nondivisible_heads", lambda: replace(c, d_model=15))
    refuses("reject_unpaired_key", lambda: replace(c, key_dim=3))
    refuses("reject_unpaired_value", lambda: replace(c, value_dim=3))
    refuses("reject_bad_source_mode", lambda: mixer(x, mode="fast"))
    refuses("reject_unsupported_precision", lambda: copy.deepcopy(mixer).half()(x.half()))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        refuses("reject_unqualified_autocast", lambda: mixer(x))
    bad_layer = replace(state.layers[0], fast_memory=state.layers[0].fast_memory[..., :0])
    refuses("reject_wrong_state_shape", lambda: mixer(
        x, state=replace(state, layers=(bad_layer, *state.layers[1:])), owners=owners))
    bad_clock = replace(state, clock=2 ** 53)
    refuses("reject_inexact_rotary_clock", lambda: mixer(x, state=bad_clock, owners=owners))

    inventory = []
    for width, depths in ((96, (3, 4, 6)), (128, (3, 4, 6)),
                           (192, (4, 6, 8)), (256, (3, 4, 5))):
        for depth in depths:
            model = TacVisualMixer(TacVisualConfig.scaled(width, depth))
            counts = model.counts()
            assert counts["trainable"] == counts["deployed"]
            assert sum(counts["parameter_breakdown"].values()) == counts["deployed"]
            inventory.append({"config": asdict(model.config), **counts,
                              "forward_state_maximum_bytes_fp32_batch1": model.maximum_state_nbytes(),
                              "bidirectional_reusable_state": None})
    record("width_depth_inventory_actual_instantiation")
    # One realistic-width synthetic forward/backward establishes the shape
    # path. It is deliberately neither a timed benchmark nor a fitting step.
    scaled = TacVisualMixer(TacVisualConfig.scaled(128, 3))
    z = torch.randn(1, 19, 128, requires_grad=True)
    values, _ = scaled(z)
    values.square().mean().backward()
    assert torch.isfinite(z.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in scaled.parameters())
    record("scaled_fp32_synthetic_backward_without_optimizer")

    report = {
        "status": "PASS_SOURCE_AND_SYNTHETIC_MATH_ONLY", "checks_passed": len(checks),
        "checks": checks, "maximum_absolute_errors": errors,
        "source_hashes": SOURCE_HASHES, "torch_version": torch.__version__,
        "device": "cpu", "real_datasets_opened": 0, "optimizer_steps": 0,
        "training_fits": 0, "ocr_evaluations": 0, "external_dispatches": 0,
        "state_storage_records_fp64": storage_records, "parameter_inventory": inventory,
        "elapsed_engineering_check_seconds": time.monotonic() - started,
        "limitation": "No OCR quality, trained checkpoint, GPU precision, latency or competitive superiority established.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "checks_passed", "optimizer_steps", "training_fits", "ocr_evaluations",
        "elapsed_engineering_check_seconds")}, indent=2))


if __name__ == "__main__":
    main()
