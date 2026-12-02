"""Synthetic engineering checks only; no optimizer steps or OCR labels."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import platform

import torch
from torch import nn

from cog_visual_mixer import (
    SOURCE_PATH, SOURCE_SHA256, FEATURE_DIM, DEFAULT_FF,
    HistoricalCogVisualMixer, HistoricalCogCTC,
    load_verified_upstream, visual_mixer_parameter_count,
    ff_for_total_budget, state_nbytes, state_storage_nbytes,
)


ROOT = Path(__file__).resolve().parents[1]


def error(a, b):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape, (a.shape, b.shape)
        return float((a - b).abs().max()) if a.numel() else 0.0
    if a is None or b is None:
        assert a is None and b is None
        return 0.0
    assert len(a) == len(b)
    return max([error(x, y) for x, y in zip(a, b)] or [0.0])


def count(model):
    return sum(p.numel() for p in model.parameters())


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    upstream = load_verified_upstream()
    receipt = {
        "status": "ENGINEERING_ONLY",
        "scientific_fits": 0,
        "optimizer_steps": 0,
        "ocr_labels_accessed": False,
        "dtype": "float32",
        "device": "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "source_sha256": hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256((Path(__file__).parent / "cog_visual_mixer.py").read_bytes()).hexdigest(),
        "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_unchanged": True,
        "state_compaction": "recursive clone without detach at visual adapter boundary",
        "state_measurement_context": "eval+inference_mode; excludes allocator and autograd saved tensors",
        "arms": [],
        "open_properties": [
            "No OCR training, validation, or quality evaluation has run.",
            "No GPU, mixed precision, quantization, export or compiler validation has run.",
            "No full-image frontend streaming or feature/image chunk boundary equivalence is established.",
            "Synthetic backward checks do not establish optimization stability or trainability over many updates.",
            "Hard routing uses straight-through surrogate gradients; finite/backward parity does not prove smooth-model finite-difference correctness.",
            "No compiled Lean4 refinement bridge or formal proof of the visual adaptation is supplied.",
            "State storage measurements exclude allocator memory, temporary activations and saved autograd tensors.",
            "Count matching does not establish matched FLOPs, latency, memory peak or tuning budget.",
            "Initial zero Side projections delay gradients to Side internals; nonzero-projection checks below are synthetic probes.",
            "Original source includes4128 permanently unused address/readaddr parameters; they remain allocated and counted.",
        ],
    }
    assert receipt["source_sha256"] == SOURCE_SHA256
    for index, kind in enumerate(("HH", "U")):
        torch.manual_seed(8100 + index)
        native = upstream.NativeLM(kind).eval()
        mixer = HistoricalCogVisualMixer.from_native(copy.deepcopy(native)).eval()
        row = {
            "kind": kind,
            "name": mixer.derivative_name,
            "native_parameters": count(native),
            "visual_mixer_parameters": count(mixer),
            "formula_parameters": visual_mixer_parameter_count(kind),
            "default_ff": list(DEFAULT_FF[kind]),
        }
        assert row["visual_mixer_parameters"] == row["formula_parameters"]
        assert row["native_parameters"] - row["visual_mixer_parameters"] == 32912
        assert all(type(block) is upstream.CogLayer for block in mixer.blocks)
        assert not any(isinstance(module, upstream.GQA) for module in mixer.modules())
        ids = torch.randint(0, 256, (2, 73))
        with torch.inference_mode():
            _, native_state, reference = native(ids, features=True)
            embeddings = native.core.emb(ids)
            initial_tail = native.core.emb(torch.zeros(2, 4, dtype=torch.long))
            got, state = mixer(embeddings, initial_tail=initial_tail)
            row["byte_embedding_hidden_parity_max_abs"] = error(got, reference)
            row["byte_embedding_layer_state_parity_max_abs"] = error(state.layers, native_state[0])
            row["byte_embedding_cache_parity_max_abs"] = error(state.visual_tail, native.core.emb(native_state[1]))
            row["byte_embedding_side_state_parity_max_abs"] = error(state.sides, native_state[2] if kind == "U" else None)
        for key, value in row.items():
            if key.endswith("_max_abs"):
                assert value <= 3e-5, (kind, key, value)

        # Deliberately activate the otherwise initially zero Side output so the
        # U numerical check exercises both channels in the hidden activations.
        if kind == "U":
            with torch.no_grad():
                for side in mixer.sides:
                    nn.init.normal_(side.proj.weight, std=0.01)
        row["streaming_probe_side_projection"] = "synthetic_nonzero_std0.01" if kind == "U" else "absent"
        x = torch.randn(2, 137, FEATURE_DIM)
        mixer.eval()
        with torch.inference_mode():
            whole, whole_state = mixer(x)
            parts, carried = [], None
            for left, right in ((0, 1), (1, 18), (18, 82), (82, 137)):
                piece, carried = mixer(x[:, left:right], carried)
                parts.append(piece)
            row["irregular_chunks_output_max_abs"] = error(whole, torch.cat(parts, dim=1))
            row["irregular_chunks_state_max_abs"] = error(whole_state, carried)
            pieces, stepped = [], None
            for token in x.unbind(dim=1):
                hidden, stepped = mixer.step(token, stepped)
                pieces.append(hidden)
            row["one_token_steps_output_max_abs"] = error(whole, torch.stack(pieces, dim=1))
            row["one_token_steps_state_max_abs"] = error(whole_state, stepped)
            changed = x.clone()
            changed[:, 47:] = torch.randn_like(changed[:, 47:])
            changed_out, _ = mixer(changed)
            row["future_change_prefix_max_abs"] = error(whole[:, :47], changed_out[:, :47])
            _, short_state = mixer(x[:, :17])
            row["state_bytes_per_example_length17"] = state_nbytes(short_state) // len(x)
            row["state_bytes_per_example_length137"] = state_nbytes(whole_state) // len(x)
            row["state_storage_bytes_per_example_length17"] = state_storage_nbytes(short_state) // len(x)
            row["state_storage_bytes_per_example_length137"] = state_storage_nbytes(whole_state) // len(x)
            assert row["state_bytes_per_example_length17"] == row["state_bytes_per_example_length137"]
            assert row["state_bytes_per_example_length17"] == row["state_storage_bytes_per_example_length17"]
            assert row["state_bytes_per_example_length137"] == row["state_storage_bytes_per_example_length137"]
            mixer.train()
            train_output, train_state = mixer(x)
            row["train_eval_output_max_abs"] = error(whole, train_output)
            row["train_eval_state_max_abs"] = error(whole_state, train_state)
        for key, value in row.items():
            if key.endswith("_max_abs"):
                assert value <= 3e-5, (kind, key, value)

        # One mathematical backward pass, no loss labels and no optimizer.
        mixer.train()
        g_input = x[:, :65].clone().requires_grad_(True)
        out, _ = mixer(g_input)
        probe = torch.randn_like(out)
        loss = (out * probe).mean()
        loss.backward()
        gradients = [p.grad for p in mixer.parameters() if p.grad is not None]
        row["backward_finite"] = bool(torch.isfinite(loss) and torch.isfinite(g_input.grad).all() and all(torch.isfinite(g).all() for g in gradients))
        row["parameter_tensors_with_grad"] = len(gradients)
        row["parameter_tensors_registered"] = sum(1 for _ in mixer.parameters())
        assert row["backward_finite"]
        address_unused = 0
        for block in mixer.blocks:
            for module in (block.address, block.readaddr):
                assert torch.count_nonzero(module.weight.grad[:8]) == 0
                assert torch.count_nonzero(module.bias.grad[:8]) == 0
                address_unused += module.weight[:8].numel() + module.bias[:8].numel()
        row["confirmed_structurally_unused_address_parameters"] = address_unused
        assert address_unused == 4128
        full_input_grad = g_input.grad.detach().clone()
        full_parameter_grads = {
            name: parameter.grad.detach().clone()
            for name, parameter in mixer.named_parameters()
        }
        # The returned-state clone must preserve across-chunk gradients.
        mixer.zero_grad(set_to_none=True)
        chunk_input = x[:, :65].clone().requires_grad_(True)
        pieces, carried = [], None
        for part in torch.split(chunk_input, [1, 7, 25, 32], dim=1):
            piece, carried = mixer(part, carried)
            pieces.append(piece)
        chunk_out = torch.cat(pieces, dim=1)
        chunk_loss = (chunk_out * probe).mean()
        chunk_loss.backward()
        row["full_chunk_input_gradient_max_abs"] = error(full_input_grad, chunk_input.grad)
        row["full_chunk_parameter_gradient_max_abs"] = max(
            error(full_parameter_grads[name], parameter.grad)
            for name, parameter in mixer.named_parameters()
        )
        delta_norm_sq = sum(
            float(((full_parameter_grads[name] - parameter.grad) ** 2).sum())
            for name, parameter in mixer.named_parameters()
        )
        full_norm_sq = sum(float((g ** 2).sum()) for g in full_parameter_grads.values())
        row["full_chunk_parameter_gradient_relative_l2"] = (delta_norm_sq / max(full_norm_sq, 1e-30)) ** 0.5
        assert row["full_chunk_input_gradient_max_abs"] <= 3e-5
        assert row["full_chunk_parameter_gradient_max_abs"] <= 3e-5
        assert row["full_chunk_parameter_gradient_relative_l2"] <= 1e-4
        assert torch.isfinite(chunk_input.grad).all()
        assert all(torch.isfinite(p.grad).all() for p in mixer.parameters())
        receipt["arms"].append(row)

    class IdentityFrontend(nn.Module):
        def forward(self, tokens, widths=None):
            return tokens, widths

    ctc = HistoricalCogCTC(IdentityFrontend(), 257, "HH", ff=(32, 32)).eval()
    with torch.inference_mode():
        x = torch.randn(2, 11, FEATURE_DIM)
        lengths = torch.tensor([11, 7])
        output = ctc(x, lengths)
        assert output.log_probs.shape == (11, 2, 257)
        assert output.carry_state is None
        norm_err = float((output.log_probs.exp().sum(-1) - 1).abs().max())
        assert norm_err < 2e-6
        complete = ctc.forward_features(x)
        assert complete.carry_state is not None
        try:
            ctc.forward_features(x, lengths, complete.carry_state)
        except ValueError:
            padding_rejected = True
        else:
            padding_rejected = False
        assert padding_rejected
    receipt["ctc_wrapper"] = {
        "log_probs_shape": list(output.log_probs.shape),
        "probability_normalization_max_abs": norm_err,
        "padded_batch_returns_no_carry": output.carry_state is None,
        "padded_stateful_chunks_rejected": padding_rejected,
        "no_ctc_labels_used": True,
    }
    receipt["budget_helper_examples"] = []
    for target in (1500000, 8000000):
        for kind in ("HH", "U"):
            #400000 is an explicit hypothetical shared frontend count. The
            # integrated study must recompute with its actual frontend count.
            example = ff_for_total_budget(kind, target, 400000, 257)
            model = HistoricalCogVisualMixer(kind, tuple(example["ff"]))
            assert count(model) == example["mixer_parameters"]
            example["kind"] = kind
            example["frontend_count_hypothetical"] = True
            receipt["budget_helper_examples"].append(example)
            del model
    assert hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest() == SOURCE_SHA256
    path = ROOT / "engineering_checks.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
