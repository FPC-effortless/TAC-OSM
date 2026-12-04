"""Initial COG route/gradient observations on actual recognizer image inputs.

No optimizer, role warm-up, soft-routing substitution, or graph change occurs.
The diagnostic uses a cloned recognizer's existing train-mode surrogate graph.
"""
from __future__ import annotations

import copy
import importlib

import torch


def initial_cog_routing_probe(model, images, widths):
    replica = copy.deepcopy(model).train()
    mixer = getattr(getattr(replica, "neck", None), "mixer", None)
    if mixer is None or not callable(getattr(mixer, "routing_summary", None)):
        return {"status": "INCONCLUSIVE_UNINSTRUMENTED", "reason": "This model has no exposed source-derived COG local route summary."}
    observed = {}
    def capture(_module, args, kwargs):
        if observed:
            raise ValueError("Expected one public neck mixer invocation per crop batch")
        observed["features"] = args[0]
        observed["lengths"] = kwargs["lengths"]
    before_buffers = {name: value.detach().clone() for name, value in replica.named_buffers()}
    handle = mixer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        log_probs, lengths = replica(images, widths)
    finally:
        handle.remove()
    features, feature_lengths = observed["features"], observed["lengths"]
    module = importlib.import_module(type(mixer).__module__)
    forward = mixer.routing_summary(features.detach(), feature_lengths)
    reverse_features = module.reverse_valid_prefix(features.detach(), feature_lengths)
    backward = mixer.routing_summary(reverse_features, feature_lengths)
    valid = torch.arange(log_probs.size(0), device=log_probs.device)[None] < lengths.to(log_probs.device)[:, None]
    # A differentiable diagnostic statistic of actual valid outputs; no targets.
    statistic = log_probs.transpose(0, 1)[valid].mean()
    selected = [(name, p) for name, p in mixer.named_parameters()
                if name.startswith(("local.", "payload_map.", "sides."))]
    gradients = torch.autograd.grad(statistic, [p for _, p in selected], allow_unused=True)
    parameters = {}
    for (name, parameter), gradient in zip(selected, gradients):
        parameters[name] = {
            "parameters": parameter.numel(), "gradient_present": gradient is not None,
            "finite": bool(torch.isfinite(gradient).all()) if gradient is not None else None,
            "gradient_l2": float(gradient.norm()) if gradient is not None else None,
            "nonzero_gradient_scalars": int(gradient.ne(0).sum()) if gradient is not None else None,
        }
    if not all(row["gradient_present"] and row["finite"] for row in parameters.values()):
        raise AssertionError("An instrumented COG parameter has missing/nonfinite gradient")
    buffers_unchanged = all(torch.equal(before_buffers[name], value) for name, value in replica.named_buffers())
    if not buffers_unchanged:
        raise AssertionError("Train-mode no-fit routing diagnostic changed persistent buffers")
    directions = {"forward": forward, "reverse": backward}
    write_tokens = sum(row["counts"]["roles"][1] for row in directions.values())
    all_background = all(row["counts"]["roles"][0] == row["valid_feature_tokens"] for row in directions.values())
    return {
        "status": "MEASURED_INITIALIZATION_ONLY", "directions": directions,
        "hard_write_events_across_both_passes": write_tokens,
        "all_valid_hard_roles_background_both_passes": all_background,
        "parameter_gradient_observations": parameters,
        "zero_gradient_tensors": [name for name, row in parameters.items() if row["nonzero_gradient_scalars"] == 0],
        "train_mode_buffers_unchanged": buffers_unchanged,
        "gradient_statistic": "mean actual valid CTC log probability; no target labels",
        "optimizer_steps": 0,
        "interpretation": {
            "zero_on_this_probe_is_not_permanently_dead": True,
            "role_argmax_occupancy_is_distinct_from_softmax_confidence": True,
            "slot_starvation_possible": write_tokens == 0,
            "side_zero_output_projection_blocks_initial_internal_gradients": getattr(mixer.config, "unified_side", False),
            "role_learning_via_local_soft_path_requires_training_evidence": "OPEN",
            "recognition_quality_and_route_learning": "OPEN",
        },
    }
