"""Complete recognizer entry point for the unchanged v2 COG model.

The reference model forward and training path stay untouched. This sidecar
only supports evaluation in torch.inference_mode on the qualified CPU dtypes.
"""
from __future__ import annotations

import torch

from compact_ocr_v2.controls import masked
from compact_ocr_v2.models import CompactOCRv2
from .cog_inference import forward_inference


def recognize_inference(model, images, widths):
    if type(model) is not CompactOCRv2 or model.config.family not in ("cog", "cog_unified"):
        raise TypeError("Expected an unchanged v2 COG or COG Unified recognizer")
    if any(module.training for module in model.modules()):
        raise RuntimeError("The complete recognizer must be in evaluation mode")
    if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
        raise RuntimeError("The sidecar requires torch.inference_mode; training uses the original graph")
    features, lengths = model.frontend(images, widths)
    neck = model.neck
    hidden = masked(neck.input_projection(masked(features, lengths)), lengths)
    hidden, state = forward_inference(neck.mixer, hidden, lengths=lengths,
                                      batch_directions=False, compact_slots=True)
    if state is not None:
        raise RuntimeError("Full-crop inference must not retain cross-crop state")
    hidden = masked(neck.output_projection(hidden), lengths)
    return model.classifier(hidden).log_softmax(-1).transpose(0, 1), lengths
