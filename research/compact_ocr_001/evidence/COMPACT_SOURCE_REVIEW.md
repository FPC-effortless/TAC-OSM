# Independent compact OCR source review

**Outcome:** no remaining blocking source defect identified in the reviewed model/data scope after two corrections. This is an engineering source review, not a source-authorized capability evaluation, mathematical completion or training approval.

The review covered `compact_ocr/models.py`, `data.py`, `cog_visual_mixer.py`, the exact historical upstream model and the existing engineering fixtures. Exact reviewed file hashes are in `COMPACT_SOURCE_REVIEW.json`.

## Corrections completed

1. **Nonfinite padded values could contaminate valid convolution edges.** The former mask multiplied by 0, which does not remove NaN/Inf. The current source uses `masked_fill`; the root's targeted fixture now poisons padding with both NaN and Inf.
2. **CPU initialization could alter CUDA RNG state.** `torch.manual_seed` affects CUDA even inside `fork_rng(devices=[])`, which restores CPU only. The current component initialization uses the CPU default generator directly. This preserves same-seed shared stem/readout values without changing an unrelated CUDA stream.

## Reviewed contracts

The stem normalizes channels per pixel, masks each stage, and produces ceil(width/4) time steps. The source acknowledges bounded horizontal convolution lookahead, so only the feature mixer is described as causal. Causal attention explicitly accounts for cache offset. Full crop forward starts a fresh mixer state and discards the padded suffix state; no prior crop state enters another crop.

The visual HH/U adapter retains exact source CogLayer/Side/scan/delta modules, replaces the old byte input with an explicit visual derivative, and clones its four-feature tail. It does not claim to be the current COG release or carry trained OCR weights. Streaming the entire image recognizer remains a separate frontend-boundary task.

UTF-8 labels reserve 0 for CTC blank and map every byte to byte+1. Decoding collapses equal successive labels before removing blanks, retains raw bytes and flags invalid UTF-8. The CTC feasibility bound includes repeated adjacent labels. The supplied source-geometry audit reports no infeasible training or validation rows. Resizing is image-geometry dependent, not target-length dependent; invalid alignments fail rather than disappear from scoring. The feasibility check should remain explicit as a data qualification stage, separate from prediction semantics.

## Parameter and claim limits

The exact HH/U source has 4,128 allocated parameter coordinates that are permanently unused: the first8 output rows of both address/readaddr projections in two CogLayers. They are inherited and disclosed, not extra padding added to fill a budget. Allocated count spread is 0.00880% at 1.5M and 0.00165% at 8M. Subtracting these known inactive coordinates yields spread 0.2823% and 0.05294%, both below 1%. This arithmetic does not prove every remaining coordinate participates on every example.

The 8M models enlarge FF dimensions while keeping recurrent width 128. Treat this as the declared FF-capacity sweep; do not claim a broad recurrent-memory scaling result. Parameter parity does not establish training-FLOP, exposure, tuning or scientific parity. The new visual/CTC graph still needs its own mathematical and independent source/evaluator/ACL obligations.

No compact model fit or forward was executed by this reviewer. The root's existing random-weight fixture log was read as engineering evidence; it is not a trained OCR result. Strict loading of the separate historical decoders and reanalysis of their saved predictions are documented separately.
