# Compact OCR COG continuation: exact-execution work and learning diagnosis

Source reviewed: `FPC-effortless/TAC-OSM` commit
`0c52d9e5a968ef304a59f4fb4996a47e063771c6`,
`research/compact_ocr_002/compact_ocr_v2/cog/scaled_cog.py` and its SHA-verified
REPAIR-009 primitive source. The source model, default forward, initializations,
checkpoint keys, parameter counts, and training graph remain unchanged.

## Implemented optional CPU inference backend

`forward_inference(mixer, features, lengths=None, *, batch_directions=False,
compact_slots=True)` owns no parameters and accepts the actual existing mixer.
It returns `(hidden, None)` for the same stateless bidirectional crop interface.
The caller must use `.eval()` and `torch.inference_mode()`; every submodule must
be in evaluation mode. CPU float32/float64 only, with no autocast. Training,
ordinary grad-enabled calls, `no_grad` without inference mode, causal streaming,
unsupported precision and nonboolean options are rejected.

The safe default keeps both crop directions separate. It hoists the following
quantities, which the original computes identically in every layer: hard role,
hard slot address, payload-category softmax and latest write/erase indices.
It also avoids allocating returned state that the bidirectional recognizer
immediately discards.

The compact slot lookup avoids a batch × time × slots × payload history. Let
`a_t` be the selected slot, `e_t` the hard write-or-erase indicator and `w_t`
the hard write indicator. The original inference branch selects, for each
slot, the largest event time up to the current token:

`I[t,j] = max({r <= t: e_r = 1 and a_r = j} union {0})`.

The stored value at a positive event is `w_r * payload_r`: a write stores its
payload, while an erase stores zero. The initial memory is zero for a fresh
crop. Selecting only `I[t,a_t]` therefore produces exactly the same queried
slot value. The code uses the source's own `cummax` indices and preserves
updates-before-read semantics, including writes followed by reads, cold reads,
erase, overwrite, collisions and untouched slots.

The inference hard operator is literally `one_hot + (p - p.detach())` in the
pinned source. With finite probabilities its forward values are exact one-hot
values. This is why selecting one slot is equivalent to the source's weighted
sum. The optimization cannot substitute for the training graph: an argmax/gather
would discard its straight-through surrogate gradient.

Explicit `batch_directions=True` remains experimental and is disabled by
default. It combines the two directions in one batch. Different GEMM shapes
can change floating-point rounding before hard routes, particularly near ties;
small errors on constructed fixtures do not prove equivalence on all unseen
inputs or trained checkpoints. Do not make it the qualified default merely
because a timing result is faster.

## Verification performed

The standalone check covers all eight existing COG configurations (HH/Unified,
tiny/small, byte/publisher alphabet) at four batch/length conditions, including
one-token input, 80 and 256 tokens, unequal valid lengths and NaN/Inf padding.
The default separate-direction backend must match the baseline bit-for-bit.
Additional checks exercise an active Unified side projection, legacy address
rows, non-square payload dimensions, float64, literal serial slot updates,
unchanged weights/buffers/RNG and refusals of unsupported execution modes.

`INFERENCE_PARITY.json` records observed results and source digests. These are
constructed engineering checks, not OCR accuracy evidence. Root integration
will separately measure complete image-to-CTC output parity and paired timing.
No optimizer was created, no OCR dataset was opened and no model fit was run.

## Why the initial zero-write result is credible

The current local router emits one hard choice among background/write/read/erase.
The slot update is

`S[t,j] = (1 - e_t * A[t,j]) * S[t-1,j]
          + e_t * A[t,j] * w_t * payload_t`.

If the crop starts with zero slot memory and has no hard write events, all slot
contents remain zero. The selected-slot read is then zero, and gradients to
payload contents and hard-address paths can be zero on that probe. This is
consistent with the reported tiny COG observation; it does not establish that
the whole model is disconnected or unable to learn. The temporal/background
paths and the soft local correction remain available, and the role head can
still receive gradient. Some roles could move to writing during actual fitting.

The constructed probe cannot measure how frequently the issue occurs on real
training crops or how long it persists. It would be misleading to claim that
this inference optimization repairs the learning issue.

An explicit role-softening warm-up or alternative surrogate could be a future
registered training intervention, evaluated against the unchanged hard baseline.
It must declare its schedule, additional tuning and train/inference mismatch
before training. Injecting a write bias or forced write schedule silently would
alter the scientific comparison and cannot be called an implementation fix.
The inspected `cog-native-write-repair-018` code in another local research lane
uses structured-fact/address supervision; those labels and that intervention
do not directly transfer to crop recognition. No such code or results were
imported here.
