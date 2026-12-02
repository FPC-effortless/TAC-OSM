# Compact visual TAC hybrid

This package implements a trainable visual feature mixer for a crop OCR recognizer. It removes the old architecture's frozen TrOCR encoder and autoregressive decoder wiring. The parent recognizer supplies its own trainable image frontend and CTC classifier. This package contains no trained OCR checkpoint and establishes no OCR accuracy or speed advantage.

## Implemented source

`tac_visual_mixer.py` imports the byte-identical `Block104`, `RMSNorm104`, `associative_read`, and `rotary_scan` from TAC-OSM commit `d2700f9b3864dab0d71a59a96643bbb72635f144`. Both operator files are checked against SHA256 before construction. `SOURCE_PROVENANCE.json` records the original paths and hashes.

- Original model: https://github.com/FPC-effortless/TAC-OSM/blob/d2700f9b3864dab0d71a59a96643bbb72635f144/research/langcache104/model.py
- Original kernels: https://github.com/FPC-effortless/TAC-OSM/blob/d2700f9b3864dab0d71a59a96643bbb72635f144/research/langcache104/kernels.py

No byte embedding, language-model head, cross-attention bridge, pretrained image encoder, or autoregressive decoder is registered. Every parameter in the mixer belongs to the active visual computation. **This is a TAC hybrid with bounded local attention**, not attention-free COG and not an unchanged byte language model.

The only new graph wiring is direct visual-feature input, hidden-feature output, optional reverse valid-prefix processing, and a counted fusion projection. Native source dimensions already permit the selected widths, head counts, key/value sizes, write rank and depth; no native operator is rewritten to enable scaling.

## API

```python
from ocr_v2_tac import TacVisualConfig, TacVisualMixer

config = TacVisualConfig(
    d_model=48, n_layers=1, n_heads=2,
    key_dim=4, value_dim=6, write_rank=1, ffn_dim=96,
    window=16, chunk_size=16,
    rotary=True, local_rope=True,
    direction="bidirectional", fusion="concat",
)
mixer = TacVisualMixer(config)
hidden, state = mixer(features, lengths=lengths)
```

`features` is floating `[batch, feature_steps, d_model]`; `lengths` is optional `Long[batch]` with positive valid-prefix lengths. Output has the same shape and dtype, and suffix padding is zero. Valid inputs and model weights must share device and FP32/FP64 dtype. The exact source rejects autocast pending mixed-precision correspondence.

For full-crop context, `direction="bidirectional"` runs the entire shared source stack twice, forward and reverse. The reverse pass reverses only each crop's valid prefix. The learned bias-free `2D→D` concatenation projection contains `2D²` counted parameters and initializes as `[0.5I, 0.5I]`. `fusion="mean"` is an explicit alternative with no fusion parameters. Two passes share their stack weights, but incur approximately twice its arithmetic and activation work. The full-crop model returns no reusable carried state.

`direction="forward"` exposes the source's causal stream interface. With an unpadded feature sequence, `(hidden, State104)` is returned. Continuing it requires matching explicit `owners`. `step(feature, state=state, owners=owners)` accepts `[B,D]` or `[B,1,D]`. Chunk and recurrent modes use the original source's paths. This describes feature-mixer streaming; an image frontend needs its own boundary policy before end-to-end image streaming can be claimed.

Padded forward batches return no state. The source write mask freezes associative/rotary state, but its local cache and residual paths still observe suffix positions. A padded batch must not be repurposed as a valid stream cache. Carried state plus padding is rejected. Suffix NaN/Inf is removed by `masked_fill`; nonfinite live observations are rejected.

Returned states clone every tensor to own compact contiguous backing storage. They do not implicitly detach: callers can differentiate across chunks. Explicit `State104.detach()` creates a truncated-backpropagation boundary. Stored state binds exact source/configuration and stream owner metadata, but does not authenticate the model's learned checkpoint. Caches must not cross different weights, checkpoint loads, or optimizer updates. Full-crop OCR does not expose such carried state.

## Exact narrow neck proposals

`NARROW_NECK_CONFIGS.json` contains the exact configurations and **actually instantiated complete neck counts**, including both bias-free projection layers. The parent model's original image stem and vocabulary classifier are excluded from these neck totals and must be included in whole-recognizer accounting.

| Component | Tiny neck | Small neck |
|---|---:|---:|
| Input projection | 160→48; 7,680 parameters | 384→64; 24,576 parameters |
| TAC width / blocks / heads | 48 / 1 / 2 | 64 / 3 / 4 |
| Per-head key / value / write rank | 4 / 6 / 1 | 16 / 16 / 1 |
| FF width | 96 (2D) | 128 (2D) |
| Local window / chunk size | 16 / 16 | 16 / 16 |
| TAC mixer including learned fusion | 27,628 | 290,844 |
| Output projection | 48→80; 3,840 parameters | 64→120; 7,680 parameters |
| **Complete neck** | **39,148** | **323,100** |
| Stated existing neck budget | 39,920 | 327,000 |
| Below neck budget | 772 (1.934%) | 3,900 (1.193%) |
| Shared stack passes | 2 | 2 |
| Hypothetical forward-only maximum state, FP32/batch1 | 1,696 bytes | 49,920 bytes |

Both configurations satisfy model-width/head divisibility, even RoPE key dimension, and even rotary value dimension. The larger neck increases depth, head count, key space, value space and field capacity; its extra capacity is not obtained merely by inflating FF layers. There is no auxiliary head or unused parameter padding. The optional common residual bypass belongs to the parent recognizer and must be counted there if it has learned parameters. Study parity uses the actual complete recognizer counts, including its common stem and original vocabulary classifier; the neck-only percentage is not that statistic.

Ordinary rounded FF widths are the primary configurations. Earlier near-budget options FF101/134 would produce complete-neck39,868/326,556; the JSON retains them as optional count-only alternatives, not selected models or evidence of better quality. No arbitrary exact parameter hit is required.

The JSON also records ordinary two-times-width FF defaults at D48/64 and depth1/2/3. A tiny neck at D48 with two or more blocks cannot fit the 39,920 budget while retaining FF≥2D: FF, fusion and bridges alone already exceed it before adding any TAC memory operators. D64's one-block minimum with FF≥2D likewise exceeds the tiny budget. These are parameter-budget constraints, not accuracy observations.

## Source mathematics and scope

Each block normalizes the feature, then computes two independent associative banks. For head-local positive query/key distributions, bounded values, write rank `R`, retention `a`, and write eligibility `e`, the masked write coefficient is `w=(1-a)e` and the source recurrence is:

\[
M_t=a_tM_{t-1}+\frac{w_t}{R}\sum_r v_{t,r}k_{t,r}^{\mathsf T},\qquad
z_t=a_tz_{t-1}+\frac{w_t}{R}\sum_r k_{t,r}.
\]

\[
\operatorname{read}_t=\frac{M_tq_t}{z_t^{\mathsf T}q_t+10^{-4}}.
\]

Fast and slow banks differ in their retention initialization; learned retention remains input-dependent. The rotary field uses fixed two-dimensional planes:

\[
f_t=a_tR(\theta_t)f_{t-1}+(1-a_t)u_t.
\]

A separate local attention path reads at most `window` source positions with ordinary scaled dot-product softmax and rotary query/key phases. Its cached keys retain their original positions. A learned comparison projection receives fast read, slow read, difference, product, optional field, local attention, and both evidence scalars. It feeds a scaled residual update, followed by RMS normalization and a gated FF residual update. Final RMS normalization precedes bidirectional fusion.

For a valid zero-start bank, nonnegative keys/queries and bounded values preserve the elementwise mass envelope `abs(M[...,j]) <= z[...,j]`; normalized reads therefore remain bounded. The rotary update has a norm envelope because it combines a norm-preserving rotation and bounded offers. These local facts do not prove global stability of the learned residual/FF network, useful information survival, OCR accuracy, or training convergence.

The maximum forward-state tensor payload in scalar elements is:

\[
BL\left(2H(VK+K)+HV+H(W-1)(K+V)\right).
\]

This counts two banks and their masses, the rotary field, and the bounded recent key/value cache. It excludes saved autograd intermediates, output activations, allocator overhead, image features and model weights. Fixed-size carried state does not mean constant training memory or constant full-crop working memory. The source's chunk algorithm has within-chunk score storage and intermediate chunk boundaries. The local attention and double-precision RoPE phases have real compute cost; no fused kernel or CPU/GPU speed advantage has been measured here.

## Verification completed

`check_tac_visual_mixer.py` completed 45 checks in CPU FP32/FP64 with zero optimizer steps. It tests exact native logits and final states when supplied the native byte model's embedded features, source recurrent/chunk/carry/step equivalence, prefix causality, full-vs-chunk input and parameter gradients, learned fusion accounting, padding and reverse-prefix semantics, realistic-width backward execution, bounded owned state storage, and malformed state/input rejection. Native logits and state match exactly; the largest recorded FP64 source-path/gradient discrepancy is about `3.6e-15`.

`math_reference.py` supplies a separate functional mathematical implementation. It does not invoke the candidate's blocks, normalization forwards, scans, SDPA, forward method, or reversal helper. It uses literal associative rank sums, literal rotary plane updates, and explicit sliding-window softmax, reading only configurations and parameter tensors. `check_math_reference.py` completed 26 comparisons of values, carry and every parameter/input gradient, including rank2, rotary/local-RoPE variations, window1, padding, shared reverse passes, and asymmetric learned fusion. This is implementation independence within this engineering task, **not** an independently operated evaluator or signed scientific audit.

`check_narrow_necks.py` instantiated both complete primary necks, verified counts and divisibility, and propagated finite gradients through both bridges and every mixer parameter on synthetic short sequences with padding. It also compared each complete neck against the literal mathematical reference at its actual narrow geometry, checking outputs, all parameter/input gradients, and causal carried values/states over a sequence longer than the local window. It performed no optimizer update.

Commands from the package's parent directory:

```bash
python ocr_v2_tac/check_tac_visual_mixer.py
python ocr_v2_tac/check_math_reference.py
python ocr_v2_tac/check_narrow_necks.py
python ocr_v2_tac/launcher_patch/check_launcher_environment.py
```

Results are retained in `SYNTHETIC_CHECKS.json`, `FUNCTIONAL_REFERENCE_CHECKS.json`, `NARROW_NECK_CONFIGS.json`, and `launcher_patch/CHECKS.json`. There were zero training fits, real OCR evaluations, external compute dispatches, or generated scientific attestations.

## Remaining scientific questions

The new crop recognizer still needs matched actual training and evaluation with the same authentic data, alphabet, image preprocessing, exposure, optimizer/tuning budget and test boundary as its controls. Both compact short crops and long text lines matter. TAC's bounded history can plausibly help long lines; a CNN or attention control may be better for short crops. No direction of superiority follows from these architecture and parameter checks.

Full-recognizer formal correspondence remains **OPEN**. This package's independent reference covers the visual TAC mixer, not the parent image frontend, classifier, CTC loss, optimizer, data boundary, or whole-model Lean formulation. No Lean build or proof audit was performed. The existing source repositories' reciprocal mathematical and real-data execution requirements have not been replaced by these synthetic checks. See `EXECUTION_ROUTE.md` for the current observed execution state and the concrete launcher repair.
