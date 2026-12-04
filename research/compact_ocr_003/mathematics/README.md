# Complete-recognizer mathematical correspondence

This sidecar adds an independent Python formulation of the complete
COMPACT-OCR-002 normalized-image-to-CTC graph. The candidates themselves,
their initialization and training gates are unchanged.

## FP32 normalization correction follow-up

The independent CPU normalization reference has now been corrected using
source-reviewed affine/FMA arithmetic and an explicit first-order backward
rule. The complete suite passes **48/48 cases with oneDNN enabled and 48/48
with it disabled**, at the original FP32/FP64 tolerances. Production models
and all original failed evidence remain unchanged.

The historical machine's exact numbers were not reproduced: the unchanged
reference already passes on the current default backend. A separately
identified oneDNN-disabled replay fails at the same SE coordinate with
identical hashed inputs/model state, and the correction removes that local
failure without sharing native BatchNorm. See
[the complete investigation and reproduction commands](fp32_resolution/README.md),
[the first corrected receipt](fp32_resolution/CORRECTED_WHOLE_GRAPH.json),
[the second backend receipt](fp32_resolution/CORRECTED_WHOLE_GRAPH_NO_MKLDNN.json),
and [remaining GPU qualification](fp32_resolution/GPU_QUALIFICATION.md).

## Original published audit (preserved history)

The full comparison covers the 24 complete recognizers, each in FP32 and
FP64, using constructed normalized image tensors and constructed CTC targets.
All learned parameter gradients and input gradients are compared; no optimizer
is constructed and no real OCR sample is scored.

| Check | Result |
|---|---|
| FP64 full forward and full gradient correspondence | 24/24 pass |
| FP32 full forward and full gradient correspondence | 23/24 pass; 1 remains failed |
| Forward correspondence alone | 48/48 pass |
| Maximum FP64 log-probability error | 2.3092638912203256e−14 |
| Maximum FP64 gradient absolute error | 1.9042545318370685e−12 |
| Maximum FP32 log-probability error | 1.239776611328125e−5 |
| Padding pixel gradients |Exactly zero in all 48 cases |
| Source CPU activation forward/backward edge cases | 4/4 exact matches |
| Whole-model formal release, CUDA and real OCR capability |OPEN / not established |

The historical failure was the **tiny publisher-alphabet COG Unified** FP32
case. One element of a 576-element early squeeze-excitation convolution weight
gradient misses the unchanged elementwise tolerance: absolute difference
`2.368539571762085e−4`, relative difference about 1.704%, target tensor relative
L2 error about `1.223e−5`. The tolerance is `atol=2e−4, rtol=2e−3`, applied
elementwise. The aggregate receipt deliberately remains
`FAIL_NUMERICAL_TOLERANCE`; the command exits 1. No tolerance was increased.

The targeted four-case diagnosis found that replacing only the reference's
literal BatchNorm arithmetic with the native BatchNorm primitive reduces
that coordinate's error to `4.360079765319824e−5` and removes all failing
gradient comparisons. This supports normalization arithmetic sensitivity in
the full composition. Additional primitive sharing weakens implementation
independence, so it **does not upgrade the literal reference gate** or prove
a global finite-precision bound.

## A source-gradient detail found and corrected in the reference

PyTorch 2.9.1 CPU HardSigmoid backward uses the float32-rounded coefficient
`0.1666666716337204`, including for FP64 inputs. It differs from the exact-real
derivative 1/6. This was first observed in an isolated primitive check and then
confirmed in the primary PyTorch source at commit
`d38164a545b4a4e4e0cf73ce67173f70574890b6`,
`aten/src/ATen/native/cpu/Activation.cpp`, function
`hardsigmoid_backward_kernel`.

The initial literal-real formulation produced FP64 gradient differences of
order 1e−6 despite forward errors of order 1e−14. The corrected reference
explicitly represents the pinned finite-source backward rule; FP64 complete
gradient differences then fall to order 1e−12. This is a reference formulation
correction, with no change to the model or its quality. The first failures and
their source versions are preserved under `prior_failures/`.

## Files and reproducibility

- `whole_graph_reference.py`: functional LCNetV4 frontend, projections, COG
  serial recurrences, literal GRU/attention/convolution, reuse of the existing
  independent TAC functional formulation, output distribution and CTC loss.
- `check_whole_graph.py`: frozen-source/hash validation plus complete forward
  and automatic-differentiation correspondence across 24 models × 2 precisions.
- `check_primitive_ad.py`: exact pinned CPU activation-boundary/gradient check.
- `diagnose_fp32_order.py`: the isolated remaining FP32 failure diagnosis.
- `WHOLE_RECOGNIZER_MATH.md`: full graph equations, types, visibility, state,
  numerical semantics and unresolved proof/compute obligations.
- `SOURCE_COVERAGE.json`: explicit source-to-reference map and OPEN obligations.
- The matching JSON files contain raw numerical receipts, not OCR accuracy.

Example, from the TAC-OSM repository after this folder is placed under
`research/compact_ocr_003/mathematics`:

```bash
python research/compact_ocr_003/mathematics/check_whole_graph.py \
  --source research/compact_ocr_002 \
  --assets research/compact_ocr_002/assets \
  --output numerical_replay/WHOLE_GRAPH_REFERENCE_CHECKS.json
```

Use the frozen COMPACT-OCR-002 dependency/assets instructions. The executed
runtime was PyTorch 2.9.1+cpu and Transformers 5.25.0, with one CPU thread.
The reference's explicit HardSigmoid AD coefficient is only qualified for
this CPU FP32/FP64 runtime; CUDA and other releases require separate review.

## Qualification limits

Constructed valid-input correspondence does not establish all-input equivalence,
trained-model quality, raw-byte preprocessing equivalence, global numerical
error bounds, correct protected execution, independent evaluator authority,
or full training-compute parity. Zero initial gradients are preserved in the
receipts and do not become evidence of useful learning.

Both PNDS reciprocal registration and a compiled/reviewed full-graph Lean 4
formulation remain OPEN. No `sorry`, placeholder theorem, fixture signature or
source hash is represented as a substitute. These results close a substantive
Python composition-coverage gap while preserving the remaining qualification
requirements.
