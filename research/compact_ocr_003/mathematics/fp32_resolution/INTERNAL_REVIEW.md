# Internal implementation and evidence review

This is a separate agent's read-only engineering review. It is not an
external scientific evaluation, source-owner signoff, independent signed
admission, or training authorization.

## Disposition

Approved for the declared local first-order CPU correspondence scope after
the following findings were addressed:

1. The helper originally accepted noncontiguous output gradients despite
   modeling a contiguous native dispatch path. It now rejects that path;
   all complete graph checks still pass with the guard.
2. The initial arithmetic ablation assigned success from gradients alone.
   Forward and CTC correspondence now affect its per-mode result.
3. The cancellation example originally only recorded the comparison.
   Native/independent correspondence is now asserted.
4. The main checker originally hashed only the top-level reference. It now
   also hashes the imported normalization helper and records runtime,
   input and model-state identities.
5. CPU capability names were initially at risk of implying cross-machine
   coverage. The report explicitly describes three dispatch profiles on
   one physical host/build and retains exact runtime binary hashes.

The reviewer independently checked both corrected complete receipts:
48/48 cases each, 24 FP32 and 24 FP64, zero padding gradients, and unchanged
tolerances. Their worst gradient tolerance fractions are 0.2338643074 and
0.3010045886. The literal no-oneDNN receipt contains the expected true
numerical failure and has worst fraction 2.2938232422.

All 48 input/state identities match across these three suites. The reviewer
also checked that the reference/helper/checker hashes match the executed
receipts, and that both historical JSON receipts are unchanged against the
pinned Git source. The three final primitive receipts pass their numerical,
finite-difference, native-entrypoint-disablement and backward-layout checks.

The implemented reference calls no native BatchNorm forward/backward.
Its affine-gradient reductions intentionally retain an independently
expressed spatial reduction tree; bitwise parameter-gradient equivalence
for all shapes is not claimed.

## Nonblocking inherited reporting issue

The original main checker's final aggregate labels any unsuccessful row as
`FAIL_NUMERICAL_TOLERANCE`, even when an individual row records a generic
execution `FAIL`. This naming issue was retained rather than changing an
unrelated error taxonomy in the numerical repair. It does not affect these
completed receipts: the corrected suites contain only passing rows and the
literal negative control contains the expected actual numerical failure.
Inspect per-row status/error when investigating an execution failure.

## Scope retained by the review

The historical machine's exact numbers were not reproduced. The locally
reproduced same-coordinate failure with oneDNN disabled and identical
input/state bytes is separately identified. The correction improves native
source correspondence; the same-fixture FP64 and cancellation checks show
that it does not establish globally better exact-real numerical accuracy.

CUDA, all-input equivalence, channels-last, mixed precision, singleton
spatial planes, train-mode BN, higher-order gradients, active Unified side
capability, OCR quality, and full release readiness remain unqualified.
