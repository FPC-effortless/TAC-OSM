# Implementation review and claim boundaries

The COG backend author, mathematical-reference author and execution-adapter
author worked separately. A second engineering reviewer inspected the complete
inference wrapper, timing harness and execution coordinator. This is internal
code review, not an access-separated scientific evaluator or signed source
attestation.

## Inference and timing review

No correctness blocker was identified for the declared CPU FP32 constructed
inputs. Both paths use one actual model object, identical weights, the original
frontend/projections/classifier/masks, and the original direction ordering.
Four timing blocks alternate which path runs first. Every competing control is
measured afresh. Source stability and model-state hashes are checked before and
after; RSS is labeled as whole-process high-water, not per-backend activation
storage. The root restoration receipt verifies the v2 source against its
published manifest.

Exact output equality is scoped to tested fixtures. Experimental direction
batching can alter near-tie hard routing and stays disabled by default. The
whole-model wrapper performs its device/dtype restriction inside the mixer,
after frontend work. A failed profiling child preserves previous complete
cases and its error, but not partial samples held only in that child's memory.
All 24 cases in this actual attempt completed; no failed timing sample was
discarded or reselected.

## Execution review and corrections

The first review found four material integration problems, all corrected before
publication:

1. The actual saved checkpoint hashes were not linked to the independently
   signed final manifest. Final verification now checks exact arm identity,
   measured hashes, current original checkpoint inventory, canonical signatures
   and prefit/postfit continuity together.
2. The generic prefit signature bound study/source/family/seed but not the full
   OCR execution contract. Additional signed fields now bind the full frozen
   manifest and an acyclic digest of all staged payload rows. Only the prefit
   signed envelope itself is excluded from that payload digest.
3. Relative CLI paths changed interpretation when nested processes changed cwd.
   The coordinator now normalizes control paths before delegation.
4. Returning immediately after fitting raced an independent evaluator's final
   publication. A bounded wait now respects both the registered postfit
   allowance and the existing campaign deadline. It never generates evaluator
   results or signatures.

The second review passed the declared offline-engineering scope for coordinator
SHA256 `9935cbaaa7bad69f24000bcc3cc6cd8b445301d07923b61ba2afbfb6b40690a4`.
Verifier module ownership is checked against the actual owning checkout. The
18 offline methods passed; actual canonical replays refused both unchanged
drafts before their sentinel child started.

This does not establish live two-T4 execution, a complete provider allocation
cap, installed offline CUDA dependencies, real evaluator ACL separation or a
signed-positive scientific gate. The source does not alter generic admission
rules or place an unsupported OCR family into the live phone queue.

## Mathematical review boundary

The independent functional graph compares complete normalized-image-to-CTC
forwards and all input/parameter gradients. It shares ordinary tensor and
convolution arithmetic primitives. All FP64 cases pass; one FP32 case remains
outside the original tolerance. A narrower normalization diagnostic explains
the sensitivity but does not replace the failed literal-reference receipt.
No Lean, universal finite-precision or CUDA completion is claimed.

## Decision

Publish as a draft engineering continuation. Preserve the original forward as
the default; there is no consistent demonstrated speed improvement or trained
accuracy result. Do not merge, submit a GPU job, open TEST, promote a checkpoint
or label the OCR model competitive on the basis of this work.
