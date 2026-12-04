# Compact OCR draft worker review

## Scope and observed result

Reviewed `compact_ocr/training.py` and `compact_ocr/data.py`, plus their immediate model configuration, inventory, and existing engineering tests. The review covered split/data binding, sample order, optimization contracts, precision/device handling, checkpoint output, and the distinction between a prepared worker and an authorized research executor.

The current implementation remains a **source-only draft**, with no optimizer step or new scientific model evaluation performed during this review. Both actual draft study manifests were passed to the worker with deliberately nonexistent data/evidence paths and traps on GPU queries, dataset access, and model construction. Both rejected at the explicit draft-registration check, before those operations. `python -m compact_ocr.training --help` also exited successfully. Exact observations and reviewed file hashes are in `compact_worker_review_receipt.json`.

## Findings addressed during review

1. **The original worker did not bind its executable contracts.** Its checks bound family, seed, FF dimensions, model counts, sample order, and exposure, but an earlier comment overclaimed external verification of actual code and optimizer behavior. The revised source hashes its local worker/model tree, checks a digest covering optimizer/LR/clipping/CTC/preprocessing/precision policy, pins runtime package versions, and expressly leaves independent reviewed-commit launcher binding OPEN. Local digest agreement is not an independent signature or authorization.

2. **Original data were checked lazily.** The revised worker checks the whole source archive digest and every selected crop/text digest before its first optimizer step. The dataset still checks each accessed crop. The train manifest is fixed, duplicates/wrong splits are rejected, and source rows are not silently removed. Width is derived solely from image aspect ratio; target length is only used to reject an impossible CTC alignment.

3. **The original CUDA CTC path conflicted with strict deterministic mode.** The installed PyTorch 2.9.1 `torch.use_deterministic_algorithms` documentation lists CUDA CTCLoss backward among operations that can raise with deterministic mode enabled. The worker's variable sequence lengths and int64 inputs also do not meet the documented cuDNN CTC constraints. The revised contract explicitly selects **CPU FP32 CTCLoss with a differentiable copy from model-device logits**, shared by every arm. Determinism was not silently relaxed. The actual T4-to-CPU loss/autograd bridge, remaining CUDA kernels, performance, and complete FLOP accounting remain OPEN; no GPU is available in this workspace, and no T4 fixture was run.

4. **Precision and CUDA prerequisites were implicit.** The revised source checks the FP32 default dtype, explicitly places the model in FP32, explicitly allocates padded images as FP32, disables TF32/AMP in the declared contract, and requires an accepted deterministic cuBLAS workspace setting. Runtime correctness on the proposed two T4 devices is still unverified.

5. **Resource and interruption behavior needed concrete bounds.** A reviewed finite positive per-run wall ceiling is now required; NaN and infinity are rejected. It is checked at batch boundaries, so it is not a preemptive hard-kill timer. The protected campaign executor still needs to own the external quota/timeout, launch exactly the registered shards, and verify actual use of both devices. The draft worker is not that launcher.

6. **Checkpoint writing was non-atomic.** The revised worker writes safetensors to a partial filename and then renames it. Final weights are marked unqualified pending the final independent gate. Resume remains deliberately unsupported: optimizer state, RNG state, and a recoverable step cursor are not saved. There is no automatic retry. Partial output/logs are retained and an incomplete marker is attempted by the CLI exception path.

## Mechanics found consistent with the declared draft

- Train data uses the exact registered train manifest; the worker does not load DEV or TEST or perform model selection.
- Each arm uses the same deterministic per-seed/per-epoch sample order, and the final consumed order is compared with its registered digest.
- The 15-epoch, batch-64 exposure is checked before fitting, including the final partial batch. UTF-8 target-byte accounting excludes BOS/EOS because this is CTC.
- CTC labels use blank zero and byte-plus-one values. Repeated labels are collapsed before blanks are removed during greedy decoding. Invalid UTF-8 is reported.
- Image preprocessing does not use target text or target length to determine the model input width. A failed alignment is an error, not a silent exclusion or zeroed loss.
- The canonical architecture-comparison preflight must return the full `PASS` result; `PASS_DIAGNOSTIC_ONLY` is not accepted.

## Remaining interpretation limits

The draft status tests establish that the current manifests fail closed. They do not establish signed evaluator independence, real source authenticity beyond the retained byte checks, actual two-device T4 execution, authorized quota, mathematical equivalence, full FLOP parity, checkpoint replay, OCR quality, or architectural superiority. The separate protected campaign/evaluator integration is absent and should remain explicit in any draft PR description.

No additional concrete defect was identified after the above changes within this bounded review. That statement is not a release or scientific execution approval.
