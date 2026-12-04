# COMPACT-OCR-002 guarded worker and draft compiler

The v2 fit worker is implemented, not executed. It uses the actual `CompactOCRv2`, `RecognizerConfig`, `RegisteredCrops`, and `collate_crops` interfaces. The compiler records a proposed36-fit primary byte-CTC matrix as two separate size-specific manifests of18arms: six families × seeds6201/6202/6203. Publisher-alphabet experiments are a separate secondary track and are not silently added to those36 proposed fits.

## Files and placement

- Worker: `compact_ocr_v2/training_v2.py`.
- Draft compiler: `prepare_protocol_v2.py` at the study root.
- Engineering negative-gate/literal-loss check: `check_training_v2.py`; result `TRAINING_V2_CHECKS.json`.

The worker imports the `compact_ocr_v2` package and should run with the study root on `PYTHONPATH`, inside the existing TAC-OSM qualified launcher. The worker's CLI has exactly `--gpu`, `--manifest`, and `--evidence`; it does not accept an actor-selected repository, arbitrary config, dataset, source override or unsigned bypass flag.

## Actual behavior implemented

The canonical signed preflight runs before any training-data or official-asset access, CUDA setup, model/optimizer construction or output writes. The canonical validator is discovered from the installed worker's owning repository ancestors. An external manifest cannot redirect validation to an invented checker. A missing owning checkout, unsigned registration, incomplete family/seed matrix, draft status, mismatched source/runtime/contract, missing mathematical receipt bindings, or null whole-compute/wall fields stops execution.

Each admitted arm uses a trainable pinned pretrained image backbone, the new context neck, and its declared CTC head. The complete instantiated trainable/deployed counts must match the manifest. Asset SHA256 checks cover the original model, config, ordered alphabet and processor metadata; the native Transformers frontend implementation files are included in the source inventory. Official source assets are loaded locally; no network download or remote model code is executed by this worker.

All new arms use height48, minimum width16, maximum width3200 and horizontal_pool1. Preprocessing is original-image-only RGB→BGR and the source-pinned uint8 bilinear tensor resize; it never stretches according to target length. The frontend removes image padding before convolution/SE and freezes BatchNorm running statistics while leaving affine parameters trainable. Each arm uses its exact registered track and alphabet; the byte track has257classes including blank, without normalization or BOS/EOS.

The worker repeats the immutable TRAIN order for the proposed15epochs/batch64 contract, with deterministic per-epoch permutations and explicit sample-order and token/exposure receipts. These constants are a draft proposal, not approved quota. Every crop/transcript is hash checked before optimizer construction and again when loaded. Only TRAIN is opened. The loss checks the model's actual observed sequence lengths, rejects impossible repeated-token alignments, and uses `zero_infinity=False`. It computes FP32 CTC on CPU without detaching the copy from GPU logits. All model operations remain FP32 with TF32/AMP disabled and deterministic algorithms required.

The worker requires exactly two observed NVIDIA/Tesla T4 devices and a frozen, nonoverlapping two-shard assignment. It executes only the run IDs assigned to its CLI GPU. An individual worker receipt does not prove that the second shard ran; the protected coordinator must establish both actual executions. There is no CPU fallback, accelerator substitution, retry, resume, early stopping, DEV checkpoint selection, evaluation or promotion path.

Per-arm wall checks operate at preparation and batch/update boundaries; a reviewed protected executor still needs the external hard time/quota limit. The code does not pretend a Python check can interrupt an already running CUDA operation. Receipts distinguish completed optimizer updates from attempted updates and preserve incomplete runs. Every successful local fit remains explicitly unqualified pending the independent final gate. Actual whole-training FLOPs are not invented from the plan: the fit receipt leaves them unqualified until the genuine external profiler receipt is attached.

## Draft generation

After all model and diagnostic source files have settled, run the compiler from the owning repository with the actual local inputs:

```bash
PYTHONPATH=research/compact_ocr_002 python research/compact_ocr_002/prepare_protocol_v2.py \
  --inventory research/compact_ocr_002/evidence/PARAMETER_COUNTS.json \
  --train-manifest "$OCR_TRAIN_MANIFEST" \
  --assets "$OCR_OFFICIAL_ASSETS" \
  --output research/compact_ocr_002/protocol
```

The inventory must contain the actual24complete-model instantiation receipts. For each new seed, the compiler checks the exact neck graph on the meta device against those observed complete-model counts; it explicitly records that provenance rather than claiming36new full image forwards. It computes TRAIN sample-order identities from the original hash-checked metadata and pins the actual official assets. It does not read original crop images or run a model during compilation.

Outputs are `protocol/byte_ctc/tiny/FAIR_COMPARISON.DRAFT.json`, `protocol/byte_ctc/small/FAIR_COMPARISON.DRAFT.json`, `DRAFT_INDEX.json`, and `WORKER_CONTRACT.json`. All data/asset/output runtime paths are null in drafts; no workspace absolute path is committed. The mathematical artifacts, approved runtime, actual wall ceiling, whole-graph compute evidence, sealed TEST identity, signed source authority and reviewed implementation commit remain null/open. `registered_before_first_fit` remains false and `execution_status` remains `DRAFT_BLOCKED`. Compiling a draft never creates a signed receipt or an approval.

The source inventory is recursive, including diagnostic additions. Copying or editing any package source after generation changes the digest and requires regeneration before an actual source freeze. Do not treat a digest computed while integration is still in progress as final.

## Existing launcher integration

The existing protected coordinator must launch both admitted shard workers through the qualified research path. A worker invocation is:

```bash
python -m compact_ocr_v2.training_v2 \
  --gpu 0 --manifest "$OCR_FROZEN_MANIFEST" --evidence "$OCR_EXTERNAL_PREFIT_EVIDENCE"
```

The second shard uses `--gpu 1` with the same exact frozen size/track manifest. This component is not a replacement campaign supervisor. The protected coordinator must collect both real shard results and arrange genuine independently produced postfit evidence before the existing outer qualified launcher can accept its final phase. No signer or live protected evaluator was provisioned by implementing this worker.

The existing launcher needs the previously prepared narrow CUBLAS/public-key handoff repair. It must pass the already verified public verification key and registered deterministic CUBLAS setting, while continuing to strip all signing/private/provider credentials. Public-key handoff is not a substitute for the real independent source/access assessment or protected execution route.

## Checks actually run

The engineering check exercised syntax, the unsigned canonical rejection path, an unavailable canonical-owner path, zero data/model/optimizer entry on both failures, invalid metadata/ceiling refusal, no CPU/other-accelerator fallback, deterministic complete sample permutations, and the literal CTC path probability for a two-step one-character example. Its gradient reaches the original synthetic logits. Repeated-character infeasibility, blank/out-of-alphabet targets, nonfinite output, wrong precision and length mismatches are rejected.

No optimizer was constructed or stepped, no real crops were read, no model was constructed or fit by these checks, and no GPU backward or real signed-positive preflight was exercised. The first check run's exact binary-float equality at a learning-rate endpoint was corrected to a numerical tolerance; the worker schedule did not change. The retained result describes engineering checks only. The package remains **not launch-ready** until genuine source/math/compute/runtime/evaluator requirements are completed.
