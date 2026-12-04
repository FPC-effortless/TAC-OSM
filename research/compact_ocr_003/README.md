# COMPACT-OCR-003 — inference, full-graph correspondence and GPU integration

**Implemented engineering continuation; no new trained model or OCR accuracy result.**
The 24 existing COMPACT-OCR-002 configurations remain unchanged at source commit
`0c52d9e5a968ef304a59f4fb4996a47e063771c6`. This sidecar adds an optional COG
inference implementation, a complete independent Python mathematical reference,
and an OCR-specific offline bundle/coordinator. It does not modify the original
weights, initialization, training worker, scientific gates or earlier evidence.

## Findings that affect the competitive model decision

1. **The COG inference rewrite did not establish a consistent CPU speed gain.**
   All eight paired complete-model cases matched outputs bit for bit on their
   constructed inputs, but latency improved in some cases and regressed in
   others. Attention and convolution remain materially faster in the fresh
   measurements. The existing forward remains the default.
2. **Complete image-to-CTC mathematical coverage is substantially stronger.**
   The original audit passed 24/24 FP64 and 23/24 FP32 cases; that failed
   receipt is preserved. A source-backed independent CPU normalization
   correction now passes 24/24 FP32 and 24/24 FP64 on each of two convolution
   backend settings. The exact historical machine's numbers were not
   reproduced; a controlled local failure at the same coordinate is closed
   without relaxing tolerances. See the
   [FP32 investigation and evidence](mathematics/fp32_resolution/README.md).
3. **The generic Kaggle harness cannot directly run the OCR worker.**
   Its CLI and one-visible-GPU-per-child policy conflict with the actual OCR
   worker. The new coordinator implements the required interface and binds
   staged bytes, reviewed manifests, worker receipts and external final evidence.
   Its live GPU/evaluator integration has not been executed or qualified.

There are **zero new optimizer steps, real OCR scores, GPU jobs or provider
submissions**. Model size is still approximately 1.1M or 5.27M complete learned
parameters. No accuracy, training-efficiency or commercial-readiness claim is
inferred from numerical checks.

## Optional COG inference implementation

`runtime/cog_inference.py` reuses hard routing and payload-category probabilities
across layers, gathers the queried slot from the same latest write/erase indices,
and avoids materializing the full batch × time × slots × payload history. It
also omits returned carry allocations that stateless OCR discards. It owns no
learned parameters and changes no state-dictionary keys.

The safe default preserves separate directions and the original Linear input
shapes. Thirty-two neck/shape/padding cases matched bit for bit in FP32; an
active Unified side-path case matched exactly in FP64. Two independent serial
slot-update checks and eight refusal checks passed. `runtime/recognizer.py`
connects this backend to the original frontend, projections and CTC classifier.
The eight complete-model paired timing cases also matched bit for bit.

These are finite tested examples, not universal finite-precision equivalence.
An explicit experimental batched-direction option remains disabled by default:
it changed GEMM rounding in 19/32 cases, and near-tie hard decisions can change.
The speed table uses only the safe, separate-direction implementation.

Only evaluation under `torch.inference_mode()` on CPU FP32/FP64 is supported.
The training graph, causal streaming and carried state are outside this API.
The complete wrapper checks some device/dtype constraints inside the mixer,
after frontend execution; it should not be used as a pre-allocation device gate.

See [implementation review](COG_IMPLEMENTATION_REVIEW.md),
[parity receipt](evidence/COG_INFERENCE_PARITY.json) and
[CPU results](CPU_RESULTS.md).

## The initial no-write learning risk remains unresolved

With empty slot memory and no hard write events, payload/address routes can
receive zero gradient. The temporal/background routes, soft local correction
and role-head gradients can remain active. This is the actual mechanism behind
the earlier tiny-model probe; it does not imply that the whole network is
disconnected or prove that memory will never learn.

The inference rewrite does not address this training risk. No write bias,
soft-routing warmup, teacher labels or auxiliary supervision was silently added.
Those would be separate, registered training interventions against the original
baseline. The structured-fact supervision used by another COG repair lane was
not assumed to be available for OCR.

## Complete mathematical correspondence

The independent reference reconstructs both LCNetV4 stems, all visual stages,
the actual post-token/SE residual placement, width masking, frozen BatchNorm,
all six context families, output projections and an independent CTC dynamic
program. It reads the model's parameters/configuration without calling its
frontend, model or neck forward methods. COG uses literal serial recurrences;
GRU and attention use explicit equations. TAC reuses the prior independently
functional TAC reference. Ordinary PyTorch tensor/convolution primitives remain
shared, so this is not an independent verification of arithmetic kernels.

| Check | Observed result |
|---|---:|
| Complete forward and gradients, FP64 | 24/24 pass |
| Complete forward and gradients, FP32 | 23/24 pass |
| Forward correspondence alone | 48/48 pass |
| Maximum FP64 forward absolute error | 2.3093e-14 |
| Maximum FP64 gradient absolute error | 1.9043e-12 |
| Padding pixel gradients | Exactly zero in all 48 cases |

The remaining failure is tiny publisher-alphabet COG Unified: one of 576
elements in an early SE weight gradient differs by 2.36854e-4 under the original
tolerance. Its tensor-relative L2 error is about 1.223e-5. A separate diagnostic
that shares the native BatchNorm primitive removes this failing comparison,
supporting normalization arithmetic-order sensitivity. That weaker-independence
diagnostic does not upgrade the literal reference's **FAIL_NUMERICAL_TOLERANCE**
status. The full replay deliberately exits 1 while this failure remains.

The initial reference also exposed a pinned CPU HardSigmoid backward detail:
PyTorch 2.9.1 uses a float32-rounded 1/6 coefficient even for FP64 tensors. The
reference now models the actual finite-source AD rule explicitly. No candidate
code or tolerance was changed. Earlier source/report versions are preserved.

See [mathematics results](mathematics/README.md),
[full equations](mathematics/WHOLE_RECOGNIZER_MATH.md), and
[coverage and OPEN properties](mathematics/SOURCE_COVERAGE.json).
Lean/PNDS reciprocal registration, complete finite-precision guarantees, CUDA
correspondence and raw-byte preprocessing correspondence remain OPEN.

## GPU execution integration

The repository owner's [operational correction](https://github.com/FPC-effortless/TAC-OSM/issues/473#issuecomment-6493133671)
states that credentials and the protected Kaggle environment already worked.
Repeated credential setup is not the current task. That historical confirmation
does not establish a new OCR quota or current OCR scientific admission.

The generic harness passes `--seed --device --output` and exposes one GPU to
each child. The OCR worker requires `--gpu --manifest --evidence` and verifies
two visible T4s. `execution/` adds a dedicated coordinator that retains both
visible devices, assigns explicit GPU 0/1 shards, enforces a managed process-group
deadline, and checks original checkpoint/exposure receipts. Its bundle builder
copies only explicitly inventoried bytes and does not upload files or install a
runtime. The existing signed preflight/final gates remain mandatory.

Independent review tightened bindings between the full frozen manifest, staged
payload, actual saved checkpoint hashes and externally signed final evidence.
It also addressed relative-path relocation and waiting for independently
published postfit files. Actual actor/evaluator filesystem separation and a
provider/session cap are still external requirements; directory names, chmod,
unit-test signatures and a subprocess timeout cannot establish those facts.

The [execution README](execution/README.md) records exact behavior, tests and
remaining requirements. The phone-queue draft stays outside the auto-scanned
queue: the existing planner does not yet register the OCR application, and no
runtime estimate, GPU quota or signed evidence has been invented.

## Reproduction

Use the pinned CPU packages from `requirements.observed.cpu.txt`. Install the
Torch CPU wheel from its official CPU index first. For image-level checks,
restore official assets with the unchanged v2 downloader; all byte hashes are
verified. No OCR dataset is needed for these engineering checks.

```bash
python research/compact_ocr_002/download_assets.py --directory research/compact_ocr_002/assets
python research/compact_ocr_003/check_inference.py --output /tmp/cog-inference-check.json
python -m unittest discover -s research/compact_ocr_003/execution -p 'test_ocr_execution.py' -v
python research/compact_ocr_003/mathematics/check_whole_graph.py \
  --source research/compact_ocr_002 --assets research/compact_ocr_002/assets \
  --output /tmp/ocr-whole-graph.json
```

The whole-graph command's current expected exit is 1 for the retained FP32
tolerance failure; do not suppress it or label the whole release qualified.
For a fresh CPU timing attempt, use `benchmark_inference.py --output` with a
new filename. It refuses to overwrite an existing attempt or its protocol.
GitHub's bounded engineering workflow replays inference and coordinator
interfaces only; it neither launches a GPU nor substitutes for the math gate.

## Evidence and custody

`evidence/RESTORATION_RECEIPT.json` verifies all 92 nonbinary entries from the
published v2 source-review manifest. Original large compressed v2 reports
remain at their pinned GitHub commit. New source hashes, observed runtime,
timing rows, mathematical failures and execution checks are retained here.
Only this continuation and its bounded CI workflow are added; v2 source and
historical findings remain unchanged. Large new timing reports may be stored
losslessly as `.json.gz`; use `unpack_evidence.py` and the archive index when
present. No checkpoint, private data archive, token or signing key is committed.

**Next capability milestone:** qualified same-data training and independently
scored accuracy/cost comparisons against attention, GRU and convolution. The
current engineering evidence does not demonstrate a competitive trained model.
