# GPU qualification assessment — no GPU execution

The CPU reference correction closes the demonstrated local normalization
discrepancy at the original tolerances. It does not qualify a CUDA arithmetic
implementation or authorize a training run. This investigation submitted no
GPU job and performed zero optimizer steps.

## CUDA correspondence work

The unchanged worker explicitly specifies FP32 without TF32 or AMP,
deterministic algorithms, `cudnn.benchmark=False`, and deterministic CUBLAS
workspace configuration. It requires exactly two visible physical T4s,
then chooses the assigned GPU. Its CTC path copies model log probabilities
to CPU **without detaching**, evaluates CPU FP32 CTC, and propagates
gradients back through that copy.

Source: [the exact worker contract, `ctc_training_loss`, and `_hardware`](https://github.com/FPC-effortless/TAC-OSM/blob/5ccb2e85875196415bb806a91a2f27fdb0733469/research/compact_ocr_002/compact_ocr_v2/training_v2.py).

| Outstanding requirement | Evidence needed before claiming it complete |
|---|---|
| Installed CUDA runtime identity | Reviewed CUDA-compatible dependency closure; exact installed Torch/library hashes, driver, CUDA/cuDNN, device identities and settings. The CPU wheel used here is not that runtime. |
| GPU normalization/activation rules | Source review and isolated forward/backward checks for the actual CUDA kernels. Do not apply the new CPU BN helper or the CPU HardSigmoid coefficient to CUDA by assumption. |
| Complete GPU numerical correspondence | Separate source-bound harness for every intended model configuration, full forward and all parameter/input gradients, true widths, padding exclusion, train/eval behavior and deterministic replays. Keep original CPU tolerances/evidence unchanged; preregister any separately justified CUDA acceptance criteria before execution. |
| Actual model-to-CPU-CTC bridge | Test the exact differentiable GPU-to-CPU loss path and returned gradients, including repeated labels and valid/impossible alignment handling under the worker contract. A CPU-only CTC comparison does not establish the bridge. |
| Boundary and state coverage | Longer crops, relevant routing boundaries, actual initialized/active Unified side paths, and immutable state/input identities. Original zero-gradient side paths do not become active-path evidence. |
| Input/checkpoint qualification | Separately verify raw RGB decoding, uint8 resize, BGR normalization, true-width grouping, exact publisher assets, and eventual trained checkpoints. The normalized constructed pixels used here do not cover this boundary. |

These are proposed qualification tasks. None was dispatched or represented
as a completed CUDA result. A bounded no-fit CUDA comparison should precede
training once its actual execution allocation is authorized and the reviewed
runtime is available.

## Training execution requirements still open

The dedicated execution adapter fixed real CLI and GPU-visibility mismatches,
but its recorded checks are offline interface tests and negative preflight
replays. They establish no successful signed admission, independent evaluator,
Kaggle fit or complete provider quota.

| Requirement | Current evidence and next concrete requirement |
|---|---|
| Full mathematical/source qualification | The CPU Python reference now has broader local numerical evidence. Complete reviewed Lean formulation/build/axiom audit, PNDS reciprocal registration, source-owner review, CUDA correspondence and required whole-model compute receipts remain open. |
| Frozen scientific registration | Register the exact source/config/assets/runtime and fair data/exposure/budget controls for each arm. The primary proposal is 36 fits across two byte-CTC sizes, six families and three seeds. Publisher-alphabet experiments are a separate secondary track. |
| Independent signed admission | Real externally signed source/outcome/reward/access evidence must bind the complete frozen registration and payload. This internal code review and constructed numerical data are not substitutes. |
| Evaluator separation and final receipts | Enforce actual actor/evaluator identities and permissions; independently bind final evaluation to the bytes of the actual saved checkpoints. A second local process, directory name, chmod or mock signature does not establish that separation. |
| Offline installation and data delivery | Verify the complete source-authorized private bundle, original data and public assets. The bundle builder inventories runtime wheels but does not itself prove their offline installation or the resulting installed runtime. |
| OCR queue registration | `PHONE_QUEUE.DRAFT.json` is deliberately outside the active queue; its `TAC_OCR` application is not registered with the planner, runtime estimates are null, and `budget_gpu_minutes` is zero. A real reviewed OCR route is needed. |
| Concrete whole-session ceiling | The coordinator's wall limit, shutdown grace, GPU-minute ceiling and evaluator wait remain null in its draft. Set a reviewed provider/session cap that also covers allocation, startup, staging, dependency installation, evaluation, verification and teardown. The child-process deadline alone does not cap the whole session. |

Sources:

- [Execution adapter and explicit remaining requirements](https://github.com/FPC-effortless/TAC-OSM/blob/5ccb2e85875196415bb806a91a2f27fdb0733469/research/compact_ocr_003/execution/README.md)
- [Coordinator draft](https://github.com/FPC-effortless/TAC-OSM/blob/5ccb2e85875196415bb806a91a2f27fdb0733469/research/compact_ocr_003/execution/COORDINATOR_CONTRACT.DRAFT.json)
- [Held OCR queue draft](https://github.com/FPC-effortless/TAC-OSM/blob/5ccb2e85875196415bb806a91a2f27fdb0733469/research/compact_ocr_003/execution/PHONE_QUEUE.DRAFT.json)
- [Whole-graph source coverage and proof obligations](https://github.com/FPC-effortless/TAC-OSM/blob/5ccb2e85875196415bb806a91a2f27fdb0733469/research/compact_ocr_003/mathematics/SOURCE_COVERAGE.json)

The pinned execution documentation records that the owner's Kaggle
credentials/protected environment previously worked. This assessment does
not ask for credential setup to be repeated. Current OCR admission, runtime,
evaluator separation and resource ceilings are the outstanding evidence;
an allocation approved for a different COG study is not an OCR allocation.

OCR competitiveness remains a separate question requiring matched real-data
training and independent accuracy/cost assessment against the registered
attention, GRU and convolution controls. This numerical repair establishes
no accuracy, throughput, energy, training-efficiency or commercial advantage.
