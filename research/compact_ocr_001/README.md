# Compact OCR continuation — engineering candidate

**Status: implemented and checked on synthetic CPU fixtures; zero new fits and zero new scientific OCR inference runs.**

This study follows the recovered TAC-OCR004/005 evidence and the CPU OCR competitor register. It supplies five crop-recognition candidates, exact parameter inventories for a proposed30-fit matrix, source-preserving historical HH/U adapters, a guarded draft fit worker and honest incomplete registrations. It does not supply trained compact OCR weights, a detector, page parser, new benchmark scores or a qualified scientific comparison.

## What is implemented

All arms use the same RGB image stem, identical within-seed stem/readout initialization, a two-block feature mixer at width128, and a257-class CTC head (256UTF-8 bytes plus blank). The shared stem uses four3×3 convolutions, per-pixel channel normalization, height32 and horizontal stride4. It masks invalid columns after every stage, so right-padding—including nonfinite values—does not contaminate a valid crop prefix. Each crop starts with fresh state.

| Family | 1.5M target: complete recognizer parameters | 8M target: complete recognizer parameters |
|---|---:|---:|
| Historical HH visual derivative | 1,499,952 | 7,999,996 |
| Historical U visual derivative | 1,500,001 | 8,000,045 |
| GRU + CTC | 1,499,927 | 7,999,971 |
| Causal attention + CTC | 1,500,057 | 8,000,101 |
| Causal convolution + CTC | 1,500,059 | 8,000,103 |

Three seeds per family and budget (6101,6102,6103) give30 configurations. All30 were instantiated for counting. Allocated-parameter spread is0.00880% at1.5M and0.00165% at8M. The original HH/U source retains4,128 structurally dormant address/read-address coordinates; these remain in the deployed count and are separately disclosed. Accounting for them, estimated structural active-parameter spread remains below0.284% and0.054%, respectively. No padding parameters were added to match budgets. Count parity does not prove FLOP parity or authorize a fit.

The original HH/U source is pinned to `FPC-effortless/cdl-attention-experiment@832230478f5a2a59ca171ea5985b645e676f353f`, `research/hh-u-search-001/model.py`. Its SHA-256 is `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`. Original CogLayer, Side, scan and delta computations are unchanged. Visual input adaptation, CTC readout and returned-state compaction are explicit new components. The names do not designate the current canonical COG release. See [source and mathematics](protocol/HISTORICAL_SOURCE_AND_MATH.md).

## Design decisions that constrain interpretation

The two budgets change supported feed-forward widths while preserving the originalD128 core. About93.55–94.91% of the8M recognizers are feed-forward weights. That is a feed-forward scaling study, not increased COG memory capacity. Review the larger design before spending training compute; first qualify the smaller comparison. Changing core width or memory capacity would be a separately source-reviewed derivative.

Recognizer counts exclude detection, layout and document parsing. They must not be compared to a complete8.1M OCR/page pipeline as if the components were identical. Mixers are left-to-right causal over visual features; the common image convolutions see a bounded neighborhood, so the whole image model is not certified as strictly streaming.

All arms have the same data, proposed examples/steps and loss policy. Complete training FLOPs have not been measured. The owner's1% compute-parity rule is therefore still OPEN. Equal parameter totals or update counts are not substituted for measured compute.

## Recovered data boundary

The registered starter archive contains11,135 filtered training crops from788 receipts and1,244 validation crops from100 receipts. Original row order and manifest hashes are preserved. There are no shared sample IDs, document IDs, original page hashes or crop hashes across these two splits. All crops have sufficient time steps for the frozen byte-CTC geometry; no gold-dependent resizing or row exclusions are used.

The targets in these supplied splits are all ASCII. UTF-8 mechanics are tested, but this dataset cannot establish broader language, Nigerian Pidgin or handwriting coverage. Original page pixels and complete page transcriptions are absent. No page benchmark or protected TEST reading is part of this package.

Required existing files remain in their original user archive collection:

- `TAC_OCR002_CORD_Starter_Data.zip`, SHA-256 `7dd4c52f306c98756997b7dfc7a92aff1b30ade2ef60888b55438b658044c87d`.
- Filtered training JSONL, SHA-256 `fc9ec2b19ffadfe60159150bc276f55fe9cfef3f27f99cf2e6b8fa03f2967eae`.
- Original validation JSONL, SHA-256 `8f69202910c61f17e2854fc695b91ac44b746febfe8b4fe628bf0615bdaaefe4`.

The recovery scripts reconstruct the exact filtered training manifest using the12 recorded receipt exclusions. Data images, labels and pretrained weights are not embedded in this source review.

## What was actually verified

`evidence/PARAMETER_COUNTS.json` contains all30 instantiated configurations. Ten distinct counts also pass the owner's canonical count-only validator. Both full comparison drafts correctly fail preflight and remain visibly blocked.

Seven integrated synthetic tests cover finite CTC gradients at both actual budgets, cache/chunk/prefix consistency, within-seed shared initialization, CPU RNG preservation without seeding CUDA, adversarial padding, crop-state resets and CTC byte/repeat handling. No optimizer step occurs in these tests. The separate historical-source checker verifies exact reference hidden/state parity, chunk/step errors below2×10⁻⁶, unchanged earlier prefixes, full/chunk surrogate-gradient agreement and compact inference-state storage. Inference state occupies5,120bytes/example forHH and5,248 forU in those fixtures, excluding activations, temporary buffers, allocator overhead and autograd storage.

Review corrected three material implementation problems: NaN/Inf surviving multiplicative padding masks; cached tensor views retaining a whole chunk's backing storage; and component initialization inadvertently reseeding CUDA. The control `step` API was also made consistent across families. The checks do not prove OCR quality, generalization, a smooth gradient for hard routing, a formal Lean4 bridge, export correctness, quantized accuracy or production throughput.

## Reproduce engineering checks only

The observed runtime is Python3.12 with official CPU `torch==2.9.1+cpu`, safetensors0.8.0, NumPy2.3.5 and Pillow12.0.0. It differs from the historical saved2.11.0 training receipt; strict loading passed, but numerical replay identity across runtime versions has not been shown. `requirements.cpu.lock.txt` records the complete observed environment.

From this directory, in that isolated runtime:

```bash
python -m unittest discover -s tests -v
python -m compact_ocr.inventory --output evidence/PARAMETER_COUNTS.json
python compact_ocr/check_historical_mixer.py
python audit_data.py --archive /path/TAC_OCR002_CORD_Starter_Data.zip --train-manifest /path/train_filtered_ocr004.jsonl --validation-manifest /path/validation_original.jsonl --output evidence/REGISTERED_DATA_AUDIT.json
python prepare_protocol.py --train-manifest /path/train_filtered_ocr004.jsonl
```

These commands do not train or score an OCR model. The data audit reads registered TRAIN/DEV inputs and checks original bytes and geometry only.

## Fit worker and unresolved execution requirements

`compact_ocr/training.py` implements the proposed15-epoch,64-example,FP32 AdamW worker. It binds source and worker-contract digests, exact runtime versions, registered family/seed/FF dimensions, allocated counts, complete archive and crop hashes, sample order, exposures, hardware and a finite wall ceiling. It requires the owner's canonical signed architecture-comparison preflight and exactly two observedT4 devices. It is not a campaign launcher, and observing two devices in one worker does not prove both shards were used. The approved external executor must attest both shards and the reviewed source commit.

The worker uses identical CPU FP32 CTCLoss with a differentiable copy from GPU logits, because PyTorch2.9 documents CUDA CTC backward as incompatible with strict deterministic mode. This CPU-loss/GPU-gradient bridge and all other CUDA paths still require a permitted T4 engineering fixture. No GPU execution was possible in the current environment. See [PyTorch's determinism contract](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html) and [CTCLoss shapes/length requirements](https://docs.pytorch.org/docs/2.9/generated/torch.nn.CTCLoss.html).

The worker does not support resume or automatic retry. It writes incomplete status on errors, preserves logs and atomically publishes only a final safetensors checkpoint. Final scientific qualification and evaluation belong to a separate trusted evaluator. The worker neither opens DEV/TEST nor promotes a fit to a quality result.

The two `FAIR_COMPARISON.DRAFT.json` files intentionally contain nulls for unmeasured or unavailable evidence, and `execution_status=DRAFT_BLOCKED`. Owner requirements in [AGENTS.md](../../AGENTS.md) and the research parity rules remain in effect:

1. Review and freeze the actual source/math registration, including the Lean4-to-executable bridge.
2. Measure full FLOPs and satisfy the registered parameter/data/compute/evaluation contract.
3. Obtain independently signed source, reward/goal separation and access evidence from the trusted evaluator; no agent-created signing key or invented receipt is supplied.
4. Register evaluation identities without opening protected TEST, qualify the T4 runtime, set actual resource ceilings and approve the protected compute route.

The canonical attestation currently binds source/study/variant-seeds rather than every worker file. Local hash consistency is useful but cannot replace an approved executor binding the reviewed commit. These gaps are documented so a draft cannot be mistaken for a launch-ready study.
