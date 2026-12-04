# OCR continuation — 2 December 2026

The continuation now has executable compact recognizers and independently reviewed engineering evidence. The historical OCR evidence is substantially more recoverable than the earlier model-export-only inspection showed. No new training or scientific OCR scoring has occurred.

## Historical result that survives verification

All six saved checkpoints have complete1,244-crop validation predictions. Their IDs, unchanged gold labels, prediction digests and reported metrics verify. All six decoder safetensors strictly load into their pinned original source with exact tensor equality and no missing/unexpected keys; no forward call is involved in that check. The public OCR003 inference helper is recovered, while the exact private OCR004/005 training runtime snapshots remain unavailable.

| Historical family, mean of two saved seeds | Character error | Word error | Exact crop accuracy |
|---|---:|---:|---:|
| TAC | 11.9453% | 28.9356% | 70.5788% |
| Transformer | 11.4528% | 27.6386% | 71.5836% |
| GRU | 11.8566% | 28.4884% | 70.3376% |

An exploratory paired bootstrap over100 receipts, with10,000 resamples, gives TAC−Transformer CER difference+0.4925percentage points and interval[+0.0237,+0.9500]. TAC−GRU is+0.0887points, interval[−0.3790,+0.5663]. These intervals condition on the two saved seeds and do not estimate seed uncertainty. They are unadjusted DEV reanalysis, not confirmatory architectural superiority. The practical inference is to retain both Transformer and GRU as serious controls; the recovered evidence supplies no demonstrated TAC advantage.

See `../ocr_recovery_20261202/RECOVERY_REPORT.md`, `RECOVERY_AUDIT.json`, `STRICT_DECODER_LOAD.json` and `PAIRED_RECEIPT_BOOTSTRAP.json` for exact evidence and limitations. The older TAC pipeline uses a frozen TrOCR visual encoder and attention; it must not be identified with the new historical HH/U visual derivatives.

## Compact study built

Five families now share a compact image stem and byte-CTC output head: historical HH visual derivative, historical U visual derivative, GRU, causal attention, and convolution. Two model budgets and three seeds produce30 instantiated configurations. Complete recognizers are within132parameters of one another at each budget. Source-intrinsic dormant HH/U rows remain explicitly counted. Allocated and estimated structurally active parameter parity both pass the1% numerical bound; complete compute parity remains unmeasured.

Seven integrated synthetic tests and a separate original-source math checker passed. Review corrected nonfinite padding leakage, oversized backing storage in returned caches, inconsistent step shape and unintended CUDA RNG seeding. Twenty constructed CPU-runner fixtures pass, including refusal of the standalone scoring CLI while protected executor integration is absent. No fixture result is represented as OCR accuracy or throughput.

The larger configurations need design review: at fixed historical width128,93.55–94.91% of their8M weights sit in FF layers. That budget explores FF capacity rather than larger COG state. Qualify the smaller comparison before spending on that larger design. Both budgets count crop recognition only; detection/layout/parser weights are absent, so these sizes are not a whole-system comparison to the8.1M headline.

## Data and execution limits

The restored TRAIN/DEV split comprises11,135 training crops from788 receipts and1,244 validation crops from100 receipts, with no cross-split shared crop or original-page hashes. The data geometry permits every registered CTC target without label-dependent resizing or silent exclusions. All supplied targets are ASCII. Page images, complete page references, Nigerian Pidgin image evidence and protected TEST results are unavailable in this scope.

TAC-OSM's current AGENTS/CHARTER and canonical parity gate require reviewed source/math registration, complete compute accounting, independently signed source/reward/access evidence and protected execution/evaluation before new scientific work. Frozen recovery replay plans to GitHub Actions at `AWAITING_OPERATOR_APPROVAL`. Fresh Tesseract validation remains `BLOCKED_EVIDENCE_OR_DESIGN` for the two recorded evidence/evaluator blockers. Both compact-study drafts fail preflight and retain unknown fields as nulls.

The draft fit worker binds source/configuration/data/order/precision/runtime/hardware/resource inputs, but the approved campaign launcher must still bind the reviewed commit and establish actual two-shard use. Its fixed CPU FP32 CTC loss avoids the documented deterministic CUDA CTC backward conflict; the cross-device gradient path and other CUDA kernels still require a permitted T4 fixture. Lean4 qualification and complete FLOP parity are OPEN. No trained compact weights, new competitor inference, public deployment, model promotion, paid compute or protected TEST read is claimed.
