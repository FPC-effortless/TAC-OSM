# COMPACT-OCR-002 — COG and TAC recognizers at useful size targets

**Implemented; new necks untrained.** The complete image-to-CTC models run with official OCR-pretrained visual backbones and pass constructed forward/backward checks. There are no new OCR accuracy results, trained compact checkpoints, page-parser results, or experimental GPU runs in this change.

This is a separately identified continuation of COMPACT-OCR-001. The earlier 8M draft kept a D128 core and put roughly 94% of its parameters into FF layers. This revision scales useful visual/context capacity and uses measured native recognizer targets: **1,106,702** and **5,275,238** learned weights. Counts include the entire trainable visual backbone, every projection, sequence operator and final classifier; BN state is reported separately. No detector, layout model or parser is included.

## Complete implementations and exact counts

The six families are COG-derived HH, COG-derived Unified, TAC hybrid, bidirectional GRU, full noncausal rotary attention, and a depthwise-convolution CTC control. COG has no token-pair attention; the visual backbone retains its ordinary SE channel gates. TAC retains bounded local attention and must be called a hybrid.

| Family | Byte CTC tiny | Byte CTC small | Publisher alphabet tiny | Publisher alphabet small |
|---|---:|---:|---:|---:|
| COG-derived HH | 1,104,484 | 5,270,403 | 1,105,260 | 5,262,068 |
| COG-derived Unified | 1,106,485 | 5,276,397 | 1,107,714 | 5,269,258 |
| TAC hybrid | 1,106,981 | 5,269,105 | 1,105,930 | 5,271,338 |
| Bidirectional GRU | 1,105,525 | 5,277,529 | 1,105,614 | 5,263,502 |
| Full attention | 1,104,661 | 5,281,697 | 1,106,670 | 5,276,750 |
| Convolution | 1,104,989 | 5,283,601 | 1,105,374 | 5,264,910 |

All 24 complete models were instantiated with the pinned pretrained trunks. Whole-model spread within any size/track is below 0.28%; the largest individual target deviation is below 0.25%. No dormant tensor or filler parameter was added. The removed historical COG address-prefix coordinates are genuinely unused in the source and exact source-conversion parity was checked. [Complete parameter receipts](evidence/PARAMETER_COUNTS.json) record every component and selected width/depth/FF setting.

The two output tracks answer different questions:

- **Byte CTC:** 257 outputs, including blank. It allocates the freed multilingual-classifier budget to context modeling. Tiny COG uses D128 with 3 blocks; small COG uses D192 with 6 blocks. TAC uses D96 with 4 blocks and D192 with 4 blocks. Their FF expansions stay between 2x and approximately2.71x; their FF paths contain roughly 18–23% of the complete weights. UTF-8 representability is not multilingual OCR skill.
- **Publisher alphabet:** all 6,906/18,710 labels remain in their original order, and the exact final pretrained linear classifier is copied unchanged. Narrow new necks fit into the original context budget. Their output bottlenecks can limit effective classifier rank: tiny COG 32, tiny TAC 48, small COG 96, small TAC 64. Keeping classifier bytes and vocabulary does not preserve the original recognition function or prove retained language quality. This is a separate retention hypothesis.

The low-rank-classifier idea was audited but is **not** silently used. Tiny rank 32 keeps only 57.05% of the original classifier matrix's squared Frobenius energy. That is too substantial a change to treat as free capacity. [Static spectrum audit](evidence/classifier_static_spectral_audit.json) contains arithmetic, not OCR accuracy evidence.

## What changed in the architecture

Both sizes use the official PP-OCRv6 LCNetV4 backbone: 507,396 or 2,684,328 learned weights. The original LightSVTR/guide neck is absent from new candidates. Each has a counted input projection, its declared context operator, a counted output projection, and a parallel CTC readout. All backbone and head weights remain trainable; BN running statistics stay frozen.

COG and TAC use two shared-weight directional passes over each complete crop, followed by a counted learned fusion. This supplies both left and right visual context and approximately doubles their context computation. It does not double their parameter storage. The GRU has ordinary independent forward/backward recurrent weights; the attention control sees the whole crop. CPU speed is measured, not inferred from the word attention-free.

COG is an explicit parameterized derivative of the historical REPAIR-009 source at `832230478f5a2a59ca171ea5985b645e676f353f`. Its scan/delta/hard operators are unchanged, while width, depth, memory dimensions, visual interface and fusion are new registered choices. It is not claimed to be the latest canonical COG release. TAC reuses unchanged Block104 and kernels at `d2700f9b3864dab0d71a59a96643bbb72635f144`. [COG equations and checks](compact_ocr_v2/cog/DESIGN_AND_EVIDENCE.md) and [TAC source/reference checks](compact_ocr_v2/tac/README.md) explain those boundaries.

## Input geometry, masks and learning risks

Inputs are RGB crops converted to BGR, bilinearly resized with height 48 and width `clamp(ceil(48*w/h),16,3200)`, then normalized to [-1,1]. These choices use image dimensions only. Every new arm uses height-only (3,1) pooling, giving horizontal stride 4. Native publisher controls retain their original (3,2) pool and own processor policy.

The native horizontal pool would leave one registered TRAIN crop with 25 steps for a 32-step CTC alignment. The new common pool supplies 51 steps for that crop. Every one of the 11,135 TRAIN and 1,244 DEV crops now has feasible byte and publisher-alphabet CTC alignment; no row was excluded and no gold-dependent resizing was introduced. Every original image and transcript hash was verified. The data are still receipt-row crops with ASCII labels; they do not establish multilingual, page-layout or handwriting performance. See [input audit](evidence/REGISTERED_DATA_GEOMETRY.json).

The backbone contains global SE pooling, so masking only its output would be insufficient. The adapter slices each image to its true width before the backbone and batches only equal widths. It freezes BN statistics and pads feature sequences afterward. Mixers mask invalid features before temporal operators, including before linear projections that could otherwise receive NaN/Inf. New crop calls have no cross-crop memory.

Hard routing remains an empirical training risk. The full-model constructed CTC probe found zero initial gradients for some tiny COG slot-routing/payload tensors when those paths were unused. Unified's zero-initialized side output projection also gives zero first-batch gradients to its upstream side operators. These are recorded in [integrated checks](evidence/INTEGRATED_CHECKS.json); finite connected gradients are not a claim that every route learns, or that the model is competitive. Any future soft-routing warmup would be a separately named architecture/training ablation.

## Verification and reproducibility

Observed runtime: Python 3.12, official torch 2.9.1+cpu, transformers 5.25.0, safetensors 0.8.0. The actual 5.8.0 Transformers wheel lacks the required model modules despite an upstream overview's stated minimum. The installed 5.25.0 implementation matches the inspected source files. [Runtime lock](requirements.cpu.lock.txt) and [source notices](source_review/SOURCE_NOTICES.md) preserve the relevant identity.

Completed engineering checks include all 24 actual image→CTC forward/backward paths, finite parameter gradients, exact parameter totals, isolated valid crops under NaN/Inf padding, zero padded-pixel gradients, CTC repetition/UTF-8 handling, identical shared initializations, and unchanged CPU RNG state during construction. Maximum integrated valid-prefix log-probability discrepancy was 1.91e-6. Seven separate frontend tests compare against the native implementation, verify color/resize behavior, both pool policies and BN handling. COG source/math and TAC's independent literal recurrence reference have their own receipts. These are constructed fixtures; real-data information isolation, qualification and formal Lean/source correspondence remain separate obligations.

From this study directory, use the pinned CPU environment and run:

```bash
python download_assets.py --directory assets
python -m compact_ocr_v2.inventory --assets assets --output evidence/PARAMETER_COUNTS.json
OCR_V2_ASSETS=assets python tests/test_models.py
python -m compact_ocr_v2.cog.check_scaled_cog
python -m compact_ocr_v2.tac.check_math_reference
```

The asset downloader fetches only fixed public safetensors/configuration URLs and verifies all hashes. It never executes remote model code. Third-party checkpoint binaries and original data archives are intentionally outside git. It does not download a dataset or score text.

## Measured CPU engineering cost

All 52 isolated model/width cases completed: 24 new configurations and two unchanged native recognizers, each at image widths 320 and 1024. Each fresh process used one pinned logical CPU, FP32, batch one, three warmups and 25 timed forwards. The host reports an AMD EPYC 9V74 CPU; the PyTorch execution was eager, without compile or quantization. Inputs were constructed normalized pixels, not OCR samples.

At height 48 and width 320, the primary byte models measured:

| Family | Tiny p50 / p95 ms | Small p50 / p95 ms |
|---|---:|---:|
| COG-derived HH | 17.14 / 18.98 | 60.06 / 66.53 |
| COG-derived Unified | 20.74 / 22.34 | 67.19 / 74.45 |
| TAC hybrid | 35.64 / 42.81 | 70.15 / 72.95 |
| Bidirectional GRU | 16.02 / 18.30 | 45.62 / 47.81 |
| Full attention | 10.17 / 10.99 | 41.21 / 43.29 |
| Convolution | 10.56 / 13.21 | 42.01 / 47.63 |

COG and TAC have no current CPU latency advantage. COG needs a quality gain sufficient to justify its additional execution cost; TAC's tiny implementation has an even larger gap. Kernel/batching/export work could change these observations, but such an improvement has not been demonstrated here. Attention or convolution had the lowest median in all four research cohorts at width 320.

Unchanged native PP-OCRv6 tiny/small measured 7.63/42.48 ms p50 at width 320. Their original horizontal pooling yields 40 sequence steps, versus 80 in the new research models. These are explicitly different-geometry product references, not a controlled attribution of the whole speed difference to the sequence operator. The full-vocabulary research cohort and width-1024 results are in the [CPU summary](evidence/CPU_ENGINEERING_SUMMARY.md), [52-row CSV](evidence/CPU_ENGINEERING_SUMMARY.csv), and [complete raw evidence](evidence/CPU_ENGINEERING_PROFILE.json.gz).

Timings exclude loading, image decoding/resizing, CTC text decoding, detection, layout and page processing. They are not pages/second, optimized deployment latency, or evidence of recognition accuracy. Imported-runtime RSS was about 310–311 MiB, and total process peaks across cases were about 340–432 MiB. These include runtime/loading/allocator memory; neither figure is activation-only or the storage size of the model weights.

FLOP instrumentation ran but has material coverage gaps, including triangular solves and CPU fused attention. Its reported counts are partial and cannot establish the owner's compute-parity gate or a training-cost budget. A source-change interruption during the first attempt was preserved and excluded; all final observations used one frozen source snapshot.

## Competition and qualification

The closest tested-size references are PP-OCRv6 tiny and small recognition components. Native original checkpoints remain unchanged controls. docTR's 2.1M and 4.5M CRNN recognizers are useful neighboring product references, but their published word-crop numbers cannot be copied into this receipt-row protocol. OCRia-nano-1's 8.1M is a complete OCR-plus-layout pipeline, not the budget of one recognizer. [Source-backed competitive targets](source_review/COMPETITIVE_TARGETS.md) preserve that distinction.

The primary proposed byte experiment is six families × two sizes × three seeds (6201–6203): 36 fits. The publisher-alphabet designs are not silently added as another 36 fits to that budget. Their preservation claim needs separate multilingual held-out evidence. The same-data experiment and pretrained-product comparison must remain labeled separately because original vendor training exposure is not established and may overlap public data.

Competitive quality requires common locked images, transcripts and decoder rules; CER, exact recognition and digit/amount slices; receipt-cluster uncertainty and seed variation; and CPU latency, peak RSS and artifact bytes. A useful model must improve the measured quality/cost tradeoff against the strongest control. A small parameter total by itself is not a win.

The [guarded training worker](TRAINING_WORKER.md) and [draft protocol compiler](prepare_protocol_v2.py) are implemented. Forty negative-gate/literal-CTC checks verify refusal before data/model/optimizer access for unqualified inputs, the actual CTC loss/gradient path, frozen sample ordering, and metadata/ceiling validation. Two 18-arm draft manifests describe the proposed 36-fit byte study. All unresolved approvals, mathematical receipts, full-compute profiles, actual GPU runtime and resource ceilings remain explicit nulls. The worker does not read DEV or TEST, dispatch a job, sign evidence or silently fall back to CPU training.

**Zero new optimizer steps or real OCR scores have been produced.** Existing owner rules require actual source/math qualification, complete measured compute accounting, independent signed evidence, and the protected executor before scientific fitting/scoring. The source-owned environment patch in [source_review/launcher_patch](source_review/launcher_patch) fixes a concrete deterministic-CUDA/public-verifier-key interface issue without passing secrets or changing the signed gates. It does not create an evaluator, quota, or approval. The new protocol remains unqualified until those real prerequisites are satisfied.

### Archived raw evidence

Large raw JSON reports are stored as lossless `.json.gz` files. Run `python unpack_evidence.py` from the study directory to verify their compressed and original SHA-256 values and restore their exact executed bytes. The archive index is `evidence/COMPRESSED_EVIDENCE_INDEX.json`; summaries and source code remain directly readable.
