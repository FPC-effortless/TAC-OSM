# Independent source review: compact OCR preparation

Review scope: source inspection and the recorded synthetic engineering checks. No real-data model inference, scientific evaluation, fitting, OCR-label access or external publication was performed by this review.

## Compact recognizer integration

Reviewed `ocr_compact_001/compact_ocr/models.py`; SHA-256 `d080362319fcec7bcf0f88190b25933ac6a74ad96ea82342ac6b42e4c0eb4620` at review.

**Source identity and counts are consistent.** The HH/U adapter instantiates the exact historical source blocks at D128. The registered source embedding/probe removal and retained dormant rows match the explicit count formula. The actual shared frontend has241,536 parameters; the257-class readout has33,153. Full recognizer count receipts include both. None includes a detector or page parser.

The4,128 inherited discarded address/readaddr coordinates are still allocated and counted, with a separate receipt field. This supports “no newly added padding parameters.” It does not support “every parameter receives a useful gradient” or “all counted dimensions are active.” All added budget-matching FF dimensions are ordinary declared FF parameters. The8M models mainly increase FF capacity; width128/state capacity remain fixed.

**Causality is accurately scoped to the sequence mixer.** GRU and left-padded Conv1d use past state; the attention path uses a correctly offset allowed mask and RoPE positions when a prefix cache exists. The shared image frontend has bounded image lookahead and is not an image-prefix causal model. PixelLayerNorm and masking after each strided layer prevent padding columns from contaminating valid outputs in later convolutions. True lengths use ceil(width/4).

**Initialization claims should remain narrow.** Independent component seeds make frontend and readout tensors identical within each seed, and the supplied test checks tensor equality. HH and U mixer backbones are not guaranteed to have identical shared tensors when their FF widths differ. Treat this as a model-family comparison, not an isolated causal effect estimate for adding Side to the same initialized backbone. A separately designed HH/U mechanism ablation could copy/slice shared tensors.

Two concrete interface/storage findings were raised and source fixes verified:

- ControlMixer.step originally returned[B,1,128] for a[B,128] input, while the historical mixer returned[B,128]. It now returns the corresponding input rank consistently.
- A Conv1d cache slice originally retained a whole joined feature chunk. It now clones its two cached positions. The historical adapter now recursively clones returned state tensors without detaching gradients. Synthetic source/chunk/step and across-chunk gradient checks passed after this fix. Attention intentionally retains the complete prefix cache and must not inherit a constant-memory claim.

Root's final integrated verification remains the authoritative gate for the combined package; this review does not claim it reran that suite.

## CPU baseline preparation

Reviewed:

- `ocr_cpu_baseline/baseline.py`, SHA-256 `2d202bb3a49ec9622bd262d084ea8a04c949d778a49f43bffb31e7e42338d7aa`.
- `ocr_cpu_baseline/ci_preflight.py`, SHA-256 `74d22b45adb5ac7f36b5af5a57d3530f952c21285d1039a4f3fe53c6b31d3c95`.
- `ocr_cpu_baseline/PROTOCOL.json`, SHA-256 `53d744125baa9e87df5ef3054378445968fcb3f9799b19659d6c86aff545a7a1`.

**Output and denominator handling support the declared metric definitions.** adapt_stdout removes exactly one final LF after strict UTF-8 decoding. It preserves spaces, CR, additional LF and formfeed. Original raw bytes and their hashes are retained, so the boundary is inspectable. Invalid UTF-8, nonzero exit and timeout use an empty prediction. All corresponding original gold character/word and region denominators remain in corpus aggregation. CER/WER are ratios of sums, not mean per-crop ratios. Document bootstrap resamples aggregate whole-document counts, preserving crop clustering.

The pipeline fixture tests a success and process failure in one complete population, retains raw output, and confirms the failed row remains in its denominator. No real OCR was run by this review.

**The CI preparation guard does not authorize execution.** It validates the canonical decision schema/kind/backend, preserves blocker lists, distinguishes an exit0 planner from an unblocked design, returns2 for a blocked design, and always reports evaluation_authorized=false. It never invokes OCR or dispatches an evaluation.

The direct runner remains callable and has no internal approval/evidence verification. Its documented safety boundary is a separate future protected repository executor. Accordingly, call this a preparation guard, not an already enforced execution authorization boundary.

### Two follow-ups reported to the root

1. `validate_protocol` checks selected frozen fields but not `target_normalization` or `confidence_interval`. A mutated protocol could describe different settings while the runner continues using its fixed metric/bootstrap defaults. Validate those declared settings exactly or bind the complete protocol digest.
2. `incomplete.json` is currently emitted only for total-wall-budget exhaustion. A subprocess-launch or I/O exception can leave a partial directory without that promised marker. No full summary is falsely produced, so this does not bias an emitted full-corpus score; it is an artifact/accounting completeness issue. Preserve an incomplete marker for unexpected failure paths if the README continues to promise it for every incomplete population.

These findings do not justify running a scientific evaluation. No quality comparison, source separation attestation or protected execution approval was established here.
