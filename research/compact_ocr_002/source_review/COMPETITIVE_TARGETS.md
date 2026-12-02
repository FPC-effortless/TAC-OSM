# Size-matched OCR targets and pretrained implementation route

Observed 2026-12-02. This is a source, checkpoint, and static matrix audit. The two official safetensors checkpoints were downloaded in full and their SHA-256 values verified. No model was fitted, no OCR inference was performed, and no local quality or latency benchmark was run. Publisher quality figures below are context, not a head-to-head evaluation of Woyengi/ORLC.

Follow-on engineering work added `pretrained_paddle_frontend.py`: the native visual backbones now import and load successfully, and random/constant-pixel feature, gradient, padding, and preprocessing checks pass. Those checks do not score real OCR samples or execute an optimizer. See `FRONTEND_INTEGRATION.md` and `frontend_engineering_evidence.json` for the exact scope and pooling policies.

## Main conclusion

The most useful primary targets are **PP-OCRv6 tiny recognition at about 1.1M deployed weights** and **PP-OCRv6 small recognition at about 5.3M**, not the 1.5M and 7.7M detector-plus-recognizer pipeline totals. Official native Transformers-compatible safetensors checkpoints and official ONNX exports exist for both. We can use a real pretrained OCR visual backbone without inventing a Paddle-to-PyTorch conversion.

For the COG/TAC experiment, a defensible design is pretrained efficient vision features, a compact sequence module, and CTC deployment. The old D128 design allocating over 93% of its 8M weights to feed-forward expansions does not have a source-backed reason to be competitive. This is an architecture recommendation to test, not evidence of superior accuracy.

## Correct competitor scope

| Candidate | Recognizer size | Detector extra | Why include it | Quality evidence and limits |
|---|---:|---:|---|---|
| PP-OCRv6 tiny | Publisher 1.1M; safetensors non-buffer elements 1,106,702 | Publisher 0.43M | Closest ultra-small deployed OCR target; convolutional backbone with CTC, medium-teacher distillation | Publisher in-house recognition accuracy 73.5%; 49 languages. Not a public CORD result. |
| PP-OCRv6 small | Publisher 5.2M; safetensors non-buffer elements 5,275,238 | Publisher 2.48M | Strong small recognizer with efficient CNN plus LightSVTR | Publisher in-house recognition accuracy 81.3%; 50 languages. Not directly comparable with tiny on every language or with our DEV result. |
| docTR CRNN-MobileNetV3-small | Publisher 2.1M | Separate detector; DB-MobileNetV3-large is reported 4.2M | Native PyTorch OCR-pretrained CNN plus bidirectional recurrent CTC baseline | Published PyTorch CORD exact 93.91% on word crops, evaluated over train+evaluation subsets together; not our held-out row-crop protocol. |
| docTR CRNN-MobileNetV3-large | Publisher 4.5M | Separate detector | Useful size neighbor to PP-OCRv6 small, without a Transformer recognition neck | Published CORD exact 94.46%, same scope caveat. |
| docTR VIPTR-tiny | Publisher 3.2M | Separate detector | Additional efficient recognition architecture, if broader baselines are needed | Published CORD exact 93.08%, same scope caveat. |

Sources: [official PP-OCRv6 overview](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html), [tiny model card](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec), [small model card](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec), [versioned docTR benchmark documentation](https://mindee.github.io/doctr/v0.12.0/using_doctr/using_models.html).

The docTR timing figures 0.05/0.08 seconds per iteration are CPU **batch 64** results on an Intel i7-11800H, after warmup, not single-crop latency. Its documentation says both the training and evaluation subsets of CORD and FUNSD were used for the reported evaluation. Most recognition models use its French vocabulary and word crops. These are useful product baselines but cannot be placed in the same metric column as our exact row-level DEV score without rerunning a common evaluation.

## Exact exported artifact inventory

Read-only download of the safetensors JSON headers gives:

| Inventory | Tiny | Small |
|---|---:|---:|
| Safetensors stored F32 elements | 1,113,470 | 5,292,614 |
| BN running-statistic buffer elements | 6,768 | 17,376 |
| Non-buffer learned-weight elements | 1,106,702 | 5,275,238 |
| Pretrained visual backbone learned-weight elements | 507,396 | 2,684,328 |
| Final CTC classifier learned-weight elements | 559,386 | 2,263,910 |
| Other recognition-head learned-weight elements | 39,920 | 327,000 |
| Output classes | 6,906 | 18,710 |
| Safetensors weight file bytes | 4,474,264 | 21,204,736 |
| Official ONNX file bytes | 4,462,639 | 21,159,378 |
| Paddle static parameter file bytes | 4,420,410 | 21,074,618 |
| Paddle static graph stored elements | 1,104,494 | 5,267,630 |

Non-buffer counts classify named BN running means/variances separately and sum the remaining declared tensor shapes. They are not a claim about the number currently unfrozen in a training run. The Paddle static graph is structurally fused and therefore has a different stored-state inventory. The Hub's safetensors parameter total includes BN state; reporting it as precisely the number of trainable parameters would be inaccurate.

The weight file bytes exclude the dictionary, preprocessor, runtime, activations, detector, and optional orientation/unwarping modules. Complete machine-readable revisions, file sizes, hashes, and counting notes are in `PP_OCRv6_artifact_inventory.json`. Full safetensors file sizes and hashes were locally verified against Hub metadata. ONNX and Paddle binary hashes remain metadata only; those full binary files were not downloaded.

### Immutable model revisions

| Format | Tiny revision | Small revision |
|---|---|---|
| Safetensors | `6f2d2d51b4b4226d7a2329a02f416f4994106f3a` | `fe049fb103f57443fe8840c54ed06b702f3c1de5` |
| ONNX | `2612ab37152ae0a677521bae4e1e3d4fb4cf7c30` | `b8f84f0b80c529de40b4fbb3544b84fa7233a513` |
| Paddle static | `0736086f72f666350ebcdc0c3a504eeac89cdfad` | `bd619643acac4b9650c040234da8d944476ee3f1` |

Official model repositories:

- [Tiny safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors)
- [Small safetensors](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors)
- [Tiny ONNX](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx)
- [Small ONNX](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx)

All four official repository cards declare **Apache-2.0**. The inspected PaddleOCR and Transformers implementation files also carry Apache-2.0 headers. That establishes published code/model license metadata; it does not establish a complete audit of original training-corpus rights or exposure.

## Pretrained trunk integration: feasible, with specific constraints

Transformers current source has `PPOCRV6TinyRecForTextRecognition` and `PPOCRV6SmallRecForTextRecognition`. In both, `.model.backbone` is a separable PPLCNetV4 visual encoder. This is a much stronger starting point than randomly initialized four-layer vision trained only on 11k CORD crops.

Source pin: Transformers `2036246671d5b6ef627385f31a2d7f6477eb5d50`.

- [Tiny model implementation](https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_ocrv6_tiny_rec/modeling_pp_ocrv6_tiny_rec.py)
- [Small model implementation](https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_ocrv6_small_rec/modeling_pp_ocrv6_small_rec.py)
- [PPLCNetV4 implementation](https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_lcnet_v4/modeling_pp_lcnet_v4.py)

The safetensors files use exactly that model hierarchy, with names beginning `model.backbone...`. Follow-on engineering checks successfully imported and loaded the native backbones and established exact random-input feature parity with the native recognition frontend. This is not Paddle-versus-Torch numerical conversion parity or real OCR accuracy evidence. **The official overview's stated Transformers >=5.8.0 dependency is insufficient for these native model classes.** We downloaded and SHA-verified the actual PyPI 5.8.0 wheel: it contains none of the tiny/small recognition or LCNetV4 modules. The also-downloaded, SHA-verified **5.25.0** wheel contains all three modules and requires Python >=3.11. The earliest usable release was not exhaustively searched. Wheel inventories and metadata are saved locally. PyPI sources: [5.8.0 metadata](https://pypi.org/pypi/transformers/5.8.0/json), [current package metadata](https://pypi.org/pypi/transformers/json).

Specific integration details:

1. **Resolution, color, and pooling.** Published preprocessor configs use height48, nominal width320, padding, and a maximum image width3200. The actual processor explicitly flips RGB to BGR, uses bilinear resizing with antialias=False, and rescales/normalizes with mean/std0.5. The JSON's `do_convert_rgb:true` does not remove that later BGR conversion. The HF `.model` wrapper applies fixed `avg_pool2d((3,2))` to the last backbone feature map. The stem has horizontal stride4 and the final pooling reduces horizontal resolution by another factor2. The old height32 RGB input is not a drop-in replacement. Reuse the raw `.model.backbone(...).feature_maps[-1]` and define the new height/width reduction explicitly, or preserve official preprocessing for the baseline.
2. **Training/export behavior differs.** Paddle's recognition backbone uses adaptive pooling to `[1,40]` in training and fixed `[3,2]` pooling for evaluation/export. Do not copy this implicitly into a variable-width byte model. Explicitly validate CTC target feasibility, especially adjacent repeated symbols and multibyte targets.
3. **CTC outputs.** The published HF recognition heads apply softmax and return probabilities. A trainable COG/TAC adapter should return its own logits and apply log-softmax once for CTC. Do not pass already-softmax values through an assumed-logit pipeline.
4. **Actual tiny temporal computation.** Documentation says tiny has no encoder neck, but its deployed CTC guide contains a depthwise Conv1d of width5 and a pointwise Conv1d before the FC projection. It is not an absence of all temporal mixing.
5. **Vocabulary and capacity.** Roughly half the tiny model and 43% of the small model reside in the final multilingual classifier. Replacing it with a 257-class byte head releases substantial capacity, but the resulting model has not inherited tested 49/50-language recognition. UTF-8 representability alone does not demonstrate multilingual skill. Any claim of being better at the same size must state the evaluated language/task scope.
6. **Attention terminology.** The PPLCNetV4 trunk contains SE channel gates. The small recognition neck has noncausal self-attention. A COG head on the trunk removes token-pair attention from the recognition neck, but should not be described as using no attention of any kind without defining channel gating. Retaining the small LightSVTR neck is a hybrid, not a pure COG replacement.

### Keep alphabet-preserving and byte experiments distinct

The exact publisher class arrays are saved as `tiny_character_list.json` and `small_character_list.json`, extracted from the pinned official preprocessor configurations. In both, ID0 is the CTC blank marker `blank`; every remaining entry is exactly one Unicode code point; there are no duplicate entries; and every printable ASCII character is present. Space is class6905 for tiny and18709 for small. Preserve the list order, not a sorted or reconstructed alphabet.

For a publisher-alphabet track, the least disruptive first budget option is replacing the small model's ~327k neck while retaining its pretrained classifier. Tiny's non-classifier head has only39,920 parameters, so a similarly sized recurrent replacement would need a narrow bottleneck. This does not establish that it will beat the existing guide convolutions.

Low-rank classifier compression creates more space, but it is a separate accuracy-risk hypothesis. Static spectral measurements on the actual checkpoint matrices give:

| Classifier option | Classifier weights with one final bias | Parameters freed | Squared Frobenius energy retained |
|---|---:|---:|---:|
| Tiny original80-dimensional classifier | 559,386 | 0 | 100% |
| Tiny rank32 | 230,458 | 328,928 | 57.05% |
| Tiny rank64 | 454,010 | 105,376 | 88.43% |
| Small original120-dimensional classifier | 2,263,910 | 0 | 100% |
| Small rank64 | 1,223,830 | 1,040,080 | 81.61% |
| Small rank96 | 1,826,390 | 437,520 | 93.59% |

These are tensor arithmetic and SVD-spectrum results, **not OCR accuracy results**. Tiny rank32 has relative Frobenius reconstruction error65.54%; small rank64 has42.88%. A substantial matrix change cannot be described as a free improvement. The full unchanged pretrained classifiers remain necessary controls. ASCII-only CORD fine-tuning cannot establish preservation of non-ASCII classes after compression.

The byte track uses the same pretrained visual backbone with a different classifier and explicitly restricted evaluation scope. Keeping an alphabet with49/50-language classes also does not by itself prove retained accuracy across those languages.

Recommended first targets, explicitly proposals:

- Around **1.1M recognition weights**: tiny OCR-pretrained trunk (~0.507M weights), projection plus small COG/TAC sequence block, byte CTC. This leaves roughly half a million weights for meaningful sequence processing instead of huge FF-only expansions.
- Around **5.3M recognition weights**: small OCR-pretrained trunk (~2.684M), COG/TAC sequence module with moderate width/depth and 2–4x feed-forward expansion, byte CTC. Keep an unchanged LightSVTR/CTC control at the same visual initialization.
- Compare a full-context/bidirectional COG variant with the causal variant for offline crops. No streaming requirement is established, and existing CRNN and small PP-OCR recognize with noncausal context. A two-pass design must count both passes in CPU cost even if it shares weights.

## Public training recipe and what is not reproducible from it

PaddleOCR source pin: `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`.

- [Tiny training configuration](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/configs/rec/PP-OCRv6/PP-OCRv6_tiny_rec.yml)
- [Small training configuration](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/configs/rec/PP-OCRv6/PP-OCRv6_small_rec.yml)
- [Multi-head implementation](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/ppocr/modeling/heads/rec_multi_head.py)
- [Visual backbone and training/export pooling](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/ppocr/modeling/backbones/rec_lcnetv4.py)
- [Recognition documentation and training checkpoint links](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/docs/version3.x/module_usage/text_recognition.en.md)

Both public configs use 100 epochs; Adam beta1=.9/beta2=.999; cosine LR with 5 warmup epochs; L2 factor3e-5; RecConAug probability.5 with two extra crops; RecAug; width320 at heights32/48/64; first batch128 with variable batch sizing; maximum target length25; CTC plus NRTR losses. Tiny LR is0.001; small LR0.0005. Small LightSVTR has width120, depth2, and FF ratio2.0, rather than extreme expansion at fixed small hidden width.

The official docs state tiny is distilled from medium. The generic tiny YAML does **not** provide a complete distillation teacher/run recipe; its dataset list is a placeholder. No complete immutable original corpus manifest, exposure count, train-validation deduplication record, or exact released-checkpoint training run was established from the material inspected. Say **public architecture, inference weights, training checkpoints, and example training configuration; original corpus/exposure not established**. Do not call that exact from-scratch reproducibility, and do not assert all of the corpus is private merely because we did not locate it.

Training checkpoint URLs exposed by the official documentation:

- [Tiny pretrained training checkpoint](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams)
- [Small pretrained training checkpoint](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams)
- [Medium pretrained training checkpoint](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams)

These full training checkpoints were not downloaded or inventoried here.

### Training costs must remain visible

The published MultiHead returns only CTC output when not training. Its training graph additionally includes an NRTR projector and autoregressive decoder with width384, 12 attention heads, four decoder layers, and FF width1536. The quoted ~1.1M/~5.2M deployment sizes therefore cannot be used as total training parameter counts. If we add a training-only auxiliary decoder, record its exact parameters, teacher parameters, teacher generation cost, training FLOPs, and wall time separately from deployed student costs. The exact original released model's total training count remains unverified.

For COG/TAC, auxiliary AR training is an ablation candidate: the deployed student can remain parallel CTC. It is not a proven free accuracy improvement. Compare CTC alone, CTC plus auxiliary supervision, and distillation under documented data/exposure budgets.

The teacher's 6,906/18,710 character classes are not aligned with a 257-byte alphabet. Direct per-timestep KL on those logits is invalid. Use explicitly mapped/common-vocabulary distillation, alignment-aware methods, visual-feature distillation, or teacher transcripts re-encoded for the student. Any transcript supervision must remain confined to permitted training data. OCRia outputs with incompatible training restrictions must not be used as teacher data.

## docTR as an alternative pretrained source

docTR source pin: `5fc160542af7a3c0cf0d04ff063dca83a77aea2f`.

- [CRNN model source with checkpoint URLs and separable feature extractor](https://github.com/mindee/doctr/blob/5fc160542af7a3c0cf0d04ff063dca83a77aea2f/doctr/models/recognition/crnn/pytorch.py)
- [Public recognition training recipe](https://github.com/mindee/doctr/blob/5fc160542af7a3c0cf0d04ff063dca83a77aea2f/references/recognition/README.md)

The pretrained PyTorch CRNN has a separable `feat_extractor`, bidirectional LSTM decoder, and linear CTC classifier. The small/large pretrained checkpoint URLs in source are:

- `https://doctr-static.mindee.com/models?id=v0.3.1/crnn_mobilenet_v3_small_pt-3b919a02.pt&src=0`
- `https://doctr-static.mindee.com/models?id=v0.3.1/crnn_mobilenet_v3_large_pt-f5259ec2.pt&src=0`

The code is Apache-2.0. The exact original checkpoint corpus and distinct asset-license provenance were not completed in this audit. The public training script supports synthetic WordGenerator data and public datasets, but that is not proof of the original checkpoint's exact mixture. Its default French vocabulary and word-only/no-space assumption need an explicit adaptation for multiword receipt rows. The new official PP-OCRv6 safetensors route is more direct for the 1.1M/5.3M targets.

## How to make a competitive claim defensible

Run two separately labeled comparisons: same-data architecture experiments to test whether COG/TAC helps, and actual pretrained-product comparisons to test usefulness against available OCR models. A scratch-only 11k-crop experiment is not evidence of competitiveness with broadly pretrained products.

Use identical locked crops/transcripts and explicitly report alphabet coverage, unsupported samples, CER, exact match, digit/currency/identifier accuracy, and domain/language slices. The publisher PP-OCR internal accuracies and docTR CORD word-crop figures are not interchangeable. Pretrained exposure is not fully established, so a fresh held-out target-domain set is more credible than treating well-known public CORD as definitively uncontaminated.

Measure CPU batch1 and batch64, fixed hardware/thread counts, preprocessing and decoding, warm p50/p95, startup/loading, serialized artifact bytes, and peak RSS. Report one shared runtime comparison when possible plus each product's supported optimized runtime. A Python recurrent implementation versus optimized ONNX convolution is an implementation/runtime comparison as well as an architectural one. Do not claim superiority until a measured accuracy-latency-memory-size frontier supports it.
