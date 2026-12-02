# Pretrained visual frontend integration

## Files and interface

Implementation: `pretrained_paddle_frontend.py`.

```python
from pretrained_paddle_frontend import PretrainedPaddleFrontEnd, preprocess_rgb_crops

frontend = PretrainedPaddleFrontEnd("tiny", assets_dir, load_pretrained=True, horizontal_pool=1)
images, widths = preprocess_rgb_crops(list_of_rgb_uint8_crops)
sequences, lengths = frontend(images, widths)
# sequences: [batch, max_observed_time, frontend.output_channels]
# lengths: int64 [batch], measured after native backbone and fixed (3, horizontal_pool) pooling
```

`kind` accepts `tiny` or `small`. `output_channels` is160 or384. Direct forward input is floating point normalized BGR with shapeB,3,48,W; widths are the true resized widths before batch padding. This contract keeps dataset/preprocessing decisions visible rather than inferring valid pixels from their values.

`horizontal_pool=2` is the default and exactly preserves the native recognition wrapper's pooling. The new study can explicitly choose `horizontal_pool=1` for every experimental arm to retain more visual time steps without label-dependent resizing or exclusions. At pixel width201, the observed sequence length is51 with pool1 rather than25 with pool2. Model parameter counts are unchanged. The extra sequence processing must remain visible in latency/compute measurements. `frontend.engineering_receipt()` exposes the chosen policy, parameter counts, and checkpoint provenance.

The adapter loads the LCNetV4 backbone only. It contains no LightSVTR, CTC classifier, or NRTR decoder. It preserves the backbone's existing SE channel gates. It never downloads anything at runtime and never executes checkpoint-provided code. Safetensors loading reads only the `model.backbone.*` tensors after whole-file SHA-256 verification. Config files are independently pinned by SHA-256; missing or unexpected non-tracking state keys cause an error.

Assets may use the audited flat names (`tiny_config.json`, `tiny_model.safetensors`, etc.), `assets_dir/tiny/config.json` and `model.safetensors`, or a single conventional HF model directory. The original complete checkpoint files must be retained for checksum verification, although only the backbone tensors are loaded.

## Parameter and batch behavior

| Backbone | Trainable weights | Output channels |
|---|---:|---:|
| Tiny | 507,396 | 160 |
| Small | 2,684,328 | 384 |

All backbone parameters, including BN affine weights, remain trainable. `.train()` forces only BN running statistics to remain in evaluation mode. The adapter enforces that invariant again at forward time in case a child BN mode was modified separately.

Every crop is sliced to its true width before entering the backbone. Only identical true widths share a visual forward call. This prevents convolutions and global SE pooling from seeing batch image padding. Features are padded only after the visual backbone and fixed(3,horizontal_pool) pooling; downstream COG/TAC blocks must respect the returned sequence lengths. Sequence tensor capacity equals the maximum observed valid length among the current batch items. A protocol probe that needs stable capacity when slicing a batch item must pad the returned sequence tensor to its explicit probe capacity while retaining the true lengths; it must not reintroduce image padding into the visual model.

The helper accepts raw RGB uint8 PIL/NumPy/Torch crops, resizes each independently to height48, flips RGB to BGR, and normalizes `(value-127.5)/127.5`. It uses bilinear resize with antialias=False. Width is the ceiling of the scaled aspect ratio, clamped to[8,3200] by default. It deliberately omits the publisher processor's minimum-width320 image padding; this is an explicit new-model preprocessing policy, not a claim of equivalence to the publisher's complete default pipeline. The unmodified publisher model/processor should remain a separate product baseline.

## Dependencies and verification

The verified local Transformers5.25.0 wheel and its required dependencies were installed into `/workspace/scratch/a8afdf33fe2e/ocr_env`. Torch remained2.9.1+cpu, and no torchvision or CUDA dependency was installed. `pip check` reports no broken requirements. The native model classes import and load successfully.

Run the engineering checks with:

```bash
/workspace/scratch/a8afdf33fe2e/ocr_env/bin/python /workspace/scratch/a8afdf33fe2e/ocr_competitive_targets_v2/test_pretrained_paddle_frontend.py
```

The seven checks cover:

- Exact installed official source blob hashes and trainable backbone counts.
- Exact feature parity with the native PP-OCRv6 recognition-model frontend at input widths8,77,143,320 for both sizes.
- Exact pool1 feature parity with the actual native backbone followed by avg_pool2d((3,1)), including odd widths5,9,77,143,201, and unchanged parameter counts.
- Invariance to arbitrary image padding and independent batch mates.
- Zero gradients in padded input columns, nonzero valid input/BN affine gradients, and unchanged BN running statistics.
- Known-color BGR normalization, aspect-ratio rounding, width caps, and independent per-crop preprocessing.
- Rejection of wrong input height, floating-point widths, out-of-bounds widths, and modified config files.

All seven passed. Padding invariance, gradient masking, and BN behavior are checked under both pooling policies. `frontend_engineering_evidence.json` contains exact observed lengths/shapes, maximum numerical differences, runtime versions, and scope. Only random or constant constructed pixels were used. No real OCR sample was scored, no optimizer ran, and no OCR accuracy claim follows from these checks.

## Primary sources

- Tiny model: https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors/tree/6f2d2d51b4b4226d7a2329a02f416f4994106f3a
- Small model: https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors/tree/fe049fb103f57443fe8840c54ed06b702f3c1de5
- Backbone: https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_lcnet_v4/modeling_pp_lcnet_v4.py
- Native tiny wrapper: https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_ocrv6_tiny_rec/modeling_pp_ocrv6_tiny_rec.py
- Native small wrapper: https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_ocrv6_small_rec/modeling_pp_ocrv6_small_rec.py
- Publisher processor: https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_ocrv6_small_rec/image_processing_pp_ocrv6_small_rec.py

Preserve `SOURCE_NOTICES.md`, the original model cards, and `transformers_5_25_0_LICENSE.txt` when packaging an adapted implementation.
