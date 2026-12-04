# Upstream source and checkpoint notices

This source review records exact official checkpoint metadata. The binary checkpoints remain outside git and are fetched by `../download_assets.py` with immutable revisions and verified byte hashes. Downloading or statically inspecting them does not imply new OCR accuracy results.

## PaddlePaddle PP-OCRv6 checkpoints

- Tiny source: https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors/tree/6f2d2d51b4b4226d7a2329a02f416f4994106f3a
- Small source: https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors/tree/fe049fb103f57443fe8840c54ed06b702f3c1de5
- The publisher's model-card license metadata is Apache-2.0.
- Original model cards remain available at the pinned repositories above; they were read during the audit.
- Both complete checkpoint files were downloaded unchanged and SHA-256 verified. See `../evidence/PP_OCRv6_artifact_inventory.json` and the runtime constants in `../compact_ocr_v2/frontend.py`.
- Class arrays were extracted without reordering from their pinned preprocessor configurations.
- No claim is made that the original complete training-data mixture or rights provenance has been audited.

## Transformers implementation

- Source: https://github.com/huggingface/transformers/tree/2036246671d5b6ef627385f31a2d7f6477eb5d50
- Static implementation inspection used official source and the SHA-verified PyPI5.25.0 wheel. Its PP-OCRv6 tiny, small, and PPLCNetV4 modeling files have the same Git blob hashes as the pinned source.
- Upstream modeling-file copyright notice: Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team. All rights reserved.
- Code license: Apache License2.0. The complete license distributed with the wheel is preserved as `../licenses/transformers_APACHE_2_0.txt`.
- The older5.8.0 wheel was also inspected; it does not contain these model modules. It is not a dependency of this package.

## Adaptation status

No upstream Python model source was modified in this research directory. Classifier rank budgets and spectra are calculations over the unchanged weight matrices. No compressed checkpoint was produced here. A separate new frontend wrapper imports the unchanged official implementation and loads the pinned visual-backbone weights. Random/constant-pixel engineering forwards and gradient checks were performed; no real OCR sample was scored and no optimizer or training run was executed.
