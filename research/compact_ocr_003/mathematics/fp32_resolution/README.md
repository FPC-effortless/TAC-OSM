# COMPACT-OCR-003: CPU FP32 normalization reference correction

## Outcome

The independent reference now represents the tested PyTorch CPU frozen
BatchNorm forward arithmetic and first-order backward rule. The complete
24-configuration comparison passes in FP32 and FP64 with oneDNN enabled
and disabled: **48/48 cases in each setting, 96/96 corrected cases total**.
All original tolerances are unchanged. Production model, initialization,
training worker, assets, and earlier numerical evidence are unchanged.

This closes a reproducible local gradient discrepancy through a source-backed
reference correction. **The exact historical machine state was not recovered,
and its original numerical values were not reproduced.** The original failed
receipt remains failed and is preserved byte for byte. Current CPU results
do not qualify CUDA, all-input equivalence, training, or OCR accuracy.

Base source: `5ccb2e85875196415bb806a91a2f27fdb0733469`, the inspected head of
[PR 743](https://github.com/FPC-effortless/TAC-OSM/pull/743).
The unchanged underlying COMPACT-OCR-002 implementation is also checked
against its published source manifest before every complete-graph run.

## Reproduction and the historical result

The target is the tiny publisher-alphabet COG Unified model, parameter
`frontend.backbone.encoder.blocks.0.blocks.0.token_squeeze_excitation.convolutions.0.weight`,
coordinate `(6, 11, 0, 0)`. The tensor has 576 elements. This model has
184 learned parameter tensors and 1,107,714 learned parameter elements.

| Setting | Original centered reference: absolute coordinate error | Corrected independent reference: absolute coordinate error |
|---|---:|---:|
| Historical published runtime | 0.0002368539571762085; one failing SE element | Exact historical replay not established |
| Current host, oneDNN enabled | 0.00003435462713241577; passes | 0.00000467151403427124; passes |
| Current host, oneDNN disabled | 0.0005202591419219971; fails | 0.00002232193946838379; passes |

The first unmodified replay passed all 48 cases on this host. That result is
preserved as `ORIGINAL_REPLAY.json`; it is not presented as reproducing the
historical failure. The historical receipt lacks complete CPU/library
identities and instantiated input/model-state hashes, so exact historical
fixture-byte identity cannot be independently established from it.

Disabling oneDNN is an explicitly labeled convolution-backend diagnostic.
It uses the **same input bytes and all the same initialized model-state
bytes** as the enabled run. The original reference then fails in 10 elements
of the same SE tensor, including the historical coordinate. The corrected
reference removes all those failures. The whole suite changes from 47/48
to 48/48 in that setting. No input, parameter, seed, tolerance, model,
target, or checkpoint was adjusted to obtain the pass.

The fixed fixture recipe remains model seed `6201`, pixel seed `9350`,
normalized image shape `[2,3,48,41]`, true widths `[25,37]`, and CTC labels
`[[2,2],[3,4]]`. NaN/Inf values remain in padding to test exclusion.
`FP32_INPUT_FIXTURE.safetensors` stores these constructed inputs, widths,
targets, and target lengths. It contains no model weights. Per-state tensor
hashes are in the arithmetic diagnostic; complete-suite receipts also bind
each configuration to its input and aggregate state hashes.

## Why the old reference differed

The preserved centered expression was

\[
y=((x-\mu)\,\operatorname{rsqrt}(v+\epsilon))\gamma+\beta.
\]

The native CPU kernel first collects an affine scale and offset:

\[
a=\operatorname{invstd}_{f}\gamma,\qquad
b=\operatorname{fma}(-\mu,a,\beta),\qquad
y=\operatorname{fma}(x,a,b).
\]

These are equal over real numbers, but their FP32 intermediate roundings are
different. The compiled CPU behavior observed here includes fused
multiply-add operations. The independent reference expresses them with
`torch.addcmul`. It calls no BatchNorm forward, BatchNorm backward, or
normalization module forward. Shared elementary tensor operations remain
part of the explicitly declared trust boundary.

Simply regrouping the forward is insufficient to model the source backward.
For frozen statistics, the tested native backward forms

\[
r_b=\operatorname{cast}_{d}\left(\operatorname{rsqrt}
  (\operatorname{FP64}(v)+\epsilon)\right),\qquad
g_x=(g_y r_b)\gamma.
\]

The source uses a double epsilon in this backward expression, unlike the
forward's input-precision addition. The two multiplications in `g_x` are
also deliberately ordered. Affine gradients are independently expressed as

\[
g_\gamma= r_b\sum_{n,h,w}(x-\mu)g_y,\qquad
g_\beta=\sum_{n,h,w}g_y,
\]

with input-precision spatial reductions followed by FP64 accumulation of
batch partials. The independent within-plane reduction tree is not the
native vector reduction tree. Its remaining differences are measured under
the original tolerances; all-shape bitwise parameter-gradient equivalence
is not claimed.

The old centered implementation is retained as
`literal_frozen_batch_norm`. A custom autograd function supplies the
explicit first-order finite-source rule. This describes the implementation's
AD convention, not the literal derivative of a discontinuous rounding map.
No higher-order AD qualification is claimed.

### Arithmetic ablation at the sensitive coordinate

| Reference arithmetic | oneDNN enabled error | oneDNN disabled error |
|---|---:|---:|
| Original centered expression | 3.4354627e-5 | 5.2025914e-4 |
| Affine forward, separate multiply/add, ordinary AD | 1.7663091e-4 | 8.2999468e-5 |
| Affine forward with FMA, ordinary AD | 2.6911497e-5 | 3.8951635e-5 |
| Independent affine/FMA forward and explicit source AD | 4.6715140e-6 | 2.2321939e-5 |
| Native BN diagnostic control | 4.6715140e-6 | 2.2321939e-5 |

The final row remains a diagnostic control with weaker independence. It is
not the implementation used by either corrected acceptance suite. The
diagnostic's PASS also requires forward and CTC loss correspondence, not
only gradients. Raw results are `NORMALIZATION_ABLATION*.json`.

## Source correspondence is not improved exact-real accuracy

The original FP64 suite generates random pixels directly in FP64 and
therefore uses different pixel values from its FP32 suite. This investigation
additionally casts the **same FP32 pixels and weights** to FP64.

For that controlled fixture, native FP64 and both independent FP64
formulations agree within the unchanged FP64 tolerance. On the enabled
backend, the target native FP64 gradient is `-0.013717926035918648`;
the native FP32 gradient is `-0.013928450644016266`. The corrected FP32
reference is closer to native FP32, but is slightly farther from this FP64
value than the original centered reference. Thus the repair improves
implementation correspondence, not established numerical accuracy of the
production model.

An additional cancellation example makes the distinction explicit: the
native affine evaluation and corrected reference match, while the centered
expression is closer to the FP64 real-equation result. No production
normalization change is justified by these tests alone.

## Executed acceptance

The elementwise rule remains `abs(actual-reference) <= atol + rtol*abs(reference)`.

| Precision | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| FP32 | 2e-4 | 2e-3 |
| FP64 | 1e-7 | 1e-5 |

| Check | Result |
|---|---|
| Complete graph, oneDNN enabled | 24/24 FP32 and 24/24 FP64 pass |
| Complete graph, oneDNN disabled | 24/24 FP32 and 24/24 FP64 pass |
| Original centered negative control, oneDNN disabled | 23/24 FP32; 24/24 FP64; expected exit 1 |
| Training/evaluation forward branches, CTC loss, all learned and input gradients | Checked in every complete case |
| Padding input gradients | Exactly zero in all corrected cases |
| Primitive BN comparisons: 3 shapes/seeds, 2 dtypes, 3 dispatch profiles | 18/18 pass |
| Primitive forward and input gradients in those cases | Bitwise equal to native |
| Primitive weight/bias gradients | Pass unchanged tolerances; reduction differences recorded |
| FP64 input/weight/bias finite-difference check | 3/3 dispatch profiles pass |
| Native BN entry points disabled during independent execution | Pass in all 3 primitive profiles |
| Noncontiguous backward input rejected | Pass in all 3 primitive profiles |
| Preserved HardSigmoid/ReLU activation AD check | 4/4 exact matches |
| Optimizer steps / real OCR samples scored / GPU submissions | 0 / 0 / 0 |

The largest gradient error divided by its elementwise allowance is
`0.2338643074` with oneDNN enabled and `0.3010045886` with it disabled.
An absolute error exceeding `atol` alone is not a failure when its relative
allowance covers it. Each 48-case suite compares 153,072,490 parameter-gradient
elements in total, counting repeated models/precisions, plus input gradients.

The corrected maximum forward log-probability errors are `4.76837158203125e-6`
in FP32 and `5.329070518200751e-15` in FP64. These are observations on the
constructed fixtures, not global numerical bounds.

## Source and runtime provenance

Recovered dependencies are PyTorch `2.9.1+cpu`, Transformers `5.25.0`, the
original locked dependencies, the source-hash-checked LCNet implementation,
and both exact public safetensors assets. `ASSET_RECOVERY.json` records their
immutable publisher revisions, sizes, and SHA-256 identities.

The installed Torch build reports git revision
`5811a8d7da873dd699ff6687092c225caffcf1bb`. The prior report cited
`d38164a545b4a4e4e0cf73ce67173f70574890b6`. The relevant BatchNorm kernel
and normalization dispatcher are byte-identical between these revisions;
`ACTUAL_BUILD_SOURCE_COMPARISON.json` retains that verification. Reviewed
upstream source, Git-blob provenance, and the PyTorch license are under
`upstream/`.

Primary source:

- [CPU BatchNorm kernel](https://github.com/pytorch/pytorch/blob/5811a8d7da873dd699ff6687092c225caffcf1bb/aten/src/ATen/native/cpu/batch_norm_kernel.cpp)
- [Normalization dispatch and scalar fallback](https://github.com/pytorch/pytorch/blob/5811a8d7da873dd699ff6687092c225caffcf1bb/aten/src/ATen/native/Normalization.cpp)

`RUNTIME_IDENTITY.json` includes the actual CPU/build description and hashes
of three Torch shared libraries. `requirements.executed.cpu.txt` records
the installed package versions. AVX512, AVX2, and DEFAULT were dispatch
overrides on this **one host/build**, not three independent computers.

The helper refuses unqualified Torch revisions, dtypes/devices, thread
counts, noncontiguous NCHW inputs/output gradients, singleton spatial planes,
and mutable running statistics. These guards delimit the checked reference;
they do not establish equivalence on every host reporting the same version.
CUDA, channels-last, mixed precision, train-mode BatchNorm and higher-order
gradients remain outside this qualification.

## Reproduce without training

Use the correction checkout identified in the delivery. From its repository
root, create an isolated Python 3.12 CPU environment and recover public assets:

```bash
python3.12 -m venv .venv-ocr-cpu
OCR_PYTHON=.venv-ocr-cpu/bin/python
"$OCR_PYTHON" -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
"$OCR_PYTHON" -m pip install -r research/compact_ocr_002/requirements.cpu.lock.txt
"$OCR_PYTHON" research/compact_ocr_002/download_assets.py --directory research/compact_ocr_002/assets
```

Run the complete corrected comparisons with new output paths:

```bash
"$OCR_PYTHON" research/compact_ocr_003/mathematics/check_whole_graph.py \
  --source research/compact_ocr_002 --assets research/compact_ocr_002/assets \
  --output numerical_replay/corrected.json

"$OCR_PYTHON" research/compact_ocr_003/mathematics/check_whole_graph.py \
  --source research/compact_ocr_002 --assets research/compact_ocr_002/assets \
  --disable-mkldnn --output numerical_replay/corrected_no_mkldnn.json

"$OCR_PYTHON" research/compact_ocr_003/mathematics/check_independent_batch_norm.py \
  --output numerical_replay/bn_primitives.json

"$OCR_PYTHON" research/compact_ocr_003/mathematics/diagnose_normalization_rounding.py \
  --source research/compact_ocr_002 --assets research/compact_ocr_002/assets \
  --disable-mkldnn --same-fixture-fp64 \
  --output numerical_replay/normalization_diagnosis.json \
  --fixture-output numerical_replay/fp32_inputs.safetensors
```

The negative control below exits 1 on the recorded host, preserving its
numerical failure. Backend sensitivity means that failure is not promised
on every other host. The corrected reference must still meet the same
elementwise tolerances there to earn a new local receipt.

```bash
"$OCR_PYTHON" research/compact_ocr_003/mathematics/check_whole_graph.py \
  --source research/compact_ocr_002 --assets research/compact_ocr_002/assets \
  --batchnorm-reference literal --disable-mkldnn \
  --output numerical_replay/literal_negative_control.json
```

No optimizer is constructed by these checks. Output overwrite is refused.
Only select additional CPU dispatch profiles supported by the physical CPU.
The unchanged original checker and reference are also replayable from
`../prior_failures/fp32_normalization/` using fresh output paths.

## Evidence preservation and remaining qualification

The original `WHOLE_GRAPH_REFERENCE_CHECKS.json` and
`FP32_ORDER_DIAGNOSTIC.json` remain unchanged. Exact copies of the old
reference, checker, diagnostic, and both historical receipts are retained
under `../prior_failures/fp32_normalization/`. `PRESERVATION_CHECKS.json`
verifies these identities and confirms no COMPACT-OCR-002 production source
changed. New results are separate artifacts, not edits to the old failure.

`INTERNAL_REVIEW.md` records a separate agent's code/evidence review. It is
internal engineering review, not an external scientific evaluator or signed
research admission. `GPU_QUALIFICATION.md` explains remaining CUDA and
execution work. Existing full-graph Lean/PNDS, real data, signed evaluator,
compute-accounting, training and OCR quality requirements remain open.
Zero-initialized Unified side paths remain zero where they were zero in
the original fixtures; this correction does not add active-side capability
coverage or claim that training has occurred.
