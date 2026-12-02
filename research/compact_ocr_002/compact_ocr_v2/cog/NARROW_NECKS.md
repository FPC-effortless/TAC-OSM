# Narrow COG necks that preserve the existing alphabet and head width

**Constructed candidates:** the 160-to-80 tiny replacement contains **38,478
parameters**, below the requested 39,920 neck budget. The 384-to-120 small
replacement contains **313,830 parameters**, below the requested 327,000 budget.
Both counts include input projection, complete tied bidirectional COG mixer,
learned fusion, and output projection. The existing classifier is excluded
from these neck counts and must remain included in the complete model total.

These are source-derived, untrained replacements. They preserve the COG
mechanism and surrounding feature dimensions; they do not reproduce the
historical neck's function. No OCR quality, improvement, or deployment-speed
claim follows from the construction.

## Explicit configurations

| Property | Tiny candidate | Small candidate |
|---|---:|---:|
| Input/output feature width | 160 / 80 | 384 / 120 |
| Internal D | 32 | 96 |
| Blocks L | 2 | 2 |
| FF width / ratio | 96 / 3 | 288 / 3 |
| Local trunk / latent width | 24 / 8 | 72 / 24 |
| Discrete slots S | 8 | 8 |
| Background keys K | 8 | 24 |
| Payload width V | 8 | 16 |
| Payload categories P | 8 | 16 |
| U side channel | Absent | Absent |
| Direction | Tied bidirectional | Tied bidirectional |
| Fusion | Bias-free Linear(64,32) | Bias-free Linear(192,96) |
| Mixer parameters | 30,798 | 265,446 |
| Input/output projection parameters | 7,680 | 48,384 |
| **Total neck parameters** | **38,478** | **313,830** |
| Requested budget | 39,920 | 327,000 |
| Unused budget | 1,442 | 13,170 |

No exact-count solver, unused rows, dummy modules, padding parameters, or
irregular feed-forward widths are used. Counts come from instantiated
`torch.nn.Module` parameters. Both feed-forward ratios are the ordinary value 3.
Both use explicit `P=V`; the small slot payload is not limited to the original
eight-category mapping.

The two bridges are bias-free. If biases are wanted, they add `D+output_width`
parameters: 112 for the tiny candidate and 216 for the small candidate. These
are implementation choices to report with the model, not hidden count savings.

The count can also be audited algebraically. For local hidden/latent widths
H,C and one block's FF width F, the parameter counts without legacy dead rows
are:

\[
\begin{aligned}
N_{local}&=5DH+7H+2HC+2C+(S+P)C+S+P+4+2CD,\\
N_{block}&=4D^2+2DF+2DK+2DV+11D+F+2K+2V+1+PV,\\
N_{side}&=4RD+5D+5R+3,\\
N_{mixer}&=N_{local}+\sum_{\ell=1}^{L}(N_{block,\ell}
             +\mathbf1_U N_{side})+2D+2D^2,\\
N_{neck}&=N_{mixer}+D(C_{in}+C_{out}).
\end{aligned}
\]

The `2D` term is final layer norm and `2D²` is the bidirectional fusion.
The block count includes its payload map. The two candidates instantiate
exactly these terms and do not enable the U side channel.

## Ready-to-import API

```python
from compact_ocr_v2.cog import ProjectedCogNeck, tiny_neck_config, small_neck_config

tiny = ProjectedCogNeck(tiny_neck_config())
small = ProjectedCogNeck(small_neck_config())

# Features are B,T,160 for tiny or B,T,384 for small.
hidden, state = tiny(features, lengths=feature_lengths)
# Hidden is B,T,80; state is None in the full-crop bidirectional configuration.
```

The wrapper masks invalid padding **before the input projection**. Masking only
after that projection can leave `0 * NaN` terms in its parameter gradient.
Padded outputs are also zeroed after the output bridge, including when a caller
enables its bias. Causal carry is available by explicitly replacing the mixer
direction with `causal`; image/crop state ownership remains the caller's duty.

The wrapper leaves classifier width and alphabet unchanged. It does not assert
that pretrained classifier weights will work without adaptation to the new
neck. The final linear output bridge has rank at most D: the tiny candidate's
80-dimensional output lies in a subspace of dimension at most 32, and the small
candidate's 120-dimensional output at most 96. Preserving every alphabet entry
does not remove this representational bottleneck.

An alternative low-rank classifier or byte classifier changes a different
component and belongs in a separately named ablation, with its full parameter
count, alphabet/sequence representation, and task scope reported. The complete
recognizer must count every retained classifier parameter even if the new neck
makes its input representation narrower in rank.

## Other ordinary configurations and their costs

All rows below use `S=8`, `K=max(8,D/4)`, `P=V`, tied bidirectional fusion, and
bias-free bridges. V is 8 for D≤64 and 16 for D≥80. These are constructed graph
counts, not performance rankings. Negative headroom means the target budget is
exceeded and the row is not an eligible replacement at that budget.

### Tiny: 160-to-80 bridges, 39,920 budget

| D | L | FF ratio | Mixer | Bridges | Total | Headroom |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 2 | 16,909 | 7,680 | 24,589 | 15,331 |
| 32 | 2 | 2 | 26,638 | 7,680 | 34,318 | 5,602 |
| **32** | **2** | **3** | **30,798** | **7,680** | **38,478** | **1,442** |
| 32 | 2 | 4 | 34,958 | 7,680 | 42,638 | −2,718 |
| 48 | 1 | 2 | 36,929 | 11,520 | 48,449 | −8,529 |
| 48 | 2 | 2 | 58,010 | 11,520 | 69,530 | −29,610 |
| 64 | 1 | 2 | 64,693 | 15,360 | 80,053 | −40,133 |
| 64 | 2 | 2 | 101,478 | 15,360 | 116,838 | −76,918 |

Even one D48/FF2 block exceeds the tiny budget after accounting for all modules.
There is no evidence here that a D32 bottleneck is sufficient for competitive
full-alphabet recognition. It is the concrete narrow candidate to test under
the requested replacement budget, with this limitation visible.

### Small: 384-to-120 bridges, 327,000 budget

| D | L | FF ratio | Mixer | Bridges | Total | Headroom |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 2 | 101,478 | 32,256 | 133,734 | 193,266 |
| 64 | 4 | 3 | 208,072 | 32,256 | 240,328 | 86,672 |
| 64 | 4 | 4 | 241,096 | 32,256 | 273,352 | 53,648 |
| 80 | 3 | 3 | 257,155 | 40,320 | 297,475 | 29,525 |
| 80 | 4 | 2 | 276,844 | 40,320 | 317,164 | 9,836 |
| 96 | 2 | 2 | 228,390 | 48,384 | 276,774 | 50,226 |
| **96** | **2** | **3** | **265,446** | **48,384** | **313,830** | **13,170** |
| 128 | 1 | 2 | 255,709 | 64,512 | 320,221 | 6,779 |

D80/four blocks and D128/one block exchange depth and width while keeping the
same output shape. They need actual recognition and latency measurements to
rank. Filling the final few thousand parameters is not an objective by itself.

## Executed narrow and payload checks

Run `ocr_env/bin/python ocr_v2_cog/check_neck_candidates.py` from the workspace
root. The machine-readable receipt is `neck_checks.json`. Execution used CPU
float32, Python 3.12.16, PyTorch 2.9.1+cpu, one thread; no optimizer was created or
stepped and no image or OCR label was used.

Eleven payload cases were exercised: D32/48/64 each with `(V,P)` equal to
`(8,8)`, `(16,16)`, or `(32,32)`, plus D64/V16 with P8 or P32. These have two
COG blocks and FF ratio 3. On each fixed synthetic probe:

- Every parameter tensor had a present, finite, nonzero gradient.
- Every scalar in the local payload-logit weight and both payload-map weights
  had a finite nonzero gradient.
- All four hard roles were used. Payload argmax categories were not always all
  used: the P32 examples used 17, 16, 23, 24 of 32 categories. Payload mapping uses
  the complete softmax vector, so this does not mean the unused argmax
  categories have no gradient.
- Full vs irregular-chunk inference agreed to at most 7.16e-7. Returned causal
  cache backing storage equaled logical tensor storage.

Both complete projected necks were checked on padded batches containing NaN or
Inf exclusively in invalid suffixes. Valid outputs and every parameter
gradient stayed finite, padded input gradients were zero, and independently
processed valid crops agreed with padded-batch results to at most 3.58e-7.

The payload gradient magnitudes differ with dimension, random initialization,
and probe. They are not a controlled performance comparison. P=V initializes
the payload map to identity, while unequal P,V uses Xavier initialization;
that is another reason not to rank cardinalities from these norms. Real-image
route saturation, long-text behavior, loss convergence, and accuracy remain
OPEN, along with the formal and execution prerequisites in
`DESIGN_AND_EVIDENCE.md`.
