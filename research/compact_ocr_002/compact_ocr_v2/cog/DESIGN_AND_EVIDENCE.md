# COMPACT-OCR-002: scalable COG visual mixer

**Status: constructed and checked on synthetic tensors; untrained for OCR.** This
component is an attention-free visual feature mixer, not a complete OCR system.
It accepts `[batch, time, width]` features supplied by a trainable image frontend.
A text readout, text detection, image processing, training data, and evaluation
are outside this component. No optimizer steps or real-image OCR scoring were
performed for these receipts. Parameter efficiency and recognition quality
remain empirical questions.

## Identity and source boundary

The pinned historical implementation is
`FPC-effortless/cdl-attention-experiment`, commit
`832230478f5a2a59ca171ea5985b645e676f353f`, path
`research/hh-u-search-001/model.py`. Its copied bytes are retained in
`upstream/repair009_model.py`, with SHA-256
`eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`.
The source hash is verified when importing and constructing this mixer. This
does not establish a source license; no permissive-license claim is made.

The new identity is **COMPACT-OCR-002/COG-SCALED**. The historical `hard`, `scan`,
and `delta` functions are called unchanged. The visual local network, COG block,
and optional U side channel are explicitly parameterized derivatives. The
historical global width is never mutated. The original source also defines
attention experiments; those classes are neither instantiated nor called here.

The changes are:

1. Replace byte embeddings with supplied visual features and a four-feature
   cache. A fresh crop starts with four zero vectors. Historical parity instead
   supplies four copies of the original byte-zero embedding.
2. Parameterize width, depth, feed-forward ratio, local-network dimensions,
   number of discrete slots, background key dimension, payload dimension,
   payload categories, and optional side dimension. Widths 96, 128, 192, and 256
   and depths 2–6 have concrete construction/verification coverage.
3. Remove the dead slot-prefix rows in both background address projections by
   default. The historical first eight outputs of each address/read-address
   projection were always sliced away. This removes 4,128 parameters in the
   two-layer D128 reference without changing its tested function. A legacy
   layout switch permits the original parameter shape for comparison.
4. Add optional shared-weight forward/reverse crop passes with a learned
   bias-free `2D -> D` concatenation fusion, initially `[0.5 I, 0.5 I]`.
   It has `2D²` parameters and executes the core twice. A whole valid crop is
   required; this mode has no streaming cache API.
5. Optionally scale the two residual-output weight matrices in each block by
   `1/sqrt(2L)` at initialization. This is a new initialization recipe, not a
   proved stability result. Source conversion copies all historical weights
   and restores the original initialized values exactly.

The final layer norm, payload mapping, hard routing semantics, paired temporal
retention, read/write/erase order, delta update, and optional reflection channel
retain their historical operations. The one local router remains shared across
all blocks, as in the source. Layer-specific routing is not an implemented
variant. Pure COG contains no Transformer attention. A future hybrid must be
separately named, counted, and evaluated.

## API and ownership

```python
import torch
from compact_ocr_v2.cog import ScaledCogConfig, ScaledCogVisualMixer

config = ScaledCogConfig(
    width=128, layers=4, ff_ratio=2,
    background_key_dim=32, payload_dim=16,
    direction="bidirectional",
)
mixer = ScaledCogVisualMixer(config)
features = torch.randn(2, 64, 128)
hidden, state = mixer(features, lengths=torch.tensor([64, 47]))
# hidden: [2,64,128], padded suffix zero; state: None
```

`direction="causal"` supports a returned `ScaledCogState`, `step`, and irregular
chunk carry. A carry is valid only for unpadded batches, the same batch order,
and the same independent crops. The calling OCR pipeline owns crop identities
and must clear state between independent images. Shapes and dtype/device are
validated, but this component cannot infer image ownership from a tensor.

Padding lengths are integer tensors in `[1,T]`. Invalid padded feature values
are replaced by zero before mixing, and valid prefixes are reversed individually
for the backward pass. Padding never moves into a valid crop. The padded output
is exactly zero. Padded batches and bidirectional calls discard returned state.
They do not offer a semantically incorrect cache after the padded suffix.

Returned states own compact cloned backing storage. Forward preserves the
autograd graph: `detach_state` is an explicit training-policy choice. Keeping a
state attached during training can retain an arbitrarily long computation
graph, despite its bounded tensor shape. Callers must distinguish inference
state storage from training activation memory.

## Equations and dimensions

Let `D` be feature width, `L` blocks, `S` discrete slots, `K` background keys,
`V` payload width, `P` payload categories, and optional side width `R`.

### Local visual routing

The current and previous four feature vectors are concatenated into `5D`, then
passed through `Linear(5D,H)`, GELU, and layer norm. Two `H -> C` projections
produce local key/value features. Heads produce four role logits, `S` slot
logits, and `P` payload logits. Defaults are `H=3D/4` and `C=D/4` with integer
truncation where necessary.

For role probabilities `p`, local features `k,v`, the source correction is

\[
\widetilde x_t=x_t+W_o[k_t(p_{t,1}+p_{t,2}+p_{t,3});v_tp_{t,1}].
\]

This five-position feature stencil is a local sequence operation after the
image frontend. It does not replace a two-dimensional visual stem.

The hard routing operator is

\[
H(p)=\operatorname{onehot}(\arg\max p)+(p-\operatorname{stopgrad}(p)).
\]

Forward is discrete; backward uses the soft probabilities' derivative. That
surrogate is not the derivative of a differentiable hard decision. Ties, role
collapse, rare writes, slot underuse, and signal quality are learning risks.
`routing_summary` reports role/slot counts and entropy without pretending to
measure OCR accuracy. It summarizes the forward input router only.

### Temporal channel

Each block computes `u=LN(h)` and `(z,g)=Linear(u)`. Adjacent dimensions share the
mean of their retention values `0.5 + 0.49 sigmoid(g)`. The recurrence is

\[
r_t=a_t\odot r_{t-1}+(1-a_t)\odot\tanh z_t.
\]

The historical parallel affine scan evaluates this recurrence in chunks of
64. For bounded initial state, each component stays in the convex hull of its
initial value and `[-1,1]` in exact arithmetic. This statement is specific to
this temporal channel; it is not a theorem about the whole model's behavior.

### Slot channel

Roles are background, write, read, erase. Let their hard values be `rho`, and
hard slot address be `a`. The write-or-erase gate for slot `s` is
`gamma_s=(rho_write+rho_erase)*a_s`. A payload is
`p=tanh(W_payload softmax(payload_logits))`. Then

\[
N_{t,s}=(1-\gamma_{t,s})N_{t-1,s}
       +\gamma_{t,s}\rho_{t,\mathrm{write}}p_t.
\]

The selected slot message is `sum_s a_s N_s`. Writes affect the read at the
same time step; erase writes zero. Training uses the source affine scan so the
surrogate gate gradient exists. Evaluation uses the historical last-write
index/cumulative-maximum gather. The evaluation fast path is for inference,
not a replacement training gradient.

### Background delta memory

Key/query projections have width `K`, independently normalized with the
historical `F.normalize` behavior. Values have `V` dimensions and are bounded
by tanh. Gate `g=sigmoid(write(u))² * rho_background`. Memory is `[K,V]`:

\[
M_t=M_{t-1}+g_tk_t^\top(v_t-k_tM_{t-1}),\qquad b_t=q_tM_t.
\]

This reads after the update. The unchanged chunk-32 triangular solve implements
the recurrence, checked against an independently coded serial recurrence for
both values and gradients. It contains chunk-local key/key and query/key
products. Consequently, “attention-free” does not mean “no pairwise token
arithmetic.” There is no growing KV history, Transformer attention layer, or
softmax over a token history in this graph.

For normalized keys and `g in [0,1]`, the homogeneous map `I-g k^T k` is
nonexpansive in exact Euclidean norm. The driven system still receives new
values indefinitely; a sequence-length-independent bound on its entire matrix
norm or retained information is not established by these checks.

### Block output and optional U channel

The slot/background message is selected by the role. After projecting its `V`
dimensions back to `D`, the source block computes

\[
h'=h+W_{out}[r+\sigma(W_c(u+r))\odot W_d m+e],
\qquad h_{next}=h'+FF(LN(h')).
\]

Here `e` is zero for HH. U adds a slow affine-scan channel and a reflection
channel of width `R`, as in the source. Reflection actions select identity or
one of two Householder matrices; one axis is normalized, the second is made
orthogonal and combined with the first at the source angle. Axis degeneracy
and floating-point errors need separate analysis. Retention bands are
`[.75,.97,.997,.9999]`, distributed across `R`; `R=8` exactly reproduces the
historical repeated-pair schedule. The side output projection is initialized
to zero. Therefore its internal parameters initially receive zero gradient
through this branch until that projection changes. Synthetic checks also use
a deliberately nonzero projection to exercise the hidden channel gradients.

### Storage and compute scope

Logical causal state per sample, in scalar elements, is

\[
4D+L\{D+(S+K)V+\mathbf{1}_{U}2R\}.
\]

It is independent of the number of previously seen feature tokens. Tested
inference backing storage equals this logical size, rather than retaining a
large time-axis tensor through a view. Complete outputs and training activations
still scale with crop length. Bidirectional full-crop processing executes two
cores and retains no persistent cache. The two passes share parameters; they
do not share directional states.

The main dense per-token costs grow with `LD²`, feed-forward width `LDF`,
address projections `LDK`, payload maps, and a `5DH` local projection. The
unchanged scans additionally contain chunk-local prefix operations; the delta
kernel's chunk products grow with `C_delta²(K+V)` for fixed chunk size 32. A
claim of competitive CPU latency requires measuring the complete exported
recognizer under the same conditions as the competitors.

## Constructed parameter allocations

All rows use tied bidirectional fusion and count every parameter once. The
frontend/readout are excluded. `K,V` are background key and payload dimensions;
`S=P=8`. U uses `R=8` for D96/128 and `R=16` for D192/256. Exact machine-readable
counts and configurations are in `synthetic_checks.json`.

| D | L | FF ratio | K,V | HH parameters | U parameters | HH FF share | HH causal state FP32/sample |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 2 | 2 | 24,8 | 224,702 | 231,892 | 33.07% | 4,352 B |
| 96 | 4 | 3 | 24,8 | 461,312 | 475,692 | 48.28% | 7,168 B |
| 128 | 4 | 2 | 32,16 | 691,064 | 710,180 | 38.16% | 14,336 B |
| 128 | 4 | 3 | 32,16 | 822,648 | 841,764 | 48.05% | 14,336 B |
| 192 | 4 | 3 | 32,16 | 1,806,440 | 1,859,764 | 49.15% | 16,384 B |
| 192 | 6 | 3 | 32,16 | 2,586,410 | 2,666,396 | 51.49% | 23,040 B |
| 256 | 4 | 3 | 48,32 | 3,238,488 | 3,309,476 | 48.69% | 36,864 B |
| 256 | 6 | 3 | 48,32 | 4,639,130 | 4,745,612 | 50.99% | 53,248 B |

The cache column describes the corresponding causal core and is not a claim
that bidirectional OCR can stream. At a roughly 1.1M total recognizer budget,
D128/L4/FF2 leaves approximately 0.409M for the frontend and readout. At 5.2M,
D192/L6/FF3 leaves approximately 2.614M. These are budget allocations, not
empirically optimized architectures. Simply increasing D256/L6 to consume
nearly the entire 5.2M budget risks starving the image frontend.

For new candidates, `payload_categories=payload_dim` is a reasonable explicit
option. The table preserves the historical eight-category slot interface, so
increasing payload width alone leaves that categorical bottleneck unchanged.
At D128/L4/V16, raising P8 to P16 adds 776 parameters; at D192/L6/V16 it adds
1,160. Background memory values already use a full `D -> V` projection.

## Executed checks and limits

Reproduce from the workspace root:

```bash
ocr_env/bin/python ocr_v2_cog/check_scaled_cog.py
```

Observed environment: Python 3.12.16, PyTorch 2.9.1+cpu, CPU float32 for model
checks, one thread. The independent recurrence checks use float64. The receipt
hashes the module, checker, and exact upstream file.

| Check | Observed result |
|---|---|
| D128 original HH/U, train/eval, retained or pruned dead address rows | Maximum forward/complete-state error 0.0 on the tested inputs |
| Original-source surrogate backward, including local input and initial tail | Maximum error 7.450580596923828e-9 |
| Independent serial affine recurrence, widths 12/96/192 | Maximum value/state error 8.88e-16; gradient error 7.11e-15 |
| Independent serial delta recurrence, K3/24/32 and V2/8/16 | Maximum value/state error 2.23e-15; gradient error 1.69e-14 |
| D96/128/192/256, 2–6 layers, FF ratio 2–4, irregular chunks | Maximum full/chunk error 1.44e-6 |
| Step, causal-prefix independence, finite output/gradient | Passed on the recorded synthetic probes |
| State storage at T17 and T137 | Logical bytes equal backing-storage bytes at both lengths |
| Bidirectional padded batch vs separate valid crops | Maximum difference 4.77e-7 |
| Padded NaN/Inf isolation and padded gradients | Finite valid outputs; padded outputs and input gradients zero |
| Invalid streaming/padding/length combinations | Six checked cases rejected |

Every trainable parameter tensor had a finite, nonzero gradient on each selected
scaled probe after activating U's zero-initialized projection. This does not
mean every scalar was active, routing is balanced on real images, or learning
will be effective. The four-role probe happened to use all roles; some discrete
slots and payload argmax categories were unused in short probes. Payload
probabilities remain soft in the actual map, so an unused payload argmax is
not by itself an unused parameter.

These are numerical regression tests on finite examples, not a universal
equivalence theorem, convergence result, or OCR benchmark. No independent
auditor attestation or Lean certificate is claimed.

## OPEN obligations before claiming competitiveness

- Train and evaluate the exact image frontend/mixer/readout graph on a declared
  crop-recognition task, language set, vocabulary, image height, text-length
  range, split policy, and reproducible data pipeline. Resolve the governing
  project execution prerequisites before optimization or real-image scoring.
- Compare against size-matched recognizers with equal task scope. Include all
  trainable frontend/head parameters. Detector and full-page pipeline costs
  must be reported separately if those capabilities are added.
- Establish route utilization and learning stability on actual OCR features,
  including rare writes, erase behavior, empty/background crops, and long text.
  Hard straight-through gates and shared routing could be serious limitations.
- Measure recognition accuracy, exact-match rate, character error, latency,
  throughput, and peak memory on the same hardware, batch, preprocessing, and
  runtime. The Python triangular-solve/reflection reference is not an optimized
  deployment kernel. A small parameter count does not guarantee fast CPU OCR.
- Establish finite-precision behavior for BF16/FP16, autocast, device transfers,
  compiled/exported execution, and quantization. Current receipts establish
  the stated CPU float32/float64 cases only.
- Complete the exact-graph mathematical specification and source bridge,
  including initialization, hard-gate surrogate differentiation, boundaries,
  source train/eval branch semantics, and any required Lean4 proof artifacts.
  A generic recurrence proof does not certify the entire OCR graph.
- Audit source/data/teacher licensing and any external publication or training
  rights before release. Source attribution is not permission to sublicense.

All full-model quality, efficient deployment, scale robustness, and formal
certification claims remain OPEN.
