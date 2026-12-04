# COMPACT-OCR-003: mathematical correspondence for the complete OCR recognizer

## Status and scope

This record extends the mathematical coverage of **COMPACT-OCR-002**, whose
implementation remains immutable at TAC-OSM commit
`0c52d9e5a968ef304a59f4fb4996a47e063771c6`. It does not introduce a new learned
architecture, change a training registration, qualify a GPU run, or report OCR
accuracy. The new Python reference covers the actual normalized-image-to-CTC
graph for all 24 candidate configurations. It does not call the candidate's
model/frontend/neck forwards or production COG scans, GRU or attention kernels.
It reuses ordinary PyTorch tensor/convolution primitives and the existing
separately reviewed TAC functional reference.

**Whole-model mathematical release remains OPEN.** A new PNDS reciprocal
registration, complete Lean 4 formulation and kernel/axiom audit, whole-model
finite-precision guarantees and CUDA correspondence remain outstanding.
Finite constructed examples establish numerical correspondence on those
examples; they do not constitute a proof for every input or parameter value.

The independent implementation is `whole_graph_reference.py`; the executable
comparison is `check_whole_graph.py`. Results, including failed tolerances, are
recorded in `WHOLE_GRAPH_REFERENCE_CHECKS.json` and preserved prior receipts.

## 1. Identity, information boundary and tensor types

Each observation is a complete text crop. The recognizer receives normalized
BGR pixels `X ∈ R^(B×3×48×Wmax)` and integer true widths `w_b`. It receives no
target transcription, page identity, publisher label, optimizer state or
cross-crop memory during prediction. Both directional passes observe the same
full crop. Bidirectional context is legal for this task and must not be
described as causal streaming.

True pixel widths must be positive and no larger than allocated tensor width.
The production preprocessing policy resizes each raw RGB uint8 crop to height 48
and `clamp(ceil(48*original_width/original_height),16,3200)` pixels wide in the
training worker. The generic preprocessing helper has minimum 8 by default;
the worker explicitly chooses 16. Resize uses uint8 bilinear interpolation with
`align_corners=False, antialias=False` before channel permutation and
`(value−127.5)/127.5`. This quantized resize boundary is not differentiated.
The new reference begins **after** this preprocessing boundary; its numerical
checks must not be presented as independent verification of image decoding or
uint8 interpolation.

For every crop, image suffix padding is removed before any spatial convolution
or squeeze-excitation pooling. The production implementation buckets crops by
identical true width; the reference deliberately computes each crop separately.
BatchNorm running statistics are fixed and all its affine weights are
trainable. Therefore one crop has no intentional dependence on a different
crop's image content, even during training. Numerical batch-kernel differences
are possible and are measured rather than assumed to be zero.

The visual output is `F ∈ R^(B×Tmax×C)` with observed valid lengths `ℓ_b`.
Here `C=160` for tiny and `C=384` for small. All suffix sequence positions are
zero. Every family returns full-crop features of width D and no reusable state.
The CTC output has shape `Tmax×B×A`, where `A=257` for byte output,6906 for
the tiny publisher alphabet, or 18710 for the small publisher alphabet.

## 2. LCNetV4 frontend, including its actual residual location

The reviewed upstream source is Transformers commit
`2036246671d5b6ef627385f31a2d7f6477eb5d50`,
`src/transformers/models/pp_lcnet_v4/modeling_pp_lcnet_v4.py`, SHA256
`dae2a29e240035df885a6b8516f8b4078931920b92246634974571701acb2e02`.
The checker verifies this against the installed native source. The original
Apache2.0 notices and license are retained by COMPACT-OCR-002.

For spatial convolution with integer kernel k, stride s, padding p and dilation d,
the size map in either dimension is

\[
 n' = \left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor+1.
\]

All convolution weights, biases, grouping and stride metadata come from the
instantiated pinned model. Frozen normalization is

\[
 \mathrm{BN}(z)_{b,c,h,w}=\gamma_c
 \frac{z_{b,c,h,w}-\mu_c}{\sqrt{v_c+\epsilon}}+\beta_c.
\]

The tiny stem applies conv-BN, GELU, then conv-BN. The small model uses the
upstream large stem: stem1, right/bottom padding, two parallel paths (two
convolution stages with intermediate padding; max-pooling), concatenation,
stem3 and stem4. The reference reconstructs both branches and the actual
stage-selection order; it does not invoke the encoder.

A depthwise-separable block first applies its token convolution, then optional
squeeze-excitation:

\[
 m_c=\frac1{HW}\sum_{h,w}z_{c,h,w},\quad
 g=\mathrm{HardSigmoid}(W_2\mathrm{ReLU}(W_1m+b_1)+b_2),\quad
 u=z\odot g.
\]

Its channel path is `BN₂(Conv₂(GELU(BN₁(Conv₁(u)))))`. If the pinned block's
`has_residual` is true, **u is added after this channel path**. The residual
is the post-token-convolution/post-SE value, not the block's original input.
This placement is material to reconstructing the original computation.

After the selected final stage, average pooling uses kernel `(3,p)` and its
default matching stride, where p=1 for the candidates andp=2 for the unchanged
native product geometry. The pooled height must equal 1. Channels become the
last sequence dimension; lengths are observed from the actual result rather
than replaced by a guessed width/stride formula. New candidates preserve
twice the horizontal sampling of the native product geometry.

### Finite-source automatic differentiation detail

For exact real arithmetic, HardSigmoid has interior derivative 1/6. In the
pinned PyTorch 2.9.1 CPU kernel, backward uses the float32 constant
`1.0f/6.0f` even for FP64 tensors. Its value is
`0.1666666716337204`, while exact binary64 evaluation of1/6 is
`0.16666666666666666`. The primitive observation is backed by PyTorch commit
`d38164a545b4a4e4e0cf73ce67173f70574890b6`,
`aten/src/ATen/native/cpu/Activation.cpp`, function
`hardsigmoid_backward_kernel`. At −3 and +3, the backward derivative is zero.
ReLU uses derivative zero at zero.

The first literal-real reference used 1/6 and preserved these numerical
differences as failed gradient comparisons. The revised reference explicitly
models the pinned finite-source backward coefficient with a custom AD rule.
This is a formulation correction, not a change to candidate weights or an
accuracy improvement. The CUDA coefficient and other framework versions are
outside the verified claim.

## 3. Shared input/output projections and valid-prefix operations

Let `M_ℓ` replace each suffix positiont≥ℓ_b with zero, and let `R_ℓ` reverse
only valid positions in each crop. It is an involution on valid-prefix
sequences and leaves padding zero. The neck begins with

\[
 h^0=M_\ell(W_{in}M_\ell(F)),\qquad
 y=M_\ell(W_{out}\,\mathrm{Mixer}(h^0,\ell)).
\]

Both linear projections have no bias. The output width is 80 for tiny and 120
for small. Masking before input projection is essential: multiplying a
downstream zero gradient by an unmasked NaN input could otherwise contaminate
the projection gradient.

For bidirectional COG/TAC, one parameter setθ is used twice:

\[
 f=G_\theta(h^0),\quad b=R_\ell(G_\theta(R_\ell h^0)),\quad
 \mathrm{Mixer}(h^0)=M_\ell(W_f[f;b]).
\]

Each pass starts with empty state. The learned fusion matrix hasD×2D entries
and initializes to `[I/2,I/2]`. Shared weights limit parameter storage but
do not remove the compute or training activations of the second pass.

## 4. COG HH: local router, temporal path, slots and background memory

Notation: D hidden width, L blocks, S slots, K background-key dimension,
V payload dimension, and F feed-forward width. The original native kernels
are pinned to commit`832230478f5a2a59ca171ea5985b645e676f353f`; scaled OCR
dimensions and the pruned unused address prefix are separately declared.

The local router uses the current and four preceding features, with a zero
prefix at the start of each crop direction. Its trunk is linear→GELU→LayerNorm.
It produces key featuresk, value featuresv, and four role logitsτ. Soft role
probabilities drive an additive local correction; hard roles drive the core.
The four roles are background, write, read and erase, in that order.

Hard selection uses straight-through automatic differentiation:

\[
 H(p)=\operatorname{onehot}(\arg\max p)+(p-\operatorname{stopgrad}(p)).
\]

This is an explicitly chosen surrogate derivative, not the classical
derivative of argmax. Exact grouping of the parenthesized subtraction matters:
it preserves exact binary0/1 forward values before integer inference routing.
The local axes are computed once per directional pass and shared by all core
layers. Each layer has its own payload map and memory.

For `u=LayerNorm(h)`, the temporal projection gives proposalz and retentiona.
Retention is `.5+.49*sigmoid(a)`, averaged over each adjacent pair of channels.
The state recurrence is

\[
 r_t=a_t\odot r_{t-1}+(1-a_t)\odot\tanh(z_t),\qquad r_0=0.
\]

Hence each temporal coordinate is a convex mixture and lies in[−1,1] when
initialized in that interval. This is a bound on this state only; it does not
bound the complete residual network or prove useful information retention.

Letq_t be the straight-through slot one-hot vector, andρ_t the hard role.
The slot update gate is `e_t=(ρ_write+ρ_erase)q_t`. With payload
`p_t=tanh(P softmax(value_logits_t))`, slotj follows

\[
 S_{t,j}=(1-e_{t,j})S_{t-1,j}
       +e_{t,j}\,\rho_{t,write}\,p_t.
\]

Write replaces one slot; erase replaces it by zero; read/background leave
slots unchanged. The read is inclusive of this token's update. In training,
the production scan retains the straight-through gate derivative. In
evaluation, the implementation uses integer last-write selection; the
reference models that inference branch with discrete conditional selection.
The two branches have the same valid forward semantics but their routing
gradients must not be conflated.

The background path computes normalized addressk_t and queryq_t, bounded
payloadv_t and gate `g_t=sigmoid(write(u_t))² ρ_background`. Its explicit
delta-rule recurrence is

\[
 B_t=B_{t-1}+k_t[g_t(v_t-k_t^TB_{t-1})]^T,\qquad m_t=B_t^Tq_t.
\]

The reference computes this recurrence serially. The production code obtains
the same exact-real recurrence using a chunked lower-triangular solve and
inclusive reads. Floating-point reduction orders differ and are tested.
For unitk and0≤g≤1, `I−gkkᵀ` is nonexpansive; this does not by itself give
a uniform full-memory bound under arbitrary additive offers or establish
long-history accuracy. Normalization uses the actual epsilon behavior when
the projected key norm is small.

The layer selects slot messages for write/read/erase and background messages
for the background role, then applies

\[
 z_t=r_t+\sigma(C(u_t+r_t))\odot D(m_t)+s_t,\quad
 \tilde h=h+Oz,\quad
 h'=\tilde h+W_2\,\mathrm{GELU}(W_1\mathrm{LN}(\tilde h)+b_1)+b_2.
\]

All linear biases present in the source are retained. `s_t=0` for HH; the
Unified side channel below supplies it for U. A final LayerNorm ends a pass.

### COG Unified side channel

Each block adds a slow affine recurrence and a reflection trajectory.
The slow retention is `sigmoid(a_t+retention_bias)` with fixed four-band bias.
Two learned axes are normalized/orthogonalized; the second reflection axis is
`.5*first+sqrt(.75)*orthogonal`. Hard straight-through action selects identity
or one of the two Householder matrices `I−2vvᵀ`. A learned initial vector is
carried through the selected matrices in order. The serial reference executes
that composition directly, while production uses a block-parallel product.
The slow/reflection outputs are concatenated and projected into D dimensions.
The output projection initializes to zero; therefore internal side-channel
gradients may initially be zero while the projection itself learns.

Exact orthogonality and norm preservation require nondegenerate normalized
axes. Epsilon-clamped normalization and near-collinearity are explicit limits;
they are not covered by a blanket orthogonality claim.

## 5. TAC hybrid: two normalized banks, rotary state and local attention

TAC operators remain pinned to commit`d2700f9b3864dab0d71a59a96643bbb72635f144`.
Its existing `tac/math_reference.py` expresses the full mixer independently of
Block104, native bank/scan implementations, source norm forwards and SDPA.
The new graph reference connects that formulation to the visual backbone,
projections, classifier and CTC loss.

Each head has two independently parameterized banks, fast and slow.
Queries/keys use softmax; values use tanh. Retentiona and eligibilitye use
sigmoid. With write rankR, the matrix/mass states are

\[
 M_t=a_tM_{t-1}+\frac{(1-a_t)e_t}{R}\sum_r v_{t,r}k_{t,r}^T,
 \qquad z_t=a_tz_{t-1}+\frac{(1-a_t)e_t}{R}\sum_r k_{t,r}.
\]

The inclusive read is `(M_t q_t)/(z_tᵀq_t+10⁻⁴)`; the denominator evidence
is also supplied to the comparison projection. Invalid suffix positions use
retention 1, so bank state is not updated by missing observations.

The rotary field rotates adjacent coordinate pairs by learned angles in
[−π,π] and combines the result with a bounded offer using learned retention.
The local attention path has rotary query/key positions and a causal window
of 16 in each directional pass. The complete crop becomes bidirectional only
through the two-pass fusion. TAC is consequently a hybrid with local
attention; it must not be labeled attention-free.

The comparison projection receives fast, slow, their difference and product,
rotary state, local-attention output, and both evidence values. Its residual
scale is `1/sqrt(2L)`. The gated FF path uses a value projection multiplied by
SiLU of a gate projection, followed by an output projection with the same
residual scale. RMSNorm precedes these paths and ends the stack.

## 6. Matched conventional controls

Each control block applies LayerNorm and masks before sequence mixing, adds
its projected mixed features, masks, applies normalized GELU feed-forward
processing, and masks again. A final LayerNorm is masked before output.

- **Bidirectional GRU:** the reference explicitly unrolls PyTorch's reset,
  update and candidate equations in both directions for each valid prefix.
  In particular, the reset gate multiplies the hidden candidate projection
  including its hidden bias; it is not moved before that projection. Packed
  sequence execution is not reused by the reference.
- **Attention:** the reference computes rotary even/odd coordinates, all
  valid query/key dot products divided by the square root of head dimension,
  explicit softmax, and value weighting. Every valid query sees the entire
  crop. Invalid keys have negative-infinite score. Production SDPA is not
  called by the reference.
- **Convolution:** the reference applies the registered depthwise temporal
  convolution, GELU and learned pointwise output projection. Padding is
  removed before temporal mixing and after residual paths.

## 7. Output distribution and CTC objective

The final classifier computes `a_t=W_c y_t+b_c`. Log probabilities are

\[
 L_{t,b,c}=a_{t,b,c}-\log\sum_j\exp(a_{t,b,j}).
\]

The classifier bias means padded logits need not be zero. CTC uses the valid
lengths and excludes suffix time steps. Byte output maps each UTF8 bytev to
class v+1; blank is 0. No BOS, EOS or normalization is inserted. The publisher
track preserves the audited character ordering. Empty/unsupported labels are
rejected by production data handling.

For target `y₁…y_U`, the reference constructs
`q=(blank,y₁,blank,…,y_U,blank)` and uses log-semiring dynamic programming.
At states and timet, predecessors are s, s−1, and s−2 only when the current
symbol is nonblank and differs from the symbol two states earlier. The
initial mass occupies the first blank and first target symbol. Terminal
likelihood is the sum of the final target and final blank states.
The per-crop negative log likelihood is divided byU; the batch loss is their
mean, matching the registered PyTorch mean reduction. `zero_infinity=False`:
impossible alignments remain an error rather than being silently removed.
The minimum required steps are `U + number_of_adjacent_repeated_labels`.

The reference does not call native CTCLoss. Its comparisons use constructed
targets, including an adjacent repeat, solely to exercise the composed AD
graph. No development/test transcription is read by these checks.

## 8. State, parallelism and compute obligations

COG's causal state, if used by a separate causal adapter, has per-sample scalar
count `4D + L[D+(S+K)V+2r*I_unified]`. This recognizer does not export that
state. TAC's causal per-sample state has
`L[2H(VK+K)+HV+H(window−1)(K+V)]` scalars. Neither count is a bound on
full-crop training activations, Python runtime memory or process peak RSS.

Serial COG recurrence work includes O(TD) temporal work andO(TKV) background
updates per layer. The implemented chunked background solve changes operation
ordering and includes quadratic-in-chunk matrix products and triangular work.
Every FF layer costs O(TDF); each bidirectional pass repeats stack work.
Control attention hasO(T²D) arithmetic; exact memory use depends on the
selected SDPA backend. GRU is O(TD²), and the depthwise convolution path is
O(TDk+TD²), before their respective feed-forward paths.

These are analytical scaling terms, **not complete measured training FLOPs**.
Backward, source scans/triangular solves, activation/norm/softmax kernels,
optimizer operations, preprocessing and two directional passes must all be
accounted for before the repository's compute-registration requirement can
be marked complete. Previous profiler totals have incomplete coverage and
cannot satisfy that gate.

## 9. Release coverage and remaining work

`SOURCE_COVERAGE.json` maps source symbols to this reference and explicitly
separates implemented equations, numerical examples, unavailable proofs and
external requirements. The intended acceptance sequence is:

1. Freeze exact implementation/configuration/assets/runtime and reference
   hashes. Reinspect every changed-source binding.
2. Verify full forward, input gradients and every learned parameter gradient
   for both sizes and output vocabularies, while retaining failed tolerances.
3. Extend independent source correspondence to actual CUDA 2T4 execution,
   preprocessing/data boundaries, longer valid crops, trained checkpoints and
   remaining parameter regions under a reviewed scope.
4. Register the same complete graph in PNDS, compile/review Lean definitions
   and proofs, audit assumptions, and preserve all unproved obligations OPEN.
5. Obtain the separate source/evaluator/compute/access prerequisites for a
   real training experiment. This reference cannot sign or replace them.

No present engineering result establishes a competitive OCR accuracy claim.

## Primary source links

- [Frozen OCR implementation](https://github.com/FPC-effortless/TAC-OSM/tree/0c52d9e5a968ef304a59f4fb4996a47e063771c6/research/compact_ocr_002)
- [Pinned LCNetV4 source](https://github.com/huggingface/transformers/blob/2036246671d5b6ef627385f31a2d7f6477eb5d50/src/transformers/models/pp_lcnet_v4/modeling_pp_lcnet_v4.py)
- [Pinned PyTorch CPU activation arithmetic](https://github.com/pytorch/pytorch/blob/d38164a545b4a4e4e0cf73ce67173f70574890b6/aten/src/ATen/native/cpu/Activation.cpp)
- [TAC mathematical-engineering contract](https://github.com/FPC-effortless/TAC-OSM/blob/0c52d9e5a968ef304a59f4fb4996a47e063771c6/research/PNDS-MATHEMATICAL-ENGINEERING-RULE.md)
- [PNDS canonical formulation policy](https://github.com/FPC-effortless/pnds-lean/blob/main/foundation/v1/MATHEMATICAL_ENGINEERING_RULE.md)
