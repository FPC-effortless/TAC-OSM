# Historical COG visual derivative: source, math and engineering handoff

Status: **ENGINEERING_ONLY**. Two executable, untrained recognition mixers were adapted from exact historical HH/U source. This record does not designate the current standard/thinking COG pair, establish OCR quality, or authorize a scientific training campaign.

## Immutable source identity

- Repository: FPC-effortless/cdl-attention-experiment.
- Commit: `832230478f5a2a59ca171ea5985b645e676f353f`.
- Source: [research/hh-u-search-001/model.py](https://github.com/FPC-effortless/cdl-attention-experiment/blob/832230478f5a2a59ca171ea5985b645e676f353f/research/hh-u-search-001/model.py).
- Git blob: `31c3555521469425d884c700aed01b48c4fab50e`.
- SHA-256: `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`, independently recomputed and equal to the upstream preflight expectation.
- Local source bytes: `upstream/repair009_8322304/model.py`, made read-only and checked before and after engineering execution.
- Runtime checked: Python 3.12.16, PyTorch 2.9.1+cpu, CPU FP32, one thread, deterministic-algorithms setting enabled. The exact model file imports only Python math and PyTorch. No private checkpoint or COG040 dependency is needed to construct fresh historical HH/U modules.
- All recovered files, source URLs, blob IDs and SHA-256 values are listed in `source_provenance.json`.

Both complete recursive source trees at the historical source pin and COG040 pin contained only root AGENTS.md as an AGENTS policy file. The relevant root AGENTS, fpc-universal skill, local HH/U PROTOCOL, TRAIN_PROTOCOL and preflight were read. Their old WikiText budgets, 48-fit factorial, seeds and data do not automatically constitute a new OCR protocol or authorize another campaign. The original protocol explicitly distinguishes attention-free U from broader similarly named Unified branches.

No LICENSE, COPYING or NOTICE path was found in either complete pinned tree; a default-branch LICENSE request returned404. A license permitting redistribution was not established by these reads. No new public publication was made.

## Names and scope

The new names are `historical_hh_visual_derivative` and `historical_u_visual_derivative`. HH contains two original CogLayer blocks. U contains the same block types plus one original Side module per block. Neither instantiates GQA, self-attention or cross-attention blocks.

This is a new visual input adaptation of historical sequence modules. It does not reuse trained OCR weights. It is not the former TAC OCR decoder, and not the current COG release.

COG040 has a different identity: [architecture.py](https://github.com/FPC-effortless/cdl-attention-experiment/blob/3e07bf2fb178b0fe6db72df8f8615042409bcc83/research/cog-kaggle-040/architecture.py) performs width448 HH/GQA continuations, expands the background payload8→32 using source rewriting, and loads earlier optimizer/checkpoint state. It imports absent `scaled_models.py` and `data.py` and needs private `COG_INPUT` artifacts whose hashes are listed in its manifest. No U arm is defined there. Its README records duplicate GPU campaigns and says not to submit another run. No COG040 source was executed.

The pinned [CURRENT_BUILD_IDENTITY.md](https://github.com/FPC-effortless/cdl-attention-experiment/blob/3e07bf2fb178b0fe6db72df8f8615042409bcc83/research/cog-thread-handoff-20261129/CURRENT_BUILD_IDENTITY.md) explicitly classifies HH/U as historical parents and leaves canonical current standard/thinking identity unresolved.

## Exact reuse and explicit changes

Unmodified upstream implementations are instantiated for CogLayer, Side, scan and delta. Their global D remains128; no global-width mutation, dynamic source rewriting, new attention component or replacement recurrence is used.

VisualLocal reuses all parameters of upstream Local and reproduces its computations after embedding. Instead of byte IDs, it accepts visual features `[batch,time,128]`. It caches four preceding feature vectors, constructs the original five-position concatenation, computes the original trunk/key/value/type heads, applies the same type-weighted correction, and passes the same role/key/value logits to both CogLayer blocks. A new crop starts from four zero feature vectors. This new boundary convention is explicit.

For reference parity only, four copies of the upstream embedding of byte0 can initialize that cache. Feeding upstream byte embeddings then reproduces the upstream hidden outputs, both block states and both Side states exactly in the checked case.

The source byte embedding and tied LM output are removed from the derivative. The original payload_probe modules are entirely unused in source forward and are not retained. The final LayerNorm and two payload_map modules remain. A separate Linear128→257 head can supply256 byte classes plus CTC blank. The integrated recognizer must declare its byte mapping, CTC blank, resizing and true-length policy.

### Allocated and inactive parameter accounting

The original default source counts are HH1,077,504 and U1,076,268. Removing the256×128 byte embedding and two unused8→8 payload probes removes32,912 parameters. Default visual mixer counts are therefore HH1,044,592 and U1,043,356; these were confirmed by instantiated parameter enumeration.

For FF widths `(f1,f2)` the visual mixer allocated count is:

```
HH = 231958 + 257*(f1+f2)
U  = HH + 9558
Linear128→V head = 129*V
recognizer total = actual shared frontend + mixer + head
```

The helper `ff_for_total_budget` finds near-target symmetric FF widths using the actual frontend count and vocabulary size. These are recognizer counts: a page detector, cropper model, layout model or document parser is absent.

There are4,128 **inherited, permanently inactive scalar parameters** in the retained source: each of two blocks allocates32-output address and readaddr linears but uses only outputs8:32. Eight discarded rows ×129 scalars/row ×two linears ×two blocks =4,128. Their gradients were confirmed zero in the engineering probe. They remain included in allocated/trainable-flag parameter counts and weight-memory estimates. No new padding tensors or dummy parameters were added to hit budgets. Removing those rows would be a further source derivative; it has not been done. An active-coordinate count, if reported, must be separately labeled and deduct those4,128, not replace the full allocated count.

## Sequence mathematics

The following equations describe the implemented forward computation; they are an inspected mathematical specification, not a compiled proof.

Let a feature token be x_t in R^128. VisualLocal uses x_(t-4:t), including its cache, to produce the corrected token h_t and logits for four roles, eight slots and eight payload categories. The source `hard` function returns a one-hot argmax in the forward pass and a straight-through softmax-gradient surrogate in backward. The same routing logits feed both blocks.

For one CogLayer, u_t=LayerNorm(h_t). Its input projection produces z_t and gate logits. The retention a_t lies in(0.5,0.99) and is shared within adjacent channel pairs. The temporal state is

```
r_t = a_t ⊙ r_(t-1) + (1-a_t) ⊙ tanh(z_t).
```

The explicit slot memory has8 slots with8 payload coordinates. Hard roles are background, write, read and erase. The selected slot is a one-hot slot address. Write and erase set an overwrite gate; write stores the mapped softmax payload, while erase stores zero. The update is

```
S_t = (1-G_t) ⊙ S_(t-1) + G_t ⊙ V_t.
```

In training this uses the source scan; in evaluation the source uses cumulative last-write indices and gather. The checked forward results agree exactly between these paths.

The remaining background memory M has shape24×8. Normalized key k_t and query q_t use only output coordinates8:32 of the address/readaddr projections. Its write strength g_t is sigmoid(write_t)^2 times the hard background-role indicator. With v_t=tanh(payload(u_t)), the delta-rule recurrence is

```
M_t = M_(t-1) + g_t * k_t^T * (v_t - k_t * M_(t-1))
background_read_t = q_t * M_t.
```

The source computes this through chunk32 triangular solves. It forms chunk-local key/query products, so “no Transformer attention block” should not be misrepresented as “no token-pair intermediate computation.” It does not retain a growing key/value token history.

The message combines the selected slot for write/read/erase roles and the background read for the background role. The residual update combines temporal state, a gated projected message, and optional Side output, then adds the source FFN residual. All routing remains the original hard forward/straight-through backward mechanism.

U adds two channels per block:

1. An eight-dimensional diagonal slow state, with base retention values0.75,0.75,0.97,0.97,0.997,0.997,0.9999,0.9999 and input-dependent gate shifts.
2. An eight-dimensional reflection state, initialized by a learned vector and multiplied by a hard-selected identity or one of two learned Householder reflection matrices. The axes are constructed to have inner product0.5 in nondegenerate exact arithmetic. The implemented normalization, floating point and associative scan have numerical qualifications; no general formal group theorem has been certified here.

The concatenated16-dimensional Side output projects to128 dimensions. Its projection starts at zero. Thus first-step gradients to Side internals can be zero even though the graph is connected; later optimization behavior remains an empirical question.

## API, state and padding

`HistoricalCogVisualMixer(kind="HH"|"U",ff=(f1,f2))` exposes:

```
forward(tokens[B,T,128], state=None) -> hidden[B,T,128], CogVisualState
step(token[B,128] or[B,1,128], state=None) -> corresponding hidden, CogVisualState
```

A state consists of two block pairs(temporal128, memory32×8), a4×128 visual feature tail, and for U two Side pairs(slow8, reflection8). The adapter recursively clones returned state tensors, without detaching gradients. This compacts last-position views that would otherwise retain the upstream scan's last-chunk backing storage; upstream recurrence operators and source bytes remain unchanged.

At FP32 the logical state payload and measured unique backing-storage both equal5,120 bytes/example for HH and5,248 for U at sequence lengths17 and137 under inference_mode. These measurements exclude parameters, allocator overhead, temporary activations, saved autograd tensors, gradient storage and frontend buffers. Small inference-state storage does not imply equally small training memory.

No state detachment occurs implicitly. `detach_state` is an explicit boundary for truncated backpropagation if a later approved protocol uses it. The engineering checks do not imply that truncating gradients is equivalent to full-sequence training.

The feature mixer is left-to-right causal. Image convolutions may see a bounded image neighborhood to the right of a feature location. Full-system image-prefix causality or streaming cannot be inferred from the mixer result.

Padded suffixes do not alter earlier valid mixer outputs. Their final state is nevertheless after padding, not after each sample's true endpoint. The CTC wrapper returns no carry state for padded batches and rejects stateful padded feature chunks. Stateless CTC training should use the true per-sample output lengths. The complete image frontend's padding, convolution boundary and normalization behavior must be tested independently.

The optional CTC wrapper accepts an injected frontend with `frontend(images,widths)->(tokens,lengths)`; it returns time-major log probabilities, lengths and a carry state only for unpadded feature sequences. It does not implement decoding, alignment filtering, training, evaluation, detector logic or data loading.

## Checked evidence

Executed `draft/check_engineering.py` on synthetic tensors only. Receipt: `engineering_checks.json`.

| Check | HH | U |
|---|---:|---:|
| Source byte-embedding hidden/state parity maximum absolute error |0|0|
| Irregular chunks hidden maximum absolute error |1.1921e-6|1.1325e-6|
| One-token steps hidden maximum absolute error |1.8478e-6|1.9372e-6|
| Irregular chunks state maximum absolute error |2.3842e-7|2.3842e-7|
| One-token steps state maximum absolute error |3.4273e-7|3.8743e-7|
| Changed future versus unchanged prefix |0|0|
| Train/eval forward and state difference |0|0|
| Finite synthetic backward |69/69 parameter tensors|87/87 parameter tensors|
| Full/chunk parameter gradient maximum absolute difference |1.2806e-9|1.0478e-9|
| Full/chunk parameter gradient relative L2 difference |3.7999e-7|3.7754e-7|
| Logical and unique backing-state bytes/example at lengths17 and137 |5120|5248|

For U streaming/backward checks, its initially zero Side projection was deliberately assigned small random weights in memory so both channels affected output. This was a synthetic mechanism probe, not a trained checkpoint or a source-file change. The exact byte-reference parity check used untouched source initialization.

Full-versus-chunk parameter and input gradient comparisons additionally checked that state compaction preserves the across-chunk autograd connection. This is parity of the implemented straight-through surrogate, not a proof that it is the true derivative of hard routing.

The CTC wrapper check verified shape[11,2,257], probability normalization to within2.3842e-7, no padded carry state, and rejection of stateful padded chunks. The budget helper was compared with actual model instantiation at1.5M and8M using an explicitly hypothetical400,000-parameter frontend; the integrated study must replace that input with its actual frontend count.

## Open properties and obligations before claims

- **No scientific fits:** zero optimizer steps; no OCR labels or validation/test data were accessed by this work. No checkpoint is a trained OCR system.
- **No compiled Lean4 bridge:** neither the recurrence specification nor Python execution has a compiled Lean4 refinement bridge, formal proof of source equivalence, or proof about the OCR adaptation.
- **Gradient interpretation:** hard argmax forwarding and straight-through backward are intentionally different mathematical objects. Finite gradients, graph connectivity and forward parity do not demonstrate finite-difference correctness for a smooth model, nor prove that the surrogate optimizes the hard system.
- **Optimization:** one synthetic backward is not evidence of convergence, stable long-run learning, useful role utilization, calibrated probabilities or OCR quality. The zero Side projection and hard routing make this a material empirical question.
- **Scaling:** D remains128. The8M target primarily enlarges FFNs. It does not evaluate a wider recurrent state, more slots, higher payload width or a COG040-width model. Count matching does not match FLOPs, latency, memory peak or effective active capacity.
- **Initialization:** constructing HH and U separately with the same global seed does not ensure identical shared tensors when FF widths differ. A new protocol must explicitly decide whether shared tensors are copied/sliced as in upstream structural studies, or whether it uses a declared independent initialization recipe. Common frontend/head initialization should be paired across model families.
- **Runtime:** only CPU FP32 was tested. CUDA, mixed precision, quantization, export/ONNX, torch.compile, long-document stability and timing remain unverified.
- **Recognition scope:** frontend+sequence mixer+CTC head excludes detection and page-layout parsing. Recognizer parameter counts and feature-state bytes cannot be presented as a complete document OCR footprint.
- **Data and quality:** train/dev/test identities, crop/label mapping, repeat-character CTC feasibility, input-length preservation, split leakage, seed policy, paired schedule, tuning budgets and decode policy belong to the new study. Historical source protocols are not substitutes.
- **Provenance and redistribution:** source attribution is complete for the inspected modules, but no repository license was located. Keep original bytes and checksums with any authorized private review package; do not imply a license was established.
