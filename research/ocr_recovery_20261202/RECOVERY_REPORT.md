# OCR recovery and CPU replay handoff

## Outcome

The missing **full validation prediction records are recovered and verified**. The saved training archives contain the original records for all six trained checkpoints, plus the unmatched pretrained TrOCR reference. The exact historical training manifest is also reconstructed byte for byte.

The public inference dependency `research/tac_ocr003/core.py` is recovered from PR692. The **exact private OCR004/005 training runtimes are still absent**. A public helper with the documented prediction interface can support a bounded frozen-weight replay, but it must not be represented as recovery of the full private training source.

This work executed archive reads, checksums, metric recalculation, public-source recovery, strict decoder state loading, an exploratory bootstrap of existing predictions, a deterministic compute planner and no-fit manifest validation. **No model inference, optimizer update, training, credential access, new OCR evaluation, TEST access or remote job occurred.**

## 1. Recovered files

All paths below are under:

`/workspace/scratch/a8afdf33fe2e/ocr_replay_recovery`

| Item | Path |
| --- | --- |
| Complete machine audit | `RECOVERY_AUDIT.json` |
| Repeatable archive/metric audit code | `audit_saved_evidence.py` |
| Original validation manifest | `data/validation_original.jsonl` |
| Exact OCR004/005 filtered training manifest | `data/train_filtered_ocr004.jsonl` |
| Six distinct final prediction files | `evidence/TAC_OCR005_Training_Checkpoints/outputs/{tac,transformer,gru}/seed-{4101,4102}/validation-15.jsonl` |
| Original TAC final predictions | `evidence/TAC_OCR004_Training_Checkpoints/TAC_OCR004_Training_Checkpoints/seed-{4101,4102}/validation-15.jsonl` |
| Original pretrained-reference predictions | `evidence/TAC_OCR005_Training_Checkpoints/outputs/pretrained-trocr/predictions.json` |
| Historical source review and protocol | `evidence/TAC_OCR005_Training_Checkpoints/reproduction/{SOURCE_REVIEW,PROTOCOL}.json` |
| Public inference source tree | `source/` |
| Public source file identities | `SOURCE_RECEIPT.json` |
| Pinned planner and reviewed draft proposals | `planning_snapshot/` |
| Governing-source identity receipt | `PLANNER_SOURCE_RECEIPT.json` |
| Governing source documents | `governance/` |

The CPU agent has materialized validation crops at `/workspace/scratch/a8afdf33fe2e/ocr_cpu_baseline/validation_data`. The archive itself is at `/workspace/scratch/a8afdf33fe2e/ocr_restore/TAC_OCR002_CORD_Starter_Data.zip`.

The starter archive has no wrapper directory. Its root contains `validation_original.jsonl` and `documents.jsonl`; images are `crops/<image_sha256>.png`. There are 12,208 crop members and 900 document metadata records, split 800 training / 100 validation. **Original page pixels are absent.** Page metadata includes original image hashes and publisher shard/row pointers, but explicitly declares incomplete page transcription. No whole-page evaluation can be performed from this archive.

## 2. Verification performed

Both training archives pass ZIP CRC verification. The OCR004 export contains 34 members; OCR005 contains 99. The retained binary checkpoints match their embedded SHA256 manifests: **4 of 4 present entries in OCR004 and 8 of 8 in OCR005**. Those manifests also reference omitted epoch checkpoints and feature-cache binaries: 32 entries absent from OCR004 and 60 absent from OCR005. The omission is consistent with the selected-export scope; it is not evidence those provider artifacts have been recovered.

Every final prediction file has **1,244 unique sample IDs**, in the exact original validation order, with unchanged gold strings. Its saved prediction SHA256 and reported CER/WER/exact accuracy agree with independent arithmetic recomputation. The two TAC prediction files duplicated in OCR005 are **byte-identical** to OCR004. The pretrained TrOCR reference has the same 1,244 IDs and gold strings and its primary metrics also recompute exactly.

The training reconstruction removes only the 12 document IDs recorded in the original source review, retaining all other original JSONL bytes. The result is **11,135 regions from 788 receipts**, matching the historical training-manifest SHA256 exactly.

### Recomputed final development metrics

All rows use 11,268 gold Unicode characters and 2,236 whitespace-split gold words. Character and word scores are micro-aggregated edit counts, with no normalization. Exact accuracy is exact case-sensitive string equality.

| Model | Seed | Character edits | CER | Word edits | WER | Exact regions | Exact accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TAC | 4101 | 1,373 | 12.18494853% | 647 | 28.93559928% | 875 | 70.33762058% |
| TAC | 4102 | 1,319 | 11.70571530% | 647 | 28.93559928% | 881 | 70.81993569% |
| Transformer | 4101 | 1,312 | 11.64359247% | 636 | 28.44364937% | 877 | 70.49839228% |
| Transformer | 4102 | 1,269 | 11.26198083% | 600 | 26.83363148% | 904 | 72.66881029% |
| GRU | 4101 | 1,345 | 11.93645722% | 636 | 28.44364937% | 879 | 70.65916399% |
| GRU | 4102 | 1,327 | 11.77671282% | 638 | 28.53309481% | 871 | 70.01607717% |
| Pretrained TrOCR reference | — | 3,960 | 35.14376997% | 1,137 | 50.84973166% | 589 | 47.34726688% |

All six custom checkpoints have zero missing-EOS outputs in these recorded final predictions. These numbers are **recalculations of historical, already exposed development predictions**. They are not a fresh replay, new held-out evaluation, independent scientific qualification or causal architecture comparison. The pretrained reference has different pretraining, vocabulary, model size and visual access, so its row is an unmatched practical reference.

### Immutable data/archive hashes

| Artifact | SHA256 |
| --- | --- |
| CORD starter archive | `7dd4c52f306c98756997b7dfc7a92aff1b30ade2ef60888b55438b658044c87d` |
| Original validation JSONL | `8f69202910c61f17e2854fc695b91ac44b746febfe8b4fe628bf0615bdaaefe4` |
| Reconstructed training JSONL | `fc9ec2b19ffadfe60159150bc276f55fe9cfef3f27f99cf2e6b8fa03f2967eae` |
| OCR004 training archive | `73c5e2e88038ab5c6499cf71047df991949d10fbe57cbf42fc438bb3f7e84948` |
| OCR005 training archive | `236485c3f8ade5ecae7639aab673baa178be821d091473a7433c0af0c862e01b` |

### Final-prediction hashes

| Model/seed | SHA256 |
| --- | --- |
| TAC 4101 | `7e49fb90c491830ed3f4342413df767f638bcdc54c68ce9ff2d40e125e4ab99e` |
| TAC 4102 | `cf042d493993445dcfaf6a440beaddac4718954473b0508b7e33945e8a4dcec0` |
| Transformer 4101 | `a2037387d8908ba89b9ec984fc589fc4f3ccd6917c4a663b535a6b291e0fa705` |
| Transformer 4102 | `4e79374095e57dcd35ad30461c4f6948fb256b4c68ed72c6ff675c9202962362` |
| GRU 4101 | `f8dd472441f771a83fed189cdb9c65dddad99dc257e935e5726858cde2e576b1` |
| GRU 4102 | `e9541bdeb2c1ee5a07b2208f36e51401e664380aee71bb65501cd07a9f91410d` |

## 3. Source recovery and remaining runtime gaps

The neural implementation is pinned at `d2700f9b3864dab0d71a59a96643bbb72635f144`. Recovered files are the TAC-OCR-001 model, encoder, tokenizer, presets and package initializer, plus LANGCACHE104 model and kernels. Their Git blob hashes match the original public source. No replacement neural implementation was written.

The missing public helper is available at [PR692's immutable source](https://github.com/FPC-effortless/TAC-OSM/blob/02f70765d6af3bad7c2600f95b3f81b99301e8ed/research/tac_ocr003/core.py), Git blob `47ddac83a34fe769c7534b5cf4367db9b9a3eb38`. PR696 contains the identical helper. Its `predict` function accepts only model, visual features, boxes, ownership metadata and a fixed byte ceiling; it starts from BOS and does not accept gold text or gold target lengths.

The exported TAC CLI imports only `predict` from that helper. The exported Transformer/GRU CLI contains its own equivalent single-crop greedy decoding loop and **does not depend on OCR003 core**. The exported CLIs load the retained vision encoder locally; they do not require the original combined TrOCR text-decoder checkpoint.

Required inference dependencies from the historical export are Python, Torch, NumPy, Pillow, `transformers==4.52.1`, `huggingface_hub==0.36.0`, `tokenizers==0.21.4`, and `safetensors==0.6.2`. The recorded original GPU runtime used Torch `2.11.0+cu128`, CUDA 12.8 and FP32. A different CPU package/runtime must be recorded as such and checked against frozen outputs; dependency availability is not established by source recovery alone. The training-only `cryptography`/parity machinery is not called by the inference CLI.

The following gaps remain:

- OCR004 private runtime commit `8ec20f27088486d806290477f582147406e71e24` and OCR005 private runtime commit `efd4942fd5a845d9e35aef53cb3ea461b011b06d` are not resolvable in the inspected public repository.
- Neither saved training archive contains `source.bin` or the exact private `core.py`. OCR005's preserved asset manifest identifies its missing `source.bin` as 314,687 bytes, SHA256 `dc901d4c7dcd6ea05d49f28d5509bb52986b1e2a49e75e80749cd56e3165e6a2`.
- The recorded private Kaggle locations remain [OCR004 runtime input](https://www.kaggle.com/datasets/eweewee2/tac-ocr004-pilot-runtime), [OCR004 output version1](https://www.kaggle.com/code/eweewee2/tac-ocr004-cord-pilot/1) and [OCR005 output version1](https://www.kaggle.com/code/eweewee2/tac-ocr005-decoder-controls/1). No authenticated access or credential retrieval was attempted.
- Public OCR003 training/staging files are retained as provenance references. Their original 11,199-row/seeds1101/1102 training protocol is **not** the later OCR004/005 recipe. Do not launch that earlier trainer as an OCR004 reproduction.

## 4. Exact execution-policy distinction

Governing files and planner were recovered from TAC-OSM master `5f288776f87be1423ec607f5077b96400654ffdc`. The source files were checked against their Git blob identities before invoking the planner. See [phone planner source](https://github.com/FPC-effortless/TAC-OSM/blob/5f288776f87be1423ec607f5077b96400654ffdc/src/tac_osm/phone_research_ops.py) and [canonical parity gate](https://github.com/FPC-effortless/TAC-OSM/blob/5f288776f87be1423ec607f5077b96400654ffdc/scripts/validate_research_parity.py).

| Activity | Correct classification | Executed result / remaining gate |
| --- | --- | --- |
| Recalculate already saved historical predictions | Recovery/arithmetic audit | Complete; all source rows and metrics agree |
| Load frozen exports and compare the first six existing crops per checkpoint with recorded output | `kind: replay`; immutable-weight correspondence diagnostic | Planner: `AWAITING_OPERATOR_APPROVAL`, GitHub Actions CPU, no planning blockers; bounded source/runtime review and existing authorization still apply |
| Produce new Tesseract predictions over 1,244 crops | `kind: evaluation`; unmatched practical reference | Planner: `BLOCKED_EVIDENCE_OR_DESIGN` with the two execution blockers below |
| Train a new compact OCR candidate or make matched architecture claims | New prospective study | Full registered-scale, data/exposure/compute, signed prefit and final gates; no training authorized by this recovery |

The no-fit manifests return `PASS_DIAGNOSTIC_ONLY`, `eligible_for_architecture_superiority:false`, and `reward_integrity:NOT_APPLICABLE_HISTORICAL_OR_NO_FIT`. This is the validator's explicit diagnostic scope, **not** evidence of source authenticity, a new accuracy result, or clearance of the phone planner's evaluation gate.

The fresh Tesseract evaluation retains these exact blockers:

1. `independent signed prefit reward/source/ACL evidence required at execution`
2. `independent evaluator and protected evaluation authorization required`

The queue planner never grants training/TEST authority and returns exit0 even when its JSON state is blocked. A launcher must inspect the JSON state and blockers. It must not relabel fresh scoring as `no_fit` to obtain `READY_NO_FIT`, manufacture an independent signature, or treat a test key or local fixture as scientific evidence.

An existing explicit user grant can satisfy operator authorization for its actual scope; the planner's static `AWAITING_OPERATOR_APPROVAL` string is not a reason to ask the same question again. It does not substitute for missing independent source/evaluator evidence.

## 5. Runnable draft and reproduction commands

From `planning_snapshot/`:

```bash
python scripts/phone_lab.py plan research/phone_queue/ocr-historical-cpu-replay-20261202.json
python scripts/validate_research_parity.py --manifest research/mathematical-engineering/ocr_historical_cpu_replay_20261202/FAIR_COMPARISON.json --phase preflight
python scripts/phone_lab.py plan research/phone_queue/ocr-tesseract-validation-20261202.json
```

The shared scoped protocol is `research/ocr_cpu_recovery_20261202/PROTOCOL.json`. The replay is frozen at the first six publisher-order crops for each of TAC/Transformer/GRU × seeds 4101/4102, maximum 64 generated bytes, FP32 CPU, two threads, 1,200-second wall cap, zero optimizer updates and exact recorded text/EOS agreement.

The prepared Tesseract baseline pins version 5.5.0, English weights SHA256 `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`, OEM 1, PSM 7, one thread and exact PNG pixels. Raw CLI output is retained; only the single terminal CLI LF is removed by the scorer adapter. The engine receives a hash-only crop filename plus fixed flags, not semantic IDs, gold text, target lengths or annotations. Seed 20261202 records analysis resampling, not stochastic Tesseract inference; the historical model seeds remain 4101/4102.

A separate CPU agent reviewed the draft's source/data scope and corrected the deterministic-seed and filename-boundary wording before final planning. That review is ordinary engineering review, **not an access-separated evaluator attestation**.

For a genuinely new trained study, the current signed preflight command is:

```bash
python scripts/validate_research_parity.py --manifest research/mathematical-engineering/<study>/FAIR_COMPARISON.json --phase preflight --reward-evidence /trusted-supervisor/prefit-attestation.json
```

The trusted public key must come from the operator-controlled `TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX` environment/configuration. The model process must never create the independent signing key. Postfit qualification uses the same command with `--phase final` and the access-separated postfit attestation. A count-only or no-fit diagnostic pass does not authorize optimization.

## 6. Claim limits retained

This restores historical evidence and an engineering replay route. It does not close full training-FLOP parity, independent source/ACL qualification, full-model mathematical obligations, Pidgin/naira coverage, handwriting, detection, table/formula, long-document or deployment claims. The historical weights, predictions, failures and study registrations remain unchanged.


## 7. Strict decoder loading completed after recovery

`strict_decoder_load.py` loaded all six exported safetensors into the exact original d2700f9 neural implementation under Torch 2.9.1+cpu / safetensors 0.8.0. **All six strict loads passed with zero missing or unexpected keys**, exact loaded tensor values, finite weights, matching allocated decoder counts and preserved embedding/output weight tying. `STRICT_DECODER_LOAD.json` retains every original config, weight/config digest, source identity and environment.

This check made **zero forward calls**, new predictions or optimizer steps. It did not load a pickle, encoder or OCR003 helper. It closes state/config/count compatibility; it does not prove end-to-end recognition or recover the private training runtime. The default system Python lacked Torch; the successful run used `/workspace/scratch/a8afdf33fe2e/ocr_env/bin/python`.

The scripts now accept explicit archive/source/output paths and use their own directory as a portable default. Example:

```bash
python strict_decoder_load.py --archive-dir /path/to/private/archives --source-root /path/to/recovered/source
python paired_receipt_bootstrap.py --validation-manifest /path/to/validation_original.jsonl --predictions-root /path/to/outputs --output-dir /path/to/results
```

## 8. Exploratory paired receipt-cluster reanalysis

`paired_receipt_bootstrap.py` uses the **saved** six-model prediction files; it produces no new model outputs. It averages the two fixed trained seeds' edit/correct counts within each receipt, then resamples the 100 original receipts jointly across families 10,000 times with NumPy RNG seed 20261202. Each resample computes the original corpus-micro metric using its resampled character/word/crop denominator. Intervals are unadjusted 95% percentile intervals.

| Difference: TAC minus reference | Point difference, percentage points | Receipt-sampling 95% interval, percentage points |
| --- | ---: | ---: |
| Transformer CER | +0.4925 | [+0.0237,+0.9500] |
| Transformer WER | +1.2970 | [+0.2871,+2.2984] |
| Transformer exact accuracy | −1.0048 | [−2.0505,0.0000] |
| GRU CER | +0.0887 | [−0.3790,+0.5663] |
| GRU WER | +0.4472 | [−0.5714,+1.4713] |
| GRU exact accuracy | +0.2412 | [−1.0261,+1.5442] |

Positive CER/WER differences mean TAC has more error; positive exact-accuracy differences mean TAC has more exact transcriptions. This conditional reanalysis supports the narrow statement that these two saved Transformer checkpoints had lower error on the resampled receipt population. It does **not** estimate training-seed uncertainty: only two training seeds are fixed here. It is post-hoc DEV analysis, with no multiple-comparison correction, no new holdout, no measured training-FLOP parity and no architecture-superiority qualification.

`PAIRED_RECEIPT_BOOTSTRAP.json` includes exact input hashes and metric definitions. `PAIRED_RECEIPT_SUFFICIENT_STATISTICS.json` preserves per-receipt integer numerator/denominator counts for reproduction. `VALIDATOR_INTERFACE.md` documents the exact current preflight/final CLI, manifest contract and external attestation schema without generating evidence or keys.
