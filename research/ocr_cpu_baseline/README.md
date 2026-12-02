# Prepared CORD CPU reference baseline

## What is complete

The source audit, isolated CPU dependency setup, strict Tesseract runner, metric implementation, fixture tests, and canonical-planner preparation entrypoint are implemented. **No Tesseract transcription or other new model evaluation has been performed. No model was fitted.**

The only real-data operation performed here was verification and extraction of the original validation manifest and its original cropped PNG files. This is data provenance evidence, not an OCR result. The fixture tests use constructed strings and trivial subprocesses; they supply no scientific accuracy evidence.

The canonical repository planner currently returns `BLOCKED_EVIDENCE_OR_DESIGN` for this fresh evaluation, requiring:

1. Independent signed prefit reward/source/ACL evidence at execution.
2. An independent evaluator and protected evaluation authorization.

`ci_preflight.py` parses that state and its blocker list, records them, and exits 2. The canonical planner's own process returns zero for a valid but blocked proposal, so its exit code alone must never authorize evaluation. The preparation entrypoint never starts OCR or dispatches an external job. **The standalone `baseline.py run` command is disabled:** it rejects before reading protocol/data files or invoking an executable, with no approval token or override. The importable evaluation function is an internal draft backend retained for constructed fixtures and a future qualified executor; it is not a security sandbox. The future repository-reviewed protected executor must verify independent signed evidence and operator authorization before using that backend.

## Frozen source and population

| Item | Verified value |
| --- | --- |
| Source archive | `TAC_OCR002_CORD_Starter_Data.zip` |
| Archive SHA256 | `7dd4c52f306c98756997b7dfc7a92aff1b30ade2ef60888b55438b658044c87d` |
| Manifest | `validation_original.jsonl` |
| Manifest SHA256 | `8f69202910c61f17e2854fc695b91ac44b746febfe8b4fe628bf0615bdaaefe4` |
| Original validation rows | 1,244 |
| Original validation documents | 100 |
| Unique cropped PNG files | 1,239 |
| Gold Unicode characters | 11,268 |
| Gold whitespace-separated words | 2,236 |
| Region definition | `publisher_row_within_field` |

Five repeated image identities remain in their original rows; they are not removed or reweighted. The full original row order remains unchanged. Every row must belong to `validation`, have a unique sample ID, preserve its text SHA256, and reference exactly `crops/<image_sha256>.png`. The runner verifies every selected PNG's SHA256 before invoking OCR. There is no subset/limit argument and no train/test scoring path.

`prepare` reads the source archive's validation manifest and only those crop members named by that manifest. It does not call `extractall`, read training/test annotations, or reconstruct source pages. The prepared data directory is `validation_data/`. `source_receipt.json` records the successful audit. A source or membership mismatch aborts before model invocation.

### Why page evaluation is unavailable

The starter archive has cropped region PNGs and publisher annotations, but no original page-image files. All 100 validation document metadata records state `complete_page_transcription: false`. Combining cropped regions would not reconstruct the original pixels, and joining annotation text would not establish a complete page reference. This runner therefore implements crop recognition only. Page detection, reading order, table reconstruction, and full-page latency remain unmeasured.

## Fixed reference configuration

`PROTOCOL.json` declares Tesseract 5.5.0, English weights, LSTM engine mode 1, page-segmentation mode 7, and one OpenMP thread. The English traineddata file is 4,113,088 bytes with SHA256 `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`.

The supplied PNG is passed unchanged. There is no resize, thresholding, deskewing, added border, case conversion, Unicode normalization, dictionary adaptation, configuration search, or validation-driven selection. Mode 7 treats each original publisher field-row crop as a text line. This is one fixed practical reference configuration; it is not a claim that this is the best possible Tesseract setup for CORD.

CORD receipt content is primarily Indonesian; only the installed English model is included here. This is an unmatched pretrained deployment reference. Its unknown pretraining exposure and learned capacity are not matched to the historical trained controls, so any eventual result cannot establish a parameter-matched architecture win.

### Prediction boundary and serialization

The engine subprocess receives a hash-only crop filename, its image bytes, fixed OCR options, and the pretrained English model. It does not receive target text, annotation labels, sample IDs, target lengths, gold word counts, or other predictions. Target text is used only in scoring after the subprocess returns. This code-level boundary is not a substitute for the repository-required independent evaluator/ACL attestation.

Raw stdout bytes and stderr are retained per crop. The explicit output adapter removes **exactly one final LF byte**, the normal CLI record terminator. It does not trim spaces, remove a second newline, convert CRLF, change case, normalize Unicode, or repair spelling. Invalid UTF-8 is recorded as an engine failure. This adapter is declared in the protocol and fixture-tested; it is not hidden text normalization.

### Exact historical score definitions

- **CER:** sum of character Levenshtein distances divided by the sum of original reference character counts. Characters are Python Unicode code points, not UTF-8 bytes. The corpus ratio is used, rather than the mean of per-crop ratios.
- **WER:** sum of Levenshtein distances over Python `str.split()` word sequences divided by the total original reference word count.
- **Exact crop accuracy:** original target string equals the adapted prediction string, case-sensitively.

No target normalization is applied. The denominator guard is `max(1, denominator)`, matching the historical scorer. A timeout, nonzero process exit, or invalid UTF-8 counts as an empty prediction and keeps its full original denominator. Raw failed output is preserved for diagnosis. An incomplete population or launch/artifact exception after output creation receives an `incomplete.json` record and no successful full-corpus summary. If the filesystem itself prevents writing that marker, the runner reports the recording failure and still raises the original error. Abrupt process/host termination cannot guarantee a final marker.

The optional uncertainty summary is a predeclared 2,000-replicate percentile bootstrap with seed 20261202, resampling whole documents rather than individual correlated crops. It is an uncertainty estimate for these 100 validation receipts, not external validation or a correction for prior validation access.

## Timing and resource scope

Each crop starts a new Tesseract CLI process and loads the model. Per-crop wall time includes process startup, model loading, image-file I/O, OCR, and process completion. No warm-up runs or persistent model process are used. The source audit reads every image before measurement, so the OS file cache is not cold. These measurements must not be described as warmed in-process model latency or compared directly with cached GPU decoder timings.

The runner records subprocess wall time, serial loop elapsed time, child process CPU time, and a 5 ms sampled child RSS peak. The sampled RSS is a lower bound on the child's true peak; it excludes the Python parent and is not total host memory. Raw artifact writes and per-row scoring are included in the serial loop time but excluded from the subprocess time. Aggregate scoring/bootstrap time and source-preflight time are reported separately.

There is a 30-second per-crop timeout and a 1,200-second evaluation ceiling. No earlier output directory is overwritten. The runner records the protocol, runner, executable, model, predictions, and summary SHA256 values. Every failure remains in the artifacts.

## Runtime prepared in this workspace

The executable is `/workspace/scratch/a8afdf33fe2e/ocr_env/bin/python`, Python 3.12.16. Imports succeeded for PyTorch 2.9.1+cpu, safetensors 0.8.0, NumPy 2.3.5, Pillow 12.0.0, and psutil 7.2.2. CUDA is unavailable. The host exposes nine logical CPUs and approximately 10.45 GB RAM.

The official PyTorch CPU index was reachable normally, but it did not list a Python 3.12 Linux CPU wheel for historical receipt version 2.11.0. Version 2.9.1+cpu was available and installed. Any future historical neural replay must disclose this runtime-version difference and verify actual output correspondence; installation/import success alone does not establish replay compatibility.

The Tesseract runner itself needs only Python, psutil, and the externally installed/pinned Tesseract binary and English weights. `requirements-baseline.txt` is the minimal Python dependency; `requirements.lock.txt` inventories the larger isolated environment prepared for potential authorized neural replay. Transformers was not installed because this runner does not need it.

## Reproduction commands

These commands only audit data or run constructed fixtures:

```bash
python baseline.py prepare --archive /path/to/TAC_OCR002_CORD_Starter_Data.zip --output /new/path/validation_data
python baseline.py audit --data /path/to/validation_data
python -m unittest -v test_baseline.py
```

The following entrypoint is suitable for a repository GitHub Actions preparation job. It never dispatches a job or evaluates a model. The data archive must already be provided through an authorized source; this script neither acquires credentials nor fetches private data:

```bash
python ci_preflight.py \
  --repository /path/to/TAC-OSM \
  --proposal research/phone_queue/ocr-tesseract-validation-20261202.json \
  --data /path/to/validation_data \
  --output /new/path/preflight_evidence
```

There is no enabled standalone scientific evaluation command. `python baseline.py run` exits 2 before any protocol/data read or process invocation. A targeted CLI trap fixture checks that boundary. A future repository-reviewed protected executor can integrate the internal `run_evaluation` backend after satisfying the real evidence and authorization gates; that integration is currently absent. No real-data evaluation has been executed.

## Files and verification evidence

| File | Purpose |
| --- | --- |
| `baseline.py` | Actual source audit, validation-only extraction, OCR subprocess, metrics, timing, and evidence implementation |
| `PROTOCOL.json` | Fixed configuration, population, failure accounting, and claim limits |
| `ci_preflight.py` | Canonical planner integration; no evaluation or dispatch |
| `test_baseline.py` | Constructed metric, split, path, serialization, subprocess, and planner fixtures |
| `final_fixture_tests.log` | Latest 20-test fixture suite, including the disabled-CLI trap |
| `ci_preflight_evidence/` | Executed source audit, fixture logs, canonical plan, and retained blocked status |
| `environment_inventory.json` | Observed imported package/runtime/Tesseract details |
| `dependency_install.log` | Actual official-source installation output |
| `install_commands.json` | Exact package installation commands |
| `requirements.lock.txt` | Complete pinned isolated environment inventory |
| `validation_data/source_receipt.json` | Original validation byte and population audit |

No trained weights, fresh real-data OCR predictions, score claims, independent signatures, or approval receipts were created in this work.
