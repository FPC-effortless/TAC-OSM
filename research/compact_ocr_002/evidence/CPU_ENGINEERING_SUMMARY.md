# CPU engineering profile: constructed pixels only

**All 52 jobs passed:** 24 actual research recognizers and two unchanged native controls, each at widths 320 and 1024. All outputs were finite, and the forward source stayed unchanged. The new COG, COG-U, TAC, BiGRU, attention, and convolution mixers remain untrained. No OCR scoring or optimizer step was performed.

At width 320, attention or convolution had the lowest measured median in every research cohort. This run does not demonstrate a CPU latency advantage for COG or TAC. It supplies execution-cost evidence for the models; quality remains unmeasured.

## Method

One fresh process per model/width; one intra-op and one inter-op CPU thread, pinned to logical CPU 0; FP32; batch 1; 48-pixel height; deterministic uniform random inputs in [-1,1], interpreted as already normalized BGR pixels. Three warmups preceded 25 timed forwards. p50/p95 use linear interpolation of the sorted raw samples. This is one serial run on a shared host; close differences and noisy p95 values are not stable rankings or service guarantees.

The host reported AMD EPYC 9V74, Linux x86_64 kernel 6.18.64, and nine visible logical CPUs. Runtime: Python 3.12.16, PyTorch 2.9.1+cpu, Transformers 5.25.0, MKLDNN enabled, eager eval/inference mode. No torch.compile or optimized ONNX/Paddle deployment was used.

Timing includes model forward, Python API overhead, and native softmax or research log_softmax. It excludes startup, image decoding/resizing/normalization, CTC text decoding, detection, layout, page processing, and FLOP instrumentation.

## Research results

Each cell reports **p50 / p95 milliseconds per forward**. All research models use horizontal pool 1: 80 sequence steps at width 320 and 256 at width 1024. Publisher models retain the full original final classifier (6,906 tiny or 18,710 small classes); the separate byte track uses 257 classes and reallocates the saved parameters to the mixer. Preserving the classifier with a new untrained mixer does not preserve the original recognizer's quality.

| Track | Size | Family | Parameters | Width 320 p50 / p95 | Width 1024 p50 / p95 |
|---|---|---|---:|---:|---:|
| Publisher | tiny | COG | 1,105,260 | 13.85 / 16.21 | 38.44 / 44.13 |
| Publisher | tiny | COG-U | 1,107,714 | 18.76 / 23.76 | 41.32 / 45.65 |
| Publisher | tiny | TAC | 1,105,930 | 17.02 / 19.15 | 36.22 / 38.18 |
| Publisher | tiny | BiGRU | 1,105,614 | 12.61 / 18.39 | 35.50 / 37.88 |
| Publisher | tiny | Attention | 1,106,670 | 9.79 / 10.59 | 28.71 / 55.65 |
| Publisher | tiny | Convolution | 1,105,374 | 10.69 / 11.72 | 30.79 / 35.57 |
| Publisher | small | COG | 5,262,068 | 49.68 / 53.88 | 135.99 / 158.19 |
| Publisher | small | COG-U | 5,269,258 | 52.52 / 60.09 | 137.33 / 144.52 |
| Publisher | small | TAC | 5,271,338 | 59.05 / 68.95 | 146.15 / 170.58 |
| Publisher | small | BiGRU | 5,263,502 | 49.69 / 54.14 | 138.77 / 142.19 |
| Publisher | small | Attention | 5,276,750 | 48.43 / 52.89 | 123.93 / 129.80 |
| Publisher | small | Convolution | 5,264,910 | 45.36 / 48.58 | 123.20 / 133.00 |
| Byte | tiny | COG | 1,104,484 | 17.14 / 18.98 | 46.41 / 55.37 |
| Byte | tiny | COG-U | 1,106,485 | 20.74 / 22.34 | 51.43 / 53.31 |
| Byte | tiny | TAC | 1,106,981 | 35.64 / 42.81 | 68.22 / 79.75 |
| Byte | tiny | BiGRU | 1,105,525 | 16.02 / 18.30 | 46.59 / 52.46 |
| Byte | tiny | Attention | 1,104,661 | 10.17 / 10.99 | 32.41 / 39.99 |
| Byte | tiny | Convolution | 1,104,989 | 10.56 / 13.21 | 29.40 / 33.33 |
| Byte | small | COG | 5,270,403 | 60.06 / 66.53 | 180.92 / 206.77 |
| Byte | small | COG-U | 5,276,397 | 67.19 / 74.45 | 189.09 / 206.56 |
| Byte | small | TAC | 5,269,105 | 70.15 / 72.95 | 172.98 / 189.28 |
| Byte | small | BiGRU | 5,277,529 | 45.62 / 47.81 | 149.69 / 165.11 |
| Byte | small | Attention | 5,281,697 | 41.21 / 43.29 | 127.85 / 150.49 |
| Byte | small | Convolution | 5,283,601 | 42.01 / 47.63 | 133.76 / 212.44 |

## Unchanged native controls

These retain the complete official guide/LightSVTR and CTC heads and original horizontal pool 2: **40 / 128 steps** at widths 320 / 1024. They are geometry-different deployment references, not an experiment isolating the new mixer. All checkpoint/config SHA-256 digests were verified. Every learned tensor loaded strictly; only absent PyTorch num_batches_tracked buffers were initialized to zero before strict loading.

| Native recognizer | Parameters | Width 320 p50 / p95 | Width 1024 p50 / p95 |
|---|---:|---:|---:|
| tiny | 1,106,702 | 7.63 / 8.11 | 22.64 / 27.97 |
| small | 5,275,238 | 42.48 / 48.74 | 114.71 / 125.01 |

## Memory and operation-count limits

Imported-runtime current RSS was 310.1–311.1 MiB; whole-process peak RSS through model loading and forwards was 340.2–432.3 MiB across all 52 jobs. These include Python/runtime, allocator state, weights, buffers, loading high-water marks, and workspaces. **They are not activation-memory estimates.** Current RSS and peak RSS are separate /proc and resource.ru_maxrss observations; small counter discrepancies are preserved in the raw record. Both were recorded before FLOP instrumentation.

All forward FlopCounterMode runs succeeded with **partial coverage**. Missing arithmetic includes COG triangular solves, CPU fused attention in attention/several TAC/native-small graphs, normalization, softmax, nonlinearities, scans, and elementwise work. Per-operator names and call counts are in the full JSON. The counted operations cannot support total-FLOP, 1% compute-parity, training-compute, or backward-cost claims. Learned routing and optimized kernels may change the eventual workload.

## Evidence and reproduction

- [Full profile](CPU_ENGINEERING_PROFILE.json.gz) contains all 52 observations, all 25 raw timing samples per observation, parameter receipts, native strict-load receipts, source hashes, host data, memory counters, and partial operation coverage.
- [CSV summary](CPU_ENGINEERING_SUMMARY.csv) contains one row per model/width with exact numeric results.
- [Original snapshot manifest](CPU_PROFILE_SOURCE_SNAPSHOT_MANIFEST.json) records the package snapshot used for timing. The current forward dependency files match that snapshot; no duplicate source package is required.
- [Packaging verification](CPU_PROFILE_PACKAGING_VERIFICATION.json) records byte identity, syntax, CLI-help checks, and artifact hashes. An earlier run was aborted on a source-change guard and excluded entirely; no rows from that attempt enter this profile.

From the project root, after installing the locked environment and preparing the pinned assets, reproduce with a fresh output directory:

```bash
python profile_cpu_engineering.py --source-dir . --assets-dir assets \
  --config-file evidence/PARAMETER_COUNTS.json \
  --output-dir runs/cpu_engineering --widths 320 1024 \
  --threads 1 --warmups 3 --repeats 25
```

The packaged profiler is byte-identical to the executed harness; its original SHA-256 is `ef2bbdd7fe538c458d956e5db43abe34b4c66ae4f87e910577858608b615ca1b`. The full aggregate is also an unchanged copy. The original absolute paths in its provenance identify the execution workspace; the command above uses portable CLI paths. The reproduced run will hash the current project source and record its own host/timing evidence.

### Archived raw evidence

Large raw JSON reports are stored as lossless `.json.gz` files. Run `python unpack_evidence.py` from the study directory to verify their compressed and original SHA-256 values and restore their exact executed bytes. The archive index is `evidence/COMPRESSED_EVIDENCE_INDEX.json`; summaries and source code remain directly readable.
