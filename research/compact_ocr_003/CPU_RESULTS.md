# CPU inference continuation — complete 24-case attempt

**No consistent speed advantage was established for the optional COG backend.** The original implementation stays unchanged. All eight complete-model paired output checks were bit-for-bit identical on their constructed inputs; parameters and buffers were unchanged.

## Paired COG results

Each path has 32 timed forwards in four alternating-order blocks, after four warmups. Each case uses the same initialized complete model and input tensor for both paths. A positive latency reduction means the sidecar was faster in that aggregate. The four block ratios expose variation; values above 1 mean reference/sidecar > 1.

| Size | Family | Width | Original p50 ms | Sidecar p50 ms | Latency reduction | Block speedup ratios |
|---|---|---:|---:|---:|---:|---|
| tiny | cog | 320 | 22.622 | 23.607 | -4.35% | 1.194, 1.084, 0.914, 0.705 |
| tiny | cog | 1024 | 51.112 | 49.771 | +2.62% | 1.111, 1.031, 1.019, 0.988 |
| tiny | cog_unified | 320 | 31.209 | 43.224 | -38.50% | 0.948, 0.522, 1.030, 1.031 |
| tiny | cog_unified | 1024 | 60.525 | 60.149 | +0.62% | 1.056, 0.968, 1.011, 1.047 |
| small | cog | 320 | 73.561 | 70.585 | +4.05% | 1.069, 1.081, 1.034, 1.020 |
| small | cog | 1024 | 189.734 | 171.675 | +9.52% | 1.054, 1.174, 0.985, 0.973 |
| small | cog_unified | 320 | 89.061 | 91.591 | -2.84% | 0.961, 0.969, 0.921, 0.986 |
| small | cog_unified | 1024 | 198.631 | 195.362 | +1.65% | 1.019, 1.014, 1.013, 1.031 |

Small HH at width 320 improved in each timing block, but the result is limited to this host/session. The width-1024 HH aggregate improved while two blocks regressed. Unified and tiny results are mixed; the tiny Unified width-320 case has substantial timing variation. No case or sample was dropped. The safe backend remains optional and is not promoted as a general speed improvement.

## Fresh original-model controls

| Size | Width | Family | Parameters | Original p50 ms | Original p95 ms |
|---|---:|---|---:|---:|---:|
| tiny | 320 | cog | 1,104,484 | 22.622 | 28.413 |
| tiny | 1024 | cog | 1,104,484 | 51.112 | 66.400 |
| tiny | 320 | cog_unified | 1,106,485 | 31.209 | 66.642 |
| tiny | 1024 | cog_unified | 1,106,485 | 60.525 | 73.234 |
| tiny | 320 | tac | 1,106,981 | 46.503 | 112.169 |
| tiny | 1024 | tac | 1,106,981 | 93.473 | 109.632 |
| tiny | 320 | bigru | 1,105,525 | 20.025 | 23.609 |
| tiny | 1024 | bigru | 1,105,525 | 58.795 | 72.544 |
| tiny | 320 | attention | 1,104,661 | 12.259 | 17.849 |
| tiny | 1024 | attention | 1,104,661 | 29.179 | 35.461 |
| tiny | 320 | conv | 1,104,989 | 11.672 | 15.272 |
| tiny | 1024 | conv | 1,104,989 | 29.780 | 33.644 |
| small | 320 | cog | 5,270,403 | 73.561 | 82.477 |
| small | 1024 | cog | 5,270,403 | 189.734 | 258.178 |
| small | 320 | cog_unified | 5,276,397 | 89.061 | 113.483 |
| small | 1024 | cog_unified | 5,276,397 | 198.631 | 213.580 |
| small | 320 | tac | 5,269,105 | 83.692 | 89.280 |
| small | 1024 | tac | 5,269,105 | 196.495 | 229.753 |
| small | 320 | bigru | 5,277,529 | 54.350 | 60.590 |
| small | 1024 | bigru | 5,277,529 | 155.318 | 185.573 |
| small | 320 | attention | 5,281,697 | 49.750 | 56.558 |
| small | 1024 | attention | 5,281,697 | 124.748 | 151.613 |
| small | 320 | conv | 5,283,601 | 47.322 | 64.617 |
| small | 1024 | conv | 5,283,601 | 130.557 | 158.027 |

## Scope and reproducibility

Host CPU: INTEL(R) XEON(R) PLATINUM 8573C. Python 3.12.16; Torch 2.9.1+cpu; Transformers 5.25.0. Each case is a fresh process pinned to logical CPU [8], with one intra-op and one inter-op thread. FP32, batch one, height 48, width 320 or 1024. Only the existing byte-output configurations are timed. The new necks remain untrained.

Inputs are constructed normalized pixels. Timing covers the complete recognizer forward and log-softmax; it excludes startup, loading, preprocessing, text decoding, detection and page layout. These are not OCR quality results or pages/second. Existing official pretrained visual weights are reused.

Whole-process high-water RSS spans 424.4–472.0 MiB. This includes imports, model loading, allocator state and both paths for paired cases. It cannot establish per-backend activation savings, deployed weight size or a memory improvement. The rewrite avoids a specified intermediate tensor by construction, but a separate deployment-memory comparison has not been performed.

The protocol and source hashes were saved before measurements. Each child verifies source stability and hashes model state before/after. RESTORATION_RECEIPT.json links the preserved v2 source to its published manifest. requirements.observed.cpu.txt records the observed environment. No compiler, quantization, accelerator, optimizer, real OCR score or remote execution was used.

The machine is shared; the four block ratios are descriptive and are not cross-host confidence intervals. Do not compare these absolute milliseconds directly to the December 2 host as an architecture change. The fresh controls remain materially faster than COG/TAC in this run.

Raw report and pre-execution protocol are preserved in evidence/CPU_INFERENCE_PAIRED.json and evidence/CPU_INFERENCE_PAIRED.protocol.json (or their lossless archives, when packaged). CPU_INFERENCE_SUMMARY.csv contains every measured path.
