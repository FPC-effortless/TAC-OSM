"""Summarize the preserved CPU attempt without changing or selecting its rows."""
from __future__ import annotations
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    report = json.loads((ROOT / "evidence/CPU_INFERENCE_PAIRED.json").read_text())
    if report["status"] != "COMPLETE_ENGINEERING_ONLY" or report["failures"] or len(report["rows"]) != 24:
        raise ValueError("Expected the complete 24-case attempt")
    paired = [row for row in report["rows"] if row["parity"] is not None]
    assert len(paired) == 8 and all(row["parity"]["bitwise_equal"] for row in paired)
    header = ["size", "family", "width", "parameters", "path", "p50_ms", "p95_ms", "samples"]
    with (ROOT / "evidence/CPU_INFERENCE_SUMMARY.csv").open("w") as out:
        writer = csv.writer(out); writer.writerow(header)
        for row in report["rows"]:
            for mode, stats in row["measurements"].items():
                writer.writerow([row["config"]["size"], row["config"]["family"], row["width"],
                                 row["parameters"], mode, stats["p50_ms"], stats["p95_ms"], stats["n"]])
    lines = ["# CPU inference continuation — complete 24-case attempt", "",
        "**No consistent speed advantage was established for the optional COG backend.** "
        "The original implementation stays unchanged. All eight complete-model paired output checks "
        "were bit-for-bit identical on their constructed inputs; parameters and buffers were unchanged.", "",
        "## Paired COG results", "",
        "Each path has 32 timed forwards in four alternating-order blocks, after four warmups. "
        "Each case uses the same initialized complete model and input tensor for both paths. "
        "A positive latency reduction means the sidecar was faster in that aggregate. "
        "The four block ratios expose variation; values above 1 mean reference/sidecar > 1.", "",
        "| Size | Family | Width | Original p50 ms | Sidecar p50 ms | Latency reduction | Block speedup ratios |",
        "|---|---|---:|---:|---:|---:|---|"]
    for row in paired:
        baseline = row["measurements"]["reference"]["p50_ms"]
        sidecar = row["measurements"]["optimized"]["p50_ms"]
        ratios = ", ".join(f"{block['paired_speedup']:.3f}" for block in row["blocks"])
        lines.append(f"| {row['config']['size']} | {row['config']['family']} | {row['width']} | "
                     f"{baseline:.3f} | {sidecar:.3f} | {(1-sidecar/baseline)*100:+.2f}% | {ratios} |")
    lines += ["", "Small HH at width 320 improved in each timing block, but the result is limited to this host/session. "
              "The width-1024 HH aggregate improved while two blocks regressed. Unified and tiny results are mixed; "
              "the tiny Unified width-320 case has substantial timing variation. No case or sample was dropped. "
              "The safe backend remains optional and is not promoted as a general speed improvement.", "",
              "## Fresh original-model controls", "",
              "| Size | Width | Family | Parameters | Original p50 ms | Original p95 ms |",
              "|---|---:|---|---:|---:|---:|"]
    for row in report["rows"]:
        stats = row["measurements"]["reference"]
        lines.append(f"| {row['config']['size']} | {row['width']} | {row['config']['family']} | "
                     f"{row['parameters']:,} | {stats['p50_ms']:.3f} | {stats['p95_ms']:.3f} |")
    first = report["rows"][0]["runtime"]
    peaks = [row["process_peak_rss_bytes"] / 1024**2 for row in report["rows"]]
    lines += ["", "## Scope and reproducibility", "",
        f"Host CPU: {first['cpu_model']}. Python {first['python']}; Torch {first['torch']}; "
        f"Transformers {first['transformers']}. Each case is a fresh process pinned to logical CPU "
        f"{first['affinity']}, with one intra-op and one inter-op thread. FP32, batch one, height 48, "
        "width 320 or 1024. Only the existing byte-output configurations are timed. The new necks remain untrained.", "",
        "Inputs are constructed normalized pixels. Timing covers the complete recognizer forward and log-softmax; "
        "it excludes startup, loading, preprocessing, text decoding, detection and page layout. "
        "These are not OCR quality results or pages/second. Existing official pretrained visual weights are reused.", "",
        f"Whole-process high-water RSS spans {min(peaks):.1f}–{max(peaks):.1f} MiB. This includes imports, model loading, "
        "allocator state and both paths for paired cases. It cannot establish per-backend activation savings, "
        "deployed weight size or a memory improvement. The rewrite avoids a specified intermediate tensor by "
        "construction, but a separate deployment-memory comparison has not been performed.", "",
        "The protocol and source hashes were saved before measurements. Each child verifies source stability "
        "and hashes model state before/after. RESTORATION_RECEIPT.json links the preserved v2 source to its "
        "published manifest. requirements.observed.cpu.txt records the observed environment. "
        "No compiler, quantization, accelerator, optimizer, real OCR score or remote execution was used.", "",
        "The machine is shared; the four block ratios are descriptive and are not cross-host confidence intervals. "
        "Do not compare these absolute milliseconds directly to the December 2 host as an architecture change. "
        "The fresh controls remain materially faster than COG/TAC in this run.", "",
        "Raw report and pre-execution protocol are preserved in evidence/CPU_INFERENCE_PAIRED.json and "
        "evidence/CPU_INFERENCE_PAIRED.protocol.json (or their lossless archives, when packaged). "
        "CPU_INFERENCE_SUMMARY.csv contains every measured path.", ""]
    (ROOT / "CPU_RESULTS.md").write_text("\n".join(lines))
    print(json.dumps({"cases": len(report["rows"]), "paired": len(paired), "whole_model_exact_cases": len(paired),
                      "general_speed_advantage_established": False, "new_fits": 0}))


if __name__ == "__main__":
    main()
