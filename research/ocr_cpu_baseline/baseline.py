#!/usr/bin/env python3
"""Prepared, validation-only Tesseract baseline; importing never invokes OCR.

`audit` and `prepare` inspect original data without invoking a model.
The standalone `run` CLI is disabled pending protected executor integration.
The importable evaluation backend is an internal draft, not a security sandbox.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import random
import resource
import shutil
import subprocess
import sys
import time
import zipfile

import psutil

MANIFEST_NAME = "validation_original.jsonl"
MANIFEST_SHA256 = "8f69202910c61f17e2854fc695b91ac44b746febfe8b4fe628bf0615bdaaefe4"
ARCHIVE_SHA256 = "7dd4c52f306c98756997b7dfc7a92aff1b30ade2ef60888b55438b658044c87d"
EXPECTED_COUNTS = {"regions": 1244, "documents": 100,
                   "gold_characters": 11268, "gold_words": 2236}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_validation_bytes(data, expected_sha256=MANIFEST_SHA256):
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Validation manifest hash differs from preregistration")
    rows = [json.loads(line) for line in data.splitlines() if line]
    seen = set()
    for row in rows:
        if row.get("split") != "validation":
            raise ValueError("Only the original validation split is permitted")
        if not isinstance(row.get("text"), str) or not row["text"]:
            raise ValueError("Every row needs its original nonempty target")
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("Missing or duplicate sample identity")
        seen.add(sample_id)
        if not isinstance(row.get("document_id"), str) or not row["document_id"]:
            raise ValueError("Missing document identity")
        text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
        if text_hash != row.get("text_sha256"):
            raise ValueError("Original target hash mismatch")
        image_hash = row.get("image_sha256", "")
        if len(image_hash) != 64 or any(c not in "0123456789abcdef" for c in image_hash):
            raise ValueError("Invalid image digest")
        expected_path = PurePosixPath("crops") / (image_hash + ".png")
        if row.get("image_path") != str(expected_path):
            raise ValueError("Only hash-named original crop PNGs are permitted")
    if not rows:
        raise ValueError("Empty validation manifest")
    return rows


def manifest_counts(rows):
    return {"regions": len(rows), "documents": len({r["document_id"] for r in rows}),
            "gold_characters": sum(len(r["text"]) for r in rows),
            "gold_words": sum(len(r["text"].split()) for r in rows)}


def verify_counts(rows):
    actual = manifest_counts(rows)
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Full validation membership changed: {actual!r}")
    return actual


def prepare_validation(archive, output):
    """Extract only allowed validation rows/crops. Never extract arbitrary ZIP paths."""
    archive, output = Path(archive), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh output directory; do not replace original data")
    if sha256_file(archive) != ARCHIVE_SHA256:
        raise ValueError("Original starter archive hash mismatch")
    with zipfile.ZipFile(archive) as z:
        names = [item.filename for item in z.infolist()]
        if len(names) != len(set(names)):
            raise ValueError("Ambiguous duplicate archive members")
        manifest = z.read(MANIFEST_NAME)
        rows = read_validation_bytes(manifest)
        counts = verify_counts(rows)
        # Audit all selected bytes before writing; no train/test annotation is opened.
        crops = {}
        for row in rows:
            name = row["image_path"]
            if name not in crops:
                pixels = z.read(name)
                if hashlib.sha256(pixels).hexdigest() != row["image_sha256"]:
                    raise ValueError("Original validation PNG hash mismatch")
                crops[name] = pixels
    output.mkdir(parents=True)
    (output / "crops").mkdir()
    (output / MANIFEST_NAME).write_bytes(manifest)
    for name, pixels in crops.items():
        (output / name).write_bytes(pixels)
    result = {"status": "SOURCE_BYTES_VERIFIED_NO_MODEL_RUN", "counts": counts,
              "unique_crop_images": len(crops), "archive_sha256": ARCHIVE_SHA256,
              "manifest_sha256": MANIFEST_SHA256, "source_split": "validation",
              "test_opened": False, "model_invoked": False}
    write_json(output / "source_receipt.json", result)
    return result


def audit_data(data_root):
    data_root = Path(data_root).resolve()
    path = data_root / MANIFEST_NAME
    rows = read_validation_bytes(path.read_bytes())
    counts = verify_counts(rows)
    checked = set()
    for row in rows:
        image = data_root / row["image_path"]
        if data_root not in image.resolve().parents:
            raise ValueError("Crop resolves outside the declared data directory")
        if row["image_path"] not in checked:
            if sha256_file(image) != row["image_sha256"]:
                raise ValueError("Original validation PNG hash mismatch")
            checked.add(row["image_path"])
    return rows, {"counts": counts, "manifest_sha256": MANIFEST_SHA256,
                  "unique_crop_images": len(checked), "source_split": "validation",
                  "test_opened": False, "model_invoked": False}


def edit_distance(a, b):
    """Unicode characters, or token sequences; no text normalization."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def score_pair(gold, prediction):
    return {"character_edits": edit_distance(gold, prediction),
            "word_edits": edit_distance(gold.split(), prediction.split()),
            "gold_characters": len(gold), "gold_words": len(gold.split()),
            "exact": int(gold == prediction), "regions": 1}


def aggregate(score_rows):
    fields = ("character_edits", "word_edits", "gold_characters", "gold_words",
              "exact", "regions")
    totals = {key: sum(row[key] for row in score_rows) for key in fields}
    if not totals["regions"]:
        raise ValueError("Cannot score an empty corpus")
    return {**totals,
            "character_error_rate": totals["character_edits"] / max(1, totals["gold_characters"]),
            "word_error_rate": totals["word_edits"] / max(1, totals["gold_words"]),
            "exact_region_accuracy": totals["exact"] / totals["regions"],
            "normalization": "none; Unicode characters; whitespace-split words"}


def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def document_bootstrap(results, repetitions=2000, seed=20261202):
    grouped = defaultdict(list)
    for result in results:
        grouped[result["document_id"]].append(result["score"])
    documents = [aggregate(grouped[key]) for key in sorted(grouped)]
    rng = random.Random(seed)
    names = ("character_error_rate", "word_error_rate", "exact_region_accuracy")
    values = {name: [] for name in names}
    for _ in range(repetitions):
        sample = aggregate([rng.choice(documents) for _ in documents])
        for name in names:
            values[name].append(sample[name])
    return {"method": "percentile bootstrap resampling whole documents with replacement",
            "documents": len(documents), "repetitions": repetitions, "seed": seed,
            "interval_level": 0.95,
            "intervals": {name: [percentile(v, .025), percentile(v, .975)]
                          for name, v in values.items()}}


def adapt_stdout(raw):
    """Remove exactly one CLI terminal LF; preserve all other characters/bytes."""
    decoded = raw.decode("utf-8", errors="strict")
    return decoded[:-1] if decoded.endswith("\n") else decoded


def invoke(command, stdout_path, stderr_path, timeout_seconds, env):
    """One serial subprocess, with startup-inclusive time and sampled child RSS."""
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_rss = 0
    samples = 0
    timed_out = False
    with Path(stdout_path).open("wb") as out, Path(stderr_path).open("wb") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, env=env)
        try:
            observer = psutil.Process(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # A very short-lived child may finish before its RSS observer exists.
            # Its real exit status/output must still be retained and scored.
            observer = None
        while process.poll() is None:
            try:
                if observer is not None:
                    peak_rss = max(peak_rss, observer.memory_info().rss)
                    samples += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if time.perf_counter() - start > timeout_seconds:
                process.kill()
                timed_out = True
                break
            time.sleep(0.005)
        process.wait()
    elapsed = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"returncode": process.returncode, "timeout": timed_out,
            "command_wall_seconds": elapsed,
            "child_cpu_seconds": (after.ru_utime + after.ru_stime) -
                                 (before.ru_utime + before.ru_stime),
            "sampled_child_peak_rss_bytes": peak_rss if samples else None,
            "rss_samples": samples, "rss_poll_interval_seconds": 0.005}


def validate_protocol(protocol):
    fixed = {"split": "validation", "manifest_sha256": MANIFEST_SHA256,
             "archive_sha256": ARCHIVE_SHA256, "language": "eng", "oem": 1,
             "psm": 7, "threads": 1, "preprocessing": "none; original PNG bytes",
             "target_normalization": "none",
             "output_adapter": "remove exactly one terminal LF; preserve all other characters",
             "confidence_interval": {"unit": "document", "method": "percentile bootstrap",
                                     "replicates": 2000, "seed": 20261202, "level": 0.95},
             "tesseract_version": "tesseract 5.5.0",
             "eng_traineddata_sha256": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"}
    for name, value in fixed.items():
        if protocol.get(name) != value:
            raise ValueError(f"Frozen protocol mismatch: {name}")
    if protocol.get("expected_counts") != EXPECTED_COUNTS:
        raise ValueError("Frozen population changed")
    if protocol.get("per_crop_timeout_seconds") != 30 or protocol.get("maximum_wall_seconds") != 1200:
        raise ValueError("Frozen runtime ceilings changed")


def _run_evaluation(protocol_path, data_root, output, tesseract, tessdata):
    """Scientific evaluation. Caller must first satisfy canonical repository gates."""
    protocol_path, data_root, output = map(Path, (protocol_path, data_root, output))
    if output.exists():
        raise FileExistsError("Use a fresh output directory; all attempts must be retained")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    validate_protocol(protocol)
    preflight_start = time.perf_counter()
    rows, source = audit_data(data_root)
    executable = Path(tesseract).resolve()
    model = Path(tessdata) / "eng.traineddata"
    version = subprocess.run([str(executable), "--version"], capture_output=True,
                             check=True, timeout=15).stdout.decode().splitlines()[0]
    if version != protocol["tesseract_version"]:
        raise ValueError("Tesseract version differs from the frozen protocol")
    if sha256_file(model) != protocol["eng_traineddata_sha256"]:
        raise ValueError("English traineddata differs from the frozen protocol")
    output.mkdir(parents=True)
    raw_dir = output / "raw"
    raw_dir.mkdir()
    shutil.copyfile(protocol_path, output / "protocol.json")
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(),
               "source": source, "protocol_sha256": sha256_file(protocol_path),
               "runner_sha256": sha256_file(__file__), "tesseract_version": version,
               "tesseract_executable_sha256": sha256_file(executable),
               "eng_traineddata_sha256": sha256_file(model),
               "platform": platform.platform(), "python": sys.version,
               "cpu_affinity": psutil.Process().cpu_affinity(),
               "threads": 1, "train_performed": False,
               "comparison_kind": "unmatched pretrained deployment reference",
               "scope": "ground-truth field-row crops; no detection or page reconstruction",
               "preflight_seconds": time.perf_counter() - preflight_start,
               "preflight_reads": "all original crop bytes for hash audit; OS cache is not cold",
               "independent_scientific_qualification": "not established by this runner"}
    write_json(output / "run_receipt.json", receipt)
    # Inference receives only original pixels, fixed OCR options and model files.
    env = {key: value for key, value in os.environ.items()
           if key in ("PATH", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH")}
    env.update({"OMP_THREAD_LIMIT": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    results = []
    loop_start = time.perf_counter()
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            remaining = protocol["maximum_wall_seconds"] - (time.perf_counter() - preflight_start)
            if remaining <= 0:
                write_json(output / "incomplete.json", {"status": "INCOMPLETE_BUDGET_STOP",
                           "attempted": len(results), "expected": len(rows),
                           "primary_metrics_withheld": True})
                raise RuntimeError("Total runtime ceiling reached; no full-corpus result")
            stem = f"{index:04d}"
            stdout, stderr = raw_dir / (stem + ".txt"), raw_dir / (stem + ".stderr.txt")
            command = [str(executable), str(data_root / row["image_path"]), "stdout",
                       "--tessdata-dir", str(Path(tessdata).resolve()), "-l", "eng",
                       "--oem", "1", "--psm", "7"]
            timing = invoke(command, stdout, stderr,
                            min(protocol["per_crop_timeout_seconds"], remaining), env)
            status = "ok"
            prediction = ""
            if timing["timeout"]:
                status = "timeout"
            elif timing["returncode"] != 0:
                status = "process_error"
            else:
                try:
                    prediction = adapt_stdout(stdout.read_bytes())
                except UnicodeDecodeError:
                    status = "invalid_utf8"
            result = {"index": index, "sample_id": row["sample_id"],
                      "document_id": row["document_id"], "image_sha256": row["image_sha256"],
                      "text_sha256": row["text_sha256"], "gold": row["text"],
                      "prediction": prediction, "status": status, "timing": timing,
                      "score": score_pair(row["text"], prediction),
                      "raw_stdout_path": str(stdout.relative_to(output)),
                      "raw_stdout_sha256": sha256_file(stdout),
                      "stderr_path": str(stderr.relative_to(output)),
                      "stderr_sha256": sha256_file(stderr)}
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    loop_seconds = time.perf_counter() - loop_start
    score_start = time.perf_counter()
    durations = [r["timing"]["command_wall_seconds"] for r in results]
    observed_rss = [r["timing"]["sampled_child_peak_rss_bytes"] for r in results
                    if r["timing"]["sampled_child_peak_rss_bytes"] is not None]
    summary = {"status": "COMPLETE_VALIDATION_MEASUREMENT_UNQUALIFIED",
               "metrics": aggregate([r["score"] for r in results]),
               "document_cluster_confidence_intervals": document_bootstrap(results),
               "failures_counted_as_empty_predictions": sum(r["status"] != "ok" for r in results),
               "items_attempted": len(results), "documents": source["counts"]["documents"],
               "timing": {"serial_loop_seconds_including_artifact_writes_and_per_row_scoring": loop_seconds,
                          "subprocess_seconds_sum": sum(durations),
                          "median_subprocess_seconds": percentile(durations, .5),
                          "p95_subprocess_seconds": percentile(durations, .95),
                          "child_cpu_seconds_sum": sum(r["timing"]["child_cpu_seconds"] for r in results),
                          "sampled_peak_child_rss_bytes": max(observed_rss) if observed_rss else None,
                          "measurement": "new CLI process, model loading and file I/O per crop; no warm-up or persistent model",
                          "memory_limit": "5ms sampled child RSS lower bound, not exact peak or total host memory"},
               "primary_claim_limits": ["No fitted architecture comparison or product qualification",
                                        "English-only pretrained Tesseract on Indonesian receipt crops",
                                        "Ground-truth crop geometry excludes page detection costs",
                                        "CLI latency is not warmed in-process neural latency"],
               "test_opened": False}
    summary["final_aggregation_seconds"] = time.perf_counter() - score_start
    write_json(output / "summary.json", summary)
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["predictions_sha256"] = sha256_file(output / "predictions.jsonl")
    receipt["summary_sha256"] = sha256_file(output / "summary.json")
    write_json(output / "run_receipt.json", receipt)
    return summary


def run_evaluation(protocol_path, data_root, output, tesseract, tessdata):
    """Internal draft backend for fixtures and a future qualified executor.

    It records incomplete runtime/launch/artifact failures. This importable
    function neither authorizes scientific evaluation nor provides a security
    sandbox; the standalone CLI remains disabled until protected integration.
    """
    output = Path(output)
    existed_before = output.exists()
    try:
        return _run_evaluation(protocol_path, data_root, output, tesseract, tessdata)
    except Exception as exc:
        # Never alter a prior attempt, including when the original error is
        # FileExistsError. Preflight failures before output creation stay blocked.
        if not existed_before and output.is_dir():
            try:
                marker = output / "incomplete.json"
                result = json.loads(marker.read_text()) if marker.exists() else {
                    "status": "INCOMPLETE_EXCEPTION", "expected": EXPECTED_COUNTS["regions"],
                    "primary_metrics_withheld": True}
                result.update(error_type=type(exc).__name__, error=str(exc),
                              requires_fresh_output_directory=True)
                # A late receipt-writing failure must not leave an apparently
                # complete summary at the normal success path.
                summary = output / "summary.json"
                if summary.exists():
                    summary.rename(output / "summary.incomplete.json")
                write_json(marker, result)
            except Exception as recording_error:
                print("Could not persist incomplete-run marker: " + type(recording_error).__name__,
                      file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Source audit and validation-only extraction; no OCR")
    prepare.add_argument("--archive", required=True)
    prepare.add_argument("--output", required=True)
    audit = commands.add_parser("audit", help="Hash and membership checks only; no OCR")
    audit.add_argument("--data", required=True)
    run = commands.add_parser("run", help="Disabled pending protected evaluation executor integration")
    run.add_argument("--protocol")
    run.add_argument("--data")
    run.add_argument("--output")
    run.add_argument("--tesseract", default="/usr/bin/tesseract")
    run.add_argument("--tessdata", default="/usr/share/tesseract-ocr/5/tessdata")
    args = parser.parse_args()
    if args.command == "run":
        parser.error("Standalone OCR evaluation is disabled pending repository-reviewed protected executor integration; no override is available")
    if args.command == "prepare":
        result = prepare_validation(args.archive, args.output)
    elif args.command == "audit":
        _, result = audit_data(args.data)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
