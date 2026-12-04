"""Audit registered crop hashes and CTC geometry without running any model."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math

from PIL import Image

from compact_ocr.data import CordCrops, encode, minimum_ctc_steps
from compact_ocr.training import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"new_fits": 0, "model_inference_calls": 0, "source_archive_sha256": file_digest(args.archive)}
    datasets = {}
    for split, manifest in (("train", args.train_manifest), ("validation", args.validation_manifest)):
        dataset = CordCrops(args.archive, manifest, split)
        datasets[split] = dataset
        bad, steps = [], []
        for row in dataset.rows:
            raw = dataset._bytes(row)  # image and text SHA checks before geometry
            with Image.open(io.BytesIO(raw)) as image:
                width = max(16, min(1024, math.ceil(32 * image.width / image.height)))
            length = (width + 3) // 4
            need = minimum_ctc_steps(encode(row["text"]))
            steps.append(length)
            if length < need:
                bad.append({"sample_id": row["sample_id"], "output_steps": length, "minimum_steps": need})
        report[split] = {"rows": len(dataset), "documents": len({r['document_id'] for r in dataset.rows}),
                         "unique_crop_images": len({r['image_sha256'] for r in dataset.rows}),
                         "manifest_sha256": dataset.manifest_sha256,
                         "all_image_and_target_hashes_verified": True,
                         "infeasible_ctc_count": len(bad), "infeasible": bad,
                         "average_output_steps": sum(steps) / len(steps),
                         "utf8_target_bytes_per_epoch": sum(len(r['text'].encode()) for r in dataset.rows),
                         "all_targets_ascii": all(r['text'].isascii() for r in dataset.rows)}
    for field in ("sample_id", "document_id", "source_image_sha256", "image_sha256"):
        report["cross_split_" + field + "_overlap"] = len(
            {r[field] for r in datasets['train'].rows} & {r[field] for r in datasets['validation'].rows})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(report[split]["infeasible_ctc_count"] for split in datasets):
        raise SystemExit("CTC geometry failed; no rows silently removed")
    print(json.dumps({"status": "PASS_DATA_GEOMETRY_ONLY", "rows": {k: len(v) for k, v in datasets.items()},
                      "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
