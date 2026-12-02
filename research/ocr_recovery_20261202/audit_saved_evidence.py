"""Read and hash saved OCR archives; no model or pickle execution."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import math
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--recovery-root", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--archive-dir", type=Path)
args = parser.parse_args()
ROOT = args.recovery_root.resolve()
INPUT = (args.archive_dir or ROOT.parent/"ocr_restore").resolve()
ROOT.mkdir(parents=True, exist_ok=True)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]

def metrics(rows):
    gold = [r["gold"] for r in rows]
    prediction = [r["prediction"] for r in rows]
    chars = sum(map(len, gold))
    words = sum(len(x.split()) for x in gold)
    ce = sum(edit_distance(a, b) for a, b in zip(gold, prediction))
    we = sum(edit_distance(a.split(), b.split()) for a, b in zip(gold, prediction))
    exact = sum(a == b for a, b in zip(gold, prediction))
    return dict(regions=len(rows), gold_characters=chars, gold_words=words,
                character_edits=ce, word_edits=we, exact_regions=exact,
                character_error_rate=ce/max(1, chars), word_error_rate=we/max(1, words),
                exact_region_accuracy=exact/len(rows))

def match_metrics(got, saved):
    keys = ("regions", "gold_characters", "gold_words", "character_error_rate",
            "word_error_rate", "exact_region_accuracy")
    return all(math.isclose(got[k], saved[k], rel_tol=0, abs_tol=1e-15) for k in keys)

with zipfile.ZipFile(INPUT/"TAC_OCR002_CORD_Starter_Data.zip") as data:
    validation_bytes = data.read("validation_original.jsonl")
    original_train_bytes = data.read("train_filtered.jsonl")
    validation = [json.loads(line) for line in validation_bytes.splitlines()]
    validation_ids = [r["sample_id"] for r in validation]
    validation_gold = [r["text"] for r in validation]
    save_path = ROOT/"data/validation_original.jsonl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(validation_bytes)

report = {"schema":"ocr-recovery-readonly-audit.v1", "model_executed":False,
          "pickle_loaded":False, "credentials_accessed":False,
          "validation_sha256":digest(validation_bytes),
          "validation_regions":len(validation),
          "validation_receipts":len({r["document_id"] for r in validation}),
          "archives":[], "predictions":[], "source_files":[]}
archive_names = ("TAC_OCR004_Training_Checkpoints.zip","TAC_OCR005_Training_Checkpoints.zip")
all_final = {}
for filename in archive_names:
    archive_path = INPUT/filename
    with zipfile.ZipFile(archive_path) as z:
        names = z.namelist()
        bad = z.testzip()
        manifest_name = next(n for n in names if n.endswith("checkpoint-sha256.json"))
        manifest = json.loads(z.read(manifest_name))
        prefix = manifest_name[:-len("checkpoint-sha256.json")]
        present = []
        absent = []
        mismatched = []
        for relative, expected in manifest.items():
            full = prefix+relative
            if full not in names:
                absent.append(relative)
            else:
                actual = digest(z.read(full))
                present.append(relative)
                if actual != expected:
                    mismatched.append(relative)
        report["archives"].append(dict(name=filename, sha256=digest(archive_path.read_bytes()),
              member_count=len(names), crc_error=bad, checkpoint_manifest_entries=len(manifest),
              present_manifest_entries=len(present), absent_manifest_entries=absent,
              mismatched_manifest_entries=mismatched,
              contains_source_bin=any(PurePosixPath(n).name == "source.bin" for n in names),
              contains_core_py=any(n.endswith("tac_ocr003/core.py") for n in names)))
        # Retain text evidence, never deserialize binary checkpoints.
        for name in names:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe archive member: " + name)
            if relative.suffix in {".json", ".jsonl", ".log", ".txt", ".py"}:
                path = ROOT/"evidence"/filename.removesuffix(".zip")/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(name))
        for name in names:
            if not name.endswith("validation-15.jsonl"):
                continue
            raw = z.read(name)
            rows = [json.loads(line) for line in raw.splitlines()]
            summary = json.loads(z.read(name[:-1]))
            got = metrics(rows)
            entry = dict(archive=filename, member=name, sha256=digest(raw),
                regions=len(rows), unique_ids=len({r["sample_id"] for r in rows}),
                order_matches_validation=[r["sample_id"] for r in rows] == validation_ids,
                gold_matches_validation=[r["gold"] for r in rows] == validation_gold,
                recorded_prediction_hash_matches=digest(raw) == summary["prediction_file_sha256"],
                recorded_metrics_match=match_metrics(got, summary),
                unterminated_regions=sum(not r["eos"] for r in rows), recomputed=got)
            report["predictions"].append(entry)
            if filename.startswith("TAC_OCR005"):
                parts=PurePosixPath(name).parts
                all_final[(parts[1],parts[2])] = raw
            else:
                parts=PurePosixPath(name).parts
                all_final[("tac004", parts[1])] = raw
        if filename.startswith("TAC_OCR005"):
            review = json.loads(z.read("reproduction/SOURCE_REVIEW.json"))
            excluded = set(review["training_documents_excluded"])
            kept_lines = [line for line in original_train_bytes.splitlines(keepends=True)
                          if json.loads(line)["document_id"] not in excluded]
            filtered = b"".join(kept_lines)
            (ROOT/"data/train_filtered_ocr004.jsonl").write_bytes(filtered)
            kept = [json.loads(line) for line in kept_lines]
            report["reconstructed_training"] = dict(
                regions=len(kept), receipts=len({r["document_id"] for r in kept}),
                excluded_receipts=len(excluded), sha256=digest(filtered),
                expected_sha256=review["train_sha256"],
                recorded_hash_matches=digest(filtered)==review["train_sha256"],
                method="remove the 12 recorded document IDs, preserving all other original JSONL bytes")
            reference = json.loads(z.read("outputs/pretrained-trocr/predictions.json"))
            ref_rows = [{"sample_id":i, "gold":g, "prediction":p} for i,g,p in
                        zip(reference["sample_ids"],reference["gold"],reference["predictions"])]
            ref_summary = json.loads(z.read("outputs/pretrained-trocr/reference.json"))
            ref_metrics = metrics(ref_rows)
            report["pretrained_reference"] = dict(
                rows=len(ref_rows), order_matches_validation=reference["sample_ids"]==validation_ids,
                gold_matches_validation=reference["gold"]==validation_gold,
                recorded_metrics_match=match_metrics(ref_metrics,ref_summary["metrics"]),
                recomputed=ref_metrics)
report["tac004_005_prediction_bytes_identical"] = {
    seed:all_final[("tac004",seed)] == all_final[("tac",seed)]
    for seed in ("seed-4101","seed-4102")}
source_receipt=json.loads((ROOT/"SOURCE_RECEIPT.json").read_text())
for entry in source_receipt["files"]:
    raw=(ROOT/"source"/entry["path"]).read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    report["source_files"].append(dict(**entry, local_sha256=digest(raw),
                                     git_blob_sha1_matches=blob==entry["git_blob_sha1"]))
save_json(ROOT/"RECOVERY_AUDIT.json",report)
print(json.dumps({k:v for k,v in report.items() if k not in ("source_files","archives")},indent=2))
print(json.dumps({"archives":[{k:v for k,v in a.items() if k!="absent_manifest_entries"}
                              | {"absent_manifest_entries_count":len(a["absent_manifest_entries"])}
                              for a in report["archives"]]},indent=2))

