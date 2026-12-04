"""Exploratory receipt-cluster bootstrap of already saved DEV predictions.

No model execution, new predictions, training, TEST, or external access.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--validation-manifest", type=Path)
parser.add_argument("--predictions-root", type=Path)
args = parser.parse_args()
ROOT = args.output_dir.resolve()
ROOT.mkdir(parents=True,exist_ok=True)
MANIFEST = (args.validation_manifest or ROOT/"data/validation_original.jsonl").resolve()
PRED = (args.predictions_root or ROOT/"evidence/TAC_OCR005_Training_Checkpoints/outputs").resolve()
SEEDS = (4101,4102)
FAMILIES = ("tac","transformer","gru")
BOOTSTRAP_SEED = 20261202
RESAMPLES = 10000

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def distance(a,b):
    row = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt = [i]
        for j,y in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

rows = [json.loads(line) for line in MANIFEST.read_bytes().splitlines()]
ids = [r["sample_id"] for r in rows]
gold = [r["text"] for r in rows]
receipt_ids = list(dict.fromkeys(r["document_id"] for r in rows))
lookup = {v:i for i,v in enumerate(receipt_ids)}
denominators = np.zeros((len(receipt_ids),3),dtype=np.int64)
for row in rows:
    i=lookup[row["document_id"]]
    denominators[i] += (len(row["text"]),len(row["text"].split()),1)

numerators=np.zeros((len(FAMILIES),len(SEEDS),len(receipt_ids),3),dtype=np.int64)
input_hashes={"validation_manifest":sha(MANIFEST)}
for fi,family in enumerate(FAMILIES):
    for si,seed in enumerate(SEEDS):
        path=PRED/family/f"seed-{seed}"/"validation-15.jsonl"
        pred=[json.loads(line) for line in path.read_bytes().splitlines()]
        assert [p["sample_id"] for p in pred]==ids
        assert [p["gold"] for p in pred]==gold
        input_hashes[f"{family}/seed-{seed}"]=sha(path)
        for source,result in zip(rows,pred):
            i=lookup[source["document_id"]];a,b=result["gold"],result["prediction"]
            numerators[fi,si,i] += (distance(a,b),distance(a.split(),b.split()),int(a==b))

# Fix the two trained seeds, average their per-receipt edit/correct counts,
# then resample the receipt as a paired cluster for every family and metric.
average=numerators.mean(axis=1)
draws=np.random.default_rng(BOOTSTRAP_SEED).integers(
    0,len(receipt_ids),size=(RESAMPLES,len(receipt_ids)))
sample_denominator=denominators[draws].sum(axis=1)
metric_names=("cer","wer","exact_accuracy")
result={"schema":"ocr-historical-dev-paired-receipt-bootstrap.v1",
        "new_model_evaluation":False,"source":"saved historical predictions",
        "method":"paired nonparametric percentile cluster bootstrap",
        "clusters":"original CORD validation receipt document_id",
        "cluster_count":len(receipt_ids),"regions":len(rows),
        "fixed_training_seeds":list(SEEDS),"bootstrap_seed":BOOTSTRAP_SEED,
        "resamples":RESAMPLES,"numpy_version":np.__version__,
        "input_sha256":input_hashes,
        "estimand":"corpus-micro metric difference TAC minus control after averaging the two fixed seeds per receipt",
        "interval_scope":"receipt-sampling uncertainty conditional on two fixed trained checkpoints; does not estimate training-seed uncertainty",
        "coverage":"exploratory unadjusted marginal 95% percentile intervals; not preregistered confirmatory tests",
        "family_metrics":{},"comparisons":[]}
for fi,family in enumerate(FAMILIES):
    point=average[fi].sum(axis=0)/denominators.sum(axis=0)
    result["family_metrics"][family]=dict(zip(metric_names,map(float,point)))
for control in ("transformer","gru"):
    ci=FAMILIES.index(control)
    diff=average[0]-average[ci]
    boot=diff[draws].sum(axis=1)/sample_denominator
    point=diff.sum(axis=0)/denominators.sum(axis=0)
    values={}
    for mi,metric in enumerate(metric_names):
        bounds=np.quantile(boot[:,mi],[.025,.975],method="linear")
        values[metric]={"delta_tac_minus_control":float(point[mi]),
                        "delta_percentage_points":float(point[mi]*100),
                        "percentile_95_interval":[float(x) for x in bounds],
                        "percentile_95_interval_percentage_points":[float(x*100) for x in bounds],
                        "positive_means":"TAC worse" if metric!="exact_accuracy" else "TAC better",
                        "interval_includes_zero":bool(bounds[0]<=0<=bounds[1])}
    result["comparisons"].append({"control":control,"metrics":values})
out=ROOT/"PAIRED_RECEIPT_BOOTSTRAP.json"
out.write_text(json.dumps(result,indent=2)+"\n")
# Preserve the per-receipt sufficient statistics for independent reproduction.
sufficient={"receipt_ids":receipt_ids,"denominator_fields":list(metric_names),
            "denominators":denominators.tolist(),
            "numerator_fields":["character_edits","word_edits","exact_regions"],
            "per_family_seed_counts":{family:{str(seed):numerators[fi,si].tolist()
                for si,seed in enumerate(SEEDS)} for fi,family in enumerate(FAMILIES)},
            "input_sha256":input_hashes}
(ROOT/"PAIRED_RECEIPT_SUFFICIENT_STATISTICS.json").write_text(json.dumps(sufficient,indent=2)+"\n")
print(json.dumps({"family_metrics":result["family_metrics"],"comparisons":result["comparisons"]},indent=2))

