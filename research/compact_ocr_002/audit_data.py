"""Registered input geometry audit only: no model inference or fitting."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from compact_ocr_v2.data import RegisteredCrops, CTCCodec, minimum_ctc_steps, ARCHIVE_SHA256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--train-manifest",type=Path,required=True)
    p.add_argument("--validation-manifest",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    sha=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    if sha != ARCHIVE_SHA256: raise ValueError("Starter archive digest mismatch")
    codecs={"bytes":CTCCodec("byte_ctc"), **{size:CTCCodec.from_assets("publisher_alphabet",size,a.assets) for size in ("tiny","small")}}
    report={"study":"COMPACT-OCR-002","archive_sha256":sha,"model_calls":0,"optimizer_steps":0,
       "geometry":{"height":48,"width":"clamp(ceil(48*source_width/source_height),16,3200)",
                   "new_horizontal_pool":1,"native_horizontal_pool":2,"target_dependent_resize":False}}
    for split,manifest in [("train",a.train_manifest),("validation",a.validation_manifest)]:
        ds=RegisteredCrops(a.archive,manifest,split,codecs["bytes"])
        lengths=[]; clipped=0; unsupported={k:[] for k in codecs}; failures={str(p):[] for p in (1,2)}
        for item in ds:
            image,row=item["rgb"],item["row"]
            natural=math.ceil(48*image.width/image.height); width=max(16,min(3200,natural))
            clipped+=natural>3200; steps=(width+3)//4;lengths.append(steps)
            for name,codec in codecs.items():
                try:tokens=codec.encode(row["text"])
                except ValueError:unsupported[name].append(row["sample_id"]);continue
                need=minimum_ctc_steps(tokens)
                for pool in (1,2):
                    if steps//pool < need:failures[str(pool)].append({"sample_id":row["sample_id"],"codec":name,"steps":steps//pool,"required":need})
        report[split]={"rows":len(ds),"receipts":len({r['document_id'] for r in ds.rows}),
            "manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "image_and_transcript_hashes_all_verified":True,"unsupported":unsupported,
            "ctc_infeasible_by_horizontal_pool":failures,"max_width_clipped":clipped,
            "new_sequence_length":{"min":min(lengths),"median":statistics.median(lengths),"max":max(lengths)}}
    report["status"]="PASS_INPUT_GEOMETRY_ONLY" if all(not report[s]["ctc_infeasible_by_horizontal_pool"]["1"] and not any(report[s]["unsupported"].values()) for s in ("train","validation")) else "FAIL"
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"train_rows":report["train"]["rows"],"dev_rows":report["validation"]["rows"],"new_geometry_infeasible":sum(len(report[s]["ctc_infeasible_by_horizontal_pool"]["1"]) for s in ("train","validation"))}))
    if report["status"] != "PASS_INPUT_GEOMETRY_ONLY":raise SystemExit(1)


if __name__=="__main__":main()
