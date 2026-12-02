"""Strict decoder safetensors compatibility audit; zero forwards/optimizer steps."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import zipfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--recovery-root",type=Path,default=Path(__file__).resolve().parent)
parser.add_argument("--archive-dir",type=Path)
parser.add_argument("--source-root",type=Path)
args=parser.parse_args()
ROOT=args.recovery_root.resolve()
INPUT=(args.archive_dir or ROOT.parent/"ocr_restore").resolve()
SOURCE=(args.source_root or ROOT/"source").resolve()
source_receipt=json.loads((ROOT/"SOURCE_RECEIPT.json").read_text())
checked={}
for entry in source_receipt["files"]:
    if not (entry["path"].startswith("research/tac_ocr001/") or
            entry["path"].startswith("research/langcache104/")):
        continue
    raw=(SOURCE/entry["path"]).read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob!=entry["git_blob_sha1"]:
        raise RuntimeError("Recovered source identity changed")
    checked[entry["path"]]=dict(git_blob_sha1=blob,sha256=hashlib.sha256(raw).hexdigest())

import torch
from safetensors.torch import load_file
torch.set_num_threads(2)
sys.path.insert(0,str(SOURCE))
from research.tac_ocr001.model import GroundedOCRDecoder,OCRConfig
import research.tac_ocr001.model as source_module
if Path(source_module.__file__).resolve()!=SOURCE/"research/tac_ocr001/model.py":
    raise RuntimeError("Unexpected model import path")

report={"schema":"ocr-decoder-strict-load.v1",
        "neural_source_commit":"d2700f9b3864dab0d71a59a96643bbb72635f144",
        "source_files":checked,
        "torch_version":torch.__version__,"safetensors_version":importlib.metadata.version("safetensors"),
        "python_version":sys.version,"platform":platform.platform(),
        "model_forward_calls":0,"new_predictions":0,"optimizer_steps":0,
        "pickle_loaded":False,"encoder_loaded":False,
        "core_helper_imported":False,
        "private_ocr004_005_runtime_recovered":False,
        "scope":"Engineering safetensors/config/state-key/value/count compatibility only; not inference replay or scientific validation",
        "models":[]}
for family in ("tac","transformer","gru"):
    filename="TAC_OCR004_Trained_Models.zip" if family=="tac" else "TAC_OCR005_Control_Decoders.zip"
    with zipfile.ZipFile(INPUT/filename) as z:
        for seed in (4101,4102):
            prefix=f"TAC_OCR004_Trained_Models/seed-{seed}" if family=="tac" else f"{family}/seed-{seed}"
            cfg_raw=z.read(prefix+"/config.json")
            raw=z.read(prefix+"/decoder.safetensors")
            folder=ROOT/"strict_load_inputs"/family/f"seed-{seed}"
            folder.mkdir(parents=True,exist_ok=True)
            config_path=folder/"config.json";weights_path=folder/"decoder.safetensors"
            config_path.write_bytes(cfg_raw);weights_path.write_bytes(raw)
            config=json.loads(cfg_raw)
            model=GroundedOCRDecoder(OCRConfig(**config)).float()
            state=load_file(str(weights_path),device="cpu")
            expected=model.state_dict()
            missing=sorted(set(expected)-set(state));unexpected=sorted(set(state)-set(expected))
            entry={"family":family,"seed":seed,"original_config":config,
                   "archive":filename,"archive_member":prefix+"/decoder.safetensors",
                   "config_sha256":hashlib.sha256(cfg_raw).hexdigest(),
                   "weights_sha256":hashlib.sha256(raw).hexdigest(),
                   "missing_keys":missing,"unexpected_keys":unexpected,
                   "tensor_count":len(state),"all_weights_finite":all(bool(torch.isfinite(x).all()) for x in state.values()),
                   "export_embedding_output_equal":torch.equal(state["embedding.weight"],state["output.weight"])
                      if "embedding.weight" in state and "output.weight" in state else None,
                   "expected_decoder_parameters":1309376 if family=="tac" else 1309312 if family=="transformer" else 1309824}
            try:
                mismatch=model.load_state_dict(state,strict=True)
                loaded=model.state_dict()
                entry.update(strict_load="PASS",
                             missing_keys=list(mismatch.missing_keys),unexpected_keys=list(mismatch.unexpected_keys),
                             loaded_values_exactly_equal=all(torch.equal(loaded[k],v) for k,v in state.items()),
                             tied_embedding_output_identity=model.embedding.weight is model.output.weight,
                             instantiated_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             instantiated_deployed_decoder_parameters=sum(p.numel() for p in model.parameters()))
                entry["count_matches"]=entry["instantiated_deployed_decoder_parameters"]==entry["expected_decoder_parameters"]
            except Exception as exc:
                entry.update(strict_load="FAIL",error_type=type(exc).__name__,error=str(exc))
            report["models"].append(entry)
            del state,expected,model
report["all_six_strict_loads_pass"]=len(report["models"])==6 and all(
    e["strict_load"]=="PASS" and e["all_weights_finite"] and e.get("count_matches") and
    e.get("loaded_values_exactly_equal") and e.get("export_embedding_output_equal")
    for e in report["models"])
(ROOT/"STRICT_DECODER_LOAD.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="source_files"},indent=2))

