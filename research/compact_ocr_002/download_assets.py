"""Fetch exact public official safetensors assets; never infer or train.

The immutable model revisions, all byte hashes and derived alphabet hashes are
checked. Existing files with a conflicting digest cause an error. No remote
Python or pickle checkpoint is executed. Third-party binaries stay outside git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request

from compact_ocr_v2.frontend import CHECKPOINTS
from compact_ocr_v2.data import ALPHABET_SHA256

PROCESSOR_SHA256 = {
    "tiny": "196f42619e2e9e0e93a6dc1a622fa1c664628e1c63ce116b376275b3e192125f",
    "small": "2b24fa36f548893f26a931cf44f1a1a6b2b14ed7e2f8f8e28e6848801a8278db",
}


def checked_download(url, path, sha256, limit):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"Existing asset digest mismatch; not overwriting: {path}")
        return "reused_verified"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",suffix=".partial",delete=False) as out:
            temporary=Path(out.name); digest=hashlib.sha256(); size=0
            with urllib.request.urlopen(url,timeout=60) as response:
                while block:=response.read(1024*1024):
                    size+=len(block)
                    if size>limit:raise ValueError("Remote asset exceeds frozen byte ceiling")
                    out.write(block);digest.update(block)
        if digest.hexdigest()!=sha256:raise ValueError("Remote asset digest mismatch")
        os.replace(temporary,path);temporary=None
        return "downloaded_verified"
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args();args.directory.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for kind,pin in CHECKPOINTS.items():
        prefix=f"https://huggingface.co/{pin['repo_id']}/resolve/{pin['revision']}"
        specs=[("config.json",pin["config_sha256"],16384),
               ("preprocessor_config.json",PROCESSOR_SHA256[kind],300000),
               ("model.safetensors",pin["weight_sha256"],pin["weight_bytes"])]
        for name,sha,limit in specs:
            path=args.directory/f"{kind}_{name}"
            status=checked_download(f"{prefix}/{name}",path,sha,limit)
            receipts.append({"name":path.name,"sha256":sha,"status":status})
        characters=json.loads((args.directory/f"{kind}_preprocessor_config.json").read_bytes())["character_list"]
        raw=(json.dumps(characters,ensure_ascii=False,indent=2)+"\n").encode("utf-8")
        if hashlib.sha256(raw).hexdigest()!=ALPHABET_SHA256[kind]:raise ValueError("Derived alphabet mismatch")
        path=args.directory/f"{kind}_character_list.json"
        if path.exists() and path.read_bytes()!=raw:raise ValueError("Existing alphabet mismatch; not overwriting")
        if not path.exists():path.write_bytes(raw)
    print(json.dumps({"status":"VERIFIED_PUBLIC_ASSETS","files":receipts,"model_forward_calls":0},indent=2))


if __name__=="__main__":main()
