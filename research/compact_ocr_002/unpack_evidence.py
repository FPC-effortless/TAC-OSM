"""Restore exact archived JSON evidence bytes; no models, scoring or fitting."""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'evidence/COMPRESSED_EVIDENCE_INDEX.json').read_text())
    for row in manifest['files']:
        target=root/row['uncompressed_path'];archive=root/row['archive_path']
        packed=archive.read_bytes()
        if hashlib.sha256(packed).hexdigest()!=row['archive_sha256']:
            raise ValueError(f'Archive hash mismatch: {archive}')
        data=gzip.decompress(packed)
        if len(data)!=row['uncompressed_bytes'] or hashlib.sha256(data).hexdigest()!=row['uncompressed_sha256']:
            raise ValueError(f'Uncompressed evidence mismatch: {target}')
        if target.exists():
            if target.read_bytes()!=data:raise ValueError(f'Conflicting existing evidence; not overwriting: {target}')
        else:
            with target.open('xb') as stream:stream.write(data)
    print(json.dumps({'status':'EXACT_EVIDENCE_BYTES_VERIFIED','files':len(manifest['files']),'model_calls':0}))


if __name__=='__main__':main()
