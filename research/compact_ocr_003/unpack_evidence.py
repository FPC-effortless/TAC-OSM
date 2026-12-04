"""Restore exact losslessly archived engineering reports; no model execution."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent


def safe_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or '..' in path.parts:
        raise ValueError("Unsafe evidence path")
    result = ROOT / path
    if any(p.is_symlink() for p in (result, *result.parents)):
        raise ValueError("Symlinked evidence path")
    if not result.resolve().is_relative_to(ROOT):
        raise ValueError("Escaped evidence path")
    return result


def main():
    index = json.loads((ROOT / 'evidence/COMPRESSED_EVIDENCE_INDEX.json').read_text())
    for row in index['files']:
        source, target = safe_path(row['compressed_path']), safe_path(row['raw_path'])
        compressed = source.read_bytes()
        if len(compressed) != row['compressed_bytes'] or hashlib.sha256(compressed).hexdigest() != row['compressed_sha256']:
            raise ValueError("Compressed evidence changed")
        with gzip.open(source, 'rb') as stream:
            raw = stream.read(row['raw_bytes'] + 1)
        if len(raw) != row['raw_bytes'] or hashlib.sha256(raw).hexdigest() != row['raw_sha256']:
            raise ValueError("Original evidence hash/size mismatch")
        if target.exists():
            if target.read_bytes() != raw:
                raise ValueError("Refusing to replace different existing evidence")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
    print(json.dumps({'status': 'EXACT_EVIDENCE_BYTES_VERIFIED', 'archives': len(index['files'])}))


if __name__ == '__main__':
    main()
