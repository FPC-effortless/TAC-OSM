"""Explicit, offline, hash-checked OCR staging. No upload, install, or approval.

The bundle inventory describes selected bytes, never trust in an evaluator or
permission to train. No credentials are discovered, copied implicitly or read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil

SCHEMA = "compact-ocr-offline-bundle.v1"
INDEX = "BUNDLE_INDEX.json"
ROLES = frozenset(("repository_source", "official_asset", "train_archive",
                   "train_manifest", "python_wheel", "runtime_lock",
                   "math_receipt", "compute_receipt", "prefit_manifest",
                   "prefit_signed_evidence"))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def payload_sha256(inventory):
    """Acyclic signed content identity: exclude only its own signed envelope."""
    return canonical_sha256({"schema": inventory["schema"],
                             "implementation_commit": inventory["implementation_commit"],
                             "files": sorted((row for row in inventory["files"]
                                              if row["role"] != "prefit_signed_evidence"),
                                             key=lambda row: row["path"])})


def safe_relative(value):
    if (type(value) is not str or not value or "\\" in value
            or any(ord(char) < 32 for char in value)):
        raise ValueError("invalid bundle destination")
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or any(
            part in ("", ".", "..", ".git", ".env", ".ssh", ".kaggle") for part in path.parts):
        raise ValueError("unsafe bundle destination")
    if path.name == INDEX or path.suffix.lower() in (".pem", ".key"):
        raise ValueError("reserved inventory or private-key destination")
    return path


def checked_file(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise ValueError("source must be a regular file without symlink ancestors")
    return path


def validate_rows(rows, *, staging):
    if type(rows) is not list or not rows:
        raise ValueError("nonempty explicit file inventory required")
    seen = set()
    keys = {"path", "role", "sha256", "size_bytes"} | ({"source"} if staging else set())
    for row in rows:
        if type(row) is not dict or set(row) != keys:
            raise ValueError("exact file inventory fields required")
        path = safe_relative(row["path"])
        if row["path"] in seen:
            raise ValueError("duplicate bundle destination")
        seen.add(row["path"])
        if row["role"] not in ROLES or re.fullmatch(r"[a-f0-9]{64}", row["sha256"] or "") is None:
            raise ValueError("known role and explicit SHA256 required")
        if type(row["size_bytes"]) is not int or row["size_bytes"] < 0:
            raise ValueError("exact nonnegative byte count required")
        expected = "repo" if row["role"] == "repository_source" else (
            "runtime" if row["role"] in ("python_wheel", "runtime_lock") else "inputs")
        if len(path.parts) < 2 or path.parts[0] != expected:
            raise ValueError("destination must match the declared content role")
        if staging and (type(row["source"]) is not str or not Path(row["source"]).is_absolute()):
            raise ValueError("explicit absolute source file required")
    return rows


def stage(spec, destination):
    if (type(spec) is not dict or set(spec) != {"schema", "implementation_commit", "files"}
            or spec["schema"] != SCHEMA
            or re.fullmatch(r"[a-f0-9]{40}", spec["implementation_commit"] or "") is None):
        raise ValueError("exact source-pinned bundle specification required")
    rows = validate_rows(spec["files"], staging=True)
    # Check every selected input before creating the output directory.
    for row in rows:
        source = checked_file(row["source"])
        if source.stat().st_size != row["size_bytes"] or file_sha256(source) != row["sha256"]:
            raise ValueError("source bytes differ from explicit inventory: " + row["path"])
    destination = Path(destination).absolute()
    if destination.exists() or any(p.is_symlink() for p in destination.parents):
        raise ValueError("fresh destination without symlink ancestors required")
    destination.mkdir(parents=True)
    for row in rows:
        target = destination / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["source"], target)
        if target.stat().st_size != row["size_bytes"] or file_sha256(target) != row["sha256"]:
            raise ValueError("copy changed during staging: " + row["path"])
        target.chmod(0o444)
    inventory = {"schema": SCHEMA, "implementation_commit": spec["implementation_commit"],
                 "status": "STAGED_OFFLINE_UNSUBMITTED_UNQUALIFIED",
                 "files": [{key: value for key, value in row.items() if key != "source"}
                           for row in rows],
                 "training_authorized": False, "uploaded": False,
                 "evaluator_independence_established": False}
    (destination / INDEX).write_text(json.dumps(inventory, indent=2, allow_nan=False) + "\n")
    (destination / INDEX).chmod(0o444)
    verify(destination, file_sha256(destination / INDEX))
    return {"status": inventory["status"], "files": len(rows),
            "index_sha256": file_sha256(destination / INDEX),
            "total_bytes": sum(row["size_bytes"] for row in rows)}


def verify(root, expected_index_sha256, *, roles=None):
    root = Path(root).absolute()
    if re.fullmatch(r"[a-f0-9]{64}", expected_index_sha256 or "") is None:
        raise ValueError("externally frozen bundle-index SHA256 required")
    index_path = checked_file(root / INDEX)
    if file_sha256(index_path) != expected_index_sha256:
        raise ValueError("bundle index differs from frozen digest")
    inventory = json.loads(index_path.read_bytes())
    keys = {"schema", "implementation_commit", "status", "files", "training_authorized",
            "uploaded", "evaluator_independence_established"}
    if (type(inventory) is not dict or set(inventory) != keys
            or inventory["schema"] != SCHEMA
            or inventory["status"] != "STAGED_OFFLINE_UNSUBMITTED_UNQUALIFIED"
            or any(inventory[name] is not False for name in
                   ("training_authorized", "uploaded", "evaluator_independence_established"))
            or re.fullmatch(r"[a-f0-9]{40}", inventory["implementation_commit"] or "") is None):
        raise ValueError("invalid bundle inventory or unsupported authority claim")
    rows = validate_rows(inventory["files"], staging=False)
    expected = {row["path"] for row in rows} | {INDEX}
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink in immutable bundle")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != expected:
        raise ValueError("unlisted or missing bundle files")
    for row in rows:
        if roles is not None and row["role"] not in roles:
            continue
        path = checked_file(root / row["path"])
        if path.stat().st_size != row["size_bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError("bundled file changed: " + row["path"])
    return inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("stage")
    build.add_argument("--spec", required=True, type=Path)
    build.add_argument("--destination", required=True, type=Path)
    check = commands.add_parser("verify")
    check.add_argument("--bundle", required=True, type=Path)
    check.add_argument("--index-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "stage":
            result = stage(json.loads(args.spec.read_bytes()), args.destination)
        else:
            inventory = verify(args.bundle, args.index_sha256)
            result = {"status": "BYTES_VERIFIED_ONLY", "files": len(inventory["files"]),
                      "training_authorized": False}
    except (ValueError, OSError, TypeError, KeyError) as error:
        print(json.dumps({"status": "BLOCKED", "error_type": type(error).__name__,
                          "training_authorized": False}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
