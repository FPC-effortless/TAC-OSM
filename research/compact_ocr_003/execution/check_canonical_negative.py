"""Replay the actual pinned canonical negative gate; no model or positive key.

The only possible child is a sentinel file writer. Two unchanged OCR drafts
must be refused before it starts. This is not independent source admission.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PINS = {
    "scripts/run_qualified_research.py": "72b02167af1160c27d5aec7fe75a528b50933f79785edc4aaa0ebf72aecc9d03",
    "scripts/validate_research_parity.py": "2ee7f27b01b1196f9c0caa29a4136e318e1aea705102af95a183939d71199f29"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.repository.resolve()
    for name, expected in PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("canonical bytes changed; review new source before replay")
    rows = []
    with tempfile.TemporaryDirectory(prefix="ocr-negative-") as temporary:
        tmp = Path(temporary)
        evidence = tmp / "unsigned.json"
        evidence.write_text("{}\n")
        sentinel = tmp / "sentinel.py"
        sentinel.write_text("from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text('CHILD_STARTED')\n")
        for size in ("tiny", "small"):
            marker = tmp / (size + ".marker")
            manifest = root / f"research/compact_ocr_002/protocol/byte_ctc/{size}/FAIR_COMPARISON.DRAFT.json"
            environment = {name: os.environ[name] for name in ("PATH", "HOME", "LANG") if name in os.environ}
            # Public, invalid-for-any-positive-fixture sentinel; no private key.
            environment["TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX"] = "0" * 64
            completed = subprocess.run([
                sys.executable, "-B", str(root / "scripts/run_qualified_research.py"),
                "--prefit-manifest", str(manifest), "--prefit-evidence", str(evidence),
                "--final-manifest", str(tmp / "absent-final.json"),
                "--final-evidence", str(tmp / "absent-final-signed.json"),
                "--", sys.executable, "-B", str(sentinel), str(marker)],
                cwd=root, env=environment, capture_output=True, text=True, timeout=30)
            report = json.loads(completed.stdout)
            passed = completed.returncode == 2 and report.get("status") == "BLOCKED" and not marker.exists()
            rows.append({"size": size, "exit_code": completed.returncode,
                         "actual_canonical_report": report, "sentinel_started": marker.exists(),
                         "expected_refusal_passed": passed,
                         "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})
    proposal = json.loads((Path(__file__).parent / "PHONE_QUEUE.DRAFT.json").read_bytes())
    ops_path = root / "src/tac_osm/phone_research_ops.py"
    spec = importlib.util.spec_from_file_location("_ocr_actual_phone_ops", ops_path)
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    planner_refused = False
    try:
        ops.decide(proposal)
    except ops.ResearchPlanError as error:
        planner_refused = True
        planner_reason = str(error)
    result = {"schema": "compact-ocr-canonical-negative-check.v1",
              "pinned_source_sha256": PINS, "canonical_negative_cases": rows,
              "ocr_phone_draft_refused": planner_refused,
              "phone_draft_reason": planner_reason if planner_refused else None,
              "phone_source_sha256": hashlib.sha256(ops_path.read_bytes()).hexdigest(),
              "passed": all(row["expected_refusal_passed"] for row in rows) and planner_refused,
              "new_fits": 0, "optimizer_steps": 0, "real_data_reads": 0,
              "gpu_jobs": 0, "independent_signed_positive_gate_tested": False}
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
