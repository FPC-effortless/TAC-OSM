#!/usr/bin/env python3
"""GitHub Actions-compatible preparation entrypoint; never executes evaluation.

Uses the canonical TAC-OSM planner and preserves its blocked state. A successful
planner process is not authorization. A separate repository-reviewed, protected
evaluation executor must verify independent evidence before calling the runner.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import baseline


def check_decision(decision):
    if decision.get("schema") != "tac-osm.compute-decision.v1":
        raise ValueError("Unknown canonical planner response schema")
    if decision.get("kind") != "evaluation" or decision.get("backend") != "github_actions":
        raise ValueError("This fresh CPU OCR score must remain a GitHub Actions evaluation")
    if decision.get("approved_to_train") or decision.get("approved_to_open_test"):
        raise ValueError("Planner response unexpectedly purports to authorize protected research")
    if decision.get("automatic_submissions"):
        raise ValueError("Automatic submission is outside this preparation entrypoint")
    if not isinstance(decision.get("blockers"), list):
        raise ValueError("Planner response omitted its blocker ledger")
    return not decision["blockers"] and decision.get("state") == "AWAITING_OPERATOR_APPROVAL"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--proposal", required=True,
                        help="Repository-relative research/phone_queue/*.json")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repo, output = Path(args.repository).resolve(), Path(args.output)
    if output.exists():
        raise FileExistsError("Use a new evidence directory; preserve earlier attempts")
    proposal_path = (repo / args.proposal).resolve()
    if not proposal_path.is_relative_to(repo / "research" / "phone_queue"):
        raise ValueError("Only repository-owned phone_queue proposals are accepted")
    proposal = json.loads(proposal_path.read_text())
    if proposal.get("kind") != "evaluation":
        raise ValueError("Do not relabel new OCR scores as a no-fit diagnostic")
    if proposal.get("real_source_sha256") != baseline.ARCHIVE_SHA256:
        raise ValueError("Proposal source differs from the frozen validation source")
    if proposal.get("requires_cuda") or proposal.get("estimated_cpu_minutes") != 20:
        raise ValueError("CPU-only 20-minute budget declaration required")
    output.mkdir(parents=True)
    _, source = baseline.audit_data(args.data)
    baseline.write_json(output / "source-audit.json", source)
    tests = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_baseline.py"],
                           cwd=Path(__file__).parent, capture_output=True)
    (output / "fixture-tests.stdout.txt").write_bytes(tests.stdout)
    (output / "fixture-tests.stderr.txt").write_bytes(tests.stderr)
    if tests.returncode:
        return tests.returncode
    command = [sys.executable, str(repo / "scripts" / "phone_lab.py"), "plan", args.proposal]
    plan = subprocess.run(command, cwd=repo, capture_output=True)
    (output / "planner.stdout.json").write_bytes(plan.stdout)
    (output / "planner.stderr.md").write_bytes(plan.stderr)
    if plan.returncode:
        return plan.returncode
    decision = json.loads(plan.stdout)
    design_unblocked = check_decision(decision)
    baseline.write_json(output / "preflight-summary.json", {
        "source_audit": "PASS", "fixture_tests": "PASS", "model_invoked": False,
        "evaluation_invoked": False, "test_opened": False,
        "planner_state": decision["state"], "planner_blockers": decision["blockers"],
        "planner_source_sha256": baseline.sha256_file(repo / "scripts" / "phone_lab.py"),
        "decision_source_sha256": baseline.sha256_file(repo / "src" / "tac_osm" / "phone_research_ops.py"),
        "proposal_sha256": baseline.sha256_file(proposal_path),
        "design_unblocked": design_unblocked,
        "evaluation_authorized": False,
        "next_step": "Canonical independent signed source/evaluator/ACL verification and protected evaluation authorization; this entrypoint never executes OCR."
    })
    print(json.dumps({"planner_state": decision["state"], "blockers": decision["blockers"],
                      "evaluation_authorized": False, "model_invoked": False}, indent=2))
    return 0 if design_unblocked else 2


if __name__ == "__main__":
    raise SystemExit(main())
