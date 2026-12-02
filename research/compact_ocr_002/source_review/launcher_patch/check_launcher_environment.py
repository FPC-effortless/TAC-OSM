"""Test a narrow launcher fix using synthetic environment sentinels only.

No live credentials, signed receipts, model execution, cloud calls or research
dispatches are read or performed. AST extraction avoids importing the launcher
into an imitation repository or weakening its actual signed gate.
"""
from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
original_path = ROOT / "original/run_qualified_research.py"
patched_path = ROOT / "scripts/run_qualified_research.py"
original_text = original_path.read_text()
patched_text = patched_path.read_text()
original = ast.parse(original_text)
patched = ast.parse(patched_text)
namespace = {}
nodes = [node for node in patched.body if (
    isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == "_ACTOR_ENV_ALLOWLIST"
            for target in node.targets)) or (
    isinstance(node, ast.FunctionDef) and node.name == "_actor_environment")]
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(patched_path), "exec"), namespace)
clean = namespace["_actor_environment"]
checks = []


def check(condition, name):
    if not condition:
        raise AssertionError(name)
    checks.append(name)


def refuses(name, callback):
    try:
        callback()
    except ValueError:
        checks.append(name)
    else:
        raise AssertionError(name)


verified = "12" * 32  # Test-only public bytes; no signed evidence is produced.
sentinels = {
    "PATH": "/synthetic/bin", "CUDA_VISIBLE_DEVICES": "0,1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "1",
    "TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX": "34" * 32,
    "TAC_OSM_PREFIT_ATTESTATION_JSON": "test-only-receipt-sentinel",
    "TAC_OSM_REWARD_VERIFIER_PRIVATE_KEY_HEX": "test-only-private-sentinel",
    "GITHUB_TOKEN": "test-only-github-sentinel", "KAGGLE_API_TOKEN": "test-only-kaggle-sentinel",
    "AWS_SECRET_ACCESS_KEY": "test-only-aws-sentinel", "UNLISTED": "test-only-unlisted",
}
expected = {
    "PATH": "/synthetic/bin", "CUDA_VISIBLE_DEVICES": "0,1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "1",
    "TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX": verified,
}
result = clean(sentinels, verified_public_key_hex=verified)
check(result == expected, "only_allowlisted_runtime_and_explicit_verified_public_key")
check(sentinels["TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX"] != verified,
      "input_environment_unmodified")
for name in ("TAC_OSM_PREFIT_ATTESTATION_JSON", "TAC_OSM_REWARD_VERIFIER_PRIVATE_KEY_HEX",
             "GITHUB_TOKEN", "KAGGLE_API_TOKEN", "AWS_SECRET_ACCESS_KEY", "UNLISTED"):
    check(name not in result, "excluded_" + name)
check(clean({}, verified_public_key_hex=verified) == {
    "TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX": verified}, "no_cuda_configuration_invented")
check(clean({"CUBLAS_WORKSPACE_CONFIG": ":16:8"}, verified_public_key_hex=verified)[
    "CUBLAS_WORKSPACE_CONFIG"] == ":16:8", "second_documented_deterministic_workspace")
refuses("reject_unsupported_cublas_workspace", lambda: clean(
    {"CUBLAS_WORKSPACE_CONFIG": "/arbitrary/path"}, verified_public_key_hex=verified))
check(clean({}, verified_public_key_hex="AB" * 32)[
    "TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX"] == "AB" * 32,
    "uppercase_key_preserves_existing_verifier_compatibility")
for i, malformed in enumerate((None, "", "12" * 31, "GG" * 32, True)):
    refuses(f"reject_invalid_public_key_{i}", lambda value=malformed: clean(
        {}, verified_public_key_hex=value))

# Compare the complete launcher's AST to the original after reverting only
# the reviewed allowlist entry/helper/call replacement. Every gate, binding,
# preregistration freeze, signed-final check and shell=False remain unchanged.
normalized = copy.deepcopy(patched)
normalized.body = [node for node in normalized.body if not (
    isinstance(node, ast.FunctionDef) and node.name == "_actor_environment")]
for node in normalized.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "_ACTOR_ENV_ALLOWLIST"
        for target in node.targets):
        node.value.args[0].elts = [value for value in node.value.args[0].elts
                                  if value.value != "CUBLAS_WORKSPACE_CONFIG"]
    if isinstance(node, ast.FunctionDef) and node.name == "guarded_execute":
        old = next(n for n in original.body if isinstance(n, ast.FunctionDef)
                   and n.name == "guarded_execute")
        old_assignment = next(n for n in old.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "clean_env" for t in n.targets))
        node.body = [copy.deepcopy(old_assignment) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "clean_env" for t in n.targets)
            else n for n in node.body]
check(ast.dump(normalized, include_attributes=False) == ast.dump(original, include_attributes=False),
      "all_other_gate_and_launcher_semantics_unchanged")

# A real, benign child checks process environment transfer only. -S suppresses
# site initialization. This command contains no model, optimizer or data code.
child = subprocess.run([sys.executable, "-S", "-c",
    "import os,json; print(json.dumps(dict(os.environ)))"], env=result,
    check=True, shell=False, capture_output=True, text=True)
observed = json.loads(child.stdout)
check(all(observed[name] == value for name, value in expected.items()),
      "actual_benign_child_receives_required_runtime_values")
check(all(name not in observed for name in sentinels if name not in expected),
      "actual_benign_child_excludes_test_secret_sentinels")

diff = "".join(difflib.unified_diff(original_text.splitlines(keepends=True),
                                  patched_text.splitlines(keepends=True),
                                  fromfile="a/scripts/run_qualified_research.py",
                                  tofile="b/scripts/run_qualified_research.py"))
(ROOT / "run_qualified_research.patch").write_text(diff)
report = {
    "status": "PASS_SYNTHETIC_ENVIRONMENT_BOUNDARY_ONLY", "checks_passed": len(checks),
    "checks": checks, "original_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
    "patched_sha256": hashlib.sha256(patched_path.read_bytes()).hexdigest(),
    "live_secrets_read": 0, "attestations_created": 0, "model_calls": 0,
    "optimizer_steps": 0, "external_dispatches": 0,
    "limitations": "No real signed preflight, GPU trainer or remote worker was invoked; source-owned review/integration still required.",
}
(ROOT / "CHECKS.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in ("status", "checks_passed", "model_calls", "external_dispatches")}, indent=2))
