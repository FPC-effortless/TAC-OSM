"""OCR-specific two-shard coordinator behind the unchanged qualified launcher.

No submission, key creation, receipt signing, evaluation, retry or checkpoint
promotion. Both workers retain two visible GPUs and select explicit GPU 0/1.
The protected executor must supply authority, read-only evidence and quotas.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ocr_offline_bundle import canonical_sha256, checked_file, file_sha256, payload_sha256, verify

WORKER_MODULE = "compact_ocr_v2.training_v2"
WORKER_ROOT = "research/compact_ocr_002"
OUTER = "scripts/run_qualified_research.py"
VALIDATOR = "scripts/validate_research_parity.py"
LIMIT_SCHEMA = "compact-ocr-coordinator-contract.v1"
CONTROL_ROLES = {"repository_source", "prefit_manifest", "prefit_signed_evidence", "runtime_lock"}
ENV_NAMES = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP",
             "VIRTUAL_ENV", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def find_repository():
    for parent in Path(__file__).resolve().parents:
        if all((parent / item).is_file() for item in
               ("AGENTS.md", OUTER, VALIDATOR, "src/tac_osm/research_reward_runner.py")):
            return parent
    raise ValueError("coordinator must be installed in its owning TAC-OSM repository")


def strict_positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError("positive integer required: " + name)
    return value


def validate_limits(manifest, repository):
    contract = manifest.get("coordinator_contract")
    keys = {"schema", "coordinator_source_sha256", "qualified_launcher_sha256",
            "hard_wall_seconds", "shutdown_grace_seconds", "gpu_minute_ceiling",
            "postfit_wait_seconds", "visible_devices", "strategy"}
    if type(contract) is not dict or set(contract) != keys or contract["schema"] != LIMIT_SCHEMA:
        raise ValueError("explicit frozen coordinator contract required")
    if (contract["coordinator_source_sha256"] != file_sha256(__file__)
            or contract["qualified_launcher_sha256"] != file_sha256(repository / OUTER)):
        raise ValueError("coordinator or qualified-launcher bytes differ")
    wall = strict_positive(contract["hard_wall_seconds"], "hard_wall_seconds")
    grace = strict_positive(contract["shutdown_grace_seconds"], "shutdown_grace_seconds")
    quota = strict_positive(contract["gpu_minute_ceiling"], "gpu_minute_ceiling")
    postfit_wait = strict_positive(contract["postfit_wait_seconds"], "postfit_wait_seconds")
    if grace > 30 or quota > 240 or postfit_wait >= wall or 2 * (wall + grace) > quota * 60:
        raise ValueError("two-device wall and shutdown exposure exceed the declared GPU-minute ceiling")
    if (contract["visible_devices"] != [0, 1]
            or any(type(x) is not int for x in contract["visible_devices"])
            or contract["strategy"] != "one_manifest_two_complete_shards"):
        raise ValueError("exact two-visible-device shard contract required")
    if (manifest.get("execution_status") != "REVIEWED_READY_FOR_SIGNED_PREFLIGHT"
            or manifest.get("registered_before_first_fit") is not True):
        raise ValueError("draft study is not executable")
    return contract


def shard_matrix(manifest):
    arms, shards = manifest.get("arms"), manifest.get("gpu_shards")
    if type(arms) is not list or not arms or type(shards) is not dict or set(shards) != {"0", "1"}:
        raise ValueError("two complete registered shards required")
    if any(type(row) is not dict or type(row.get("run_id")) is not str
           or re.fullmatch(r"[a-z0-9_-]+", row["run_id"]) is None for row in arms):
        raise ValueError("safe registered run IDs required")
    ids = [row["run_id"] for row in arms]
    if any(type(shards[key]) is not list or not shards[key] for key in ("0", "1")):
        raise ValueError("both shards must be nonempty")
    assigned = shards["0"] + shards["1"]
    if (any(type(value) is not str for value in assigned)
            or len(set(ids)) != len(ids) or len(assigned) != len(ids) or set(assigned) != set(ids)):
        raise ValueError("duplicate, missing or unknown shard run ID")
    return {row["run_id"]: row for row in arms}, shards


def actor_environment(repository, environ):
    public = environ.get("TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX")
    if type(public) is not str or re.fullmatch(r"[a-fA-F0-9]{64}", public) is None:
        raise ValueError("operator-pinned public verification key missing")
    if environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1"):
        raise ValueError("refusing to override an existing CUDA visibility restriction")
    cublas = environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cublas not in (":4096:8", ":16:8"):
        raise ValueError("deterministic CUBLAS configuration required")
    result = {key: environ[key] for key in ENV_NAMES if key in environ}
    result.update({"TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX": public,
                   "CUDA_VISIBLE_DEVICES": "0,1", "CUBLAS_WORKSPACE_CONFIG": cublas,
                   "PYTHONPATH": os.pathsep.join(str(repository / p) for p in
                                                  (WORKER_ROOT, "src", "."))})
    return result


def worker_commands(manifest_path, evidence_path):
    return [[sys.executable, "-B", "-m", WORKER_MODULE, "--gpu", str(gpu),
             "--manifest", str(manifest_path), "--evidence", str(evidence_path)]
            for gpu in (0, 1)]


def write_new(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def output_root(manifest, manifest_path, bundle):
    value = manifest.get("worker_paths", {}).get("output_root")
    if type(value) is not str or not value or Path(value).is_absolute():
        raise ValueError("portable relative worker output root required")
    path = (Path(manifest_path).parent / value).resolve()
    if not path.is_relative_to(bundle.parent / "outputs"):
        raise ValueError("worker outputs must be beneath the sibling outputs directory")
    raw = (Path(manifest_path).parent / value).absolute()
    if any(p.is_symlink() for p in (raw, *raw.parents)):
        raise ValueError("symlinked output ancestry refused")
    return path


def checkpoint_inventory(manifest, manifest_path, bundle):
    arms, shards = shard_matrix(manifest)
    root = output_root(manifest, manifest_path, bundle)
    items = []
    for gpu in (0, 1):
        for run_id in shards[str(gpu)]:
            folder = root / run_id
            row = {"run_id": run_id, "gpu": gpu, "status": "MISSING_OR_INCOMPLETE"}
            try:
                receipt = json.loads(checked_file(folder / "fit_receipt.json").read_bytes())
                checkpoint = checked_file(folder / "final.safetensors")
                expected = arms[run_id]
                if (receipt.get("status") != "FIT_COMPLETE_UNQUALIFIED_PENDING_EXTERNAL_FINAL_GATE"
                        or receipt.get("run_id") != run_id or type(receipt.get("active_gpu")) is not int
                        or receipt["active_gpu"] != gpu or receipt.get("study_id") != manifest["study_id"]
                        or receipt.get("checkpoint_sha256") != file_sha256(checkpoint)):
                    raise ValueError("receipt identity/checkpoint mismatch")
                for actual, registered in (("actual_steps", "steps"), ("actual_examples", "examples_seen"),
                                           ("actual_tokens", "tokens_seen")):
                    if type(receipt.get(actual)) is not int or receipt[actual] != expected["budget"][registered]:
                        raise ValueError("actual exposure differs from registration")
                if (receipt.get("config") != expected["config"]
                        or receipt.get("actual_sample_order_sha256") != expected["training_sample_order_sha256"]
                        or receipt.get("trainable_parameters") != expected["trainable_parameters"]
                        or receipt.get("deployed_parameters") != expected["deployed_parameters"]):
                    raise ValueError("configuration, order or complete counts differ")
                row.update(status="FIT_BYTES_AND_EXPOSURE_CONSISTENT_UNQUALIFIED",
                           checkpoint_sha256=receipt["checkpoint_sha256"],
                           checkpoint_bytes=checkpoint.stat().st_size,
                           receipt_sha256=file_sha256(folder / "fit_receipt.json"))
            except (OSError, ValueError, TypeError, KeyError) as error:
                row["error_type"] = type(error).__name__
                row["incomplete_marker_present"] = (folder / "incomplete.json").is_file()
                row["training_log_present"] = (folder / "training.jsonl").is_file()
            items.append(row)
    return {"rows": items, "all_registered_fits_present": all(
        row["status"] == "FIT_BYTES_AND_EXPOSURE_CONSISTENT_UNQUALIFIED" for row in items),
        "scientific_qualification": False, "independent_device_attestation": False}


def stop_group(process, grace):
    """The outer launcher and its children share this newly created session."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def bounded_process(command, *, cwd, env, log_path, wall, grace):
    """No shell. Terminate the entire ordinary process tree at the hard limit."""
    with Path(log_path).open("x") as stream:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            code = process.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_group(process, grace)
            code = process.returncode
        finally:
            # Also removes descendants left behind when their parent exits.
            if not timed_out:
                stop_group(process, grace)
    return {"exit_code": code, "timed_out": timed_out,
            "automatic_resume_or_retry": False}


def load_context(args):
    # Freeze caller-relative paths before the launcher changes cwd to repo.
    for name in ("bundle", "manifest", "prefit_evidence", "final_manifest", "final_evidence", "receipt_dir"):
        setattr(args, name, Path(getattr(args, name)).absolute())
    repository = find_repository()
    bundle = Path(args.bundle).resolve()
    if repository != bundle / "repo":
        raise ValueError("installed owning repository must be exactly bundle/repo")
    inventory = verify(bundle, args.index_sha256, roles=CONTROL_ROLES)
    manifest_path, evidence = checked_file(args.manifest), checked_file(args.prefit_evidence)
    entries = {row["path"]: row for row in inventory["files"]}
    if any(sum(row["role"] == role for row in inventory["files"]) != 1
           for role in ("prefit_manifest", "prefit_signed_evidence")):
        raise ValueError("exactly one frozen registration and signed prefit envelope per bundle")
    for path, role in ((manifest_path, "prefit_manifest"), (evidence, "prefit_signed_evidence")):
        key = path.relative_to(bundle).as_posix()
        if entries.get(key, {}).get("role") != role:
            raise ValueError("prefit input must be explicitly inventoried by role")
    required = {"repository_source", "official_asset", "train_archive", "train_manifest",
                "python_wheel", "runtime_lock", "math_receipt", "compute_receipt"}
    if not required.issubset({row["role"] for row in inventory["files"]}):
        raise ValueError("offline source/assets/data/runtime/math/compute bundle incomplete")
    manifest = json.loads(manifest_path.read_bytes())
    contract = validate_limits(manifest, repository)
    shard_matrix(manifest)
    if manifest.get("implementation_commit") != inventory["implementation_commit"]:
        raise ValueError("source commit differs between registration and bundle")
    output_root(manifest, manifest_path, bundle)
    for key, value in manifest.get("worker_paths", {}).items():
        if type(value) is not str or not value or Path(value).is_absolute():
            raise ValueError("worker paths must be frozen portable relative paths")
        if key != "output_root" and not (manifest_path.parent / value).resolve().is_relative_to(bundle):
            raise ValueError("worker input path escapes the bundle")
    for record in list(manifest.get("source_math_receipts", {}).values()) + [
            {"path": row.get("whole_graph_profile_receipt_path")} for row in manifest["arms"]]:
        value = record.get("path")
        if (type(value) is not str or not value or Path(value).is_absolute()
                or not (manifest_path.parent / value).resolve().is_relative_to(bundle)):
            raise ValueError("math/compute receipts require portable paths within the bundle")
    for name in ("final_manifest", "final_evidence", "receipt_dir"):
        path = Path(getattr(args, name)).absolute()
        allowed = bundle.parent / ("coordination" if name == "receipt_dir" else "trusted_postfit")
        if not path.resolve().is_relative_to(allowed) or any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError("postfit/coordinator paths must use their declared sibling roots without symlinks")
    env = actor_environment(repository, os.environ)
    return repository, bundle, manifest_path, evidence, manifest, contract, env


def verify_prefit_content_binding(manifest_path, evidence_path, inventory):
    """Extra OCR bindings, called only after genuine canonical signature checks."""
    payload = json.loads(checked_file(evidence_path).read_bytes()).get("payload")
    if (not isinstance(payload, dict)
            or payload.get("ocr_prefit_manifest_sha256") != file_sha256(manifest_path)
            or payload.get("ocr_bundle_payload_sha256") != payload_sha256(inventory)):
        raise ValueError("signed OCR prefit must bind full manifest and exact bundle payload")


def final_checkpoint_binding(prefit, final, inventory):
    """Connect signed measured hashes to observed local checkpoint bytes."""
    expected = {row["run_id"]: row for row in prefit["arms"]}
    rows = final.get("arms")
    if (type(rows) is not list or len(rows) != len(expected)
            or any(type(row) is not dict or row.get("run_id") not in expected for row in rows)
            or len({row["run_id"] for row in rows}) != len(expected)):
        raise ValueError("final manifest must cover the exact registered run IDs")
    local = {row["run_id"]: row for row in inventory["rows"]}
    for row in rows:
        original, saved = expected[row["run_id"]], local[row["run_id"]]
        if (row.get("architecture") != original.get("architecture") or row.get("seed") != original.get("seed")
                or saved["status"] != "FIT_BYTES_AND_EXPOSURE_CONSISTENT_UNQUALIFIED"
                or not isinstance(row.get("measured"), dict)
                or row["measured"].get("checkpoint_sha256") != saved["checkpoint_sha256"]):
            raise ValueError("externally measured checkpoint differs from actual saved bytes")


def verify_final_outputs(repository, manifest_path, evidence, final_path, final_evidence_path, inventory):
    """Re-read and genuinely verify exact postfit bytes; no independent signer."""
    source_paths = {
        "scripts.validate_research_parity": repository / VALIDATOR,
        "tac_osm.research_reward_runner": repository / "src/tac_osm/research_reward_runner.py"}
    for name, expected in source_paths.items():
        cached = sys.modules.get(name)
        if cached is not None and Path(cached.__file__).resolve() != expected.resolve():
            raise ValueError("conflicting canonical verifier import")
    launcher = repository / OUTER
    spec = importlib.util.spec_from_file_location("_ocr_qualified_" + file_sha256(launcher), launcher)
    if spec is None or spec.loader is None:
        raise ValueError("canonical launcher import unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if (Path(module.check_manifest.__code__.co_filename).resolve() != (repository / VALIDATOR).resolve()
            or Path(module.binding.__code__.co_filename).resolve() != source_paths["tac_osm.research_reward_runner"].resolve()):
        raise ValueError("canonical launcher imported a verifier from another checkout")
    paths = [checked_file(path) for path in (manifest_path, evidence, final_path, final_evidence_path)]
    raw = [path.read_bytes() for path in paths]
    prefit, prefit_envelope, final, final_envelope = [json.loads(value) for value in raw]
    if module._registration_without_measured(prefit) != module._registration_without_measured(final):
        raise ValueError("postfit registration changed outside measured receipts")
    public = os.environ.get("TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX")
    for phase, frozen, envelope in (("preflight", prefit, prefit_envelope), ("final", final, final_envelope)):
        result = module.check_manifest(frozen, phase, reward_attestation=envelope,
                                       trusted_reward_public_key_hex=public)
        if result.get("reward_integrity", {}).get("status") != "PASS_SIGNED_EXTERNAL_AUDIT":
            raise ValueError("current signed evidence failed canonical validation")
    module.verify_stage_continuity(prefit_envelope, final_envelope)
    final_checkpoint_binding(prefit, final, inventory)
    if any(path.read_bytes() != before for path, before in zip(paths, raw)):
        raise ValueError("source/evidence files changed during final verification")
    return {"status": "CURRENT_SIGNED_FINAL_MATCHES_ACTUAL_CHECKPOINT_BYTES",
            "prefit_manifest_sha256": hashlib.sha256(raw[0]).hexdigest(),
            "prefit_evidence_sha256": hashlib.sha256(raw[1]).hexdigest(),
            "final_manifest_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "final_evidence_sha256": hashlib.sha256(raw[3]).hexdigest()}


def wait_for_postfit(manifest_path, evidence_path, *, seconds, campaign_deadline):
    deadline = min(campaign_deadline, time.monotonic() + seconds)
    while True:
        paths = [Path(manifest_path), Path(evidence_path)]
        if any(any(part.is_symlink() for part in (path, *path.parents)) for path in paths):
            raise ValueError("symlinked postfit delivery refused")
        if all(path.is_file() for path in paths):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("independent atomic postfit delivery not available before deadline")
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))


def workers(args):
    started = time.monotonic()
    repository, bundle, manifest_path, evidence, manifest, contract, env = load_context(args)
    # Actual canonical signed gate, before data/assets, Torch/CUDA or worker entry.
    gate = subprocess.run([sys.executable, "-B", str(repository / VALIDATOR),
                           "--manifest", str(manifest_path), "--phase", "preflight",
                           "--reward-evidence", str(evidence)], cwd=repository, env=env,
                          check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          timeout=contract["hard_wall_seconds"])
    if gate.returncode != 0:
        raise ValueError("canonical signed preflight rejected coordinator")
    bundle_inventory = verify(bundle, args.index_sha256, roles=CONTROL_ROLES)
    verify_prefit_content_binding(manifest_path, evidence, bundle_inventory)
    verify(bundle, args.index_sha256)
    import torch
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names) != 2 or any(re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", name) is None for name in names):
        raise ValueError("exactly two observed T4 devices required")
    for gpu in (0, 1):
        probe = torch.ones(1, device=f"cuda:{gpu}")
        torch.cuda.synchronize(gpu)
        if probe.item() != 1:
            raise ValueError("CUDA device probe failed")
    receipt_dir = Path(args.receipt_dir)
    commands = worker_commands(manifest_path, evidence)
    children, streams, codes = [], [], [None, None]
    try:
        for gpu, command in enumerate(commands):
            stream = (receipt_dir / f"gpu-{gpu}.log").open("x")
            streams.append(stream)
            # Keep both GPUs visible. No independent session: the outer process
            # group deadline can terminate both workers and ordinary descendants.
            children.append(subprocess.Popen(command, cwd=repository, env=env,
                                              stdout=stream, stderr=subprocess.STDOUT))
        while any(code is None for code in codes):
            if time.monotonic() - started >= contract["hard_wall_seconds"]:
                raise RuntimeError("coordinator wall ceiling reached")
            codes = [child.poll() for child in children]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError("one shard failed; campaign remains incomplete")
            time.sleep(0.05)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + contract["shutdown_grace_seconds"]
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for stream in streams:
            stream.close()
    inventory = checkpoint_inventory(manifest, manifest_path, bundle)
    write_new(receipt_dir / "workers_complete.json", {
        "status": "TWO_SHARDS_COMPLETE_UNQUALIFIED" if inventory["all_registered_fits_present"] else "INCOMPLETE",
        "observed_devices": names, "visible_devices": [0, 1], "worker_exit_codes": codes,
        "checkpoint_inventory": inventory, "independent_final_gate_required": True})
    if not inventory["all_registered_fits_present"]:
        raise RuntimeError("a registered checkpoint or exposure receipt is missing/inconsistent")
    # Wait only for the separate evaluator's atomic publication, within both
    # the frozen postfit allowance and the existing whole child deadline.
    wait_for_postfit(args.final_manifest, args.final_evidence,
                     seconds=contract["postfit_wait_seconds"],
                     campaign_deadline=started + contract["hard_wall_seconds"])
    return {"status": "WORKERS_COMPLETE_PENDING_OUTER_FINAL_GATE", "trained_quality_claim": False}


def guarded(args):
    repository, bundle, manifest_path, evidence, manifest, contract, env = load_context(args)
    receipt_dir = Path(args.receipt_dir)
    receipt_dir.mkdir(parents=True, exist_ok=False)
    if Path(args.final_manifest).exists() or Path(args.final_evidence).exists():
        raise ValueError("postfit evidence must be produced for this fresh run")
    child = [sys.executable, "-B", str(Path(__file__).resolve()), "--mode", "workers"]
    for name in ("bundle", "index_sha256", "manifest", "prefit_evidence", "final_manifest", "final_evidence", "receipt_dir"):
        child += ["--" + name.replace("_", "-"), str(getattr(args, name))]
    command = [sys.executable, "-B", str(repository / OUTER),
               "--prefit-manifest", str(manifest_path), "--prefit-evidence", str(evidence),
               "--final-manifest", str(args.final_manifest), "--final-evidence", str(args.final_evidence),
               "--", *child]
    process = bounded_process(command, cwd=repository, env=env,
                              log_path=receipt_dir / "qualified_launcher.log",
                              wall=contract["hard_wall_seconds"], grace=contract["shutdown_grace_seconds"])
    inventory = checkpoint_inventory(manifest, manifest_path, bundle)
    passed = process["exit_code"] == 0 and not process["timed_out"] and inventory["all_registered_fits_present"]
    final_verification = None
    final_error = None
    if passed:
        try:
            frozen_bundle = verify(bundle, args.index_sha256, roles=CONTROL_ROLES)
            verify_prefit_content_binding(manifest_path, evidence, frozen_bundle)
            final_verification = verify_final_outputs(repository, manifest_path, evidence,
                                                       args.final_manifest, args.final_evidence, inventory)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, ImportError) as error:
            passed = False
            final_error = {"error_type": type(error).__name__, "detail": str(error)}
    result = {"status": "OUTER_SIGNED_GATES_PASSED" if passed else "BLOCKED_OR_INCOMPLETE_UNQUALIFIED",
              "process": process, "checkpoint_inventory": inventory,
              "final_verification": final_verification, "final_error": final_error,
              "bundle_index_sha256": args.index_sha256,
              "coordinator_contract_sha256": canonical_sha256(contract),
              "declared_gpu_minute_ceiling": contract["gpu_minute_ceiling"],
              "quota_authority_supplied_by_this_receipt": False,
              "independent_device_attestation": False, "trained_quality_claim": False}
    write_new(receipt_dir / "coordinator_receipt.json", result)
    if not passed:
        raise RuntimeError("outer signed qualification or complete campaign evidence failed")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("guarded", "workers"), default="guarded")
    for name in ("bundle", "manifest", "prefit-evidence", "final-manifest", "final-evidence", "receipt-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = guarded(args) if args.mode == "guarded" else workers(args)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, ImportError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"status": "BLOCKED_OR_INCOMPLETE_UNQUALIFIED", "error_type": type(error).__name__,
                          "detail": str(error),
                          "automatic_resume_or_retry": False, "trained_quality_claim": False}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
