"""Lightweight negative-gate and literal CTC fixtures; zero optimizer steps."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
import py_compile
import sys
import tempfile
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--canonical-snapshot", type=Path,
                    help="Optional actual canonical source checkout for unsigned rejecting fixtures only")
CHECK_ARGS = parser.parse_args()
WORKER_PATH = (ROOT / "compact_ocr_v2/training_v2.py"
               if (ROOT / "compact_ocr_v2").is_dir() else ROOT / "training_v2.py")
if (ROOT / "compact_ocr_v2").is_dir():
    sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("_compact_v2_worker_under_check", WORKER_PATH)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
checks = []
torch.set_num_threads(1)


def check(condition, name):
    if not condition:
        raise AssertionError(name)
    checks.append(name)


def refuses(name, callback, fragment=None):
    try:
        callback()
    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as error:
        if fragment is not None and fragment not in str(error):
            raise AssertionError(f"Unexpected rejection for {name}: {error}") from error
        checks.append(name)
    else:
        raise AssertionError("Unexpected acceptance: " + name)


py_compile.compile(str(WORKER_PATH), doraise=True)
py_compile.compile(str(ROOT / "prepare_protocol_v2.py"), doraise=True)
checks.append("worker_and_protocol_generator_syntax")
check(worker.WORKER_CONTRACT["preprocess"]["height"] == 48
      and worker.WORKER_CONTRACT["preprocess"]["horizontal_pool"] == 1
      and worker.WORKER_CONTRACT["preprocess"]["min_width"] == 16
      and worker.WORKER_CONTRACT["preprocess"]["max_width"] == 3200,
      "new_geometry_is_explicit_and_shared")
check(worker.WORKER_CONTRACT["primary_campaign"]["fits"] == 36
      and tuple(worker.SEEDS) == (6201, 6202, 6203)
      and len(worker.FAMILIES) == 6, "primary_matrix_36_secondary_track_separate")
refuses("draft_registration_cannot_execute", lambda: worker.validate_registration({}, 0), "Draft")
refuses("reject_boolean_gpu_index", lambda: worker.validate_registration({}, True), "GPU")
for name, value in (("null", None), ("boolean", True), ("NaN", float("nan")),
                    ("infinity", float("inf")), ("zero", 0), ("negative", -1)):
    refuses("reject_" + name + "_compute_or_wall_value", lambda value=value: worker._positive(value, "fixture"))
check(not worker._hex(None) and not worker._hex("") and not worker._hex("OPEN"),
      "null_source_math_profile_pins_not_valid_hashes")
refuses("null_runtime_path_is_unusable", lambda: worker._path(None, ROOT, "fixture"))
fixture_config = worker.RecognizerConfig("tiny", "tac", "byte_ctc", 48, 1, 96, 4, 6,
                                        seed=6201, heads=2).to_dict()
fixture_arm = {"config": fixture_config, "architecture": "tac", "seed": 6201}
check(worker.validate_arm_config(fixture_arm, "tiny", "byte_ctc").seed == 6201,
      "exact_integer_config_metadata_is_supported_not_an_admission")
for label, seed in (("float", 6201.0), ("boolean", True), ("null", None)):
    arm = {**fixture_arm, "config": {**fixture_config, "seed": seed}, "seed": seed}
    refuses("reject_" + label + "_config_seed", lambda arm=arm: worker.validate_arm_config(
        arm, "tiny", "byte_ctc"))
refuses("reject_float_arm_seed_even_with_integer_model_seed", lambda: worker.validate_arm_config(
    {**fixture_arm, "seed": 6201.0}, "tiny", "byte_ctc"))
refuses("reject_float_model_dimension", lambda: worker.validate_arm_config(
    {**fixture_arm, "config": {**fixture_config, "width": 48.0}}, "tiny", "byte_ctc"))
refuses("reject_boolean_horizontal_pool", lambda: worker.validate_arm_config(
    {**fixture_arm, "config": {**fixture_config, "horizontal_pool": True}}, "tiny", "byte_ctc"))

with tempfile.TemporaryDirectory() as temporary:
    tmp = Path(temporary)
    manifest = tmp / "unsigned-negative-manifest.json"
    evidence = tmp / "unsigned-negative-evidence.json"
    manifest.write_text(json.dumps({"execution_status": "DRAFT_BLOCKED"}))
    evidence.write_text("{}")  # No signature, no fabricated findings.
    args = argparse.Namespace(gpu=0, manifest=manifest, evidence=evidence)
    blocked = []

    def forbidden(name):
        def callback(*args, **kwargs):
            blocked.append(name)
            raise AssertionError("Unqualified worker reached " + name)
        return callback

    with (mock.patch.object(worker, "bind_runtime_inputs", forbidden("data_or_assets")),
          mock.patch.object(worker, "_hardware", forbidden("hardware_setup")),
          mock.patch.object(worker, "CompactOCRv2", forbidden("model_constructor")),
          mock.patch.object(worker, "RegisteredCrops", forbidden("dataset_constructor")),
          mock.patch.object(worker, "_fit_registered_arm", forbidden("fit_body")),
          mock.patch.object(worker.torch.optim, "AdamW", forbidden("optimizer_constructor"))):
        with mock.patch.object(worker, "find_owning_repository", side_effect=RuntimeError(
                "canonical validator unavailable in the negative fixture")):
            refuses("unavailable_canonical_owner_blocks_before_data_model_optimizer",
                    lambda: worker.run_shard(args), "canonical validator unavailable")
        check(not blocked, "zero_data_assets_hardware_model_optimizer_calls_on_missing_gate")
        snapshot = CHECK_ARGS.canonical_snapshot
        if snapshot is None:
            try:
                snapshot = worker.find_owning_repository()
            except RuntimeError:
                snapshot = None
        if snapshot is not None:
            snapshot = snapshot.resolve()
            check((snapshot / "scripts/validate_research_parity.py").is_file()
                  and (snapshot / "src/tac_osm/research_reward_runner.py").is_file(),
                  "explicit_or_owning_canonical_rejecting_fixture_source_exists")
            # Existing canonical source is exercised only on an unsigned
            # rejecting fixture. This is not an alternate qualified owner.
            with (mock.patch.object(worker, "find_owning_repository", lambda: snapshot),
                  mock.patch.object(worker, "validate_registration", forbidden("post_canonical_registration"))):
                refuses("actual_canonical_validator_rejects_unsigned_unregistered_fixture",
                        lambda: worker.run_shard(args))
            check(not blocked, "zero_data_model_optimizer_calls_on_canonical_rejection")
        check(sorted(p.name for p in tmp.iterdir()) == [evidence.name, manifest.name],
              "no_output_artifact_created_by_failed_prefit")

with (mock.patch.object(worker.os, "environ", {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
      mock.patch.object(worker.torch.cuda, "device_count", lambda: 0)):
    refuses("no_cpu_training_fallback", lambda: worker._hardware(0), "Exactly two")
with (mock.patch.object(worker.os, "environ", {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
      mock.patch.object(worker.torch.cuda, "device_count", lambda: 2),
      mock.patch.object(worker.torch.cuda, "get_device_name", lambda i: "NVIDIA RTX 4090")):
    refuses("no_other_accelerator_substitution", lambda: worker._hardware(0), "two T4")

# Literal two-step, one-character CTC: valid paths are aa, a-blank,
# blank-a; their probability is .75*.4 + .75*.6 + .25*.4 = .85.
logits = torch.tensor([[math.log(.25), math.log(.75)],
                       [math.log(.6), math.log(.4)]], dtype=torch.float32, requires_grad=True)
log_probs = logits.log_softmax(-1)[:, None, :]
batch = {"targets": torch.tensor([1]), "target_lengths": torch.tensor([1])}
loss = worker.ctc_training_loss(log_probs, torch.tensor([2]), batch)
check(abs(float(loss.detach()) + math.log(.85)) < 3e-7, "ctc_matches_literal_three_path_probability")
loss.backward()
check(logits.grad is not None and torch.isfinite(logits.grad).all()
      and float(logits.grad.abs().sum()) > 0, "cpu_ctc_gradient_reaches_original_logits")
refuses("repeated_character_requires_intermediate_blank", lambda: worker.ctc_training_loss(
    log_probs.detach(), torch.tensor([2]),
    {"targets": torch.tensor([1, 1]), "target_lengths": torch.tensor([2])}), "Impossible")
refuses("ctc_never_accepts_blank_target", lambda: worker.ctc_training_loss(
    log_probs.detach(), torch.tensor([2]),
    {"targets": torch.tensor([0]), "target_lengths": torch.tensor([1])}))
refuses("ctc_never_accepts_out_of_alphabet_target", lambda: worker.ctc_training_loss(
    log_probs.detach(), torch.tensor([2]),
    {"targets": torch.tensor([2]), "target_lengths": torch.tensor([1])}))
refuses("ctc_uses_observed_length_not_static_guess", lambda: worker.ctc_training_loss(
    log_probs.detach(), torch.tensor([3]), batch))
refuses("ctc_rejects_nonfinite_log_probabilities", lambda: worker.ctc_training_loss(
    torch.full_like(log_probs, float("nan")), torch.tensor([2]), batch))
refuses("ctc_rejects_unqualified_precision", lambda: worker.ctc_training_loss(
    log_probs.detach().double(), torch.tensor([2]), batch))
refuses("ctc_rejects_target_count_mismatch", lambda: worker.ctc_training_loss(
    log_probs.detach(), torch.tensor([2]),
    {"targets": torch.tensor([1]), "target_lengths": torch.tensor([0])}))
orders = [worker.epoch_order(6201, epoch, 17) for epoch in (0, 1)]
check(all(sorted(order) == list(range(17)) for order in orders)
      and orders[0] != orders[1] and orders[0] == worker.epoch_order(6201, 0, 17),
      "epoch_order_is_repeatable_complete_without_replacement")
check(abs(worker._rate(0, 2610) - 3e-6) < 1e-18 and abs(worker._rate(2609, 2610) - 3e-5) < 1e-15,
      "frozen_learning_rate_endpoints")
tree = ast.parse(WORKER_PATH.read_text())
flags = {node.args[0].value for node in ast.walk(tree) if isinstance(node, ast.Call)
         and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
         and node.args and isinstance(node.args[0], ast.Constant)}
check(flags == {"--gpu", "--manifest", "--evidence"}, "worker_cli_has_only_reviewed_three_inputs")
report = {"status": "PASS_FAIL_CLOSED_AND_LITERAL_CTC_ENGINEERING_ONLY",
          "checks_passed": len(checks), "checks": checks,
          "optimizer_steps": 0, "optimizer_constructions": 0, "model_constructions": 0,
          "real_crop_reads": 0, "real_ocr_evaluations": 0, "external_dispatches": 0,
          "ctc_fixture_loss": float(loss.detach()), "literal_expected_loss": -math.log(.85),
          "gpu_backward_verified": False, "signed_positive_preflight_executed": False,
          "canonical_rejecting_fixture_source": "explicit_snapshot" if CHECK_ARGS.canonical_snapshot else "owning_checkout_if_available",
          "initial_check_correction": "The first check run rejected exact binary-float equality at the declared warmup endpoint; the test tolerance was corrected, with no worker schedule change.",
          "source_digests_finalized": False, "launch_readiness": "NOT_ESTABLISHED"}
result_path = (ROOT / "evidence/TRAINING_WORKER_CHECKS.json"
               if (ROOT / "evidence").is_dir() else ROOT / "TRAINING_V2_CHECKS.json")
result_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "checks_passed", "optimizer_steps", "real_crop_reads")}, indent=2))
