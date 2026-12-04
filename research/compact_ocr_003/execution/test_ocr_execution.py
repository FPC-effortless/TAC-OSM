"""Offline regression fixtures: no model, data download, CUDA or signed-positive fit."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import ocr_offline_bundle as bundle
import ocr_dual_t4_coordinator as coord


class OfflineBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source.py"
        self.source.write_text("# synthetic source fixture; no model\n")
        self.spec = {"schema": bundle.SCHEMA, "implementation_commit": "a" * 40,
                     "files": [{"source": str(self.source), "path": "repo/test.py",
                                "role": "repository_source", "sha256": bundle.file_sha256(self.source),
                                "size_bytes": self.source.stat().st_size}]}

    def tearDown(self):
        self.temp.cleanup()

    def staged(self):
        target = self.root / "bundle"
        result = bundle.stage(self.spec, target)
        return target, result["index_sha256"]

    def test_lossless_selected_copy_and_no_authority(self):
        target, digest = self.staged()
        actual = bundle.verify(target, digest)
        self.assertEqual(self.source.read_bytes(), (target / "repo/test.py").read_bytes())
        self.assertFalse(actual["training_authorized"])
        self.assertFalse(actual["uploaded"])
        self.assertNotIn("source", actual["files"][0])

    def test_changed_source_refused_before_destination_creation(self):
        self.source.write_text("changed")
        with self.assertRaises(ValueError):
            bundle.stage(self.spec, self.root / "bundle")
        self.assertFalse((self.root / "bundle").exists())

    def test_bad_destination_and_duplicate_refused(self):
        for name in ("../escape.py", "/absolute.py", "repo/../escape.py", "repo/.env/token", "repo/key.pem"):
            with self.subTest(name=name):
                value = copy.deepcopy(self.spec)
                value["files"][0]["path"] = name
                with self.assertRaises(ValueError):
                    bundle.stage(value, self.root / "bundle")
        value = copy.deepcopy(self.spec)
        value["files"] *= 2
        with self.assertRaises(ValueError):
            bundle.stage(value, self.root / "bundle")

    def test_symlink_source_refused(self):
        alias = self.root / "alias.py"
        alias.symlink_to(self.source)
        self.spec["files"][0]["source"] = str(alias)
        with self.assertRaises(ValueError):
            bundle.stage(self.spec, self.root / "bundle")

    def test_same_size_tampering_and_extra_file_refused(self):
        target, digest = self.staged()
        extra = target / "extra.txt"
        extra.write_text("unlisted")
        with self.assertRaises(ValueError):
            bundle.verify(target, digest)
        extra.unlink()
        changed = target / "repo/test.py"
        changed.chmod(0o644)
        changed.write_bytes(b"X" * changed.stat().st_size)
        with self.assertRaises(ValueError):
            bundle.verify(target, digest)

    def test_index_substitution_and_symlink_refused(self):
        target, digest = self.staged()
        with self.assertRaises(ValueError):
            bundle.verify(target, "b" * 64)
        (target / "repo/alias").symlink_to(self.source)
        with self.assertRaises(ValueError):
            bundle.verify(target, digest)


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bundle = self.root / "bundle"
        self.repo = self.bundle / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / coord.OUTER).write_text("# synthetic gate stub\n")
        self.manifest_path = self.bundle / "inputs" / "frozen.json"
        self.manifest_path.parent.mkdir()
        self.manifest = {
            "study_id": "synthetic-test-only", "execution_status": "REVIEWED_READY_FOR_SIGNED_PREFLIGHT",
            "registered_before_first_fit": True,
            "worker_paths": {"output_root": "../../outputs/fits"},
            "arms": [{"run_id": f"arm{gpu}", "architecture": "fixture", "seed": gpu + 1, "config": {"fixture": True},
                      "training_sample_order_sha256": str(gpu) * 64,
                      "trainable_parameters": 10, "deployed_parameters": 10,
                      "budget": {"steps": 2, "examples_seen": 4, "tokens_seen": 8}}
                     for gpu in (0, 1)],
            "gpu_shards": {"0": ["arm0"], "1": ["arm1"]},
            "coordinator_contract": {
                "schema": coord.LIMIT_SCHEMA,
                "coordinator_source_sha256": bundle.file_sha256(coord.__file__),
                "qualified_launcher_sha256": bundle.file_sha256(self.repo / coord.OUTER),
                "hard_wall_seconds": 55, "shutdown_grace_seconds": 5,
                "postfit_wait_seconds": 10,
                "gpu_minute_ceiling": 2, "visible_devices": [0, 1],
                "strategy": "one_manifest_two_complete_shards"}}

    def tearDown(self):
        self.temp.cleanup()

    def test_total_gpu_limit_includes_two_devices_and_shutdown(self):
        coord.validate_limits(self.manifest, self.repo)
        for field, value in (("hard_wall_seconds", 56), ("gpu_minute_ceiling", True),
                             ("visible_devices", [0, True])):
            bad = copy.deepcopy(self.manifest)
            bad["coordinator_contract"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                coord.validate_limits(bad, self.repo)
        bad = copy.deepcopy(self.manifest)
        bad["execution_status"] = "DRAFT_BLOCKED"
        with self.assertRaises(ValueError):
            coord.validate_limits(bad, self.repo)

    def test_exact_worker_interface_and_both_visible_devices(self):
        commands = coord.worker_commands(Path("frozen.json"), Path("signed.json"))
        self.assertEqual([cmd[cmd.index("--gpu") + 1] for cmd in commands], ["0", "1"])
        for command in commands:
            self.assertNotIn("--seed", command)
            self.assertNotIn("--device", command)
            self.assertNotIn("--output", command)
        env = coord.actor_environment(self.repo, {
            "TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX": "a" * 64,
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "KAGGLE_API_TOKEN": "sentinel",
            "PRIVATE_SIGNING_KEY": "sentinel", "PREFIT_SIGNED_EVIDENCE": "sentinel",
            "PYTHONPATH": "/untrusted"})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertNotIn("sentinel", env.values())
        self.assertNotIn("/untrusted", env["PYTHONPATH"])
        with self.assertRaises(ValueError):
            coord.actor_environment(self.repo, {**env, "CUDA_VISIBLE_DEVICES": "0"})

    def test_shards_must_cover_every_arm_once(self):
        coord.shard_matrix(self.manifest)
        for shards in ({"0": ["arm0"], "1": ["arm0"]}, {"0": ["arm0", "arm1"], "1": []},
                       {"0": ["arm0"], "1": ["unknown"]}):
            with self.assertRaises(ValueError):
                coord.shard_matrix({**self.manifest, "gpu_shards": shards})

    def test_output_escape_and_symlink_refused(self):
        self.assertEqual(coord.output_root(self.manifest, self.manifest_path, self.bundle), self.root / "outputs/fits")
        for path in ("/tmp/absolute", "../inside", "../../../elsewhere"):
            bad = copy.deepcopy(self.manifest)
            bad["worker_paths"]["output_root"] = path
            with self.assertRaises(ValueError):
                coord.output_root(bad, self.manifest_path, self.bundle)
        (self.root / "outputs").mkdir()
        (self.root / "outputs/fits").symlink_to(self.root)
        with self.assertRaises(ValueError):
            coord.output_root(self.manifest, self.manifest_path, self.bundle)

    def make_receipts(self):
        for gpu, arm in enumerate(self.manifest["arms"]):
            folder = self.root / "outputs/fits" / arm["run_id"]
            folder.mkdir(parents=True)
            checkpoint = folder / "final.safetensors"
            checkpoint.write_bytes(b"synthetic checkpoint hash fixture; never loaded")
            receipt = {
                "status": "FIT_COMPLETE_UNQUALIFIED_PENDING_EXTERNAL_FINAL_GATE",
                "run_id": arm["run_id"], "study_id": self.manifest["study_id"], "active_gpu": gpu,
                "checkpoint_sha256": bundle.file_sha256(checkpoint),
                "actual_steps": 2, "actual_examples": 4, "actual_tokens": 8,
                "config": arm["config"], "actual_sample_order_sha256": arm["training_sample_order_sha256"],
                "trainable_parameters": 10, "deployed_parameters": 10}
            (folder / "fit_receipt.json").write_text(json.dumps(receipt))

    def test_receipts_require_both_shards_and_original_checkpoint_bytes(self):
        self.assertFalse(coord.checkpoint_inventory(self.manifest, self.manifest_path, self.bundle)["all_registered_fits_present"])
        self.make_receipts()
        inventory = coord.checkpoint_inventory(self.manifest, self.manifest_path, self.bundle)
        self.assertTrue(inventory["all_registered_fits_present"])
        self.assertFalse(inventory["scientific_qualification"])
        (self.root / "outputs/fits/arm1/final.safetensors").write_bytes(b"changed")
        inventory = coord.checkpoint_inventory(self.manifest, self.manifest_path, self.bundle)
        self.assertFalse(inventory["all_registered_fits_present"])

    def test_wrong_exposure_and_gpu_receipts_refused(self):
        self.make_receipts()
        path = self.root / "outputs/fits/arm0/fit_receipt.json"
        original = json.loads(path.read_bytes())
        for key, value in (("active_gpu", 1), ("actual_steps", True), ("actual_tokens", 7),
                           ("actual_sample_order_sha256", "bad")):
            path.write_text(json.dumps({**original, key: value}))
            with self.subTest(key=key):
                self.assertFalse(coord.checkpoint_inventory(self.manifest, self.manifest_path, self.bundle)["all_registered_fits_present"])

    def test_signed_final_hash_must_match_actual_local_checkpoint(self):
        self.make_receipts()
        local = coord.checkpoint_inventory(self.manifest, self.manifest_path, self.bundle)
        final = copy.deepcopy(self.manifest)
        for row, saved in zip(final["arms"], local["rows"]):
            row["measured"] = {"checkpoint_sha256": saved["checkpoint_sha256"]}
        coord.final_checkpoint_binding(self.manifest, final, local)
        final["arms"][1]["measured"]["checkpoint_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            coord.final_checkpoint_binding(self.manifest, final, local)

    def test_extra_prefit_binding_fields_are_required(self):
        # Constructed binding fixture only. This helper never verifies a signature.
        self.manifest_path.write_text(json.dumps(self.manifest))
        index = {"schema": bundle.SCHEMA, "implementation_commit": "a" * 40,
                 "files": [{"role": "repository_source", "path": "repo/test.py", "sha256": "b" * 64, "size_bytes": 3}]}
        with_envelope = copy.deepcopy(index)
        with_envelope["files"].append({"role": "prefit_signed_evidence", "path": "inputs/signed.json",
                                       "sha256": "c" * 64, "size_bytes": 5})
        self.assertEqual(bundle.payload_sha256(index), bundle.payload_sha256(with_envelope))
        with_envelope["files"][0]["sha256"] = "d" * 64
        self.assertNotEqual(bundle.payload_sha256(index), bundle.payload_sha256(with_envelope))
        evidence = self.root / "prefit.json"
        evidence.write_text(json.dumps({"payload": {}}))
        with self.assertRaises(ValueError):
            coord.verify_prefit_content_binding(self.manifest_path, evidence, index)
        evidence.write_text(json.dumps({"payload": {
            "ocr_prefit_manifest_sha256": bundle.file_sha256(self.manifest_path),
            "ocr_bundle_payload_sha256": bundle.payload_sha256(index)}}))
        coord.verify_prefit_content_binding(self.manifest_path, evidence, index)
        self.manifest_path.write_text("changed")
        with self.assertRaises(ValueError):
            coord.verify_prefit_content_binding(self.manifest_path, evidence, index)

    def test_relative_control_paths_are_frozen_before_nested_cwd(self):
        args = type("Args", (), {})()
        names = ("bundle", "manifest", "prefit_evidence", "final_manifest", "final_evidence", "receipt_dir")
        for name in names:
            setattr(args, name, Path(name))
        original = Path.cwd()
        with mock.patch.object(coord, "find_repository", side_effect=ValueError("stop after normalization")):
            with self.assertRaises(ValueError):
                coord.load_context(args)
        for name in names:
            self.assertEqual(getattr(args, name), original / name)

    def test_postfit_wait_handles_atomic_delivery_and_timeout(self):
        final, evidence = self.root / "final.json", self.root / "evidence.json"
        def publish():
            time.sleep(0.05)
            for path in (final, evidence):
                temporary = path.with_suffix(".partial")
                temporary.write_text("{}")
                temporary.replace(path)
        writer = threading.Thread(target=publish)
        writer.start()
        coord.wait_for_postfit(final, evidence, seconds=1, campaign_deadline=time.monotonic() + 1)
        writer.join()
        final.unlink()
        with self.assertRaises(RuntimeError):
            coord.wait_for_postfit(final, evidence, seconds=0.02, campaign_deadline=time.monotonic() + 1)

    def test_failed_canonical_preflight_never_reaches_cuda_or_worker(self):
        args = type("Args", (), {})()
        args.bundle, args.index_sha256 = self.bundle, "a" * 64
        context = (self.repo, self.bundle, self.manifest_path, self.root / "signed.json",
                   self.manifest, self.manifest["coordinator_contract"], {})
        with mock.patch.object(coord, "load_context", return_value=context), \
                mock.patch.object(coord.subprocess, "run", return_value=subprocess.CompletedProcess([], 2)) as gate, \
                mock.patch.object(coord, "verify") as bytes_after_gate, \
                mock.patch.object(coord.subprocess, "Popen") as worker:
            with self.assertRaises(ValueError):
                coord.workers(args)
            gate.assert_called_once()
            bytes_after_gate.assert_not_called()
            worker.assert_not_called()

    @unittest.skipUnless(os.name == "posix" and Path("/proc").exists(), "Linux process-tree check")
    def test_deadline_terminates_parent_and_descendant(self):
        script = self.root / "sleeper.py"
        pidfile = self.root / "child.pid"
        script.write_text("import subprocess,sys,time,pathlib\n"
                          "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\n"
                          f"pathlib.Path({str(pidfile)!r}).write_text(str(child.pid))\n"
                          "time.sleep(30)\n")
        result = coord.bounded_process([sys.executable, str(script)], cwd=self.root,
                                       env={"PATH": os.environ.get("PATH", "")},
                                       log_path=self.root / "timeout.log", wall=0.5, grace=0.2)
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["automatic_resume_or_retry"])
        self.assertTrue(pidfile.is_file())
        status = Path("/proc") / pidfile.read_text() / "stat"
        self.assertTrue(not status.exists() or status.read_text().split()[2] == "Z")


if __name__ == "__main__":
    unittest.main(verbosity=2)
