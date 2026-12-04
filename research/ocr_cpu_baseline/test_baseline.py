"""Constructed fixtures only: no OCR engine, real image or model is evaluated."""
import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import baseline
import ci_preflight


def fixture_row(**changes):
    text = "A  é"
    digest = "a" * 64
    row = {"split": "validation", "sample_id": "fixture", "document_id": "fixture_doc",
           "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "image_sha256": digest, "image_path": "crops/" + digest + ".png"}
    row.update(changes)
    return row


def read_fixtures(rows):
    data = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
    return baseline.read_validation_bytes(data, hashlib.sha256(data).hexdigest())


class MetricFixtures(unittest.TestCase):
    def test_known_edit_distance(self):
        self.assertEqual(baseline.edit_distance("kitten", "sitting"), 3)
        self.assertEqual(baseline.edit_distance("", "abc"), 3)
        self.assertEqual(baseline.edit_distance("😀", ""), 1)

    def test_no_hidden_normalization(self):
        scores = [baseline.score_pair("A  B", "A B"),
                  baseline.score_pair("é", "e\u0301"),
                  baseline.score_pair("a", "A")]
        self.assertEqual([row["character_edits"] for row in scores], [1, 2, 1])
        self.assertEqual(scores[0]["word_edits"], 0)
        self.assertEqual(baseline.aggregate(scores)["exact_region_accuracy"], 0)

    def test_corpus_weighting_not_mean_sample_cer(self):
        metrics = baseline.aggregate([baseline.score_pair("a", ""),
                                      baseline.score_pair("123456789", "123456789")])
        self.assertEqual(metrics["character_error_rate"], .1)
        self.assertEqual(metrics["exact_region_accuracy"], .5)

    def test_failure_keeps_denominator(self):
        metrics = baseline.aggregate([baseline.score_pair("a b", "")])
        self.assertEqual(metrics["character_error_rate"], 1)
        self.assertEqual(metrics["word_error_rate"], 1)

    def test_empty_word_denominator_matches_historical_guard(self):
        self.assertEqual(baseline.aggregate([baseline.score_pair(" ", "x")])["word_error_rate"], 1)

    def test_document_resampling_preserves_cluster_members(self):
        rows = [{"document_id": "d1", "score": baseline.score_pair("abcd", "abcd")},
                {"document_id": "d1", "score": baseline.score_pair("ef", "ef")}]
        result = baseline.document_bootstrap(rows, repetitions=10)
        self.assertEqual(result["intervals"]["character_error_rate"], [0, 0])
        self.assertEqual(result["intervals"]["exact_region_accuracy"], [1, 1])


class SourceBoundaryFixtures(unittest.TestCase):
    def test_valid_fixture(self):
        self.assertEqual(len(read_fixtures([fixture_row()])), 1)

    def test_sealed_test_and_train_rejected(self):
        for split in ("train", "test", "dev", "Validation"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                read_fixtures([fixture_row(split=split)])

    def test_duplicate_identity_rejected(self):
        with self.assertRaises(ValueError):
            read_fixtures([fixture_row(), fixture_row()])

    def test_source_or_target_mutation_rejected(self):
        with self.assertRaises(ValueError):
            read_fixtures([fixture_row(text="changed")])
        with self.assertRaises(ValueError):
            baseline.read_validation_bytes(b"[]", "0" * 64)

    def test_paths_cannot_escape(self):
        for path in ("../test.png", "/tmp/test.png", "crops/../test.png"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                read_fixtures([fixture_row(image_path=path)])

    def test_protocol_rejects_tuning_or_split_changes(self):
        source = Path(__file__).with_name("PROTOCOL.json")
        protocol = json.loads(source.read_text())
        baseline.validate_protocol(protocol)
        for key, value in (("split", "test"), ("psm", 6), ("threads", 8),
                           ("preprocessing", "upscale 2x"), ("target_normalization", "lowercase"),
                           ("confidence_interval", {"replicates": 20, "seed": 1})):
            changed = dict(protocol, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                baseline.validate_protocol(changed)


class ProcessFixtures(unittest.TestCase):
    def test_fast_child_without_rss_observer_still_has_failure_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            out, err = Path(folder) / "out", Path(folder) / "err"
            with mock.patch.object(baseline.psutil, "Process",
                                   side_effect=baseline.psutil.NoSuchProcess(123)):
                result = baseline.invoke([sys.executable, "-c", "raise SystemExit(4)"],
                                         out, err, 2, dict(os.environ))
            self.assertEqual(result["returncode"], 4)
            self.assertIsNone(result["sampled_child_peak_rss_bytes"])
            self.assertEqual(result["rss_samples"], 0)

    def test_cli_adapter_removes_one_lf_only(self):
        self.assertEqual(baseline.adapt_stdout(b" A  \n"), " A  ")
        self.assertEqual(baseline.adapt_stdout(b"A\n\n"), "A\n")
        self.assertEqual(baseline.adapt_stdout(b"A\r\n"), "A\r")
        self.assertEqual(baseline.adapt_stdout(b"A\f"), "A\f")
        with self.assertRaises(UnicodeDecodeError):
            baseline.adapt_stdout(b"\xff")

    def test_subprocess_bytes_failure_and_timeout_are_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            out, err = Path(folder) / "out", Path(folder) / "err"
            command = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'A  \\n'); sys.stderr.write('fixture'); sys.exit(3)"]
            result = baseline.invoke(command, out, err, 2, dict(os.environ))
            self.assertEqual(result["returncode"], 3)
            self.assertFalse(result["timeout"])
            self.assertGreater(result["command_wall_seconds"], 0)
            self.assertEqual(out.read_bytes(), b"A  \n")
            self.assertEqual(err.read_text(), "fixture")
            result = baseline.invoke([sys.executable, "-c", "import time; time.sleep(10)"],
                                     out, err, .03, dict(os.environ))
            self.assertTrue(result["timeout"])
            self.assertNotEqual(result["returncode"], 0)


class PlannerFixtures(unittest.TestCase):
    def test_exit_zero_planner_can_still_block_evaluation(self):
        decision = {"schema": "tac-osm.compute-decision.v1", "kind": "evaluation",
                    "backend": "github_actions", "approved_to_train": False,
                    "approved_to_open_test": False, "automatic_submissions": False,
                    "state": "BLOCKED_EVIDENCE_OR_DESIGN",
                    "blockers": ["independent signed prefit reward/source/ACL evidence required at execution"]}
        self.assertFalse(ci_preflight.check_decision(decision))
        decision.update(state="AWAITING_OPERATOR_APPROVAL", blockers=[])
        self.assertTrue(ci_preflight.check_decision(decision))
        decision.update(kind="no_fit", state="READY_NO_FIT")
        with self.assertRaises(ValueError):
            ci_preflight.check_decision(decision)


class CommandLineBoundaryFixture(unittest.TestCase):
    def test_standalone_run_rejects_before_data_or_executable_access(self):
        stderr = io.StringIO()
        argv = ["baseline.py", "run", "--protocol", "/must-not-read/protocol.json",
                "--data", "/must-not-read/data", "--output", "/must-not-create/output",
                "--tesseract", "/must-not-execute/tesseract"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(stderr), \
             mock.patch.object(baseline.Path, "read_bytes", side_effect=AssertionError("unexpected data read")) as read_bytes, \
             mock.patch.object(baseline.Path, "read_text", side_effect=AssertionError("unexpected protocol read")) as read_text, \
             mock.patch.object(baseline.subprocess, "run", side_effect=AssertionError("unexpected executable")) as run, \
             mock.patch.object(baseline.subprocess, "Popen", side_effect=AssertionError("unexpected process")) as popen, \
             mock.patch.object(baseline, "run_evaluation", side_effect=AssertionError("unexpected backend")) as backend:
            with self.assertRaises(SystemExit) as raised:
                baseline.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Standalone OCR evaluation is disabled", stderr.getvalue())
        for trap in (read_bytes, read_text, run, popen, backend):
            trap.assert_not_called()


class PipelineFixture(unittest.TestCase):
    def test_launch_or_io_exception_leaves_incomplete_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            def fail(*unused):
                output.mkdir()
                (output / "summary.json").write_text('{"fixture_only": true}')
                raise OSError("fixture artifact or launch error")
            with mock.patch.object(baseline, "_run_evaluation", side_effect=fail):
                with self.assertRaises(OSError):
                    baseline.run_evaluation("unused", "unused", output, "unused", "unused")
            marker = json.loads((output / "incomplete.json").read_text())
            self.assertEqual(marker["status"], "INCOMPLETE_EXCEPTION")
            self.assertTrue(marker["primary_metrics_withheld"])
            self.assertFalse((output / "summary.json").exists())
            self.assertTrue((output / "summary.incomplete.json").exists())

    def test_existing_attempt_is_never_modified_on_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            original = b'{"prior_attempt": true}'
            (output / "summary.json").write_bytes(original)
            with self.assertRaises(FileExistsError):
                baseline.run_evaluation("unused", "unused", output, "unused", "unused")
            self.assertEqual((output / "summary.json").read_bytes(), original)
            self.assertFalse((output / "incomplete.json").exists())

    def test_full_fixture_artifacts_keep_failed_rows_and_raw_bytes(self):
        # A trivial byte-emitting process replaces OCR. No model or real image is used.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            (data / "crops").mkdir(parents=True)
            rows = []
            for index, (pixels, target) in enumerate(((b"one", "A"), (b"two", "B"))):
                digest = hashlib.sha256(pixels).hexdigest()
                row = fixture_row(sample_id=str(index), document_id=str(index), text=target,
                                  text_sha256=hashlib.sha256(target.encode()).hexdigest(),
                                  image_sha256=digest, image_path="crops/" + digest + ".png")
                (data / row["image_path"]).write_bytes(pixels)
                rows.append(row)
            raw_manifest = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
            (data / baseline.MANIFEST_NAME).write_bytes(raw_manifest)
            digest = hashlib.sha256(raw_manifest).hexdigest()
            engine = root / "fixture_process"
            engine.write_text(f"#!{sys.executable}\nimport pathlib,sys\n"
                              "if '--version' in sys.argv: print('tesseract 5.5.0')\n"
                              "elif pathlib.Path(sys.argv[1]).read_bytes() == b'one': sys.stdout.buffer.write(b'A\\n')\n"
                              "else: sys.stderr.write('fixture failure'); sys.exit(2)\n")
            engine.chmod(0o700)
            weights = root / "weights"
            weights.mkdir()
            (weights / "eng.traineddata").write_bytes(b"not a model; fixture only")
            protocol = json.loads(Path(__file__).with_name("PROTOCOL.json").read_text())
            protocol["eng_traineddata_sha256"] = baseline.sha256_file(weights / "eng.traineddata")
            protocol_file = root / "fixture_protocol.json"
            protocol_file.write_text(json.dumps(protocol))
            original_reader = baseline.read_validation_bytes
            with mock.patch.object(baseline, "validate_protocol"), \
                 mock.patch.object(baseline, "MANIFEST_SHA256", digest), \
                 mock.patch.object(baseline, "EXPECTED_COUNTS", baseline.manifest_counts(rows)), \
                 mock.patch.object(baseline, "read_validation_bytes",
                                   side_effect=lambda raw: original_reader(raw, digest)):
                result = baseline.run_evaluation(protocol_file, data, root / "output", engine, weights)
            self.assertEqual(result["metrics"]["regions"], 2)
            self.assertEqual(result["metrics"]["character_error_rate"], .5)
            self.assertEqual(result["metrics"]["exact_region_accuracy"], .5)
            self.assertEqual(result["failures_counted_as_empty_predictions"], 1)
            self.assertEqual((root / "output" / "raw" / "0000.txt").read_bytes(), b"A\n")
            outputs = [json.loads(x) for x in (root / "output" / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([x["status"] for x in outputs], ["ok", "process_error"])
            self.assertEqual(outputs[1]["prediction"], "")
            receipt = json.loads((root / "output" / "run_receipt.json").read_text())
            self.assertEqual(receipt["summary_sha256"], baseline.sha256_file(root / "output" / "summary.json"))


if __name__ == "__main__":
    unittest.main()
