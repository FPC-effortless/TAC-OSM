"""Execute the pinned owner's probes on actual synthetic OCR/neck inputs."""
from __future__ import annotations

from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path

import torch

from compact_ocr_v2.inventory import candidate_configs
from compact_ocr_v2.models import CompactOCRv2, RecognitionNeck, NATIVE_HIDDEN, NATIVE_CLASSES
import compact_ocr_v2.diagnostics.probe_adapter as integration


def assert_raises(call):
    try:
        call()
    except (ValueError, KeyError):
        return
    raise AssertionError("The invalid owner/state operation was not rejected")


def check_report(report, input_name):
    owner = report["source_owned_report"]
    assert report["status"] == "INCONCLUSIVE", report["status"]
    assert owner["memory"]["coverage"] == "stateless_model"
    assert owner["memory"]["state_components"] == []
    assert owner["memory"]["query_does_not_write_state"] is True
    assert owner["memory"]["candidate_permutation"]["status"].startswith("INCONCLUSIVE")
    assert report["source_owned_entity_isolation"]["status"] == "PASS", report["source_owned_entity_isolation"]
    heads = owner["dependencies"]["heads"]
    for head in ("actual.neck_features", "actual.ctc_log_probs"):
        assert heads[head][input_name]["connected"] and heads[head][input_name]["finite"]
    classifier = heads["classifier_replay.ctc_log_probs"]["neck_feature_leaf"]
    assert classifier["connected"] and classifier["finite"]
    if input_name == "images":
        feature = heads["neck_replay.ctc_log_probs"]["frontend_feature_leaf"]
        assert feature["connected"] and feature["finite"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Directory of locally verified model/config assets")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for this invocation's JSON evidence")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parent
    output = args.output_dir
    output.mkdir(exist_ok=True)
    configurations = candidate_configs()
    rows = []

    # Actual RecognitionNeck classes from all six families, with the complete
    # native tiny-alphabet classifier dimensions. This fixture has no frontend.
    configs = [c for c in configurations if c.size == "tiny" and c.track == "publisher_alphabet"]
    for index, config in enumerate(configs):
        torch.manual_seed(10001 + index)
        model = integration.NeckProbeFixture(RecognitionNeck(config), torch.nn.Linear(
            NATIVE_HIDDEN[config.size], NATIVE_CLASSES[config.size])).eval()
        sample = integration.neck_sample(torch.randn(3, 9, 160), torch.tensor([9, 9, 5]),
                                         ("neck-a", "neck-b", "neck-c"))
        adapter = integration.make_ocr_probe_adapter("neck_fixture")
        assert isinstance(adapter, integration.load_probe_contract().ResearchProbeAdapter)
        state = adapter.start(model, sample)
        assert_raises(lambda: adapter.forecast(model, state, replace(sample, owners=sample.owners[::-1])))
        assert_raises(lambda: adapter.validate(model, replace(sample, owners=("same",) * 3)))
        assert_raises(lambda: adapter.patch_state(state, "invented_native_TAC_memory", torch.zeros(1)))
        report = integration.run_ocr_probes(model, sample, isolation_tolerance=1e-5)
        check_report(report, "input_features")
        name = f"neck_tiny_publisher_{config.family}"
        (output / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        rows.append({"name": name, "fixture_assertions": "PASS", "evidence_status": report["status"],
                     "isolation_max_error": report["source_owned_entity_isolation"]["max_absolute_difference"],
                     "scope": report["scope"]})
        print(name, "PASS", flush=True)
        del model, report

    # Use actual complete CompactOCRv2 + actual local verified pretrained vision.
    # A tiny full-alphabet arm and small byte arm cover all families and widths;
    # samples are normalized random pixels, with no text or task scoring.
    configs = [c for c in configurations if (c.size == "tiny" and c.track == "publisher_alphabet")
               or (c.size == "small" and c.track == "byte_ctc")]
    for index, config in enumerate(configs):
        model = CompactOCRv2(config, args.assets).eval()
        generator = torch.Generator().manual_seed(11001 + index)
        images = torch.rand((3, 3, 48, 41), generator=generator) * 2 - 1
        widths = torch.tensor([41, 41, 23])
        sample = integration.image_sample_from_forward(model, images, widths, ("image-a", "image-b", "image-c"))
        adapter = integration.make_ocr_probe_adapter("images")
        single = adapter.batch_item(sample, 2)
        assert single.time_capacity == sample.time_capacity
        assert single.images.shape[-1] == images.shape[-1]
        report = integration.run_ocr_probes(model, sample, isolation_tolerance=1e-4)
        check_report(report, "images")
        name = f"image_{config.size}_{config.track}_{config.family}"
        (output / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        rows.append({"name": name, "fixture_assertions": "PASS", "evidence_status": report["status"],
                     "isolation_max_error": report["source_owned_entity_isolation"]["max_absolute_difference"],
                     "scope": report["scope"], "observed_time_capacity": sample.time_capacity,
                     "actual_ctc_gradient_to_images": report["source_owned_report"]["dependencies"]["heads"]["actual.ctc_log_probs"]["images"]})
        print(name, "PASS", flush=True)
        del model, report

    original = integration.PROBE_SOURCE_ROOT
    try:
        integration.PROBE_SOURCE_ROOT = original / "missing_required_source"
        absent = integration.run_ocr_probes(None, None)
        assert absent["status"] == "INCONCLUSIVE_MISSING_SOURCE"
    finally:
        integration.PROBE_SOURCE_ROOT = original
    result = {"status": "PASS", "scope": "source-owned adapter integration fixtures only",
              "research_evidence_status": "INCONCLUSIVE", "full_source_or_formal_closure_claimed": False,
              "new_optimizer_steps": 0, "ocr_quality_scores": 0, "device": "cpu",
              "torch": torch.__version__, "threads": torch.get_num_threads(),
              "rows": rows, "missing_source_fails_inconclusive": True,
              "owner_mismatch_duplicate_owner_and_fake_memory_rejected": True,
              "source_contract_commit": integration.PROBE_SOURCE_COMMIT,
              "source_contract_files": integration.PROBE_SOURCE_HASHES,
              "artifact_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                  for name in ("probe_adapter.py", "check_probe_adapter.py")}}
    (args.output_dir / "probe_adapter_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "fixtures": len(rows),
                      "max_image_isolation_error": max(r["isolation_max_error"] for r in rows if r["scope"] == "full_image_recognizer"),
                      "receipt": str(args.output_dir / "probe_adapter_checks.json")}), flush=True)


if __name__ == "__main__":
    main()
