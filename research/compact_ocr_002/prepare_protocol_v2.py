"""Build COMPACT-OCR-002 draft registrations from real count/data identities.

No fitting, prediction, signed evidence, TEST access, GPU allocation or approval
is performed. Observed source/asset/count pins are recorded; unknown mathematical,
source-authority, whole-compute and runtime ceilings remain explicitly open.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from compact_ocr_v2.data import ARCHIVE_SHA256, MANIFEST_HASHES
from compact_ocr_v2.models import RecognizerConfig, FAMILIES, TARGETS, structural_count

try:
    from compact_ocr_v2.training_v2 import (
        EPOCHS, BATCH_SIZE, SEEDS, MATH_RECEIPTS, WORKER_CONTRACT,
        canonical_digest, file_digest, order_digest, official_asset_pins,
        runtime_versions, source_digest, source_inventory,
    )
except ModuleNotFoundError as error:
    if error.name != "compact_ocr_v2.training_v2":
        raise
    # Engineering workspace placement before the parent integrates this file.
    from training_v2 import (
        EPOCHS, BATCH_SIZE, SEEDS, MATH_RECEIPTS, WORKER_CONTRACT,
        canonical_digest, file_digest, order_digest, official_asset_pins,
        runtime_versions, source_digest, source_inventory,
    )


def prepare(args):
    train_path = Path(args.train_manifest)
    if file_digest(train_path) != MANIFEST_HASHES["train"]:
        raise ValueError("Expected exact registered TRAIN metadata, not a revised split")
    rows = [json.loads(line) for line in train_path.read_text().splitlines()]
    if (not rows or any(row.get("split") != "train" for row in rows)
            or len({row["sample_id"] for row in rows}) != len(rows)):
        raise ValueError("Unique original TRAIN identities required")
    inventory_path = Path(args.inventory)
    inventory = json.loads(inventory_path.read_text())
    if inventory.get("status") != "ALL24_COMPLETE_PRETRAINED_FRONTENDS_INSTANTIATED_NEW_NECKS_UNTRAINED":
        raise ValueError("Actual complete-model count receipt is required; structural estimate alone is insufficient")
    if inventory.get("new_optimizer_steps") != 0:
        raise ValueError("Expected prefit inventory; do not rewrite prior fitting history")
    track = args.track
    selected = [row for row in inventory["rows"] if row["config"]["track"] == track]
    if len(selected) != 2 * len(FAMILIES):
        raise ValueError("Both sizes and all six families required in actual count receipt")
    by_identity = {(row["config"]["size"], row["config"]["family"]): row for row in selected}
    if len(by_identity) != len(selected):
        raise ValueError("Duplicated actual count identity")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    orders = {seed: order_digest(rows, seed) for seed in SEEDS}
    source_pin = source_digest()
    contract_pin = canonical_digest(WORKER_CONTRACT)
    compiler_rows = []
    manifests = []
    for size in TARGETS:
        assets = official_asset_pins(args.assets, size)
        if track == "byte_ctc":
            tokens_per_pass = sum(len(row["text"].encode("utf-8")) for row in rows)
        else:
            from compact_ocr_v2.data import CTCCodec
            codec = CTCCodec.from_assets(track, size, args.assets)
            tokens_per_pass = sum(len(codec.encode(row["text"])) for row in rows)
        arms = []
        for family in FAMILIES:
            counted = by_identity[(size, family)]
            original = RecognizerConfig(**counted["config"])
            if original.horizontal_pool != 1:
                raise ValueError("New study must preserve feature length with horizontal_pool1")
            if counted["trainable_parameters"] != counted["deployed_recognizer_parameters"]:
                raise ValueError("Current proposed graph trains all deployed learned weights")
            for seed in SEEDS:
                config = replace(original, seed=seed)
                # Meta allocation executes the actual neck constructors without
                # native forward/backward or heavy CPU work during timing. The
                # common frontend/head totals were separately fully instantiated.
                total = structural_count(config)
                if total != counted["deployed_recognizer_parameters"]:
                    raise ValueError("Per-seed exact graph shapes differ from full inventory")
                run_id = f"{family}-{size}-{track}-s{seed}"
                compiler_rows.append({"run_id": run_id, "config": config.to_dict(),
                    "trainable_parameters": counted["trainable_parameters"],
                    "deployed_parameters": total,
                    "count_provenance": "actual_complete_reference_seed_receipt_plus_per_seed_actual_neck_meta_shape_verification",
                    "original_full_instantiation_seed": original.seed})
                arms.append({
                    "run_id": run_id, "architecture": family, "seed": seed, "config": config.to_dict(),
                    "trainable_parameters": counted["trainable_parameters"], "deployed_parameters": total,
                    "nontrainable_state_bytes": counted["buffer_bytes"],
                    "state_definition": "registered_nonparameter_buffers_no_reusable_fullcrop_state_excludes_activation_allocator_working_memory",
                    "dataset_sha256": ARCHIVE_SHA256, "train_split_sha256": MANIFEST_HASHES["train"],
                    "dev_split_sha256": MANIFEST_HASHES["validation"], "test_split_sha256": None,
                    "training_sample_order_sha256": orders[seed],
                    "feature_contract_sha256": canonical_digest(WORKER_CONTRACT["preprocess"]),
                    "target_contract_sha256": canonical_digest(WORKER_CONTRACT["target_tracks"][track]),
                    "optimizer_schedule_sha256": canonical_digest({name: WORKER_CONTRACT[name]
                                                                  for name in ("optimizer", "schedule")}),
                    "tuning_policy_sha256": canonical_digest({"tuning_trials": 0, "posthoc_arm_specific_search": False}),
                    "selection_policy_sha256": canonical_digest(WORKER_CONTRACT["selection"]),
                    "evaluation_contract_sha256": None,
                    "hardware_profile": "PROPOSED_KAGGLE_EXACTLY_TWO_T4_NOT_OBSERVED_OR_ALLOCATED_FOR_THIS_STUDY",
                    "whole_graph_profile_receipt_sha256": None,
                    "whole_graph_profile_receipt_path": None,
                    "budget": {"steps": EPOCHS * math.ceil(len(rows) / BATCH_SIZE),
                        "examples_seen": EPOCHS * len(rows), "tokens_seen": EPOCHS * tokens_per_pass,
                        "batch_size": BATCH_SIZE, "history_events": 1,
                        "planned_training_flops": None, "max_training_flops": None,
                        "prefit_profile_training_flops": None, "tuning_trials": 0, "tuning_flops": 0,
                        "prefit_profile_method": "OPEN_COMPLETE_GRAPH_FORWARD_BACKWARD_OPTIMIZER_ACCOUNTING_NOT_QUALIFIED"},
                })
        counts = [arm["deployed_parameters"] for arm in arms]
        if (max(counts) - min(counts)) / min(counts) > 0.01:
            raise ValueError("Complete deployed cross-arm gap exceeds1%")
        if max(abs(count / TARGETS[size] - 1) for count in counts) > 0.05:
            raise ValueError("Complete model exceeds declared size target band")
        manifest = {
            "schema_version": "tac-osm.parity.v1", "study_id": f"COMPACT-OCR-002-{track}-{size}",
            "study_type": "architecture_comparison", "size": size, "track": track,
            "execution_status": "DRAFT_BLOCKED", "registered_before_first_fit": False,
            "implementation_commit": None, "model_scale_policy": "declared-target-v2",
            "parameter_scale": {"target_trainable_parameters": TARGETS[size],
                "target_deployed_parameters": TARGETS[size], "relative_tolerance": 0.05,
                "registered_before_first_fit": False,
                "rationale": "Complete crop recognizer including all pretrained visual weights, active context and output head; detector/page parser excluded"},
            "real_world_source": {
                "name": "CORD-v2 original starter crops; source revision7f0115a4b758a71d6473b8d085751692da2fef98",
                "sha256": ARCHIVE_SHA256, "license": "CC-BY-4.0 publisher annotation source",
                "observed_real_outcomes": None,
                "source_authority_status": "OPEN_INDEPENDENT_SOURCE_ACCESS_OUTCOME_ATTESTATION_REQUIRED"},
            "literature_gap": {
                "unresolved_TAConly_question": "Whether source-preserving TAC or COG visual context improves matched-size CTC error/cost relative to bidirectional GRU, full attention and convolution on identical original crops",
                "what_is_not_being_rediscovered": "CTC, convolutional image features, recurrent recognition and attention OCR are established; no novelty or superiority follows from this design",
                "established_work": [
                    {"paper": "Connectionist Temporal Classification (Graves et al.,2006)",
                     "established_result": "Alignment-free sequence transcription with a differentiable path-summed loss",
                     "url": "https://www.cs.toronto.edu/~graves/icml_2006.pdf"},
                    {"paper": "An End-to-End Trainable Neural Network for Image-based Sequence Recognition (Shi et al.,2015)",
                     "established_result": "Convolutional visual features and recurrent context with transcription form an established recognizer control",
                     "url": "https://arxiv.org/abs/1507.05717"}]},
            "worker_source_sha256": source_pin, "worker_contract_sha256": contract_pin,
            "official_asset_sha256": assets,
            "source_math_receipts": {name: {"path": None, "sha256": None} for name in MATH_RECEIPTS},
            "runtime_versions": None, "per_run_wall_seconds": None,
            "worker_paths": {"archive": None, "train_manifest": None, "assets_dir": None, "output_root": None},
            "path_policy": "explicit_protected_runtime_paths_to_be_reviewed_before_execution_no_embedded_workspace_paths",
            "gpu_shards": {str(gpu): [arm["run_id"] for i, arm in enumerate(arms) if i % 2 == gpu]
                           for gpu in (0, 1)},
            "arms": arms, "new_fits": 0,
            "open_requirements": [
                "Independent genuine signed original-source/evaluator/protected-access preflight and approved source commit",
                "Whole-recognizer Lean/Python/source forward-backward/mask/precision correspondence and actual owner review",
                "Complete original whole-graph profiled training FLOPs, matched compute and real maximum ceilings",
                "Exact reviewed two-T4 runtime and protected real quota;15epochs/batch64 is a proposal only",
                "Independent evaluation protocol and externally frozen sealed TEST identity; do not open TEST to fill a form",
                "Existing qualified launcher public-key/deterministic-CUBLAS handoff patch and real two-shard execution integration",
                "Actual GPU deterministic-loss/backward and memory feasibility evidence; CPU fixtures do not establish it",
                "All runtime paths and wall ceiling remain null until concretely reviewed"],
        }
        folder = output / track / size
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "FAIR_COMPARISON.DRAFT.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifests.append({"study_id": manifest["study_id"], "path": f"{track}/{size}/FAIR_COMPARISON.DRAFT.json",
                          "arms": len(arms), "minimum_parameters": min(counts), "maximum_parameters": max(counts),
                          "deployed_spread_fraction": (max(counts) - min(counts)) / min(counts)})
    summary = {"study": "COMPACT-OCR-002", "track": track, "proposed_fits": len(compiler_rows),
        "status": "DRAFT_BLOCKED_NOT_LAUNCH_READY", "manifests": manifests,
        "actual_count_inventory_sha256": file_digest(inventory_path),
        "train_metadata_sha256": MANIFEST_HASHES["train"], "train_rows": len(rows),
        "training_sample_order_sha256_by_seed": orders,
        "worker_contract": WORKER_CONTRACT, "worker_contract_sha256": contract_pin,
        "worker_source_sha256": source_pin, "worker_source_inventory": source_inventory(),
        "local_engineering_runtime_versions_not_approved_gpu_runtime": runtime_versions(),
        "count_compiler_rows": compiler_rows,
        "new_optimizer_steps": 0, "new_fits": 0, "new_evaluations": 0,
        "source_math_compute_signatures_and_resource_approval_created": False}
    (output / "DRAFT_INDEX.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "WORKER_CONTRACT.json").write_text(json.dumps({
        "contract": WORKER_CONTRACT, "contract_sha256": contract_pin,
        "worker_source_sha256": source_pin, "status": "DRAFT_NOT_APPROVED_FOR_EXECUTION",
        "new_fits": 0}, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "proposed_fits": len(compiler_rows),
                      "studies": manifests, "new_fits": 0}, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "protocol")
    parser.add_argument("--track", choices=("byte_ctc", "publisher_alphabet"), default="byte_ctc")
    return prepare(parser.parse_args(argv))


if __name__ == "__main__":
    main()
