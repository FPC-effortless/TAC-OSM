"""Freeze honest draft contracts from observed counts; never invent missing evidence."""
from pathlib import Path
import json

from compact_ocr.data import EXPECTED
from compact_ocr.training import WORKER_CONTRACT, canonical_digest, order_digest, source_digest


def prepare(train_manifest, package):
    package = Path(package)
    rows = [json.loads(line) for line in Path(train_manifest).read_text().splitlines()]
    counts = json.loads((package / "evidence/PARAMETER_COUNTS.json").read_text())
    data = json.loads((package / "evidence/DATA_MANIFEST_AUDIT.json").read_text())
    orders = {seed: order_digest(rows, seed) for seed in (6101, 6102, 6103)}
    contract = {"schema": "compact-ocr-worker-contract.v1", "contract": WORKER_CONTRACT,
                "contract_sha256": canonical_digest(WORKER_CONTRACT), "worker_source_sha256": source_digest(),
                "training_sample_order_sha256_by_seed": orders,
                "new_fits": 0, "status": "DRAFT_NOT_APPROVED_FOR_EXECUTION"}
    (package / "protocol/WORKER_CONTRACT.json").write_text(json.dumps(contract, indent=2) + "\n")
    for budget in (1_500_000, 8_000_000):
        arms = []
        for count in counts["counts"]:
            if count["target_parameters"] != budget:
                continue
            arm = {
                "run_id": count["run_id"], "architecture": count["family"], "seed": count["seed"],
                "ff": count["ff"], "trainable_parameters": count["trainable_parameters"],
                "deployed_parameters": count["deployed_recognizer_parameters"],
                "structurally_active_parameters": count["structurally_active_parameters"],
                "nontrainable_state_bytes": None,
                "dataset_sha256": data["source_archive_sha256"],
                "train_split_sha256": EXPECTED["train"], "dev_split_sha256": EXPECTED["validation"],
                "test_split_sha256": None, "training_sample_order_sha256": orders[count["seed"]],
                "feature_contract_sha256": canonical_digest(WORKER_CONTRACT["preprocess"]),
                "target_contract_sha256": canonical_digest(WORKER_CONTRACT["targets"]),
                "optimizer_schedule_sha256": canonical_digest({k: WORKER_CONTRACT[k] for k in ("optimizer", "schedule")}),
                "tuning_policy_sha256": canonical_digest({"tuning_trials": 0, "no_posthoc_arm_specific_search": True}),
                "selection_policy_sha256": canonical_digest(WORKER_CONTRACT["selection"]),
                "evaluation_contract_sha256": None,
                "hardware_profile": "Proposed Kaggle two NVIDIA T4 devices; not observed for this study",
                "budget": {"steps": 2610, "examples_seen": 167025, "tokens_seen": 1513200,
                           "batch_size": 64, "history_events": 1, "planned_training_flops": None,
                           "max_training_flops": None, "prefit_profile_training_flops": None,
                           "tuning_trials": 0, "tuning_flops": 0,
                           "prefit_profile_method": "OPEN: complete source-operation/FLOP accounting required"},
            }
            arms.append(arm)
        manifest = {
            "schema_version": "tac-osm.parity.v1", "study_id": f"COMPACT-OCR-001-{budget}",
            "study_type": "architecture_comparison", "execution_status": "DRAFT_BLOCKED",
            "registered_before_first_fit": False,
            "model_scale_policy": "declared-target-v2",
            "parameter_scale": {"target_trainable_parameters": budget, "target_deployed_parameters": budget,
                                "relative_tolerance": 0.05, "registered_before_first_fit": False,
                                "rationale": "Proposed total crop-recognizer scale, excluding unavailable detector and page parser"},
            "real_world_source": {"name": "CORD-v2 starter crop archive, source revision7f0115a4b758a71d6473b8d085751692da2fef98",
                                  "license": "CC-BY-4.0, supplied publisher annotations",
                                  "observed_real_outcomes": True, "sha256": data["source_archive_sha256"]},
            "literature_gap": {"unresolved_TAConly_question": "Whether historical HH/U visual derivatives improve the error/CPU-cost tradeoff versus causal GRU, attention and CNN controls on identical crops",
                               "what_is_not_being_rediscovered": "CTC, convolutional OCR and recurrent/attention text recognition are established; no novelty claim is made for these components",
                               "established_work": [
                                   {"paper": "Connectionist Temporal Classification (Graves et al.,2006)",
                                    "established_result": "Differentiable sequence labeling sums alignment paths without character-level alignment labels",
                                    "url": "https://www.cs.toronto.edu/~graves/icml_2006.pdf"},
                                   {"paper": "An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition (Shi et al.,2015)",
                                    "established_result": "Convolutional image features and recurrent sequence modeling with transcription provide a standard OCR control",
                                    "url": "https://arxiv.org/abs/1507.05717"}]},
            "worker_source_sha256": contract["worker_source_sha256"],
            "worker_contract_sha256": contract["contract_sha256"],
            "runtime_versions": None, "per_run_wall_seconds": None,
            "gpu_shards": {str(gpu): [a["run_id"] for i, a in enumerate(arms) if i % 2 == gpu] for gpu in (0, 1)},
            "arms": arms,
            "open_requirements": [
                "Review/freeze the preregistration and actual GPU runtime, resource ceilings and phone proposal",
                "Obtain independent signed source/reward/access evidence and protected evaluator approval",
                "Complete Lean4-to-source math bridge; executable synthetic checks alone do not close it",
                "Measure complete prefit FLOPs and meet owner compute-parity rule; do not insert guessed equal values",
                "Register independent evaluation identities without opening protected TEST",
                "Bind approved launcher to reviewed source commit; canonical attestation does not itself bind all worker bytes",
                "Verify deterministic CPU-CTC/GPU-autograd bridge and all remaining CUDA operations in a permitted T4 fixture",
                "Review the FF-dominated8M scaling design before any larger-arm fitting",
            ],
            "new_fits": 0,
        }
        folder = package / "protocol" / str(budget)
        folder.mkdir(exist_ok=True)
        (folder / "FAIR_COMPARISON.DRAFT.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--package", default=str(Path(__file__).parent))
    args = parser.parse_args()
    prepare(args.train_manifest, args.package)
