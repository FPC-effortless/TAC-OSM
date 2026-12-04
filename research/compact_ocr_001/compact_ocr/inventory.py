"""Count every one of the 30 proposed fits; do not fit or score a model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .models import CompactOCR, FAMILIES, choose_config


def build_inventory():
    torch.set_num_threads(1)
    configs, counts = [], []
    for budget in (1_500_000, 8_000_000):
        for family in FAMILIES:
            for seed in (6101, 6102, 6103):
                config = choose_config(family, budget, seed)
                model = CompactOCR(config)
                count = model.count_receipt()
                count["seed"] = seed
                count["run_id"] = f"{family}-{budget}-s{seed}"
                configs.append({"run_id": count["run_id"], **config.to_dict()})
                counts.append(count)
                del model
    parity = []
    for budget in (1_500_000, 8_000_000):
        values = [r["deployed_recognizer_parameters"] for r in counts if r["target_parameters"] == budget]
        active = [r["structurally_active_parameters"] for r in counts if r["target_parameters"] == budget]
        gap = (max(values) - min(values)) / min(values)
        if gap > 0.01:
            raise AssertionError(f"Matched-budget gap exceeds1%: {gap}")
        parity.append({"target": budget, "minimum": min(values), "maximum": max(values),
                       "relative_max_min_gap": gap, "within_one_percent": True,
                       "structurally_active_minimum": min(active), "structurally_active_maximum": max(active),
                       "structurally_active_relative_max_min_gap": (max(active)-min(active))/min(active)})
    return {
        "schema": "compact-ocr-count-only.v1", "study_id": "COMPACT-OCR-001",
        "status": "ENGINEERING_ONLY_UNTRAINED", "new_fits": 0,
        "new_scientific_inference_runs": 0, "proposed_fits": 30,
        "counted_instantiations": len(counts), "torch_version": torch.__version__,
        "counts": counts, "budget_parity": parity, "configs": configs,
        "scope": "Crop recognizer only; detector/layout/parser absent",
        "scaling": "D128 and2blocks fixed; budget changes active FF widths only",
        "qualification": "Count parity is not training authorization, FLOP parity, or a quality result",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = build_inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "proposed_fits": receipt["proposed_fits"], "new_fits": 0,
                      "budget_parity": receipt["budget_parity"]}, indent=2))


if __name__ == "__main__":
    main()
