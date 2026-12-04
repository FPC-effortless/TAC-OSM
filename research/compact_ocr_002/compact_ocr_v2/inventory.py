"""Select substantive architectures, then count actual graphs; no fits.

Publisher-alphabet configurations keep their entire pretrained classifier.
Byte models use moderate FF expansions (2..4) and real width/depth scaling.
Only byte FF widths are rounded to a multiple of eight within that range to
reduce whole-model parameter spread. No unused tensors or padding are added.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .models import RecognizerConfig, TARGETS, FAMILIES, structural_count

SEEDS = (6201, 6202, 6203)


def candidate_configs(seed=6201):
    full = {
        "tiny": {
            "cog": (32, 2, 96, 8, 8, 4),
            "cog_unified": (32, 2, 96, 8, 8, 4),
            "tac": (48, 1, 96, 4, 6, 2),
            "bigru": (48, 1, 144, 8, 8, 4),
            "attention": (48, 1, 192, 8, 8, 4),
            "conv": (32, 4, 96, 8, 8, 4),
        },
        "small": {
            "cog": (96, 2, 288, 24, 16, 4),
            "cog_unified": (96, 2, 288, 24, 16, 4),
            "tac": (64, 3, 128, 16, 16, 4),
            "bigru": (96, 3, 192, 24, 16, 4),
            "attention": (96, 3, 288, 24, 16, 4),
            "conv": (128, 3, 256, 24, 16, 4),
        },
    }
    byte = {
        "tiny": {
            "cog": (128, 3, 16, 8), "cog_unified": (128, 3, 16, 8),
            "tac": (96, 4, 12, 12), "bigru": (128, 3, 16, 8),
            "attention": (128, 3, 16, 8), "conv": (160, 3, 24, 8),
        },
        "small": {
            "cog": (192, 6, 32, 16), "cog_unified": (192, 6, 32, 16),
            "tac": (192, 4, 24, 24), "bigru": (256, 3, 32, 16),
            "attention": (256, 4, 32, 16), "conv": (256, 5, 32, 16),
        },
    }
    result = []
    for size, families in full.items():
        for family, (d, l, ff, k, v, heads) in families.items():
            result.append(RecognizerConfig(size, family, "publisher_alphabet", d, l, ff, k, v,
                                           seed=seed, heads=heads))
    for size, families in byte.items():
        for family, (d, l, k, v) in families.items():
            base = RecognizerConfig(size, family, "byte_ctc", d, l, 2*d, k, v,
                                    seed=seed, side_dim=max(8, d // 16))
            choices = [replace(base, ff_width=ff) for ff in range(2*d, 4*d+1, 8)]
            chosen = min(choices, key=lambda c: abs(structural_count(c)-TARGETS[size]))
            result.append(chosen)
    for track in ("publisher_alphabet", "byte_ctc"):
        for size in TARGETS:
            counts = [structural_count(c) for c in result if c.track == track and c.size == size]
            if (max(counts)-min(counts))/min(counts) > .01:
                raise ValueError(f"Whole-model spread exceeds1%: {track}/{size}/{counts}")
            if max(abs(n/TARGETS[size]-1) for n in counts) > .05:
                raise ValueError("A model exceeds the declared target band")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--assets", type=Path)
    args=p.parse_args()
    configs=candidate_configs()
    if args.assets:
        from .models import CompactOCRv2
        rows=[]
        for config in configs:
            model=CompactOCRv2(config,args.assets)
            row=model.count_receipt()
            if row["deployed_recognizer_parameters"] != structural_count(config):
                raise AssertionError("Actual frontend/full graph differs from structural inventory")
            rows.append(row)
            del model
        status="ALL24_COMPLETE_PRETRAINED_FRONTENDS_INSTANTIATED_NEW_NECKS_UNTRAINED"
    else:
        rows=[{"config":c.to_dict(),"deployed_recognizer_parameters":structural_count(c)} for c in configs]
        status="ACTUAL_NECKS_COUNTED_FIXED_COMPONENTS_FROM_VERIFIED_CHECKPOINT_INVENTORY"
    spread={}
    for track in ("publisher_alphabet","byte_ctc"):
        for size in TARGETS:
            counts=[r["deployed_recognizer_parameters"] for r in rows
                    if r["config"]["track"]==track and r["config"]["size"]==size]
            spread[f"{track}/{size}"]={"minimum":min(counts),"maximum":max(counts),
                                      "spread_fraction":(max(counts)-min(counts))/min(counts)}
    payload={"study":"COMPACT-OCR-002","status":status,"new_optimizer_steps":0,
             "ocr_quality_evaluations":0,"rows":rows,"whole_model_spread":spread,
             "primary_proposed_study":{"track":"byte_ctc","fits":36,
                "seeds":list(SEEDS),"families":list(FAMILIES),"sizes":list(TARGETS),
                "status":"NOT_EXECUTED_NOT_QUALIFIED"},
             "publisher_alphabet_study":"Separate candidate family; needs multilingual held-out evidence before a retention claim. Not added to the36-fit pilot."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({"status":status,"models":len(rows),"whole_model_spread":spread}))


if __name__=="__main__": main()
