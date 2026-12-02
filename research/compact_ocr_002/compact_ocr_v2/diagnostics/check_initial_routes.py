"""Record initial routes at the same random-pixel seed as integrated checks."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from compact_ocr_v2.inventory import candidate_configs
from compact_ocr_v2.models import CompactOCRv2
from compact_ocr_v2.diagnostics.routing_probe import initial_cog_routing_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Directory of locally verified model/config assets")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for this invocation's JSON evidence")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    for config in candidate_configs():
        if config.family not in ("cog", "cog_unified"):
            continue
        model = CompactOCRv2(config, args.assets).eval()
        raw = torch.rand(2, 3, 48, 103, generator=torch.Generator().manual_seed(9350)) * 2 - 1
        widths = torch.tensor([65, 93])
        # Invalid pixels are finite zeros here; the frontend slices them away.
        for index, width in enumerate(widths.tolist()):
            raw[index, :, :, width:] = 0
        report = initial_cog_routing_probe(model, raw, widths)
        row = {"config": config.to_dict(), "report": report}
        rows.append(row)
        print(config.size, config.track, config.family,
              "roles", {k: v["counts"]["roles"] for k, v in report["directions"].items()},
              "zero_gradient_tensors", len(report["zero_gradient_tensors"]), flush=True)
        del model
    folder = Path(__file__).resolve().parent
    result = {"status": "MEASURED", "scope": "initialization diagnostics on normalized random pixels; no text accuracy",
              "input_seed": 9350, "widths": [65, 93], "new_optimizer_steps": 0,
              "model_graph_changed": False, "rows": rows,
              "artifact_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                  for name in ("routing_probe.py", "check_initial_routes.py")}}
    path = args.output_dir / "initial_routing_checks.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path, flush=True)


if __name__ == "__main__":
    main()
