# Source-owned OCR diagnostics

`probe_adapter.py` maps the actual full-crop recognizer to the unchanged
`ResearchProbeAdapter` contract from TAC-OSM commit
`5f288776f87be1423ec607f5077b96400654ffdc`. Its three required source files are
included under `upstream/tac_osm_probe_5f288776/` and verified by SHA-256 before
loading. No arbitrary adapter is loaded from JSON or a checkpoint.

The adapter observes actual images, integer widths, frontend/neck features, and
CTC log probabilities. Crop owners are explicit. Output capacity is read from a
real forward and retained when isolating one crop; only sequence outputs are
padded for comparison. The public full-crop API has no persistent state. Native
TAC memories, candidate actions, and gradients of integer widths are not invented.
Unsupported diagnostics and incomplete source/formal evidence stay INCONCLUSIVE.

## Run from the project root

Use the project's prepared Python environment and locally verified model/config
assets. Choose a new output directory to preserve previously executed evidence.

```bash
PYTHONPATH=. python -m compact_ocr_v2.diagnostics.check_probe_adapter \
  --assets /path/to/assets --output-dir evidence/probes-rerun

PYTHONPATH=. python -m compact_ocr_v2.diagnostics.check_initial_routes \
  --assets /path/to/assets --output-dir evidence/routes-rerun
```

These run synthetic no-fit engineering checks. They do not optimize parameters
or calculate OCR accuracy. Avoid running them concurrently with CPU timings.

The adapter checker covers six actual neck fixtures and twelve complete image
paths across all six families. It preserves the source-owned report and invokes
source-owned entity isolation separately with explicit tolerance: `1e-5` for
necks and `1e-4` for complete images. `routing_probe.py` measures COG role
occupancy, entropy, and selected initial parameter gradients on actual image
features, using a cloned model's existing train-mode graph.

## Evidence and packaging status

Executed receipts and 18 detailed reports are in `evidence/probes/`;
`evidence/initial_routing_checks.json` records the eight COG initialization
cases. They were executed with the original harness before packaging. The
packaged harness changes only imports, asset paths, and output-directory
arguments and was subsequently rerun successfully on all 18 adapter fixtures and eight routing fixtures. Original executed hashes are preserved;
separate packaged utility hashes and provenance are recorded in
`evidence/probes/packaged_utility_manifest.json`.

The integration assertions passed, while research evidence remains
INCONCLUSIVE. The tiny byte COG fixture made zero slot writes in both directions,
blocking slot-head/payload-map gradients on that probe. U also has expected
initially zero internal side gradients while its output projection starts at
zero. These observations are learning risks, not proof of permanently dead
parameters or proof of OCR competitiveness.

The packaged CLI rerun receipts are `evidence/probes/packaged_cli_verification.json` and `evidence/initial_routing_packaged_cli_verification.json`. This rerun does not change the INCONCLUSIVE research qualification.
