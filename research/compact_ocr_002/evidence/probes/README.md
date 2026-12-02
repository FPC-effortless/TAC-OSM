# Executed source-owned probe evidence

`probe_adapter_checks.json` summarizes 18 successful integration fixtures:
six actual necks and twelve complete image paths. The other per-model JSON
files retain the original source-owned reports and observations unchanged.

Maximum observed isolation difference was `9.54e-7` for necks at tolerance
`1e-5`, and `2.64e-5` for complete images at tolerance `1e-4`. Images were
normalized random pixels; no optimizer or OCR quality evaluation was run.
Forecast purity and finite local gradient connections were observed. Research
evidence remains INCONCLUSIVE for the reasons recorded in each report.

These runs used the original harness. Packaging subsequently changed only
imports and asset/output paths. The packaged CLI has not been rerun. Original
executed hashes remain in the receipts; separately labeled packaged hashes,
raw-report hashes, and source provenance are in `packaged_utility_manifest.json`.
Do not interpret the packaging hashes as evidence that those edited harness
bytes were executed.

The initialization-routing receipt is `../initial_routing_checks.json`.
The portable commands and adapter contract are documented in
`../../compact_ocr_v2/diagnostics/README.md`.

## Subsequent packaged verification

The portable packaged CLI was run successfully after profiling, covering all 18 fixtures. See `packaged_cli_verification.json`; the original 18 detailed reports remain preserved. The route CLI also passed all eight cases; see the sibling `initial_routing_packaged_cli_verification.json`. Scientific qualification remains INCONCLUSIVE.

Large full-image reports are stored with an additional `.gz` suffix. Run `python unpack_evidence.py` from the study directory to restore their exact original bytes. The uncompressed report digests above remain the original execution digests.
