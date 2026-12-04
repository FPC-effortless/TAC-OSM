# Narrow deterministic-runtime/public-key handoff repair

`original/run_qualified_research.py` is the observed upstream file, blob `650b210cdbc6daa7cbd0d1d0bf08dfe313f82c8a`. `scripts/run_qualified_research.py` is the proposed replacement. `run_qualified_research.patch` is a normal unified diff relative to the repository's script path.

The repair preserves a small deterministic CUBLAS setting and the outer verifier's already-verified **public** key for a nested worker. It passes no signing secret, evaluator credential, raw attestation environment variable, GitHub token, Kaggle token or generic host environment through to the actor. Signed evidence should be referenced by explicit command artifact paths.

All existing signed prefit/final, frozen-registration, binding and stage-continuity code remains unchanged. `check_launcher_environment.py` verifies that through a normalized full-file AST comparison and real benign child-environment checks using obvious synthetic sentinels. It never imports the full guarded launcher, obtains secrets, signs receipts, trains a model, or dispatches external compute.

Run the check from any working directory:

```bash
python /path/to/ocr_v2_tac/launcher_patch/check_launcher_environment.py
```

The checked result is `CHECKS.json`:20 passing synthetic environment-boundary checks. This is a proposed source patch for owner review, not an attestation of a provisioned evaluator or an executed training run. No repository file has been modified by this package.
