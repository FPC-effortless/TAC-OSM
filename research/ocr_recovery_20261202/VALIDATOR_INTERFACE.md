# Current TAC-OSM signed preflight interface

Source commit: `5f288776f87be1423ec607f5077b96400654ffdc`.

This document describes the current verifier. It is **not an attestation** and contains no fabricated PASS findings, signatures or keys. The exact validator and verifier sources are retained in `planning_snapshot/scripts/validate_research_parity.py` and `planning_snapshot/src/tac_osm/research_reward_runner.py`.

## Command

```bash
python scripts/validate_research_parity.py --manifest research/mathematical-engineering/<study>/FAIR_COMPARISON.json --phase preflight --reward-evidence /trusted-supervisor/prefit-attestation.json
```

Supply the public verification key through the operator-controlled `TAC_OSM_REWARD_VERIFIER_PUBLIC_KEY_HEX` environment/configuration. Its value is 64 hex characters encoding an Ed25519 public key. The private signing key must remain outside the model/agent environment.

The final command uses `--phase final` and the independently signed postfit evidence. Exit2 blocks the respective training or qualification step. A direct count-only check does not authorize training.

## New architecture-comparison manifest

Use `schema_version: tac-osm.parity.v1`, a new `study_id`, `study_type: architecture_comparison`, and `registered_before_first_fit: true` only when it is factually true. Use a **separate study manifest per absolute size tier**, because `parameter_scale` is one shared target declaration.

The v2 scale object requires exactly:

- Integer `target_trainable_parameters` and `target_deployed_parameters`, with deployed ≥ trainable.
- `relative_tolerance:0.05`.
- `registered_before_first_fit:true`.
- A meaningful scientific `rationale`.

The outer `model_scale_policy` must be `declared-target-v2`. This ±5% band is separate from the ≤1% cross-arm parameter and training-FLOP checks.

The manifest requires:

- `real_world_source`: original source SHA256, source name, license and authenticated observed-real-outcome semantics.
- `literature_gap`: unresolved TAC-only question, what is not being rediscovered, and at least two actual prior works with paper, established result and HTTPS URL.
- At least two architectures × two matching seeds in `arms`, with an identical family matrix per seed.

Each arm requires architecture, integer seed, actual trainable/deployed counts, nontrainable state bytes and hardware profile. Each arm must also carry original SHA256s for:

`dataset_sha256`, `train_split_sha256`, `dev_split_sha256`, `test_split_sha256`, `training_sample_order_sha256`, `feature_contract_sha256`, `target_contract_sha256`, `optimizer_schedule_sha256`, `tuning_policy_sha256`, `selection_policy_sha256`, `evaluation_contract_sha256`.

A protected TEST identity must come from the authorized frozen data contract; do not open sealed TEST merely to complete a form or insert a placeholder digest.

Each arm's budget requires steps, examples seen, tokens seen, batch size, history events, planned training FLOPs, maximum training FLOPs, tuning trials/FLOPs, original prefit-profile method, and `prefit_profile_training_flops`. The validator requires data/exposure/tuning identities within each seed and ≤1% gaps in active/deployed parameter counts, profiled prefit FLOPs and planned FLOPs. CPU elapsed time is an efficiency result, not a parity constraint.

Final arm receipts additionally require original measured actual steps/examples/tokens, training FLOPs, optimizer CPU seconds, peak memory, trainable/deployed counts, profiler provenance, checkpoint SHA256, actual sample-order SHA256 and evaluation split SHA256. Planned and consumed resources must not be conflated.

A frozen-checkpoint engineering check can use the explicit `noncomparative_diagnostic` branch with `no_new_model_fits:true`, `no_architecture_superiority_claim:true` and meaningful scientific-purpose text. Its PASS_DIAGNOSTIC_ONLY output is not a path to authorize new fitting or override fresh-evaluation gates.

## Independent attestation envelope

The verifier accepts an envelope with **exactly** two keys: `payload` and `signature_hex`. The signature is 128 hex characters, verified over canonical UTF-8 JSON of the payload using sorted keys, compact separators and no NaN values.

The payload must have:

- `schema: tac-osm.reward-runner-attestation.v1`.
- The exact phase, `preflight` or `final`.
- Exact `binding`: study ID, lower-case original source SHA256, study type, and a `variant_seeds` array sorted by variant then seed. It must include every registered arm.
- `source_authority: independently_verified_real_source`.
- `evaluator_executed_outside_actor:true`.
- SHA256 identities for `reward_scorer_sha256`, `goal_evaluator_sha256`, `access_policy_sha256`, `protected_assets_sha256`, and `evaluation_policy_sha256`. Reward scorer and goal evaluator hashes must differ.
- A `checks` object containing exactly the phase's required check names, each factually established as PASS by the independent evaluator.

Preflight check names are:

`protected_assets`, `source_provenance`, `goal_evaluator_separation`, `actor_access_isolation`.

Final check names are:

`protected_assets`, `reward_recomputation`, `goal_recomputation`, `reward_noninterference`, `proxy_goal_alignment`.

Final payloads also require an `evaluated` array, in the same sorted variant/seed order. Each entry has exactly variant, seed, checkpoint SHA256, outcome-evidence SHA256 and positive integer observation count. The checkpoint digest must equal the measured checkpoint in the final resource manifest.

Cryptographic verification only establishes that the configured key signed the bound contents. Real evaluator separation, source authenticity, original outcomes and actual permissions remain independently established facts; they cannot be created by copying these field names into a model-authored JSON.

