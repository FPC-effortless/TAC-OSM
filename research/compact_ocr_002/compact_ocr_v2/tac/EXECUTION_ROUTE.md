# Observed execution route and concrete repair

This is a read-only execution-state investigation plus a proposed source patch. The user's instruction to continue building and researching the model already authorizes the current source implementation, inspection and bounded synthetic checks. Nothing in this document requests that permission again or claims an experiment was started.

## What exists and what was actually observed

1. TAC-OSM PR743 at head `6f3f876c2aa823faadf04bd2e5ce572f632a9a39` has five successful repository CI runs: anticheat, scientific parity, CI, source/agent safety, and the no-fit observatory. These show the submitted engineering checks passed; they do not provide real source/outcome attestations for a fresh OCR fit. Source: https://github.com/FPC-effortless/TAC-OSM/pull/743

2. The current protected workflow `.github/workflows/phone-kaggle-dispatch.yml` defines the existing execution route: a reviewed proposal, `phone_lab.py plan`, the full signed preflight, and Kaggle staging/submission. It uses the `kaggle-research` environment and an explicit `APPROVE_T4_X2` dispatch input. It references operator-injected verifier public-key/prefit evidence and Kaggle credentials by name. Reading these definitions does not establish that the protected settings, true evaluator, quota or accelerator are presently configured. No secret values were requested or read. Source: https://github.com/FPC-effortless/TAC-OSM/blob/master/.github/workflows/phone-kaggle-dispatch.yml

3. A current scheduled monitor did complete successfully: run `46634238693`, job `142596428165`, including `Read Kaggle state without leaking credentials` and `Archive read-only remote status`. Only job/step metadata was inspected. This proves a monitoring workflow ran, not that a signed evaluator exists, that a training job is active, or that two T4s/quota are currently available. Source: https://github.com/FPC-effortless/TAC-OSM/actions/runs/46634238693

4. The latest OCR-specific operating record found in Veritas is LAB-OCR-048, 30 November 2026. It covers source/math binding recovery for existing draft PR696. It explicitly accepts only bounded recovery and a prospective plan; integration, mathematical completion and scientific qualification remain blocked. The role-addressed owner handoff has an unverified head identity and pending acknowledgment. This is historical operating evidence, not additional permission required for the user's current engineering request.

   - https://github.com/FPC-effortless/veritas/issues/482#issuecomment-7288177513
   - https://github.com/FPC-effortless/veritas/issues/495#issuecomment-7288169918

5. Later council and coordinator updates retain the OCR consultation without a new signed admission. The latest inspected 2 December checkpoint reports zero new verified fits/native model calls and no verified deployment/liveness. The issue body still describes the persistent Python host as not deployed/unestablished. No live independent evaluator or signed source authorization for this new study was established by these records. This is a statement about accessible observed evidence, not proof that no private service could exist elsewhere.

   - https://github.com/FPC-effortless/veritas/issues/495#issuecomment-7290425122
   - https://github.com/FPC-effortless/veritas/issues/482#issuecomment-7342514082
   - https://github.com/FPC-effortless/veritas/issues/482

6. `research_reward_supervisor.py` provides a privileged attestation-issuing interface, but its contract requires independently observed original source, separate goal evaluator, genuine protected-file/ACL evidence, and an external signing callback. A helper function is not a deployed evaluator. Running it inside the trainer/agent or inventing findings would not satisfy its separation requirement. No private key, fake signature or fabricated PASS receipt was created. Source: https://github.com/FPC-effortless/TAC-OSM/blob/master/research/REWARD-INDEPENDENT-RUNNER-GATE-2026-10-26.md

## Launcher interface repaired in a reviewable patch

The current `scripts/run_qualified_research.py` strips the child's inherited environment. That policy is appropriate, but it also drops two nonsecret values required by the intended deterministic nested worker: `CUBLAS_WORKSPACE_CONFIG` and the public verification key. The latter is verification material, not an evaluator signing credential. A nested worker cannot revalidate the same prefit evidence through its current interface when the public key is absent.

The exact proposed patch is `launcher_patch/run_qualified_research.patch`; the original and patched whole file are preserved beside it. Original GitHub blob: `650b210cdbc6daa7cbd0d1d0bf08dfe313f82c8a`.

- Keep the original default-deny environment allowlist.
- Add only the two documented deterministic CUBLAS workspace settings, `:4096:8` and `:16:8`, when supplied by the invoking environment.
- Pass the public key already verified by the outer signed preflight into the child's environment; do not allow an actor manifest or competing inherited value to choose it.
- Continue excluding all GitHub/Kaggle/cloud/evaluator/signing credentials and raw attestation environment variables. A nested worker receives evidence through explicit artifact paths in its command.
- Leave preflight and final signature verification, exact source/variant/seed binding, frozen-registration checks, `shell=False`, and stage continuity unchanged.

Twenty synthetic tests pass, including a benign local child-process environment transfer, negative secret-sentinel checks, uppercase-public-key compatibility with the existing verifier, and whole-file AST equality after reversing only the reviewed allowlist/helper/call change. The patch was not applied to the source repository and does not by itself authorize or trigger training. It needs source-owned review/integration before dependent GPU execution. PyTorch2.9.1's installed `torch.__init__` documentation records both accepted deterministic CUBLAS settings; no GPU behavior is claimed from this CPU test.

## Exact remaining execution step

The engineering work can continue now: integrate the chosen neck, retain and count the original classifier/stem, freeze the concrete whole-recognizer source/config/data/resource contract, and complete its source/formal/probe correspondence under the existing project rules. A caller cannot replace these facts by renaming the work or moving its files.

For actual new fitting, the existing protected executor needs a genuine externally issued prefit attestation for the **new** exact study and family/seed matrix, together with the operator-pinned public key and a separately isolated actor/evaluator data boundary. An older unrelated receipt is not transferable. The source-owned launcher fix can remove the deterministic-runtime/key handoff defect; it cannot supply independent original-data/access findings or a real signing service.

Once those concrete prerequisites are supplied and verified, the existing command is:

```bash
python scripts/run_qualified_research.py \
  --prefit-manifest <frozen-new-study.json> \
  --final-manifest <measured-new-study.json> \
  --prefit-evidence <genuine-external-prefit.json> \
  --final-evidence <genuine-external-postfit.json> \
  -- python <reviewed-actual-ocr-runner.py> <frozen-runner-arguments>
```

These placeholders identify missing genuine artifacts; they are not dummy artifacts offered to a verifier. The full preflight must pass before an optimizer runs. The final receipt must be produced independently from actual outcomes after fitting. GPU dispatch uses the already existing private/no-internet exactly-two-T4 route, actual two-way shard/DDP use, and existing protected quota control. No new generic operator approval layer was introduced by this investigation.

## Count-policy interaction to preserve

The current declared-target-v2 validator requires deployed target parameters to be at least trainable target parameters. A training-only auxiliary head can make an otherwise honest model violate that target declaration. If such a head is proposed, record its true training/deployment counts and resolve the actual policy/source compatibility; never hide its weights, count dummy deployed weights, or silently change the validator. The two necks in this package have equal trainable and deployed counts and add no auxiliary head.

## Mathematical status

The current reciprocal TAC/PNDS index contains no `langcache104` entry and describes its indexed historical entries as partial shared-kernel coverage. The new literal functional reference advances visual-mixer source correspondence but leaves whole-recognizer Lean/Python registration and formal obligations OPEN. Sources:

- https://github.com/FPC-effortless/TAC-OSM/blob/master/research/PNDS-MATHEMATICAL-ENGINEERING-RULE.md
- https://github.com/FPC-effortless/pnds-lean/blob/main/foundation/v1/MATHEMATICAL_ENGINEERING_RULE.md
- https://github.com/FPC-effortless/TAC-OSM/blob/master/research/pnds-variant-math-links.json
