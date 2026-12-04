# COMPACT-OCR-003 execution integration

This is an offline packaging and execution adapter for the **unchanged**
`compact_ocr_002/compact_ocr_v2/training_v2.py` worker. It is implemented and
locally tested with constructed fixtures. It has not run a model, CUDA,
training, an independent signed-positive gate, Kaggle or an evaluator.

## Why the existing dispatch cannot directly run this worker

The repository's generic Kaggle entrypoint calls workloads with
`--seed --device --output` and masks each child to one visible GPU. The OCR
worker accepts `--gpu --manifest --evidence` and requires two visible T4s
before choosing GPU 0 or 1. The generic stager also copies only its workload,
entrypoint and configuration, without the OCR package or offline assets.
These interfaces do not fit together even if independent admission succeeds.

The adapter leaves the generic entrypoint and canonical scientific gates
unchanged. It provides the missing two-worker interface and explicit content
inventory. It does not itself submit a Kaggle notebook or grant GPU quota.

## Implemented behavior

- `ocr_offline_bundle.py` copies only explicitly selected files with known
  SHA256 and byte counts. It refuses symlinks, traversal, duplicate paths,
  unknown content roles, changed source bytes and unlisted output files.
  Sources, assets, original TRAIN archive/manifest, offline wheels, runtime
  lock, source/math receipts, complete compute receipts, frozen registration
  and externally signed prefit evidence have separate inventory roles.
- `ocr_dual_t4_coordinator.py` requires its actual owning repository at
  `bundle/repo`; it does not accept an arbitrary validator or worker command.
  It invokes the unchanged `scripts/run_qualified_research.py` with genuine
  prefit/final manifests and signed evidence. The nested coordinator and
  each original worker repeat the canonical prefit gate.
- The externally signed prefit payload must additionally contain
  `ocr_prefit_manifest_sha256` for the complete frozen registration bytes
  and `ocr_bundle_payload_sha256` for the selected bundle payload. The latter
  excludes only the signed prefit envelope itself to avoid a circular hash.
  The original canonical verifier checks the actual signature before these
  extra OCR bindings are accepted. A self-reported matching hash is not a
  positive signature or independent evaluator.
- Both workers receive `CUDA_VISIBLE_DEVICES=0,1`, then explicit `--gpu 0`
  or `--gpu 1`. A preflight-approved coordinator observes and probes both
  T4 devices; both workers independently enforce their original hardware
  requirement. Hardware observations remain local process evidence, not an
  independent provider device attestation.
- The coordinator strips provider, signing and evaluator environment
  material. The operator-pinned public verification key and deterministic
  CUBLAS setting are retained. No credential discovery is implemented.
- A new-session outer process group contains the launcher, coordinator,
  both workers and their ordinary child processes. A hard deadline sends
  TERM, then KILL after a bounded grace period. The declared GPU-minute
  ceiling must cover **two devices times managed child wall limit plus
  shutdown grace**. Initial staging/control verification, provider allocation,
  runtime installation, final local inventory verification and provider
  teardown lie outside this managed child window. A protected provider/session
  ceiling with a reserve for these costs is still required. This adapter does
  not measure or cap complete Kaggle billing, and a limit is not permission
  to spend it.
- Each registered arm must appear exactly once in the two shard mappings.
  Completion requires both subprocesses and every expected checkpoint,
  original checkpoint hash, config, exposure, order and parameter receipt.
  Failed/timed-out runs retain logs, original worker incomplete markers
  where present, checkpoint inventory and a coordinator failure receipt.
  The adapter creates no replacement checkpoint and never resumes/retries.
- The coordinator publishes completed-worker inventory and waits a frozen,
  bounded time for atomic delivery of external final files. The wait stays
  inside the managed child deadline. Missing external final evidence makes
  the existing outer launcher fail.
  Surviving completed fit files remain explicitly unqualified. The adapter
  neither computes DEV/TEST scores nor creates or signs postfit evidence.
- After the outer launcher succeeds, the coordinator rereads the exact
  current final files through the same canonical validators and binds every
  signed measured checkpoint hash to the observed saved bytes. A different
  internally consistent checkpoint/worker receipt cannot be substituted for
  the checkpoint certified by the independent evaluator.

## Portable layout

Use a writable executor workspace, with these separate roots:

```
workspace/bundle/repo/
workspace/bundle/inputs/
workspace/bundle/runtime/
workspace/outputs/
workspace/coordination/
workspace/trusted_postfit/
```

The inventory has relative paths only. Explicit source paths supplied to
the offline builder are local inputs and are omitted from the resulting
inventory. The frozen worker registration also uses relative paths: input
paths resolve within `bundle`, and its output path resolves beneath the
sibling `outputs` directory. Coordinator logs stay in `coordination`;
final evidence is read from `trusted_postfit`.

These paths do **not** create independence. The protected executor must
enforce actual actor-versus-evaluator identities and write permissions.
Simple chmod, a signed JSON fixture or a second Python process is not an
independent evaluator. The current private/no-internet Kaggle route has not
been shown to provide this complete postfit boundary.

The runtime wheels are inventoried but are not automatically installed.
The protected runtime must install the reviewed dependency closure offline,
then meet the original worker's exact runtime-version check. No assertion
that a host CPU wheel is a usable T4 CUDA runtime is made. Merely packaging
a wheel does not prove the installed runtime came from that wheel; complete
offline installation/runtime closure remains OPEN.

## Invocation after actual admission

The protected executor invokes the staged, reviewed coordinator with a
separately frozen bundle-index digest, an operator-provisioned public key,
the approved deterministic CUBLAS setting and the actual independent paths.

```bash
python -B bundle/repo/research/compact_ocr_003/execution/ocr_dual_t4_coordinator.py \
  --bundle bundle --index-sha256 "$OCR_REVIEWED_BUNDLE_SHA256" \
  --manifest bundle/inputs/FAIR_COMPARISON.json \
  --prefit-evidence bundle/inputs/prefit-signed.json \
  --final-manifest trusted_postfit/MEASURED_COMPARISON.json \
  --final-evidence trusted_postfit/postfit-signed.json \
  --receipt-dir coordination/approved-run
```

`--mode workers` is an internal component interface used by the outer
qualified launcher. It retains prefit enforcement but is not a stand-alone
qualified execution route. Only the default guarded route supplies the
outer process-group deadline and the existing signed final gate. Authorized
deployment must fix that entrypoint, as required by the owner repository.

No suggested value for the full training quota or runtime has been invented.
`COORDINATOR_CONTRACT.DRAFT.json` deliberately retains null ceilings.
It also leaves the postfit wait allowance unresolved; external evaluator
time must be included in the reviewed managed-child ceiling.
Changing the full frozen registration to include the reviewed coordinator
contract requires normal independent prefit review; no prior signed
registration is silently mutated or reused.

## Phone queue draft

`PHONE_QUEUE.DRAFT.json` is intentionally held here, outside the auto-scanned
`research/phone_queue` directory. The current planner's family enum does not
include `TAC_OCR`; labeling this as one of the six original model families
would be inaccurate. The draft also has unknown runtime estimates, no GPU
quota and no independently authorized private Kaggle dataset reference.
The general planner was not loosened. A reviewed OCR application registration
and concrete limits are needed before making this a live queue item.

## Verified operational context on 4 December 2026

The dispatch workflow is active, and the owner's latest note on issue #473
says repository credentials and the protected environment already worked.
It explicitly says not to ask the owner to repeat that setup. This historical
success does not establish current OCR quota, source admission or a complete
independent execution/evaluation route. The unresolved old smoke receipts
are a separate, non-blocking operational evidence task.

- [Owner's operational correction](https://github.com/FPC-effortless/TAC-OSM/issues/473#issuecomment-6493133671)
- [Existing protected dispatch](https://github.com/FPC-effortless/TAC-OSM/blob/master/.github/workflows/phone-kaggle-dispatch.yml)
- [Generic entrypoint](https://github.com/FPC-effortless/TAC-OSM/blob/master/scripts/kaggle_dual_t4_entry.py)
- [Generic stager](https://github.com/FPC-effortless/TAC-OSM/blob/master/scripts/stage_kaggle_research.py)
- [Unchanged OCR worker](https://github.com/FPC-effortless/TAC-OSM/blob/0c52d9e5a968ef304a59f4fb4996a47e063771c6/research/compact_ocr_002/compact_ocr_v2/training_v2.py)

## Checks and limits

Run `python -m unittest -v test_ocr_execution.py` from this directory. The
18 integrated test methods cover selected-file losslessness; source/index
and same-size corruption; path/symlink/duplicate refusals; two-device quota
math; actual worker CLI and environment contract; missing/duplicate shard
coverage; checkpoint/exposure consistency; a rejected preflight control;
and a real Linux process-group timeout with a sleeping descendant. Independent
review added regressions for absolute forwarding across nested working
directories, signed-extra-field binding, actual-versus-certified checkpoint
identity, and bounded atomic postfit delivery.

The preflight unit control mocks a rejection. It does not supply a fake
positive attestation or claim actual independent gate success. Constructed
checkpoint byte fixtures are hashed, never loaded as model tensors. No
training data, model, GPU, remote account or optimizer is used by the tests.

`check_canonical_negative.py` separately replays the **actual pinned**
qualified launcher and validator against both unchanged OCR draft manifests.
Both returned exit 2 / `ParityError`, without starting their sentinel child.
The actual phone planner also rejected the deliberately unregistered OCR
application. `CANONICAL_NEGATIVE_CHECKS.json` records the exact source and
manifest hashes. No signed-positive gate or research fit was exercised.
