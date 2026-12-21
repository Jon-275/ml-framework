# Verify a delivery and rehearse recovery

Use this exercise to test what happens when a saved model changes after review. It needs a local installation of ML Delivery, a new directory and no credentials.

```sh
python -m ml_delivery.staging_demo work/recovery-01
```

The exercise writes two synthetic meter forecasts twice, checks every saved value, simulates a review and repeats the process with a new model. It then changes the second model's bytes. The active check must fail. Recovery should restore run `first` at generation 3 and verify the original batch. The result includes the recovery time in seconds and a batch digest. Keep the directory as private rehearsal evidence. Choose a fresh directory for the next exercise.

## Connect a local assessment

Use `ml_delivery.staging.Rehearsal` and the typed records in `ml_contracts.staging`. Assign a separate workspace to each tenant, target and role configuration. One SQLite journal owns the simulated history. The second database owns the staged rows. Keep both outside source control. Neither affects the active model registry, a customer record or an operational destination.

1. Implement a read-only `resolve(run_id)` function returning `Evidence` from independent records. Recompute eligibility against the frozen policy. Hash the model bytes, source and installed software manifests, comparison, reference, policy and planned output. Check the governed source, cutoffs and outcome maturity for the training and scoring snapshots before binding them in the lineage digest. Return the original expiry on every call. Refuse missing or inconsistent facts. A copied request or a caller-supplied eligibility flag cannot perform this check.
2. Supply that function to `Rehearsal` with separate reviewer and operator identities. Construct a tuple of `Score` objects. Key and UTC instant identify each row. Encode values as decimal text in fixed notation or use null for an unavailable value. The digest preserves units and leading zeros in identifiers. Repeated keys at the same instant, empty batches and floating point inputs fail.
3. Run `stage(evidence, rows, attempt_id)`. The journal records the intent before submission. For an interrupted write, call it again with the same inputs and attempt ID. An unreadable destination blocks progress. Restore access and retry the original attempt. Never discard the journal. A second distinct attempt performs a real replacement in one transaction. An independent connection checks every committed value.
4. Call `candidate(run_id)`, then `approve(candidate, reviewer, expires)` with an aware UTC timestamp. The evidence must outlast or equal the approval window. Use `revoke(approval, reviewer)` to withdraw approval. The next active check will refuse that version.
5. Simulate `deploy(approval, operator, expected_generation)` starting at zero. Check `active()` before using a result. A second deployment of the active run is refused, even under a new approval. This preserves the previous generation for rollback. If authority or readback fails, halt use. Call `rollback(operator, expected_generation)` at the last recorded generation. Inspect the new record and independently check the restored batch. A manual state means no distinct, verified predecessor was available. This includes failures in the evidence reader. Stop scoring and return to the manual process.

The exercise trusts its local filesystem, host clock, application resolver and role labels. It tests ordering, identity checks and recovery under those assumptions. It provides no independent authentication, signatures, external deployment verification or business authorization.
