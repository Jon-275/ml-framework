# Review the evidence before changing a decision

1. [Inspect and freeze a file](import-and-export.md). A completed training run records its scores. Exporting them grants no authority to change a customer workflow.
2. [Freeze the comparison](comparison.md) before fitting a challenger. Use held-out predictions from the same population, matching the outcome and cutoff precisely. The separate audit interface takes explicit prediction pairs. A training export alone lacks the required reference predictions and outcomes.
3. Render a local review with `ml-delivery --workspace trial report --candidate "$result_digest" --format markdown`. Supply `--previous` with a comparable earlier result to see both gains and blocker counts. Check the original plan for the full membership of each numbered group. Keep the evidence directory private.
4. [Try the demand pilot](demand-pilot.md). Run the following in a Python environment with forecasting installed.

```python
from ml_delivery.demand_pilot import run_pilot
from ml_delivery.brief import portfolio

pilot = run_pilot()
print(portfolio([pilot]))
```

The portfolio view recomputes the comparison on the rolling backtest. This panel is for development. Keep the final reserved hours sealed until the methods have been fixed. The pilot cannot establish prospective performance. A missing or invalid scale withholds the affected meter and blocks an unqualified result.

5. Run `python -m ml_delivery.staging_demo work/recovery` in an empty location. It simulates two releases and recovery after a change to an artifact. Keep each target in its own directory. Roles are simulated locally. No external system receives a write.

For a demand rehearsal, `ml_delivery.brief.demand_evidence(pilot, expires)` provides the candidate evidence and exact scoring rows. Resolve the evidence again from a trusted copy of the original pilot at each step. A failed comparison must stay on hold. Check the active generation and read back the committed batch before relying on a recovery. If no prior release meets the checks, use the manual process.

## Who controls a release

GTM owns operational approvals, threshold choices and customer actions. The ML workspace tracks reproducible local evidence. A staging receipt or local model activation must never update the GTM production pointer. Record the exact ML revision, evidence digest and reviewer decision in the consumer's release record. An ML code rollback and a business decision rollback are separate operations.

### If setup stops before the first delivery

Use a local filesystem that supports hard links. Reopen the same workspace with
the original tenant, target and roles. Setup reserves that scope before creating
the staging database. A retry can finish an interrupted setup only if the
destination is absent or the reserved, empty database matches the original claim.
An unclaimed file from an older interrupted setup needs manual reconciliation.
Preserve both databases and any journal files together. Never delete the staging
database to force a retry.

A workspace created before ownership tokens can still show its verified
candidate history through `candidate(run_id)`. It cannot authorize serving,
new deliveries, approvals or rollbacks. Keep the original files for review.
Start a fresh rehearsal and repeat delivery and approval with verified evidence.
