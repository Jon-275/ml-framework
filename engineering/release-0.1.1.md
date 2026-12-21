# ML Framework 0.1.1 release candidate

The five Python 3.12 distributions move together. Install them from the same verified release. The contract schema versions are unchanged.

1. Check a source file and [profile the training partition](profile.md). Exports add a partition column and reconciliation counts. Update readers that require the previous exact CSV header.
2. Retrain tabular models with new run IDs. [Repeated observations](entity-evidence.md) now affect uncertainty and event support through the full declared entity key. The point metric still weights rows. Without declared entities, rows remain the sampling units. Verify the grouping and source timestamps independently.
3. [Reserved release checks](holdout.md) apply to classification and regression contracts marked active. Prior active contracts lacking this evidence can still be inspected. Requalify before relying on them for scoring or rollback. Development contracts retain the local demonstration workflow. Stop all workers together before upgrading and preserve a matching workspace and environment backup.
4. [Build historical features](history.md), [compare two rankings](business-baseline.md) and [monitor observed outcomes](monitoring.md) from Python. These descriptive reports have no operational authority.

For recovery, stop workers and restore a verified environment and its matching workspace together. Test scoring in isolation. Do not downgrade a guarded workspace in place. If evidence cannot be restored, use a manual process. The release provides no claim of revenue impact, authentication of upstream data, managed service deployment or permission to contact customers.
