# Check quality and explore the training sample

Before fitting, record what decision is being made, when the inputs were available, which rows represent the same entity, and when the outcome becomes final. Agree on the control counts, totals and time boundaries with the data owner.

From a Python 3.12 environment with ML Delivery installed, try this local example.

```sh
set -eu
w=$(mktemp -d)
ml-delivery --workspace "$w" init --example renewal-review --rows 1500
d="$w/decisions/renewal-review"
ml-delivery --workspace "$w" inspect-data --mapping "$d/fields.json" --input "$d/example.csv"
ml-delivery --workspace "$w" freeze-data --mapping "$d/fields.json" --input "$d/example.csv" --snapshot train
ml-delivery --workspace "$w" profile-data --snapshot train --task classification
```

**Inspect the whole file first.** Read the inspection report even when the command succeeds. Any issue blocks freezing. Reconcile malformed records, duplicate keys, late features, immature outcomes and incorrect control totals at source. The freeze command repeats the checks. Keep the manifest and profile together. Use a new snapshot after a correction.

**Explore training rows only.** The profile verifies snapshot contents, reconstructs the same split as the tabular runner, then reports feature summaries for training rows. Compare the split digest with the later run. Validation, audit and purged counts reconcile the population. No outcomes or feature distributions from those rows contribute to the profile.

- Use `--task regression` for a numeric target or `--task clustering` for an unlabeled table. Forecast backtests have separate rolling windows.
- Review missing rates over training rows, cardinality over observed values, constant fields, possible identifiers and the 25th, 50th and 75th percentiles of observed numeric values. Investigate unusual distributions and apparent target proxies. Check temporal and segment coverage with the data owner.
- A null entity count means the dataset declares no grouping. Support then counts rows. With grouping, support counts distinct entities. The profile rejects primary keys, entity fields and decision times that include the target or a field available only after the outcome. Under random splitting, `repeated_entities_in_random_split` flags repeated training entities or an entity shared across any two partitions. Only the warning is shown. Consider an entity split when testing generalization to new accounts.
- Numeric quartiles require ten observed units and exclude declared identifiers. The class rate uses labeled rows and requires ten units supporting each class. Mixed histories can support both classes. These display thresholds do not establish statistical adequacy or anonymity. Protect all aggregates. Null summaries are unavailable, never zero.
- Review `blockers` and `warnings` before fitting. A successful profile means the report was computed. It grants no authority. The command never trains, deletes rows, repairs source data or activates a model.

## Understand withheld summaries

Use `support_unit` to tell whether support counts distinct training entities or
training rows. `issue_counts` reports warnings, blockers and withheld summaries
separately. A warning and a withheld summary can describe the same limitation.
Use `guidance` for the next action.

`withheld_by_reason` counts one summary for each withheld set of numeric
quartiles and one for the classification summary as a whole. These counts
never tell you how many observations are missing. Identifiers stay hidden.
For a nonfinite result, review the numeric scale. For low support, collect
more mature training observations with the owner and profile a new snapshot.
Keep validation and audit outcomes reserved. The ten-row example in
[CSV intake](import-and-export.md) has six training entities. Its two warnings
cover training size and class support. The usage quartiles and class summary
are withheld.

## Verify the diagnostics

Run `devloop tasks verify --task intake-guidance` in a synced checkout.
On December 19, 2026 UTC, the automated check at `137dce7` found four issues
across three rejected rows in the overlapping-error example. Three structural
issues were omitted from a 1,003-error fixture. Both synthetic timing headers
that appeared on the parent revision were absent after correction.
The [tests](../tests/test_intake_guidance.py) check verbose output, failed
freezes and corrected retries. The grouped fixture with nine supporting
entities per class withheld the class summary. At ten it displayed it.
Changing held-out labels and values left the profile unchanged.

At `f79d901`, the follow-up tests also checked that a calculation overflow
withholds the affected quartiles even when warnings are errors. The CSV
exception now counts all 1,003 detected problems. Failed freezes retain the
`SNAPSHOT_NOT_FOUND` and `MISSING_DEPENDENCY` codes without revealing paths.

Continue with [the offline model and export](import-and-export.md). Keep final outcomes sealed until the release review.
