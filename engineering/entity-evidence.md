# How repeated observations affect promotion

Suppose six accounts each appear in 50 weekly extracts. Three accounts always
renew and three always churn. Those 300 validation rows describe six customer
histories. A policy requiring 100 events retains the current model.

## Choose the independent unit

Set `dataset.entity_columns` to the complete identity of the unit whose
observations can be correlated. For account numbers unique only within a
tenant, use `["tenant_id", "account_id"]`. The primary key might include
`observed_at` as well. Leave it out of the entity key so all weeks for the
same account stay together. Missing or blank validation identifiers stop the
comparison. With no entity columns, the framework assumes independent rows.

Choose the split separately. An entity split keeps an account out of other
partitions within that snapshot. When comparing with an active model, validation
must also exclude the complete entity keys used to train that model. The check
covers both training sets. It makes no claim about all earlier uses of an account.
Random validation checks observation keys. A temporal split allows older observations of
the same account to contribute to training. Resampling cannot correct a leak
across a time boundary or identify dependence between related accounts.

## Read the result

For automatic classification and regression comparisons, inspect these fields
on a completed training run and its release comparison.

| Field | Meaning |
| --- | --- |
| `validation_rows` on a run | Observations scored. The policy's minimum row count applies here. |
| `decision.gain.units` | Distinct entities resampled as complete histories, or rows if undeclared. |
| `decision.gain.events` | For regression, the unit count. For classification, the smaller of the distinct unit counts supporting each label. An account with both labels contributes once to each count. |
| `decision.gain.lower_bound` | One-sided bootstrap lower bound for improvement over the reference. |

The reported score still weights every observation equally. In each paired
bootstrap draw, sampling an account twice gives both models two copies of its
entire history. A long history therefore contributes more to the score than a
short history. The separate [offline assessment](comparison.md) gives each
entity equal weight and can answer a different question.

Fewer than two units yield no gain evidence. Ranking draws containing only one
class have no usable gain and are omitted from the quantile. A missing estimate
blocks automatic selection. Review event counts and the independence assumption
before interpreting any bound, especially for small samples.

The same calculation runs again when comparing against an active model. Old
receipts retain their original meaning. Use a fresh run ID after upgrading,
and repeat validation before relying on a prior row-based decision. Python
callers of `tabular_gain` should pass
`entities=entity_keys(validation, spec.entity_columns)` from
`ml_framework.promotion_evidence`, with outcomes and predictions in exactly
the same order as the validation frame.
