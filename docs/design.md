# Choose a model and edit its settings

Start with the question you need to answer. Decide what you could have known
at the time of prediction, how long you must wait for the outcome and what
you would do without a model. Those choices determine a fair comparison.

| Question | Method | What to compare |
| --- | --- | --- |
| Which accounts are most likely to renew? | Classification with logistic regression or a random forest | How well scores rank renewals against the training renewal rate. |
| How large will the expense be? | Ridge regression for numeric predictions, or a comparison of supplied estimates | The typical error in dollars against the training median or the supplied reference. |
| Which sites behave similarly? | K-means clustering | How distinct the groups are and whether assignments remain consistent. |
| How much electricity will each meter use? | Forecasting with repeating seasonal patterns | Error at each horizon against a simple repeat of past demand. |

If you already have predictions from two methods, [compare them](compare.md)
on the same observations. If you need predictions for new accounts, use a
[saved model](lab.md#score-eight-new-accounts). Keep new outcomes out of
the input until you can measure performance.

## Read the renewal design

Create `model.yaml` with the [renewal walkthrough](workflow.md#prepare-the-files).
The generated file uses JSON syntax, which is valid YAML. These two sections
show how the example separates fitting from evaluation. Keep the other sections
of the generated file when you make an edit.

```yaml
split:
  strategy: temporal
  validation_fraction: 0.2
  audit_fraction: 0.2
  gap_hours: 0
  group_by: account_id
  seed: 42
  training_window: expanding
tuning:
  mode: fixed
```

The example sorts observations by time. The model learns from the first 900
records. The next 300 measure performance. The last 300 stay separate for a
final audit. A gap can remove rows near the boundaries when outcomes arrive
late. Read the counts from the data check before relying on the percentages.

| Setting | What to decide |
| --- | --- |
| `purpose` | Which outcome matters, when you need the prediction and what you will use it for. |
| `data` | Which CSV to read, which fields identify one observation, the cutoff time and the totals you expect. |
| `split` | How to separate training, validation and audit observations. |
| `model` | Which algorithm to use, how to prepare its inputs and which parameters to fix. |
| `tuning`, `calibration` | Whether to compare parameter choices on training data or reserve a separate period to adjust probabilities. |
| `evaluation` | Which baseline, metric, minimum gain and sample size will govern the decision. |
| `explanation`, `monitoring` | Whether to examine a supported model's behavior or compare a later batch with a reference. |
| `execution`, `output` | How the run should execute, which reports to save and which small groups to withhold. |

## Make one change at a time

The renewal model allows up to 300 iterations for its solver to find a fit.
The [starter notebook](../examples/notebooks/start.ipynb) changes that limit to
400 and saves `revised.yaml`. This gives the solver more time to settle.
It does not add data or guarantee a better score.

Compare the two designs before submitting the [edited job](workflow.md#queue-the-edit).
Use a fresh request ID for the change. Keep the baseline, observation dates and
minimum gain fixed if you want to isolate the effect of the new setting.

For a parameter search, compare the candidates on progressively later parts
of the training period. Keep validation and audit outcomes out of that search.
For probability estimates, calibration learns a mapping from scores to observed
frequencies on a separate slice. Check the final probabilities on data the
mapping has never seen.

## Check your own file

Put the CSV beside the design. Keep identifiers and timestamps quoted in YAML.
Check the time at which **each value became available**. An invoice dated
Monday but posted Wednesday cannot inform a Tuesday prediction. Resolve
duplicate keys and unexpected totals before running the model.

[Prepare data](data.md) · [Check the source](workflow.md#inspect-the-source) · [Read the report](reports.md)
