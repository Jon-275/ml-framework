# Trace a Ridge prediction

Use this private diagnostic to check one prediction from the built-in
Ridge regression pipeline. Keep the original model, score and input
revision together. Individual contributions can reveal sensitive data.
Limit access to approved reviewers.

From the locked Python 3.12 checkout, run the synthetic check offline.

```sh
devloop tasks verify --task ridge-diagnostics
```

The [tests](../../tests/test_diagnostics.py) exercise
[the engine](../../packages/ml_framework/src/ml_framework/diagnostics.py)
without opening a live workspace. To inspect your own trusted in-memory
fit, pass its original contract and one normalized row of feature columns
to `ml_framework.diagnostics.explain(contract, model, row)`. Leave out
identifiers, labels and frame metadata. Verify the fit's origin separately.
Compatible preprocessing and model settings cannot prove artifact identity.

For an `Explanation`, use `names(field)` for all transformed names,
`source(name)` for the reverse lookup and `total(field)` for the signed
sum in target units. Names such as `x[1]` refer to positions within
this fit. Encoded display names can collide or disclose training values.

## Check the arithmetic

At `452b7f1` on December 19, 2026 UTC, ten diagnostic cases passed.
The mixed fixture used alpha 1 and four training rows. Inputs were
(0, A), (0, B), (2, A), (2, B), with targets 8, 2, 18, 12.
Centering and scaling give the numeric term 4 × (x − 1). The intercept
is 10, the prediction when all transformed inputs are zero.

| Input | Numeric term | Group term | Prediction |
| --- | ---: | ---: | ---: |
| 2, A | 4 | 2 | 16 |
| Missing, B | 0 | −2 | 8 |
| 0, unseen | −4 | 0 | 6 |

The training median replaces missing x. An unseen group gives all-zero
indicators. Each transformed value times its coefficient contributes one
term. The intercept plus all terms must match the fitted prediction
within 1e−10 absolute or relative tolerance. The tests also check each
term independently. A correct sum alone can hide a swapped field.

## When a result is withheld

A `Withheld` result contains one reason and no partial explanation.

| Reason | What to check |
| --- | --- |
| `unsupported_model` | Check the catalog ID and use the built-in regression pipeline. |
| `invalid_row` | Supply exactly one row with the declared feature names. |
| `unverified_mapping` | Check the fit, original schema, transform steps and coefficient width. |
| `calculation_failed` | Check input types, missing values and category rules in private. |
| `prediction_mismatch` | Compare the prediction and model revisions before retrying. |

Keep the original score and its provenance. Never substitute zeros for a
withheld explanation. The terms describe one fitted prediction. They
establish neither stability across fits nor causal effects.

At `b113d61`, 12 cases passed. The two additional checks refuse malformed
column names and a shifted category boundary even if the prediction
and total width stay unchanged. This depends on the fitted encoder’s
block widths in the locked version. Recheck after an upgrade.

## Check stability on later hours

The same prediction can assign different contributions to correlated
fields. To repeat this test, follow the [public input guide](public-inputs.md)
for the pinned `hour.csv` from [Hugging Face](https://huggingface.co/datasets/t22000t/bike-sharing-tabular).
Only the bike file is required. The source is H. Fanaee-T,
[Bike Sharing](https://doi.org/10.24432/C5W894), UCI (2013), CC BY 4.0.
The study derives calendar features and reports aggregate changes.

From the locked checkout run the [study](../../examples/explanation_stability.py).
The command reads local data and prints JSON. It saves no models.

```sh
uv run --locked python -m examples.explanation_stability
devloop tasks verify --task explanation-stability
```

On December 19, 2026 UTC, `6ffeb16` reproduced these results. The source
checks reconcile all 17,379 hours and leave 165 absent hours missing.
We trained on the 4,250 observed hours from January through June 2011.
The diagnostic used all 31 July noons on the source clock. It excluded
13,098 other observed hours. Later outcomes enter source checks only.

Three Ridge fits used alpha 1 and the same training rows. The first
used calendar fields. The second added an exact copy of the working-day
indicator. The third used the original fields with training counts
permuted once using seed 42. No fit used weather or rental components.

### Mean absolute changes in rentals per hour

Each comparison uses the first fit as its reference. The term columns
compare contributions assigned to the working-day field. The pair
column combines both copies before comparing. Results are rounded to
four decimal places. Each hour represents one distinct date.

| Slice | Dates | Duplicate prediction | Original term | Pair | Shuffled prediction | Shuffled term |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All noons | 31 | 0.0036 | 0.3811 | 0.1000 | 70.9768 | 0.2221 |
| Working noons | 20 | 0.0030 | 0.3811 | 0.1000 | 71.5502 | 0.2221 |

The working subset overlaps the full sample. All 93 explanations were
available. The one holiday noon fell below the predeclared five-date
minimum, so the report gives only its count. If any fit withholds an
explanation, the affected slice lists the first refusal per incomplete
hour and omits all means. Check the input revision and refusal reasons
before repeating the study.

Duplicating a field moved its individual contribution much more than
the prediction. Combining the pair reduced the discrepancy. The
permutation changed predictions substantially. One permutation gives
no significance test. These are descriptive sensitivity checks.
They establish neither causality nor forecast accuracy and authorize
no action.
