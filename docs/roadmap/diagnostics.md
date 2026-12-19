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
