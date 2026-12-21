# Is the improvement large enough?

Compare both methods on the same observations. Decide in advance what
counts as an independent unit, which direction is better and the smallest
improvement worth acting on. A lower average error can still leave too
little evidence for a change.

## Measure expense error

From a [source checkout](install.md#run-the-examples-from-source), run
the [monthly expense example](../examples/compare_predictions.py).

```sh
.venv/bin/python -BI examples/compare_predictions.py
```

Six business units each submit one estimate. For the first unit, actual
spending is 100 dollars. The reference predicts 105 and the candidate
predicts 102. Each of the other five units has the same pair of errors.

Mean absolute error (MAE) averages the distance between the prediction
$\hat y_i$ and the actual amount $y_i$.

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat y_i-y_i|
$$

| Quantity | Dollars per unit |
| --- | ---: |
| Reference MAE | 5 |
| Candidate MAE | 2 |
| Gain | 3 |

The improvement exceeds the required dollar per unit. The result still
lists `insufficient independent units` because only six of the required
ten units contributed. Additional months from those six units would
increase the row count without adding independent units.

## Measure probability error

For a binary event, the Brier loss is $(p-y)^2$. The score is the
average of these losses. Smaller values are better. In the
[probability example](lab.md#check-a-probability-comparison), the candidate
assigns 0.85 when the outcome is 1 and 0.15 when it is 0. Both give
the same loss.

$$
(0.85-1)^2=(0.15-0)^2=0.0225=2.25\times10^{-2}
$$

The reference always predicts 0.5, so its loss is 0.25. The gain is
$0.25-0.0225=0.2275$. This is an absolute difference in Brier score.
A ranking metric such as [AUC](models.md#read-the-json-in-order)
answers a different question.

## Account for repeated observations

In a matched assessment, average losses **within each entity** first.
For entity $i$, subtract the candidate’s mean loss from the reference’s
mean loss. Average the resulting differences $d_i$ across $m$ entities.

$$
G=\frac{1}{m}\sum_{i=1}^m d_i
$$

If account A has nine observations with average gain 0.10 and B has
one with gain −0.10, the equal-account gain is zero. Averaging all ten
rows would give 0.08 and let A dominate the result.

To check uncertainty, the assessment samples whole entities with
replacement, keeps each pair together and recalculates $G$. The example
uses 1,000 draws. The fifth percentile uses the lower observed value
when it falls between two draws. It must be positive and meet the
required gain. Row, unit, class and group checks must also pass.

If the same event affects many entities, such as a regional outage,
resampling individual entities can understate uncertainty. Review the
grouping and hold the decision when independent evidence is scarce.

[Save a final assessment](audit.md) · [Compare at fixed capacity](decisions.md) · [User guide](README.md)
