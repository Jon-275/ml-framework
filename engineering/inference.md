# Check a paired comparison

Compare the same observations under both methods. When lower loss is
better, subtract the candidate loss from the reference loss. A positive
difference favors the candidate.

## Choose the unit before comparing methods

Suppose one entity saves a dollar on each of 100 observations. Ten other
entities each lose two dollars once. Giving every row equal weight yields
$(100-20)/110$ dollars of savings per row. Giving each entity equal weight
yields $(1-20)/11$ dollars per entity, a loss.

The [worked assessment](../tests/test_paired_inference.py) uses the entity
as its primary unit. It resamples 11 whole entities with replacement
1,000 times. In draws without the long history, every sampled entity loses
two dollars. Both lower bounds reflect that risk.

| Rows | Entities | Gain per entity (USD) | Gain per row (USD) | Lower bounds (USD) | Inference |
| --- | --- | --- | --- | --- | --- |
| 110 | 11 | −19/11 | +80/110 | −2 | Withheld |

One required group has no observations, and the lower bound falls below
the required gain of $0.01$ dollars per entity. Keep the row result as
a diagnostic. Switching units after seeing the result would change the
question.

## Count how often a method wins

A sign test asks whether wins are more frequent than losses. It ignores
the size of each difference. Count wins $w$ and losses $l$, exclude exact
ties and set $n=w+l$. Under the null hypothesis, each independent
non-tied unit has probability $1/2$ of a win. For one prespecified
outcome the one-sided probability of at least $w$ wins is

$$
p=2^{-n}\sum_{k=w}^{n}\binom{n}{k}.
$$

The following hand calculations use a threshold of 0.05. The example
with two outcomes has no rule for multiple testing, so it reports
counts only. An all-tie sample has no informative observations.

| Case | Outcomes | Wins | Losses | Ties | Probability | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Wins | 1 | 7 | 1 | 0 | 9/256 | Reject |
| One tie | 1 | 6 | 1 | 1 | 1/16 | Do not reject |
| Balanced | 1 | 4 | 4 | 0 | 163/256 | Do not reject |
| All ties | 1 | 0 | 0 | 8 | Withheld | Descriptive only |
| Family | 2 | 7 | 1 | 0 | Withheld | Descriptive only |

Seven gains of one and one loss of ten give seven wins but a mean gain
of $-3/8$. Check both frequency and magnitude before changing a decision.
The [enumeration test](../tests/test_paired_inference.py) checks the table
by counting all possible sign patterns.

[Compare interventions](experiments.md) · [Engineering guide](README.md)
