# Read a renewal model result

A renewal team wants to rank accounts by their likelihood of renewing.
Run the [first model](../README.md#try-a-renewal-model) and keep the
output open. The example uses synthetic accounts and a binary outcome,
where 1 means renewed and 0 means did not renew.

This page uses the quick `demo` command. For the separate YAML example,
use [the workflow report](reports.md). Each example has its own model settings.

## How a score is calculated

The model uses usage, account value and segment. Logistic regression
combines the prepared features $x_j$ with learned weights $w_j$ and
an intercept $b$. It converts that sum into a score between 0 and 1.

$$
z=b+\sum_j w_jx_j,\qquad p=\frac{1}{1+e^{-z}}
$$

For example, $z=0$ gives $p=0.5$ and $z=\ln(4)$ gives $p=0.8$.
A higher score ranks an account higher for renewal. Before treating
0.8 as an 80% renewal rate, check whether roughly eight in ten comparable
accounts with that score actually renewed. This is a calibration check.

## Which rows count?

| Partition | Accounts | Use |
| --- | ---: | --- |
| Training | 900 | Learn preprocessing, model weights and the baseline renewal rate. |
| Validation | 300 | Compare rankings on accounts held out of training. |
| Audit | 300 | Keep outcomes sealed for a separate final review. |

The run saves 1,500 predictions. Only the 300 validation rows determine
the comparison. A baseline that gives every account the same score
cannot distinguish renewals from nonrenewals.

## Read the JSON in order

| Field | Example | Interpretation |
| --- | ---: | --- |
| `candidate.score` | 0.8737 | Validation ROC AUC for the fitted model. |
| `baseline.score` | 0.5000 | ROC AUC when all scores tie. |
| `decision.gain.gain` | 0.3737 | Candidate AUC minus baseline AUC. |
| `decision.gain.lower_bound` | 0.3413 | Lower estimate from paired resampling. |
| `decision.gain.events` | 143 | Number of accounts in the less frequent validation class. |
| `decision.status` | `eligible` | The comparison met the configured criteria. |

ROC AUC measures ranking. Pick one renewal and one nonrenewal at random.
Count 1 when the renewal ranks higher, 0 when it ranks lower and ½ for
a tie. The average over all such pairs is AUC. An AUC of 0.8737 does
not mean 87.37% of accounts were classified correctly.

The [example policy](../models/synthetic-renewal/policy.json) requires
at least 100 events and a lower bound of 0.02 AUC. It uses 1,000 resamples.
The run clears both thresholds. A one-class sample cannot establish AUC.
Check `usable_resamples` and any warnings when support is sparse.

## Decide what to do next

- **Eligible** means the result merits review. The demo contract is a draft.
  It can train, but it cannot become the active scoring model.
- **Retain** means the comparison favors keeping the reference under the
  configured rule. Review the gain and the uncertainty bound.
- **Blocked** means evidence or a required check is missing. Read the
  reason and correct the input or evidence before trying again.

For a different question, change the outcome and comparison rule
together. A team targeting churn needs a high risk score for
nonrenewal. For a binary renewal score, $1-p$ reverses the ranking once.

[Score eight accounts](lab.md#score-eight-new-accounts) · [Compare errors](compare.md) · [User guide](README.md)
