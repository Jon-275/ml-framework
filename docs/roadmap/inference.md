# Choose the claim before comparing models

M09c limits each study to one predeclared primary comparison at one final review.
Choose the outcome, baseline, model, horizon, unit, direction and method before
seeing final outcomes. Freeze the roster and tie rule. Use the [sampling plan](sampling.md)
to check dependence, exclusions and the history available to each model.

## Method registry

| Question | Method | Limit |
| --- | --- | --- |
| How large is the mean loss reduction per independent cluster? | [Experimental paired cluster interval](sampling.md#check-a-paired-cluster-interval) | One-sided lower bound. Withhold for any blocker. The 30-cluster floor has no coverage guarantee. |
| How often does the candidate win among independent units without a tie? | Exact paired sign test below | Review example only. Every untied unit counts once, regardless of gain size. |
| How was a historical comparison computed? | [Assessment and promotion rules](sampling.md#what-the-existing-functions-measure) | Preserve the original weighting, bound and blockers when replaying a receipt. |

These are review rules. They add no runtime claim, change no receipt and grant
no promotion or release approval. A predictive comparison cannot establish a
treatment effect. [Check how the action was assigned](experiments.md).

## Review one endpoint

1. Match both losses to every frozen unit exactly once. Stop on an incomplete
   pair, a repeated ID, a changed rule, an immature label or unsupported dependence.
   Retain the counts and reasons. Missing outcomes are never ties.
2. For the sign test, require independent units from the same population with
   a common conditional win probability. Use one paired loss per unit. Count
   reference loss minus candidate loss above zero as a win, below zero as a loss
   and exactly zero as a tie at the declared measurement precision.
3. Keep ties in the population count. Condition on the number of untied pairs.
   With no untied pairs, report counts only. Otherwise test whether the conditional
   win probability exceeds one half. Under the null it is at most one half.
   Compute the upper tail at one half, including the observed number of wins.
   Reject the null only if the one-sided p-value is at most 0.05.
4. Report all counts, the chosen method and its limits. Failure to reject leaves
   the question open. A high win rate can accompany a worse mean loss.

## Decline a family of claims

There is no reviewed correction for multiple endpoints or repeated looks.
If several outcomes, models, slices, directions or horizons could decide the
claim, withhold the whole family. Report descriptive counts and estimates
without inferential labels. With one primary comparison fixed in advance,
other summaries remain descriptive. Never substitute a favorable secondary
result for a failed primary one. Record deviations and require a new protocol
and fresh final data before another confirmatory comparison.

## Check the arithmetic

Each row is a separate synthetic exercise. Eight independent units each have
reference loss of one point. In **Wins**, seven candidate losses are zero and
one is 11. In **One tie**, change one zero to one. **Balanced** uses four zeros
and four twos. **All ties** uses eight ones. **Family** repeats the first panel
for two proposed primary outcomes. Counts in that row are per outcome.

| Case | Endpoints | Wins | Losses | Ties | Upper tail | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Wins | 1 | 7 | 1 | 0 | 9/256 | Reject |
| One tie | 1 | 6 | 1 | 1 | 1/16 | Do not reject |
| Balanced | 1 | 4 | 4 | 0 | 163/256 | Do not reject |
| All ties | 1 | 0 | 0 | 8 | Withheld | Descriptive only |
| Family | 2 | 7 | 1 | 0 | Withheld | Descriptive only |

At the null boundary, eight untied pairs give 256 equally likely sign patterns.
Eight patterns have seven wins and one has eight. Despite the small upper tail,
mean gain is (7 − 10) / 8 or −3/8 point. With one tie, seven untied pairs give
(7 + 1) / 128 or 1/16. The balanced null example gives
(70 + 56 + 28 + 8 + 1) / 256 or 163/256.

From a synced Python 3.12 checkout, run the [enumeration check](../../tests/test_paired_inference.py).

```sh
uv run --locked python -m pytest -q tests/test_paired_inference.py
```

On December 19, 2026 UTC, the local automated review matched all five rows by
enumerating sign patterns for eligible cases and checking both refusals.
If counts or decisions disagree, withhold the result and reconcile the original
pairs, direction and tie rule before interpreting it.

## Freeze the six enhancement replays

Use the [study register](../../tests/fixtures/studies.csv) and the independently
[pinned test](../../tests/test_study_designs.py) before repeating these comparisons.
These are retrospective checks with known answers. They cannot confirm a new
hypothesis. Each row allows one primary endpoint at one look. Compute reduction
as reference loss minus candidate loss. For wins subtract reference hits from
candidate hits. Zero is a tie. A group at its harm limit passes that safeguard.

Use the [pinned public sources](public-inputs.md), [first close and unequal
histories](pilots.md) and [synthetic cases](enhancements/README.md#use-the-right-comparison).
For the bike study sort by source clock and use only the seven calendar fields.
Keep forest, unconditional median and signed errors descriptive. For GTM break
ties by ascending source ID and count missed and immature cases separately.
For the three-series diagnostic enumerate every sign combination using the
demo policy. The four-series minimum is a synthetic test setting. It conveys
no guarantee of coverage. Keep the original bounds for historical comparisons.

Freeze roster, input revision, feature times, sampling rule, model and reference
before scoring. Reject changed inputs or an additional look. Record a new study
for any change and preserve the first result. No comparison approves an action.

### Check the original observations before scoring

From the locked development checkout run
`.venv/bin/python scripts/check_repeated_measures.py`. The
[replay](../../scripts/check_repeated_measures.py) uses
[`frozen_panel`](../../packages/ml_framework/src/ml_framework/evidence.py)
to check the separately retained plan and prediction digests. Pass every
proposed primary pair of metric and weighting. Only `(("mae", "entity"),)`
matches this study. Each of the 110 predictions must match its original key,
outcome, candidate and reference. Reordered submissions return to the frozen
roster order before either calculation.

Expect −19/11 USD per entity and +80/110 USD per row across 11 entities.
The row figure is descriptive. Both lower bounds are −2 USD and population
inference stays withheld. On a mismatch, compare the original roster, unit,
source revision, training cutoff, feature availability and outcome times
before retrying. Keep the [original pins](pilots.md#m27b--reproduce-the-unequal-history-study)
unchanged. Use the matching source and wheels for a historical replay.
This in-memory check cannot verify upstream availability or track prior looks.
