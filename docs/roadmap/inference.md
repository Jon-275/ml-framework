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

### Check the single-use audit

The statistics row asks whether the frozen candidate reduces absolute error
in USD by at least 0.01 per entity. Compare the same snapshot and incumbent
at the January 1 cutoff using only features already available then. The first
outcome is one day later and the last is 109 seconds after that. All outcomes
mature by January 3. Review once on January 21. Keep the original seed 7,
1,000 whole-entity draws, exact ties and required groups. Use the measured
row reduction only to diagnose the effect of unequal histories.

| Scored pairs | Entities | Primary USD | Descriptive USD | Both lower bounds USD | Inference |
| --- | --- | --- | --- | --- | --- |
| 110 | 11 | −19/11 | +80/110 | −2 | Withheld |

One entity gains 1 on each of 100 observations. Ten others each lose 2 once.
All 110 eligible keys are present, with zero missing, immature or purged.
Group `all` has 11 entities. Group `absent` has zero and fails the minimum of
three. The lower bound also fails. The group check and primary estimate
both stand even if the descriptive estimate favors the candidate.

For a new study, retain the plan digest and reserve the final cohort before
tuning. Keep fitting and any calibration on separate earlier data. In a trusted
single-writer workspace use `ml_delivery.assessment.freeze` to persist the plan.
Freezing alone does not spend observations. Call `evaluate` once after matching
the complete frozen panel. Read a committed result with `recover` using the
original plan ID. A changed reference cannot reopen the same observations.
The enumeration check above exercises this sequence on disposable synthetic
data. It cannot establish that a cohort was untouched outside that workspace.

## Registered conditional error check

X03b supplements the [existing trials](sampling.md#n02c-results). Keep their
overlap, sparse-series, mixed-support and four-series null results separate.
The additional synthetic screen compares four designs in order. Each uses
128 panels of 40 clusters, two observations per cluster. Each panel has one
primary mean reduction per cluster, reference loss minus candidate loss.
Recommend only when the one-sided lower bound is positive and at least 0.10.
The controls below are engineering checks on this generator. They do not
qualify a confidence level for new populations.

Use NumPy PCG64 with SeedSequence `[270903, case, panel, stream]` and
zero-based indices. On stream 0 draw 40 standard normal effects, then 80
standard normal errors in cluster order. Add the effect and 0.25 times
the error to the true reduction. For the shock draw one fair sign first
(0 negative, 1 positive), replace the effect by 0.75 times that sign for
every cluster and use 0.01 times the error. Use stream 1 for 1,999 whole
cluster draws, taking the 100th ordered mean as the lower bound. Check
each indexed draw by counting multiplicities to within 1e−12.

| Case | True mean | Recommendation target | Lower-bound coverage |
| --- | ---: | --- | --- |
| Null | 0 | At most 5% | At least 88% |
| Benefit | 0.65 | At least 90% | At least 88% |
| Harm | −0.65 | Zero | At least 88% |
| Common shock | 0 | Withhold all before sampling | Unknown |

Require every supported panel and draw, no unplanned refusal and no redraw.
For the shock also compute the misleading bound under a deliberately false
independence declaration. Keep that diagnostic separate and require at least
one false recommendation. Report both denominators and 95% Wilson intervals,
unknown for no supported trials. The target worst-case half-width is 8.7
percentage points for 128 trials. Apply thresholds to observed rates only.
This precision cannot establish 5% error control.

Check subgroup safety separately on 60 binary observations against probability
0.5. Cross four or six harmed entities with independent or unconfirmed
sampling. Require five per group, no harm in either group and one look.
Verify both probability bins against outcomes. Keep a safe independent
control. For a two-entity ranking panel, count one-class draws as exclusions
without replacing them. These fixed diagnostics carry no population claim.

### Reproduce the conditional check

From a synced Python 3.12 checkout, keep every run in a fresh private
directory. The [runner](../../scripts/check_conditional_inference.py)
writes one JSON line per panel plus a start record, four case summaries
and the final disposition.

```sh
set -eu
umask 077
run=$(mktemp -d)
echo "$run"
.venv/bin/python -m scripts.check_conditional_inference > "$run/study.jsonl"
.venv/bin/python -m pytest -q tests/test_resampling.py tests/test_group_assessment.py
```

Require 512 panel records in order and a final `complete` record with
`passed` true. On a failure, retain the incomplete file, check the first
failed panel against the frozen seed and draw counts, and withhold inference.
Never replace a failed panel.

### Observations from the registered run

At `b47e419`, Python 3.12.16 and NumPy 2.5.4 produced the following counts.
The recommendation rates use all 128 panels per case. Parentheses give
95% Wilson limits. Coverage counts bounds at or below the true mean among
supported panels.

| Case | Supported | Recommended | Rate over all | Rate among supported | Coverage |
| --- | ---: | ---: | --- | --- | --- |
| Null | 128 | 1 | 0.78% (0.14–4.29) | 0.78% (0.14–4.29) | 124/128 |
| Benefit | 128 | 122 | 95.31% (90.15–97.83) | 95.31% (90.15–97.83) | 119/128 |
| Harm | 128 | 0 | 0% (0–2.91) | 0% (0–2.91) | 122/128 |
| Common shock | 0 | 0 | 0% (0–2.91) | Unknown | Unknown |

Each supported case used all 255,872 draws with zero exclusions. The
dependence check withheld all 128 shock panels before attempting their
255,872 draws. Falsely declaring independence on those same panels used
255,872 diagnostic draws and produced 69 false recommendations, or
53.91% (45.28–62.30). The observed screen passed its registered targets.
The shock result depends on declaring the dependence correctly.

In the separate ranking control, 486 of 1,000 draws contained only one
class, leaving 514 usable. In the six-entity harm control, the aggregate
Brier reduction was 0.15 and the small group lost 0.75. Among 30 scores
of zero, three outcomes were positive. Among 30 scores of one, 27 were
positive. The harm safeguard withheld the comparison. The four-entity
version also failed the group floor.
