# Choose a sampling unit before comparing models

Record the population, primary outcome, scoring rule, reference, unit, horizon,
training cutoff and outcome maturity rule before fitting. State whether a randomly
selected entity, observation or series should count equally. Freeze the complete
evaluation roster and required groups. Keep observations paired when resampling.

## What the existing functions measure

| Question | Point estimate | Resampling unit |
| --- | --- | --- |
| How much does a typical entity gain? | [Assessment](../../packages/ml_framework/src/ml_framework/assessment.py) averages reference loss minus candidate loss within each entity, then averages entities | Whole entity, including all periods |
| How much does a typical observation gain? | [Tabular promotion](../../packages/ml_framework/src/ml_framework/promotion_evidence.py) averages paired loss differences across rows | Sample whole entities when keys are declared. Use rows only when independent |
| How does ranking quality change? | Recompute the candidate and reference ranking scores on the same panel and subtract the reference | Use the same sampled history counts for both rankings |
| How much does a typical forecast series gain? | Average paired reductions in mean absolute scaled error across series | Whole series, preserving the time order within each |

For the [unequal-history study](pilots.md), ten entities each lose 2 on one event.
Another gains 1 on each of 100 events. Entity weighting gives (−20 + 1) / 11 or
−19/11. Row weighting gives (−20 + 100) / 110 or +80/110. Both comparisons have
11 units. The first answers the declared study question. Choosing the second after
seeing the signs would reverse the conclusion.

Assessment reports the lower empirical fifth percentile using the lower order statistic.
Promotion uses the policy alpha, linear quantile interpolation and a bound capped at the
point estimate. Store the seed or seed material, draw count and method with each result.
Preserve both conventions for old receipts. Neither calculation tests independence.

## When to withhold inference

Review these conditions before using any method. The experimental interval below
checks the submitted pairs and declarations. Legacy methods retain their original checks.

- Require independent sampling units, or a declared independent cluster that contains
  every related row. A center, account or series ID cannot rule out common shocks,
  shared customers or overlapping outcome windows. If dependence crosses clusters
  or the sampling design is unknown, report descriptive counts and decline inference.
- Reject repeated or missing pairs. Count and explain immature labels, unavailable
  features and missing outcomes before scoring. Preserve the original denominator.
  Never fill a missing outcome with zero or exclude a difficult group after scoring.
- Record attempted, usable and excluded draws by reason. A one-class ranking draw
  cannot contribute a paired ranking comparison under the current promotion rule.
  Preserve legacy behavior. Withhold a new inferential claim if any required draw
  is undefined or counts cannot be reconciled. Never resample until a desired count passes.
- Report all existing blockers. Use one primary endpoint. Keep other groups and
  horizons descriptive. [Decline joint claims](inference.md) across endpoints and
  repeated looks. A predictive gain establishes no treatment effect.

## Check a paired cluster interval

Use the experimental [resampling module](../../packages/ml_framework/src/ml_framework/resampling.py)
for one predeclared loss difference. It runs in memory. Existing assessment and promotion
results keep their original methods. With Python 3.12 after `uv sync --locked`, run
this synthetic example from the repository root.

```sh
uv run --locked python - <<'PY'
from ml_framework.resampling import ClusterPlan, Member, PairedLoss, cluster_interval

roster = tuple(Member(f"row{i}", f"site{i}") for i in range(30))
plan = ClusterPlan(roster, "site", "independent", "points", (33, 5))
pairs = tuple(PairedLoss(member, i, 0) for i, member in enumerate(roster))
result = cluster_interval(plan, pairs)
print(result.gain, result.lower_95, result.usable, result.blockers)
print(cluster_interval(plan, pairs[:-1]).blockers)
PY
```

The reference loss averages 14.5 points and the candidate loss is zero. Expect a
gain of 14.5, a one-sided lower bound near 11.93, 1,999 usable draws and no blockers.
Removing the last observation gives `missing pair` and withholds both estimates.

Freeze unique observation IDs and cluster assignments before scoring. The first
appearance of each cluster in the roster sets sampling order. Observed pairs may
arrive in any order. Use finite Python floats or exactly representable integers,
a common loss unit and a nonempty tuple of unsigned 32-bit seed words. Use public
labels and seed material because the result repeats them. The caller checks
source completeness, identity aliases, outcome maturity and independence.
Declare `unknown` or `common_shock` when independence cannot be justified.

Check all blockers. Compare roster and submitted row counts with the number of
distinct IDs matched on cluster with a usable loss difference. A repeated pair
blocks inference even if counts match by ID. Clusters count distinct valid roster
assignments. Preflight refusals attempt zero draws. An overflow during sampling
counts as an excluded draw. Any exclusion or draw count mismatch withholds the
bound. Correct inputs against the frozen roster and retain the failed result.
Never discard rows or replace seeds to obtain a bound.

## Frozen M09b experiment

Assess one-sided coverage on synthetic paired reductions with known mean. This design
covers independent clusters with dependent observations inside each cluster. General
serial dependence, spatial dependence and cross-cluster shocks remain unsupported.
Do not use these simulated observations to tune a model.

1. Use NumPy PCG64 with a SeedSequence built from 270901, case index, replication
   index and stream index, all zero-based. Use stream zero for data and one for
   bootstrap draws. Run 2,000 independent replications per case and 1,999 paired
   bootstrap draws per replication. Record versions and all refusals.
2. Use 100 independent clusters. Compare four cases in order, crossing a true gain
   of 0 then 0.25 with a history length of one then eight. For each replication
   draw 100 independent standard normal cluster effects, then an independent standard
   normal residual per observation in cluster order. Add the true gain, cluster effect
   and half the residual. If losses are needed, set reference loss to the positive
   part of the difference and candidate loss to the positive part of its negative.
3. Average within clusters and weight clusters equally. Resample 100 clusters with
   replacement per draw. Use the lower fifth percentile as in assessment. Require
   independent reference arithmetic within 1e−12 on identical sampled indices.
   Require the fraction of lower bounds at or below truth to lie in [0.93, 0.97]
   separately in each case. Report the fraction above zero under both effects.
   A refusal in a supported case fails the experiment.
4. Negative controls use a single cluster, fewer than 30 clusters, repeated pairs,
   an undeclared cluster key or a declared common shock across clusters. Require
   refusal of inference in every case. Thirty is an experimental floor. These
   cases provide no general minimum sample size.

If a case fails, retain the run, withhold the claim and register any revised method
under a new design before drawing new data.

## M09b coverage results

On December 19, 2026 UTC, the local automated review ran the frozen design once
at `3c18f86` with Python 3.12.16 and NumPy 2.5.4. Each row reports 2,000 replications
with 100 independent clusters. Coverage counts lower bounds at or below truth.
The final column gives the largest absolute difference in loss units across
the point estimate, every draw and the lower bound, rounded to four significant digits.

| True gain | Rows per cluster | Coverage | Bound above zero | Max difference |
| --- | --- | --- | --- | --- |
| 0.0 | 1 | 1,874 (93.70%) | 126 (6.30%) | 3.331e-16 |
| 0.0 | 8 | 1,900 (95.00%) | 100 (5.00%) | 2.22e-16 |
| 0.25 | 1 | 1,887 (94.35%) | 1,469 (73.45%) | 4.441e-16 |
| 0.25 | 8 | 1,881 (94.05%) | 1,599 (79.95%) | 3.331e-16 |

All four cases met the registered 1,860 to 1,940 coverage count and 1e−12 arithmetic
limits. Each case used all 3,998,000 attempted draws with zero exclusions or
refusals. The [reference calculation](../../scripts/check_cluster_interval.py)
averaged reductions separately, counted cluster multiplicities on identical indices
and selected the 100th smallest draw. All five negative controls refused before sampling.

The shortest null case produced positive bounds 6.30% of the time. The nominal
95% bound does not guarantee exact coverage. These results apply only to the four
synthetic designs. Coverage at the 30-cluster floor remains untested.

Run `devloop tasks verify --task cluster-interval` for the [routine checks](../../tests/test_resampling.py).
For a separate reproduction, use a clean synced checkout at the recorded revision.
This writes aggregate records to a fresh private directory. Keep failed runs.

```sh
run=$(mktemp -d) && (
  umask 077
  echo "$run"
  git rev-parse HEAD > "$run/revision" &&
  uv run --locked python scripts/check_cluster_interval.py > "$run/results.jsonl" 2> "$run/errors"
)
```

Require exit zero, the start record, all controls, four ordered case records and
a final `complete` record with `passed` true. Inspect refusals and incomplete logs
before proceeding. Retry only an operational interruption with the unchanged design.

### Arithmetic review after the experiment

Separate tests exposed a sign reversal at the recorded revision. Give each
of 30 clusters three reference and candidate pairs in points, (10¹⁸, 2),
(0, 10¹⁸) and (1, 0). Subtracting in floating point lost the 2 and returned
+1/3 for both gain and bound. The correct result for both is −1/3.

Use the correction in `dbcea44` for new work. It keeps exact fractions of
the submitted numbers through cluster and overall averaging. When converting
cluster means to floats can affect a draw near zero, it recomputes that draw
from the fractions on the same indices. This can cost more on extreme inputs.
The registered cases used one zero loss per pair. The table records the original
run only. The automated review checked the correction separately with synthetic regressions,
including cancellation across clusters and a continuous random stream across batches.

The revised runner distinguishes I/O failures (`io`) from computation failures
(`computation`) when output remains writable. A missing final record still means
an incomplete run. Confirm the cause before any retry.

## Reproduce the weighting check

From the synced checkout run the following tests.

```sh
uv run --locked python -m pytest -q tests/test_assessment_engine.py -k equal_entity
uv run --locked python -m pytest -q tests/test_entity_evidence.py tests/test_promotion_evidence.py
```

On December 19, 2026 UTC, the automated M09a review compared both existing functions
with the same 110-row panel. Both signs matched within 1e−12. Both functions counted
11 units. All requested tabular draws were usable. M09b tested the design after this check.

## Count independent forecast series

Run `.venv/bin/python -m examples.sparse_series` in the locked development
checkout to see why 216 forecast events can give weak evidence. The
[synthetic replay](../../examples/sparse_series.py) enumerates three independent
series, three successive origins and 24 hours per origin. Each series has
one fair sign for all 72 hours. Its gain in mean absolute scaled error (MASE)
is +0.5 or −0.5 relative to reference error 1. The expected gain is zero.

The [demo policy](../../packages/ml_delivery/src/ml_delivery/forecast_demo.py)
requires 100 events and a lower bound of at least 0.05 MASE. The bound uses
1,000 paired draws of whole series and the linear fifth percentile capped at
the observed gain. The panel digest and the two synthetic vectors of scaled
errors determine the seed. The output includes every decision.

| Series signs in order | Mean gain | Lower bound | Legacy decision |
| --- | ---: | ---: | --- |
| −−− | −1/2 | −1/2 | Retain |
| −−+, −+−, +−− | −1/6 | −1/2 | Retain |
| −++, +−+, ++− | +1/6 | −1/6 | Retain |
| +++ | +1/2 | +1/2 | Eligible |

Expect one eligible panel out of eight equally likely panels (12.5%).
This fraction describes only this zero-mean experiment. Eligibility grants
no authority to activate a model. If counts or bounds differ, withhold the
comparison and check the [eight cases](../../tests/test_promotion_evidence.py)
and the [original demo](../../tests/test_forecast_cli_ux.py) against the
matching locked versions.

### Withhold a recommendation on sparse evidence

For an optional review, run the [synthetic checks](../../tests/test_forecast_support.py)
and print the original estimates beside their new support status. The review uses synthetic inputs.
The activation tests also create disposable local workspaces.

```sh
.venv/bin/python -m pytest -q tests/test_forecast_support.py
.venv/bin/python - <<'PY'
from examples.sparse_series import support_reviews
for item in support_reviews():
    print(item.events, item.series, item.gain, item.legacy_lower_bound, item.status, item.blockers)
PY
```

Expect eight withheld recommendations for insufficient independent series.
All eight retain their original gains and lower bounds. The [study](inference.md#freeze-the-six-enhancement-replays)
requires four independent series, a synthetic setting without a coverage guarantee.
At four series a constant gain of 0.5 passes and a loss of 0.5 retains the reference.

Before scoring, retain the digest of the [ForecastSupportPlan](../../packages/ml_framework/src/ml_framework/promotion_evidence.py)
with the automatic forecast policy digest, both artifact identities, full series roster,
windows (cutoff, first target, last target), observations per series per window,
dependence and minimum series. Keep the completed decision digest independently.
Use `review_forecast` with those two digests and the original policy, evaluation
records and decision. The check requires equal-length folds and replays the runner's
paired draws from per-series fold means. A mismatched digest, forecast schedule or
bound stops review. Reconcile the original records before retrying.

Zero-scale exclusions never count toward support. Unknown dependence, cross-series
shocks or overlapping target windows withhold the recommendation. Inspect all
blockers and the original reason. Verify the independence assumption and upstream
inputs separately. A recommendation grants no approval or activation.

### Require support before a forecast switch

Stop all older writers and back up the private workspace. With the updated
packages installed, use [require_forecast_support](../../packages/ml_delivery/src/ml_delivery/releases.py)
before training. This permanently binds the model ID to a single policy,
dataset schema, forecast specification, backtest design, roster including
exclusions, dependence declaration and minimum. Confirm the series are
independent before declaring them so. A count cannot establish independence.

The example writes only to a temporary directory. Run from the locked checkout.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from ml_delivery.forecast_demo import forecast_model, forecast_policy, panel_spec
from ml_delivery.releases import require_forecast_support
from ml_framework.forecasting import BacktestPlan

with TemporaryDirectory() as root:
    rule = require_forecast_support(
        Path(root), forecast_model(panel_spec(), "naive"), forecast_policy(min_events=10),
        BacktestPlan(audit_steps=168), series=("meter-000", "meter-001"),
        min_series=4, dependence="independent",
    )
    print(rule.kind, rule.min_series, len(rule.series))
PY
```

Expect `forecast-support 4 2`. The [activation checks](../../tests/test_forecast_support.py)
exercise this shortfall and a four-series control. Keep the rule digest.
The usual promotion, CLI and scheduler paths bind each completed run and
actual reference before rescoring. Check `support.blockers` and `activated`.
Even if `decision.status` is eligible, insufficient support leaves the
incumbent unchanged. A scheduled comparison may complete without switching.
Support grants no enrolled authority or reserved review.

Earlier receipts keep their original bytes and unknown support. Use
`ReleaseRegistry.receipt` with the original operation ID and binding for
historical readback. Calling `promote_run` also checks the runtime. After an
upgrade that check can refuse the same operation. Inspect the original backup
with its matching software in isolation. Use a fresh run ID and operation ID
for a new comparison. Rollback
requires a predecessor approved under the same rule. On mismatch suspend
the schedule, restore verified evidence and retry the original operation.
Do not resume an older writer or lower the rule to clear a refusal.

## Frozen N02c forecast trial

First repeat [M09b](#frozen-m09b-experiment) unchanged, including its separate
coverage limits and negative controls. Then challenge the four-series rule
using the [demo policy](#count-independent-forecast-series). These synthetic
trials assess a decision rule. Do not use them for tuning or approval.

Use 1,000 replications per design, in table order, with zero-based design and
replication indices. Use NumPy PCG64 with SeedSequence words
`[270902, design, replication]`. For the mixed case first draw a uniform
integer in [0, 2) to select 3 or 24 series respectively. Use series IDs
`s00`, `s01` and so on. Each series draws one independent uniform deviation
in [−0.5, 0.5), except that the shock case shares one draw and the floor
case draws independent fair signs of magnitude 0.5 instead. Add truth to
obtain reference minus candidate MASE. Reference error is one. Repeat the
same errors over three successive 24-hour windows starting after January 1,
2026 at midnight UTC, stepping origins by 24 hours or by 12 in the overlap case.

| Design | Series | True gain | Acceptance on this design |
| --- | ---: | ---: | --- |
| Null | 24 | 0 | False recommendations at most 5% |
| Useful | 24 | +0.25 | Power at least 85% |
| Adverse | 24 | −0.25 | At most 1% recommendations |
| Shared shock | 24 | 0 | Withhold every trial |
| Overlap | 24 | 0 | Withhold every trial |
| Sparse | 3 | 0 | Withhold every trial |
| Mixed null | 3 or 24 | 0 | Withhold exactly the sparse trials, false recommendations at most 5% among supported trials |
| Floor null | 4 | 0 | Recommendation rate within 3 percentage points of 1/16 |

For each case pin the synthetic forecasters by the canonical digest of
`["forecast-trial", design, role]` for roles `candidate` and `reference`.
Freeze the support plan before generating the series errors. Supply the
digest of `[270902, design, replication]` as the synthetic panel identity.
Use the runner's seed from the panel and two artifact digests, 1,000 paired
series draws and the production linear 5% lower bound capped at the estimate.
Check the recorded gain and bound against independent arithmetic on identical
indices within 1e−12. Reject changed historical estimates, missing or invalid
trials, unexpected refusals, exclusions or a substituted reason. Count every
attempt. Never redraw a failed case.

Report the recommendation rate over all and separately over supported trials.
Use two-sided 95% Wilson intervals for binomial uncertainty, with unknown for
an empty denominator. Target a worst-case half-width of 3.1 percentage points
for 1,000 trials and 5 points for the supported mixed case. Apply acceptance to
point estimates, separately by case. Report legacy eligibility and bound
coverage descriptively. The floor case checks frequency against the all-positive
outcome under this two-point distribution. It does not establish 5% error
control. Preserve failures and withhold any claim for a failed design.

### Reproduce the support trial

Run from the locked Python 3.12 checkout on an idle host. These commands
write aggregate records in a new private directory. Keep incomplete runs.

```sh
set -eu
umask 077
run=$(mktemp -d)
echo "$run"
git rev-parse HEAD > "$run/revision"
.venv/bin/python scripts/check_cluster_interval.py > "$run/cluster.jsonl"
.venv/bin/python -m scripts.check_forecast_support > "$run/forecast.jsonl"
```

Check for a start record, all cases in order and a final `complete` record
with `passed` true in each file. The [forecast runner](../../scripts/check_forecast_support.py)
calls the production gain, decision and support review with fixed synthetic
errors. No model is trained. The independent calculation counts series
multiplicities for the same draws. See [denominator and control tests](../../tests/test_paired_inference.py).
If results disagree, check the original revision, lock, seeds and complete
logs before interpreting any comparison.

### N02c results

The [cluster replay](enhancements/cluster-replay.jsonl) at `725aa02` reproduced the four
[M09b coverage counts](#m09b-coverage-results) with Python 3.12.16 and
NumPy 2.5.4. All five refusal controls passed before drawing. All 15,992,000
requested draws were usable. The largest arithmetic difference was below
5 × 10⁻¹⁶.

The four-series floor admitted **68 false recommendations in 1,000 trials**
under the two-point null. This agrees with the registered 1/16 benchmark
within three percentage points and exceeds 5%. Even a correctly enforced
series floor cannot guarantee the nominal error rate. At 24 independent
series with uniform deviations the false recommendation rate was 0.8% and
power at a gain of 0.25 MASE was 96.7%.

The [forecast run](enhancements/forecast-trials.jsonl) at `9866fc4` met
each design's target. Each row covers 1,000 trials. The first count is
eligibility under the original demo policy. Rates show recommendations
after the support check, with 95% Wilson limits in parentheses. Coverage
counts the original lower bounds at or below truth, including withheld cases.

| Design | Legacy eligible | Supported | Withheld | Recommended | Rate over all | Rate among supported | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Null | 8 | 1000 | 0 | 8 | 0.80% (0.41–1.57) | 0.80% (0.41–1.57) | 95.2% |
| Useful | 967 | 1000 | 0 | 967 | 96.70% (95.40–97.64) | 96.70% (95.40–97.64) | 94.3% |
| Adverse | 0 | 1000 | 0 | 0 | 0.00% (0.00–0.38) | 0.00% (0.00–0.38) | 95.6% |
| Shared shock | 444 | 0 | 1000 | 0 | 0.00% (0.00–0.38) | Unknown | 50.0% |
| Overlap | 8 | 0 | 1000 | 0 | 0.00% (0.00–0.38) | Unknown | 94.8% |
| Sparse | 141 | 0 | 1000 | 0 | 0.00% (0.00–0.38) | Unknown | 81.0% |
| Mixed null | 69 | 511 | 489 | 4 | 0.40% (0.16–1.02) | 0.78% (0.30–2.00) | 88.0% |
| Floor null | 68 | 1000 | 0 | 68 | 6.80% (5.40–8.53) | 6.80% (5.40–8.53) | 93.2% |

All 8,000 forecast trials were valid. Each used all 1,000 draws with zero
exclusions. Independent point and bound arithmetic matched within 1e−12.
In the mixed sample, all 489 three-series panels were withheld. The four
false recommendations came from 511 supported panels. The shared shock
produced 444 legacy eligibilities, all withheld by the declared dependence
check. Incorrectly declaring those series independent could hide that risk.
These synthetic checks grant no field approval.
