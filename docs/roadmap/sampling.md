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

These are review requirements. Automated enforcement is future work.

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
  horizons descriptive pending the M09c multiplicity decision. A predictive gain
  establishes no treatment effect.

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

## Reproduce the weighting check

From the synced checkout run the following tests.

```sh
uv run --locked python -m pytest -q tests/test_assessment_engine.py -k equal_entity
uv run --locked python -m pytest -q tests/test_entity_evidence.py tests/test_promotion_evidence.py
```

On December 19, 2026 UTC, the automated M09a review compared both existing functions
with the same 110-row panel. Both signs matched within 1e−12. Both functions counted
11 units. All requested tabular draws were usable. The simulation above is registered for later validation.
