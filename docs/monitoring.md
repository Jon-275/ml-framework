# Check whether scores and outcomes have changed

Run this example with ML Delivery installed. Use complete scoring windows from one classifier with the same population definition, positive outcome and horizon. Supply a unique observation key and scoring instant for each prediction. Reuse that pair exactly when the outcome arrives.

```python
from datetime import UTC, datetime, timedelta

from ml_delivery.monitoring import Observation, Outcome, monitor

start = datetime(2026, 1, 1, tzinfo=UTC)
day = timedelta(days=1)


def observation(offset: int, score: float) -> Observation:
    """Build one synthetic prediction with a two-day outcome window."""
    time = start + offset * day
    return Observation(key="a", scored_at=time, mature_at=time + 2 * day, score=score)


result = monitor(
    (observation(0, 0.1),),
    (observation(3, 0.1), observation(4, 0.8)),
    (Outcome(key="a", scored_at=start + 3 * day, recorded_at=start + 5 * day, actual=0),),
    as_of=start + 5 * day,
)
assert result.total_variation == 0.5
assert (result.matched, result.missing, result.immature) == (1, 0, 1)
print(result.model_dump_json(indent=2))
```

The reference window must precede the current window. Five equal bands include the lower edge and exclude the upper edge, except the last band includes 1. Total variation is half the sum of absolute differences in the bands’ shares across windows. Zero means equal shares and one means no overlap. This measure can miss movement within bands.

For each current score, wait until its outcome window closes even if a label arrives early. A closed window with no label available by the cutoff counts as missing. Recompute with a later cutoff to include late outcomes. Unmatched or duplicate label keys stop the comparison.

Compare mean score with observed positive rate in each band. The Brier score averages squared prediction errors over all matched, mature rows. Empty estimates are null. Interpret these as calibration diagnostics only for scores intended as probabilities. Repeated accounts receive one vote per observation. Missing outcomes and sparse bands can distort comparisons.

Check the model, timestamps, completeness and source data independently. Keep even aggregate reports private where small counts could identify individuals. This historical summary sets no thresholds and authorizes no release or customer action.

## Review one scoring window

The development engine includes [the monitoring calculations](../packages/ml_framework/src/ml_framework/monitoring.py).
Existing delivery imports remain available. With the development wheels for
`ml-framework` and `ml-contracts` installed,
use `summarize` when no earlier score distribution is needed.

```python
from datetime import UTC, datetime, timedelta
from ml_framework.monitoring import Observation, Outcome, summarize

start = datetime(2026, 1, 1, tzinfo=UTC)
end = start + timedelta(days=1)
rows = (Observation(key="a", scored_at=start, score=0.2, mature_at=end),)
labels = (Outcome(key="a", scored_at=start, recorded_at=end, actual=1),)
report = summarize(rows, labels, as_of=end)
print(report.matched, round(report.brier, 2), report.bands[1].observed_rate)
```

Expect `1 0.64 1.0`. The score of 0.2 belongs in the second band. Its squared
error is (0.2 − 1)². A single outcome cannot establish calibration. If the join
fails, check the full scoring instant and key on both sides. Preserve earlier
results when reviewing a later cutoff.
