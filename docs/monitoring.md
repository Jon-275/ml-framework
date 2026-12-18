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
