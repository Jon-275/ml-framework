# Replay hourly bike demand

Ridge reduced mean absolute error (MAE) by **6.42 rentals per hour** against
the [declared reference](../inference.md#freeze-the-six-enhancement-replays).
The forest beat the overall training median by 62.47 but lost to the median
by hour and workday by 17.41. This single validation window cannot establish
future performance.

From a locked Python 3.12 checkout, put the [pinned bike file](../public-inputs.md)
in `work/sources/hour.csv`. The [replay](../../../examples/bike_validation.py)
runs offline, fits in memory and writes one JSON report to standard output.
The [tests](../../../tests/test_bike_validation.py) use synthetic rows only.

```sh
.venv/bin/python -m pytest -q tests/test_study_designs.py tests/test_bike_validation.py
.venv/bin/python -m examples.bike_validation
```

Expect 17,379 observed hours and 3,292,679 rentals. Leave 165 missing hours
absent. In source-clock order train on 10,427 hours, validate on the next
3,476 and reserve the final 3,476. Both [model contracts](../../../models/bike/)
use only the seven calendar fields. Match all three sets of keys for both fits
and align predictions by validation key before computing errors.

| Method | MAE in rentals per hour | Mean prediction minus actual in rentals per hour |
| --- | ---: | ---: |
| Training median | 199.60 | −154.16 |
| Training median by hour and workday | 119.72 | −113.74 |
| Ridge | 113.30 | −10.53 |
| Random forest | 137.13 | −105.62 |

The local Python 3.12.16 replay matched all four [review MAEs](README.md#use-the-right-comparison)
to two decimals. Negative bias means underprediction. No prediction was negative.
Adding one rental to every reserved label in a copy preserved both fitted model
and baseline hashes and every validation prediction. Expect
`reserved_mutation_invariant` and `descriptive_only` to be true.

If the replay stops or figures differ, withhold the comparison. Restore the matching
input, model contracts and locked environment and reconcile the split before retrying.
Keep changed data separate for a new study.
