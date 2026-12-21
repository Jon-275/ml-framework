# Separate prediction from intervention

A renewal score can help rank accounts. To estimate whether a call changes
renewal behavior, you also need to know which accounts were assigned to
receive a call and which were assigned to a control group.

## Measure predictive gain

In the [probability example](../docs/compare.md#measure-probability-error),
the reference gives every observation a probability of 0.5. The candidate
assigns 0.85 to events and 0.15 to non-events. Its squared error is
$0.15^2 = 2.25 \times 10^{-2}$ in either case.

| Rows | Entities | Reference loss | Candidate loss | Gain | Intervention effect |
| --- | --- | --- | --- | --- | --- |
| 12 | 6 | 0.25 | 0.0225 | 0.2275 | Withheld |

The [prediction test](../tests/test_experiment_protocol.py) checks the
losses. Neither score reveals what would happen under a different action.

## Compare randomized groups

In this synthetic exercise, four of eight units receive an action at random.
The other four serve as controls. Measure each unit once after seven days.
The table gives both possible outcomes in points for units A through H.
In a real experiment you observe only the outcome for the assigned group.

| Scenario | Control outcomes | Action outcomes | Mean effect (points) |
| --- | --- | --- | ---: |
| Constant increase | 1, 2, 3, 4, 5, 6, 7, 8 | 3, 4, 5, 6, 7, 8, 9, 10 | +2 |
| No change | 1, 2, 3, 4, 5, 6, 7, 8 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |

Subtract the control mean from the action mean. There are
$\binom{8}{4}=70$ equally likely assignments. The [enumeration test](../tests/test_randomized_contrast.py)
checks every one against the [assignment table](../tests/fixtures/randomized-contrast.csv).

| Scenario | Assignments | Negative | Zero | Positive | Mean | Minimum | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant increase | 70 | 7 | 5 | 58 | 2 | -2 | 6 |
| No change | 70 | 31 | 8 | 31 | 0 | -4 | 4 |

Even when everyone benefits by two points, assigning A through D to the
action produces a mean of 4.5 against 6.5 for the controls. The observed
difference is −2. Randomization balances the groups on average across
assignments. Any single assignment can leave an imbalance.

[Check paired measurements](inference.md) · [Engineering guide](README.md)
