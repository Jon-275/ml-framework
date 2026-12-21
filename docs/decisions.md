# Compare business decisions

Start with a constraint the team actually faces. A ranking must fit the
contact budget. A cash flow comparison must apply both policies to
the same economic conditions.

## Choose accounts for outreach

A renewal team can make one call. Freeze both rankings at the same
cutoff, before the 90-day outcomes are known. Higher scores mean higher
priority. Here is an illustrative comparison.

| Account | Existing rule | Model | Lost within 90 days? |
| --- | ---: | ---: | --- |
| A | 80 | 20 | No |
| B | 60 | 90 | Yes |
| C | 10 | 30 | No |

The rule picks A. The model picks B. Define a hit as a selected account
that later records a loss. With $K$ contact slots, $H$ hits and $L$ losses
among eligible accounts, calculate

$$
\text{Hits per slot}=\frac{H}{K},
\qquad
\text{Share of losses captured}=\frac{H}{L}.
$$

Here the model captures the only loss. The rule captures none. If there
are no losses, the second fraction is undefined. With a larger list, the
two metrics can differ. Two hits from five slots and ten losses give
40% hits per slot and 20% of losses captured.

**Would the call have prevented the loss?** These data cannot answer
that question. A prospective comparison would need a credible control
group, consistent follow-up and a way to account for effects on other
accounts.

To apply the example, use [the ranking interface](../packages/ml_delivery/src/ml_delivery/business_baseline.py).
Record one eligible entity per cutoff, a stable tie rule and the time both
scores were available. Freeze the selection with `freeze_selection`.
Use `review` only after all outcomes have matured. Report omitted and
unscored accounts separately. For segment analysis, intersect the original
list with each segment. Allocating a fresh set of slots to each group
would change the question.

## Study the effect of an action

Suppose a researcher randomly assigns four of eight eligible units to
receive a service and observes all eight outcomes after seven days.
Compare the average in the assigned service group with the average in
the control group, keeping every unit in its original group.

$$
\widehat{\Delta}=\bar y_{\text{service}}-\bar y_{\text{control}}
$$

There are $\binom{8}{4}=70$ equally likely ways to assign four units.
In a synthetic check, the eight control outcomes are 1 through 8 points.
If service adds exactly 2 points to every outcome, the average difference
over all 70 assignments is 2. A single assignment can give a different
answer. Assigning service to the four lowest starting values gives a
mean of 4.5 versus 6.5 for the controls, an observed difference of −2.

The [enumeration example](../tests/test_randomized_contrast.py) checks
that arithmetic. The prediction report does not estimate a treatment
effect. For a real experiment, verify the assignment record, missing
outcomes, interactions between units and uncertainty method before
drawing conclusions.

## Compare cash flows

Run the [synthetic ledger](../examples/simulated_cashflow.py) from the
[source checkout](install.md#run-the-examples-from-source).

```sh
.venv/bin/python -m examples.simulated_cashflow
```

The example compares a fixed interest rate with an indexed rate over
three years on each of two paths. Both start at 10,020 cents and withdraw
250 cents at each year-end. One basis point equals $10^{-4}$ as a fraction,
so 250 basis points equals $250\times10^{-4}=0.025$, or 2.5%.

For opening balance $B_t$ in cents and rate $r_t$ in basis points,
the next opening balance is

$$
B_{t+1}=B_t+\operatorname{round}(B_t r_t/10^4)-250.
$$

Round interest once to the nearest cent, breaking ties toward the even
integer. The first fixed-rate credit is 250.5 cents, which rounds to
250. The withdrawal leaves 10,020 cents. On path A the indexed rate
starts at 260 basis points, so the credit is 261 cents and the balance
rises to 10,031 cents.

| Path | Fixed closing cents | Indexed closing cents | Difference |
| --- | ---: | ---: | ---: |
| A | 10,020 | 10,028 | +8 |
| B | 10,020 | 10,027 | +7 |

The average difference is 7.5 cents. At or below 10,027 cents, the fixed
rule has two paths and the indexed rule has one. These are counts from
two constructed paths. They provide no estimate of a real-world probability.
If reconciliation fails, check the opening balance, rates, rounding,
withdrawals and closing balance against the original ledger.

[Assign account owners](territories.md) · [User guide](README.md)
