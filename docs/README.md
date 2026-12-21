# User guide

Start with the decision you need to make. Choose what you will compare,
when the inputs must be available and which outcome will count as success.

## Run a model from a saved design

Start with the [renewal walkthrough](workflow.md). Check a YAML design,
run it once, and reopen the result from Python or Jupyter. The report shows
the candidate, baseline, validation gain, uncertainty and next action.
A completed run can still leave the decision on hold.

For an interactive session, put [Start](../examples/notebooks/start.ipynb)
and [Renewal](../examples/notebooks/renewal.ipynb) beside the generated
`model.yaml`. Use [Monitor](../examples/notebooks/monitor.ipynb) to compare
a later batch with the saved reference. You can do all three locally without
an AI client.

[Choose a model and edit YAML](design.md) · [Read a report](reports.md) · [Use an AI assistant](skills.md)

## Find your starting point

| Decision | What you need | What the example tells you |
| --- | --- | --- |
| Can I recover the same decision across clients? | A synthetic renewal project and a private workspace | [Run, verify and reopen a model from the CLI, Python or Jupyter](workflow.md) |
| Has my scoring population changed? | A saved reference and a later unlabeled batch | [Check distribution shifts and review a local alert](monitor.md) |
| Which accounts are likely to renew? | Account features at a cutoff and later renewal labels | [How well the scores rank renewals](models.md) |
| Can I use today’s file? | A field mapping, keys, timestamps and expected totals | [Which records need correction](data.md) |
| Does a forecast improve the budget? | Two estimates and the same actual expense per business unit | [How much typical error falls and whether the sample is large enough](compare.md) |
| How much electricity will customers use? | Regular readings by meter and a forecast horizon | [How prediction error compares with a repeating daily pattern](forecast.md) |
| Whom should the team call? | A ranking, a contact limit and mature outcomes | [Which list captured more losses at equal capacity](decisions.md#choose-accounts-for-outreach) |
| Did an action change an outcome? | Random assignment, a control group and complete follow-up | [How to distinguish an experimental contrast from predictive gain](decisions.md#study-the-effect-of-an-action) |
| How sensitive is cash flow to an interest rate rule? | Two rules evaluated on identical scenarios | [Which closing balances changed](decisions.md#compare-cash-flows) |
| Can sellers cover the market? | Account groups, skills, workload, territories and seller time | [Which changes are feasible and who would move](territories.md) |

For recurring work, review [local schedule controls](workflow-schedules.md).
Check [how to measure resource use](workflow-benchmark.md) before increasing the workload.

## Complete a first analysis

1. [Set up the workspace](install.md). Use the source checkout for the examples.
2. [Work through the Python and command-line examples](lab.md). See how late
   information can change a result and how to score a batch without labels.
3. [Evaluate the evidence](compare.md). Count independent units and compare
   against the same baseline on the same observations.
4. [Record the final evaluation](audit.md) after you have fixed the method.
5. [Monitor and recover](operations.md). Keep the inputs, policies and results together.

**Choosing a method.** Classification estimates a category or its probability.
Regression estimates a number. Forecasting estimates a future sequence.
Clustering groups similar records when labels are unavailable. A cluster
can help segment accounts, but you still need an independent outcome to
show that the grouping improves a decision.

[Back to the first model](../README.md)

## Recover a private workspace

Before making a backup, stop all writers and [record an independent checkpoint](workflow-recovery.md).
An unapproved copy cannot open the original request history.
