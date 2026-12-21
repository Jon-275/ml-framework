# Investigate a shift

Use the [renewal walkthrough](workflow.md#prepare-the-files) to create a private
project with 1,500 synthetic accounts. Put the [monitoring notebook](../examples/notebooks/monitor.ipynb)
beside `example.csv` and open it in the same Python environment. Keep the
request IDs if you want to reopen the results.

## What changed?

The first run records a validation reference. The second scores a later batch of eight unlabeled accounts with that model. The third compares the two distributions on fixed bins. It checks the committed ancestry, feature keys, model, time range and exact batch bytes. It reads stored predictions without training. A changed score run needs a matching design and new request ID.

Total variation measures how much the mix changed across the same bins.
A value of 0 means the proportions match. A value of 1 means the two
distributions have no occupied bins in common. For example, suppose low
and high usage account for 60% and 40% of the reference batch and 35%
and 65% of the new batch. Total variation is half the sum of the absolute
differences, or $(0.25+0.25)/2 = 0.25$.

## What should I check?

Review the input and score values separately. Check source coverage, measurement changes and the account mix before attributing the shift to the model. The example opens a local episode above 0.20 with at least eight units. Replaying the same observation leaves a single opening per signal. No alert is sent externally. Reopening a report never acts on the alert.

The observation ends at midnight UTC on February 11, 1994, exclusive. There are no outcomes. Neither the alert nor a quieter unlabeled day establishes whether accuracy changed. Recovery requires mature evidence below 0.10. Keep corrections under operator review. Retain the original receipts, check the current generation and reconcile any later windows before revising conclusions. Never issue a new automatic action based on a corrected observation.

## Reopen the result

The notebook writes **score.yaml** and **window.yaml** next to **batch.csv**. Use the original **work/monitor** workspace to inspect the same results in a terminal.

```sh
ml-delivery --workspace work/monitor workflow --json status --request-id observe01
```

The restricted ml-monitor skill can request this check only through a separately authorized broker. The shipped templates do not establish live client support.
