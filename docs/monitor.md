# Investigate a shift

Open [the monitoring notebook](../examples/notebooks/monitor.ipynb) in a private 1,500-row synthetic renewal project. Use a fresh project if the batch or reference has changed. Keep the new workspace private. Its request IDs let you recover a lost response or reopen the original report.

The first run records a validation reference. The second scores a later batch of eight unlabeled accounts with that model. The third compares the two distributions on fixed bins. It checks the committed ancestry, feature keys, model, time range and exact batch bytes. It reads stored predictions without training. A changed score run needs a matching design and new request ID.

Review the two total variation values separately. Check source coverage, measurement changes and the account mix before attributing the shift to the model. The example opens a local episode above 0.20 with at least eight units. Replaying the same observation leaves a single opening per signal. No alert is sent externally. Reopening a report never acts on the alert.

The observation ends at midnight UTC on February 11, 1994, exclusive. There are no outcomes. Neither the alert nor a quieter unlabeled day establishes whether accuracy changed. Recovery requires mature evidence below 0.10. Keep corrections under operator review. Retain the original receipts, check the current generation and reconcile any later windows before revising conclusions. Never issue a new automatic action based on a corrected observation.

The notebook writes **score.yaml** and **window.yaml** next to **batch.csv**. Use the original **work/monitor** workspace to inspect the same results in a terminal.

```sh
ml-delivery --workspace work/monitor workflow --json status --request-id observe01
```

The restricted ml-monitor skill can request this check only through a separately authorized broker. The shipped templates do not establish live client support.
