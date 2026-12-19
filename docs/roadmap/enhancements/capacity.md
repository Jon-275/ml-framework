# Decide whether a local workload fits

Use this N12 protocol to decide whether to retain serial scoring and one
local writer. The profiles are synthetic. They establish no business
benefit, support ceiling or service guarantee. This plan precedes timing.

## Check the host first

Run from the locked Python 3.12 checkout. The [profile tool](../../../examples/capacity_profiles.py)
only reads host counters and prints JSON. Each trial lists repeat, rows,
workload, feature count and mode. No workers or timers start here.

```sh
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_profiles stages
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_profiles alternatives
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_profiles recovery
.venv/bin/python -m pytest -q tests/test_capacity_profiles.py
```

Expect 45, 12 and 6 planned processes respectively and an empty `holds`
list. Exit 2 means defer the run. Check resource counters, other jobs and
the interpreter. Repeat preflight before each process. Keep earlier
failures in the record. Replan on a different machine or runtime.

On December 19, 2026 at 23:15:56 UTC this Apple M5 Pro had 15 cores,
24 GiB RAM, macOS 26.7.3 arm64 and Python 3.12.16. Estimated available RAM
was 6.46 GiB, free disk 202.65 GiB, one-minute load 1.77 and memory pressure
normal. The estimate multiplies free plus inactive pages from `vm_stat`
by page size. Inactive pages may take time to reclaim.

Require normal pressure (level 1), at least 4 GiB estimated available,
8 GiB free on this volume and one-minute load at most 12. Leave room
for other work. Serialize heavy checks and trials. Start one isolated
interpreter per trial with one numeric thread and a private temporary
directory on this volume. Stop the child at 60 seconds. Stop the series
on a failed check, abnormal exit, pressure warning or peak RSS above
1,536 MiB. This RSS gate applies at readback and cannot enforce a live
memory quota. Preserve the failed case, diagnose it and rerun the pair
from fresh processes before continuing. Never silently replace a sample.

After review, a single clean rehearsal can use the existing recovery
client. This command creates and removes a temporary workspace. It
prints one CSV row on success. Keep this standalone check outside the
ordered study and check its peak RSS before continuing.

```sh
env -i PATH=/usr/bin:/bin OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B - <<'PYTHON'
import subprocess
import sys
from examples.capacity_profiles import MAX_SECONDS, observe

holds = observe().holds()
if holds:
    raise SystemExit(", ".join(holds))
subprocess.run(
    [sys.executable, "-B", "-m", "examples.recovery_profile", "17379", "1", "0"],
    timeout=MAX_SECONDS, check=True,
)
PYTHON
```

## Freeze inputs and order

For three repeats use ascending 10,000, 40,000 and 80,000 rows. At each
size run the repeated panel, then GTM, then finance. Use four numeric
features before 32 on odd repeats and reverse the widths on even repeats.
Keep the same keys, targets and first four features. The wider model can
produce different scores. Hold inputs fixed across implementations.

| Workload | Frozen data and method |
| --- | --- |
| Repeated observations | Use the [original panel](../../../examples/scale_comparison.py) with one complete feature taking 47 values, two groups and N/2 entities. One has N/4 rows, the rest one or two each. Outcomes advance by one second per key from the same cutoff. Use the original integer score, deterministic global ranking and equal-entity Brier comparison against 0.5, seed 7 and 1,000 paired resamples. No fit. |
| GTM | Ten complete weekly periods, one row per account per week, N/10 accounts. Fit logistic regression on weeks 1–8 and score weeks 9–10. Use L-BFGS, C=1, up to 500 iterations and seed 7. Rank probabilities descending with key ascending for ties. Record Brier loss. |
| Finance | Twenty complete monthly periods, one row per center per month, N/20 centers. Fit Ridge with alpha 1 and Cholesky solver on months 1–16. Score months 17–20. Use signed integer cents for outcomes and report MAE in cents. |
| Recovery | Repeat the [binary drill](../../../examples/recovery_profile.py) at 17,379 distinct accounts, one row per minute, two numeric features and one three-level category, no missing cells. Use the demo logistic regression, generation seed 7 and split seed 42. |

GTM and finance use the deterministic `training_rows` generator with
seed 7. Each feature has integer values in 0–100 and exactly 5% missing
cells by row and column offset. CSV contains four additional fields for
key, period, unit and target. Exclude all four from fitting. Fit median
imputation and standardization only on the training periods. Reject
nonfinite results and convergence failures. These fixtures exercise cost
and repeatability independently of the application studies.

## Compare costs and outcomes

- **N12b** Record milliseconds for fixture creation, CSV intake, fit,
  scoring, ranking and aggregation, durable write with readback, and
  retry of the retained receipt. Mark absent stages inapplicable.
  Separate the [serial comparison](../scaling.md) from training. Record
  total process wall time including cold start, stage total, process peak
  RSS in MiB including imports, input and output bytes and retry count.
  Use a fresh workspace and interpreter. Leave OS file caches uncontrolled.
- **N12c** At 80,000 rows pair full-file GTM intake at width 32 with
  parsing at most 4,096 rows per batch. Pair the original complete panel
  with a bounded alternative that limits intermediate work, preserving
  one global ranking and one paired interval. State which buffers still
  grow with the roster. Run serial first on odd repeats and second on even
  repeats for each pair. Require the same rejection of incomplete,
  duplicate or changed input and corrupted output.
- **N12d** Alternate clean and interrupted runs starting clean. Record
  wall-clock queue delay from submission to service, actual writer wait,
  retries, elapsed time, peak RSS and verified restore time. Separate
  simulated expiry and backoff from measured time. Require the 250 ms
  busy timeout to refuse a contending write, then allow one retry.
  Compare the matching inputs, prediction digests, restored receipts
  and job outcomes under the [recovery rules](../reliability.md). Two
  calls after acknowledgement loss must leave one destination receipt.
  No committed loss, stale completion or duplicate side effect is acceptable.

Retain source revision, lock digest, host snapshot, trial order, raw
samples and failure dispositions. Check input identities, every key,
score, rank where applicable, totals, decision, bounds, blockers and
receipt digest across matching repeats and implementations. Require
exact agreement before counting any timing. A read error blocks the
comparison. Stop writes and reconcile from a complete trusted copy.

Report median and min–max for each measure per profile, plus maximum RSS,
failure and retry counts. Three observations cannot establish tail
latency. Consider an alternative only if all three pairs complete, at
least two improve the same measure, and median end-to-end time or median
peak RSS falls by at least 15% while the other median rises at most 5%.
Investigate a clean queue delay or writer wait over one second, a verified
restore over ten seconds, or interrupted median runtime over twice clean
plus 250 ms. These are local investigation thresholds. Keep the
[single-writer design](../storage.md) absent a reproducible problem.
A different database or shared worker model requires separate review.
