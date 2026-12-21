# Decide whether a local workload fits

Use this N12 protocol to decide whether to retain serial scoring and one
local writer. The profiles are synthetic. They establish no business
benefit, support ceiling or service guarantee. This plan precedes timing.

For the original stage study use checkout `bc9bfe1`. For its alternatives
use `b3657f4`. Both used the earlier 1.0.0 workspace lock. The recovery
study used the local 1.1.0rc1 lock. Keep each study with its own inputs.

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
- **N12d** Alternate which member of each pair goes first. Run clean
  first in pairs one and three and interrupted first in pair two.
  This clarification matches the original executable order. Record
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

## Serial results for this host

At 80,000 repeated observations, global ranking and comparison took a median
3,006.85 ms. Computing scores took 6.35 ms. Keep serial scoring for this
fixture. Test the cost of assembling the panel and reading wide inputs next.
The two training examples spent more time generating their CSVs than fitting
their estimators. A workflow that already has input files would skip that
generation cost.

All 45 fresh processes completed on December 19, 2026 between 23:24:49
and 23:25:41 UTC. No holds or failed attempts occurred. The host above had
6.16–6.82 GiB estimated available memory, at least 201 GiB free disk, normal
pressure and one-minute load 3.54–4.44 at launch. Other work ran on the
machine. File caches were uncontrolled.

Each row below covers three processes. Times are median milliseconds per
stage and for the complete process including startup. Memory is maximum
process RSS in MiB. A dash means the repeated panel had no file intake or
fit. The [full summary](stages-summary.csv) gives medians, minima and maxima
for every stage, storage, retry, total, wall time and RSS. The
[ordered measurements](stages.csv) retain input and output digests, byte
counts, evaluated rows and training losses.

| Rows | Profile | Features | Intake | Fit | Score | Aggregate | Wall | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | Repeated | 1 | — | — | 0.69 | 340.18 | 481.14 | 117.22 |
| 40,000 | Repeated | 1 | — | — | 3.18 | 1,482.31 | 1,707.49 | 308.66 |
| 80,000 | Repeated | 1 | — | — | 6.35 | 3,006.85 | 3,342.14 | 539.70 |
| 80,000 | GTM | 4 | 10.95 | 23.92 | 0.78 | 5.11 | 868.11 | 209.52 |
| 80,000 | GTM | 32 | 48.44 | 119.95 | 2.94 | 5.33 | 1,262.01 | 325.45 |
| 80,000 | Finance | 4 | 12.34 | 18.71 | 0.72 | 3.97 | 875.37 | 210.31 |
| 80,000 | Finance | 32 | 49.47 | 114.68 | 2.75 | 4.08 | 1,261.37 | 328.78 |

All 15 profiles reproduced their input and output identities across three
runs. The 10,000-row repeated digest also matched the [old samples](../scaling.csv).
For that family the input size counts serialized plan, features and labels.
Aggregation includes global ranking, paired loss, bootstrap, blockers and
digest computation. GTM and finance record validation Brier and MAE in cents,
respectively. They issue no recommendations. Storage flushed and read back one
64-byte digest per process. Each process read it again once, taking 0.011–0.026
ms. This exercises receipt reuse only. The recovery trial covers the job journal.

### Replay the serial matrix

Use the [stage runner](../../../examples/capacity_stages.py) at source
`88c88fae4bdc91fdd9e546797396c04f20a3960b` with `uv.lock` SHA-256
`ecf1bcf50cb1a0ec43aeff4e50c938d031dc0273fc77f27714ed8d1bb7a6c363`.
The [summary reader](../../../examples/capacity_summary.py) and results
were added after measurement. From the checkout containing both, run the
preflight above and then the following commands. The runner launches the
entire series, creates and removes private trial directories and writes
one new file. Use a fresh output name for every attempt.

```sh
mkdir -p work/capacity
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_stages work/capacity/stages-1.csv
.venv/bin/python -B -m examples.capacity_summary work/capacity/stages-1.csv
.venv/bin/python -m pytest -q tests/test_scale_comparison.py tests/test_capacity_profiles.py
```

Expect 45 successful samples and 15 summary rows. A failed worker or
admission check stops the sequence and leaves its row in the CSV.
Inspect the failure, keep the partial file and use a new destination after
correcting the cause. The summary rejects missing or failed rows, host
limit violations and inconsistent identities. It cannot authenticate files.

## Bounded alternatives at 80,000 rows

Retain serial execution for these two workloads. Neither alternative
met the predeclared 15% reduction in median process time or peak RSS.
All six paired comparisons preserved exact source and output digests
from the earlier serial matrix. Each process successfully reread its
receipt once. No attempts failed.

| Workload | Median wall ms, serial → alternative | Faster pairs | Median peak MiB, serial → alternative | Lower memory pairs |
| --- | ---: | ---: | ---: | ---: |
| GTM, 32 features | 1,377.54 → 1,304.55 (−5.3%) | 2/3 | 325.50 → 296.13 (−9.0%) | 3/3 |
| Repeated observations | 3,594.15 → 3,421.11 (−4.8%) | 3/3 | 540.41 → 545.70 (+1.0%) | 0/3 |

The [12 process records](alternatives.csv) and [stage summary](alternatives-summary.csv)
include the ranges, peak memory and storage observations. The slowest
serial GTM receipt write took 13.11 ms. That observation remains in the
sample. GTM parsing alone took a median 50.29 ms for the full file and
51.73 ms for chunks. End-to-end differences include startup, file
generation and other work on this host. Three pairs give limited evidence
about future runs.

The [experimental code](../../../examples/capacity_alternatives.py)
parses at most 4,096 GTM rows at once into one contiguous array. The
training array and fitted transformations still grow with the input.
For repeated observations, it scores up to 4,096 rows at a time and
indexes scores in a temporary SQLite file with a 1 MiB cache target.
The scoring stage includes insertion and indexing. Aggregation restores
input order, computes one full paired assessment and reads the index for
one global ordering, including key tie breaks. The plan, score tuple,
assessment data and receipt serialization still grow with the roster.
The file is temporary scratch space. These tests make no change to the
workspace journal, prediction stores or estimation rules.

### Replay the paired trials

Use the same host, lock and admission rules as above. The measured source
was `e1ac624d6fec73c41a8ee7b958d6221adf94c598`. Between 23:31:08 and
23:31:38 UTC on December 19, 2026, estimated available memory was
6.49–6.66 GiB, one-minute load 4.04–4.88 and disk headroom above 200 GiB.
Each launch saw normal pressure. From the checkout with both results
files, run these commands with a fresh destination. The runner reads the
retained serial records before starting and removes private trial files.

```sh
mkdir -p work/capacity
env -i PATH=/usr/bin:/bin .venv/bin/python -B -m examples.capacity_stages work/capacity/alternatives-1.csv alternatives
.venv/bin/python -B -m examples.capacity_summary work/capacity/alternatives-1.csv alternatives
.venv/bin/python -m pytest -q tests/test_capacity_alternatives.py
```

Expect four summary rows. The [parity tests](../../../tests/test_capacity_alternatives.py)
cover missing and duplicate keys, changed digests, incomplete serial
evidence, corrupted output, rank ties and both passing and withheld
assessments. On a mismatch stop, preserve the partial log and restore
the original inputs and matching environment before trying a fresh pair.
