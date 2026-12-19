# Choose how to score a comparison

Keep serial scoring for this local workload. At 10,000 rows, two worker
processes raised median elapsed time from 380 to 513 ms. The statistical
comparison and ranking took far more time than the simple score rule.
Recheck using the actual estimator and target machine before changing
the worker count.

## Repeat the trial

Use the locked Python 3.12 checkout on macOS or Linux. The
[trial](../../examples/scale_comparison.py) creates synthetic data,
writes one private temporary digest, checks the stored bytes and removes
the directory. It prints one aggregate CSV record after reconciling the
result with a direct serial calculation. Arguments select size, scoring
mode and repetition.

```sh
env -i PATH=/usr/bin:/bin .venv/bin/python -BI examples/scale_comparison.py 10000 pool 1
devloop tasks verify --task scale-comparison
```

The [27 samples](scaling.csv) were measured on December 19, 2026 UTC
on an Apple M5 Pro with 15 CPU cores and 24 GiB, macOS 26.7.3 arm64
and Python 3.12.16. Other work ran on the host. Each sample starts
a fresh interpreter. For each of three repetitions, visit 100, 1,000
and 10,000 rows. Rotate the starting mode through `serial`, `batch`
and `pool`, keeping the cyclic order.

## What the trial measures

The panel has two groups and half as many entities as rows. One entity
owns a quarter of all observations. Scores use a fixed arithmetic rule
on synthetic features. The paired Brier comparison gives each entity
equal weight and uses seed 7 and 1,000 bootstrap draws.

- Input constructs the panel, features and outcomes in memory.
- Scoring uses one direct pass, reversed batches of up to 128 rows, or
  those batches on two spawned processes. This includes worker startup,
  transport, shutdown, key checks and reassembly for partitioned runs.
- Aggregation orders scores from highest to lowest with key order for ties.
  It runs one full-panel comparison and binds every score, rank, total
  and report digest, including the lower confidence bound.
- Storage flushes and rereads the 64-byte digest. No database is involved.
  See [storage](storage.md) for training and full workspace measurements.

Median wall times below are in milliseconds. Each column is summarized
separately. Total excludes interpreter startup, imports, temporary
directory setup, cleanup and the extra serial parity check.

| Rows | Mode | Input | Score | Aggregate | Storage | Total | Total range |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Serial | 0.56 | 0.01 | 8.26 | 0.21 | 9.01 | 8.70–9.77 |
| 100 | Batch | 0.55 | 0.03 | 7.77 | 0.17 | 8.52 | 8.42–8.55 |
| 100 | Pool | 0.55 | 112.98 | 8.51 | 0.22 | 122.14 | 120.16–127.31 |
| 1,000 | Serial | 1.83 | 0.29 | 38.92 | 0.20 | 41.23 | 39.47–41.57 |
| 1,000 | Batch | 1.67 | 0.44 | 39.38 | 0.23 | 41.78 | 38.84–43.90 |
| 1,000 | Pool | 1.67 | 123.95 | 39.84 | 0.25 | 166.23 | 165.20–167.36 |
| 10,000 | Serial | 18.93 | 0.76 | 360.17 | 0.28 | 380.10 | 376.89–381.09 |
| 10,000 | Batch | 19.19 | 2.13 | 357.84 | 0.26 | 380.15 | 373.84–387.24 |
| 10,000 | Pool | 20.04 | 133.78 | 357.78 | 0.22 | 512.98 | 502.15–517.86 |

At 10,000 rows the largest process peaks were 116.31 MiB for direct
serial scoring, 117.31 MiB for batches and 117.06 MiB for the pool
coordinator. The child peak was 46.84 MiB. Process peaks include imports
and are measured before the serial replay. They cannot establish peak
combined memory. Three repetitions give no reliable tail latency.

## Check the decision

At `d3299fc`, the [checks](../../tests/test_scale_comparison.py)
reproduced the same digest for all nine samples at each size. Replacing
a key, losing a row, changing a score or corrupting the stored digest
prevented a measurement. An abrupt child exit during a later batch
withheld the result. A fresh serial retry succeeded.

If a check fails, discard the timing, restore the locked environment and
repeat the serial reference. Keep the partitioned path in this experiment
until it shows a repeatable end-to-end benefit with identical results
for a named workflow. These observations establish no machine-independent
limit or benefit for more expensive predictors.
