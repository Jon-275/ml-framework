# ML Framework 1.0.0 for one local operator

Use the five matching packages from revision
`ef80989fa6c68e02eb1071ba31c87224e9641c9a`. The [manifest](stable-sha256.txt)
identifies the final local wheels, source archives and constraints. Later commits
record the checks. The [release register](releases.csv) tracks publication separately.
Keep existing consumer installations and workspaces unchanged.

## Decision and support

On December 19, 2026 UTC, Jon Malone approved this operating policy under his name.
He authorized local designation of this exact set after verification and independent
automated replay and restoration. He accepted the [three application decisions](pilots.md)
for 1.0 scope and waived separate consumer signatures. This covers release scope only.
A new deployment, data access or change to a business process needs its own decision.

- **Owner** — Jon Malone provides best-effort maintenance for the current 1.x line.
  There are no fixed response hours or resolution deadlines. Report the version,
  failing step, expected behavior and a sanitized reproduction to the owner.
- **Operation** — One trusted local operator and one writer at a time. Follow the
  [workspace policy](trust.md). Keep shared scheduling, managed delivery and remote
  destinations outside this approval. Measure workload, data size and host capacity
  together. Repeat the [recovery checks](reliability.md) when any of them changes.
- **Compatibility** — Freeze the documented public APIs for 1.x. Give deprecation
  notice and migration guidance before removal in the next major version.
  The [import inventory](interfaces.md) also includes private compatibility paths.
  It does not make them public. Preserve historical receipts and schema identities.
- **Recovery** — Stop writers. Preserve the failed generation and its receipts.
  Restore the prior environment and its complete backup together. Check inventory,
  seals, predictions, jobs and activation state. Reconcile delivery receipts before
  retrying. Keep writes paused if any check fails. Never use old software to open
  new state.

## Upgrade in isolation

Use Python 3.12. Upgrade the packages together in a disposable environment. All nine
internal requirements, including extras, specify 1.0.0. GTM's existing requirements
exclude 1.0.0. Keep its [current pin](upgrade.md) until a separate migration.
Use fresh training run IDs and requalify runtime evidence. Both tabular and forecasting
runtime fingerprints changed with package versions. Existing sealed results remain
historical evidence.

Compared with `1039533`, the only changes in the 143 files outside wheel metadata
were the five package version declarations. No third-party lock entry changed.
Each forecast installation with the requests extra resolved all 171 tracked names
in 43 modules. The two builds agreed on both new runtime fingerprints.
The locked environment is recorded in [uv.lock](../../uv.lock) with SHA-256
`ecf1bcf50cb1a0ec43aeff4e50c938d031dc0273fc77f27714ed8d1bb7a6c363`.

## Verify a local copy

Use a trusted checkout containing this guide and the reviewed manifest. The checks
used uv 0.13.6, Python 3.12.16 and a populated offline cache on an Apple M5 Pro
with 15 CPU cores and 24 GiB running macOS 26.7.3. Set `BUILD` to the absolute
directory containing `constraints.txt`, `direct` and `rebuilt`. For a fresh build,
use the directory containing the inspection file printed by
`UV_OFFLINE=1 uv run --locked python scripts/verify_install.py`.

```sh
uv run --locked --offline python -m scripts.check_stable "$BUILD"
```

Expect five wheel pairs, five archives and the constraints to match. This verifies
bytes against the checkout. It cannot authenticate a producer. Stop on any mismatch.
Preserve the files, inspect their source and rebuild in a new private directory.
Never replace a checksum just to clear an error.

For a full rehearsal, set `PRIOR` to the verified v0.1.1 assets. The following
command creates temporary installations, then writes two CSV files under a new
`work/candidate-*/complete` directory after all checks pass.

```sh
uv run --locked --offline python -m scripts.check_stable "$BUILD" --rehearse "$PRIOR"
```

## Independent verification

On December 19, 2026 UTC, a separate automated operations reviewer checked all
11 manifest entries and the five rebuilds. The reviewer installed the five direct
wheels outside the checkout and followed the [three reference procedures](candidate.md#reference-replays).
The GTM and statistics outputs matched both retained SHA-256 values. All 10
finance and protocol tests passed.

- GTM retained four mature weeks and withheld 978 immature scores in the fifth.
- The finance fixture reduced mean absolute error from 600 to 250 US cents.
  Two centers fell below the required ten.
- Statistics reconciled 110 pairs across 11 entities. Gains had opposite signs
  under entity and row weighting. Population inference stayed withheld.

The reviewer created a v0.1.1 seal, checked a separate copy with 1.0.0 and restored
the previous environment and backup in isolation. All 36 installed distributions
matched the original inventory. All three reads preserved the [prior digest](../../tests/test_assessment_engine.py)
and 12 claims. Each refused reuse. Removing a claim from a disposable copy caused
the expected refusal. No live consumer was exercised.

## Installation and recovery results

The [installation record](stable-installs.csv) covers contracts, engine, tabular
and forecast on both builds. Each clean environment matched the corresponding
in-place upgrade from 0.1.1. All eight restores matched the old inventories. The
[walkthroughs](../../tests/test_onboarding.py) include interpreter startup, the
expected refusal and remedy. Empty fields mark unavailable features. Times are
wall seconds for the automation.

| Walkthrough | Runs | Minimum | Maximum |
| --- | ---: | ---: | ---: |
| Comparison | 12 | 0.251 | 0.337 |
| History | 12 | 0.242 | 0.303 |
| Profile | 8 | 4.353 | 8.061 |

The [raw recovery trials](stable-trials.csv) use the direct tabular install and
the [same synthetic workload](reliability.md) as the development study. For each
size, 20 pairs alternated clean and interrupted runs in fresh processes. Times are
inclusive p95 milliseconds. Peak memory is maximum process RSS in MiB.

| Rows | Mode | Elapsed | Peak RSS | Writer wait | Restore |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,311 | Clean | 2314.9 | 262.8 | 0.0 | 86.8 |
| 1,311 | Interrupted | 1932.9 | 264.3 | 286.8 | 89.9 |
| 8,800 | Clean | 2300.6 | 277.2 | 0.0 | 187.7 |
| 8,800 | Interrupted | 2661.7 | 278.0 | 289.2 | 188.9 |
| 17,379 | Clean | 3072.0 | 291.2 | 0.0 | 327.3 |
| 17,379 | Interrupted | 3367.2 | 291.4 | 290.5 | 319.6 |

All 120 jobs restored the expected predictions, job state and single successful
training attempt. All 60 interrupted jobs recovered from a full-database write,
a held lock, a stale worker and a lost acknowledgement. The receiver recorded
180 calls and 120 receipts. There were no lost checked commits, activations or
discarded trials.

The first clean job took 15.14 seconds. That observation raises the smallest
clean p95, consistent with the [first-use investigation](candidate.md#investigate-the-first-job).
Interrupted medians rose by about 0.30 seconds at each size. Maximum RSS differed
by at most 1.5 MiB within a size. Median times were 77 to 111 ms higher than in
the earlier development study. Host load varied and the samples cannot establish
a change in processing speed. Other local checks overlapped some installation
walkthroughs, including the slowest profile check. Use these timings for local
planning only. The trials simulate faults and leave power loss, physical disk
exhaustion and remote delivery untested.

The rehearsal ran the qualification driver from `ef80989` with the 1.0.0
version and manifest pins supplied in a private process. The [repeat command](../../scripts/check_stable.py)
passes those values explicitly. The historical development pins remain available.
All 32 walkthroughs produced the expected error and remedy. No installation,
replay or recovery failure remained open.
