# Local package qualification

This historical study used the development packages. Use a clean checkout of
`1039533adfc97a27a366a25f0a8acf79ecd971cb` to reproduce it. That revision contains
the driver and the same package inputs. See the [1.0 decision](stable.md) for the
subsequent package set, support policy and verification.

Use this record to decide whether to prepare final packages. On December 19, 2026 UTC,
the automated local operator tested five `0.2.0.dev0` distributions built at
`5b9a3703ac0e448177da316799bf2a184e1f5fde`. The 0.9.0 roadmap milestone names the
qualification step. Keep GTM on its [existing pin](upgrade.md). No consumer changed.

## Repeat the checks

Use the [declared Mac and workload](reliability.md), Python 3.12.16, uv 0.13.6 and
a trusted, populated uv cache at `~/.cache/uv`. Use the reviewed checkout and an
unused working area. Set `PRIOR` to a directory with the five original v0.1.1
wheels checked against the release checksums. Set `BUILD` to the directory containing
`inspection.json` from `UV_OFFLINE=1 uv run --locked python scripts/verify_install.py`.
Reuse a verified build when its inputs match.

```sh
uv run --locked --offline python -m scripts.qualify_candidate "$PRIOR" "$BUILD"
```

The [driver](../../scripts/qualify_candidate.py) checks the ten wheel SHA-256 pins
and the constraints digest. Both candidate builds must match the same pins.
It installs offline in temporary environments and writes aggregate files under
`work/candidate-*/complete` on success. If a check fails, stop, inspect the failing
stage and compare its inputs with the retained build. Preserve earlier results.
Never point the rehearsal at a live workspace.

## M28c · Installation and rollback

The [matrix](candidate-installs.csv) covers contracts, engine, tabular and forecast
on direct and source-rebuilt wheels. Each combination starts clean and also upgrades
a separate v0.1.1 environment in place. Require installed imports, dependency checks,
matching clean and upgraded inventories and both forecasting libraries in that profile.
The registry warning points to `ml_framework.algorithm_catalog`. The alias warning for
`statsforecast.autoets` identifies `autoets` and the digest change. The canonical
spelling has no alias warning.

Restore by reinstalling the old wheels into a fresh environment and comparing the
full inventory with the baseline. In both full profiles, read a copy of the prior
seal after upgrade. Restore a separate backup copy with the old packages. Require the
same digest and refusal to reuse consumed observations each time. This tests a paired
environment and backup. Never open newly written state with an older package set.

[Walkthroughs](../../tests/test_onboarding.py) include process startup, expected
failure and remedy. Times are wall seconds for automation. Empty cells in the matrix
mark unavailable features. The engine adds two Python checks. Full profiles add the CLI.

| Walkthrough | Runs | Minimum | Maximum |
| --- | ---: | ---: | ---: |
| Comparison | 12 | 0.244 | 0.288 |
| History | 12 | 0.234 | 0.302 |
| Profile | 8 | 4.394 | 4.791 |

Comparison rejected the wrong digest. History rejected a changed source revision.
The CLI rejected `group_by` with `INVALID_INPUT`. After removing that option, each
profile retained two warnings, two withheld summaries and one withheld table.
All three examples required the documented outputs after correction.

## M24c · Load and recovery

Use the direct tabular wheels once because both builds match. The [trial log](candidate-trials.csv)
contains 20 pairs per size in alternating order. Each row uses a fresh process with
the installed packages. Apply the [predeclared expectations](reliability.md) within
each size. Times are inclusive p95 milliseconds. Memory is maximum process RSS in MiB.

| Rows | Mode | Elapsed | Peak RSS | Writer wait | Restore |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,311 | Clean | 2450.2 | 265.5 | 0.0 | 92.6 |
| 1,311 | Interrupted | 2059.2 | 263.5 | 287.8 | 94.5 |
| 8,800 | Clean | 2333.2 | 281.6 | 0.0 | 184.4 |
| 8,800 | Interrupted | 2882.7 | 277.4 | 291.0 | 209.8 |
| 17,379 | Clean | 3325.6 | 290.9 | 0.0 | 357.9 |
| 17,379 | Interrupted | 3400.2 | 292.7 | 290.8 | 333.1 |

All 120 trials restored the original predictions, job state and single successful
training attempt. All 60 interrupted runs rolled back a full-database write,
rejected the expired worker and recovered after the held lock. Two calls per
interruption produced one receipt each time. Clean jobs used one call. There were
no lost commits, extra training attempts, activations or discarded trials.
Physical disk exhaustion, power loss and remote delivery remain untested.

Interrupted medians rose by 295, 305 and 304 ms in size order. Peak memory stayed
within 4.2 MiB of clean runs. Restore p95 differed by at most 25.4 ms. The smallest
clean p95 includes a 14,549 ms first job. With 20 observations, the interpolated
p95 weights the slowest two runs differently. Use the raw pairs when planning.

### Investigate the first job

Medians were 628 to 708 ms above the [earlier sample](reliability.md) after
rounding. The client also checks more restored state now. The clean installation
disabled bytecode writes. Timed work includes imports triggered inside the job.
A separate fresh installation reproduced the long first job and the sustained
difference disappeared after allowing bytecode writes.

For diagnosis, repeat the clean 1,311-row job five times in fresh processes
on a new direct tabular install. Use the flags below in order on the same
environment. After importing the client, time calls to the Python loaders
`ExtensionFileLoader.create_module` and `SourceFileLoader.source_to_code`
during `measure(1311, 1, 0)` with a monotonic clock. Sum durations within each
method. Calls may nest, so do not add the columns. Times here are milliseconds.

| Flags | Elapsed | Native creation | Source compilation | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| -BI | 16936.6 | 15308.7 | 804.4 | 260.8 |
| -BI | 1437.1 | 234.1 | 662.4 | 260.4 |
| -I | 1584.4 | 241.0 | 673.5 | 269.1 |
| -BI | 800.3 | 233.0 | 0 | 238.6 |
| -BI | 795.9 | 231.6 | 0 | 238.5 |

The first two jobs each compiled 778 modules and loaded 134 native extensions.
The last two reused bytecode. Budget separately for the first job and measure
on the target host. Keep these five diagnostic runs outside the paired sample.

### Incident log and decision

- The first install stopped at the import check because macOS exposed the
  temporary folder through two paths. Resolve the folder first. Separate engine
  and tabular probes passed before the full 16-case matrix.
- The isolated finance runner first loaded the repository test configuration
  and lacked Hypothesis. Disable parent configuration for this standalone
  fixture. Only that check needed repeating.
- The full run passed 32 expected refusals and remedies and all eight rollbacks.
  No unexpected failure remained. The timing investigation found first-use
  costs with no repeated training or lost data. No P0 or P1 defect or failed
  local expectation remains in this exercise. Proceed to final package preparation.

## Reference replays

A separate direct tabular installation at `79beee4` matched the candidate wheel hashes.
Set `PY` to the absolute path of the verified direct tabular interpreter. Start
in the checkout with the [pinned inputs](public-inputs.md) under `work/sources`.
Run in a fresh shell. Keep the private copy until you verify both output hashes
and the test count. The original run copied only the referenced files.

```sh
set -eu
umask 077
PRIVATE=$(mktemp -d)
mkdir -p "$PRIVATE/work/sources"
cp work/sources/pipeline.zip work/sources/hour.csv work/sources/county.csv "$PRIVATE/work/sources/"
cp -R scripts tests docs examples "$PRIVATE/"
uv export --locked --offline --no-emit-workspace --no-hashes >"$PRIVATE/constraints.txt"
cd "$PRIVATE"
uv --offline --no-config pip install --no-build --target runner -c constraints.txt pytest
export HOME="$PRIVATE" TMPDIR="$PRIVATE"
"$PY" -BI -c 'import sys; sys.path.insert(0,"."); from examples.replay_opportunities import main; sys.exit(main())' >gtm.json
"$PY" -BI scripts/check_repeated_measures.py >study.json
"$PY" -BI -c 'import sys; sys.path.append("runner"); import pytest; sys.exit(pytest.main(["-q","--noconftest","-c","/dev/null","tests/test_reference_protocols.py"]))'
shasum -a 256 gtm.json study.json
```

- GTM matched the [five weekly results](public-inputs.md) with the last week withheld.
  SHA-256 was `025e27455a3b5c20e076f7629815772f65b86ced2dc268dc3179de1b58ecb967`.
- Finance and protocol checks passed 10 tests. The [ledger](pilots.md) reproduced
  the 350-cent decrease in mean absolute error and the two-center sample blocker.
- Statistics matched all 110 pairs and withheld population inference.
  SHA-256 was `051df21266f1f97f2db97b6c6287ee02ae41a7d4579cb196ac02ae9657d33a37`.

## M28d · Stable decision

At the time of this study, the decision was to hold 1.0. The [application decisions](pilots.md) stand. These development wheels and
automated replays do not establish production adoption. To complete the stable review,
maintainers need to supply the following.

1. Designate the final revision, five versioned wheels, source archives and checksums.
   Freeze the [supported interfaces](interfaces.md). Record consumer release dispositions
   for that revision, including any explicit waiver of sign-off.
2. Name the support owner and approve the supported environments, response hours,
   maintenance period, deprecation window and recovery policy. Record the signed
   local operating limits for the 0.7.0 release gate. Proposed initial scope is one local writer on the tested Mac. Shared scheduling and managed delivery stay
   outside that scope. Recalibrate for different data, models, hardware and concurrency.
3. Have an independent operator install the exact final artifacts, repeat all three
   references and recover the prior environment and backup. Record inputs, exceptions,
   hashes and disposition. Update the rehearsal pins only after reviewing the new build.
   Keep the [release receipts](releases.csv) separate from this decision.
