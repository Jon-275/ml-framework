# Engine review evidence and reproduction

[Read the architecture decision and migration order](engine-review.md). Baseline `fee19d2` is v0.1.1. Candidate `c6fbffa` is a local development build, 0.1.2.dev0. This document records a local exercise on macOS arm64 with CPython 3.12.16 and NumPy 2.5.4. All examples and benchmarks use synthetic data.

## Repository inventory on the baseline

Counts include blank lines and comments in package Python source files. They exclude tests, generated JSON, notebooks, virtual environments and the lockfile. Line counts identify review targets. They are a poor substitute for measures of correctness or maintainability.

| Distribution | Python files | Lines | Most important boundary |
| --- | ---: | ---: | --- |
| ml-contracts | 18 | 4,287 | Validation, versioned documents and digest conventions. Also contains CSV and SQLite helpers. |
| ml-framework | 20 | 5,427 | Data transformations, models, validation and statistics. |
| ml-adapters | 13 | 2,673 | Snapshots, artifact bytes, registry, control database and locks. |
| ml-http | 8 | 1,774 | Transport and reliability controls. |
| ml-delivery | 30 | 9,571 | Application workflows, scheduling, CLI, model release, staging and examples. |
| Total | 89 | 23,732 | Five distributions and one enforced package-layer rule. |

`scheduling.py` has 1,863 lines and `algorithm_catalog.py` has 1,766. The former combines registration, time calculation, leasing, failure handling, execution and notifications. The latter combines definitions, runtime registration, Python object fingerprinting, resolution, tuning and documentation. The catalog holds 16 entries spanning five classification, seven regression, two clustering and six forecasting bindings. Some entries support multiple tasks. These counts describe available catalog bindings. They do not imply that every algorithm is appropriate or tuned.

From a separate clean baseline checkout with its own environment, run these inventory checks.

```sh
uv sync --locked
wc -l packages/*/src/*/*.py | sort -nr | head
.venv/bin/python - <<'PY'
from collections import Counter
from pathlib import Path
from ml_framework.algorithm_catalog import ALGORITHMS
for package in sorted(Path("packages").glob("ml_*/src/ml_*")):
    files = list(package.rglob("*.py"))
    print(package.name, len(files), sum(len(p.read_text().splitlines()) for p in files))
print(len(ALGORITHMS), Counter(t for a in ALGORITHMS for t in a.tasks))
PY
```

## Reproduce the boundary failures

Use the same snippet on both revisions. Each case is independent. The first replaces one expected observation with an alias. The second moves availability 100 ns past cutoff. The third supplies a Python time zone whose offset includes seconds, then checks whether its serialized form still represents the original instant.

```python
from datetime import timedelta, timezone
import json
from ml_delivery.assessment import Plan, compare, example

plan, panel = example()
a, b, *rest = plan.population
alias = a.model_copy(update={"key": b.key})
try:
    report = compare(plan.model_copy(update={"population": (a, alias, *rest)}), panel)
    print("alias", report.rows, report.blockers)
except ValueError:
    print("alias rejected")

raw = json.loads(plan.model_dump_json())
raw["population"][0]["available"] = "2025-01-01T00:00:00.0000001Z"
try:
    print("same digest", Plan.model_validate_json(json.dumps(raw)).digest() == plan.digest())
except ValueError:
    print("precision rejected")

offset = timezone(timedelta(seconds=30))
changed = a.model_copy(update={"cutoff": a.cutoff.astimezone(offset)})
try:
    validated = Plan.model_validate(plan.model_copy(update={"population": (changed, b, *rest)}))
    saved = Plan.model_validate_json(validated.model_dump_json())
    print("cutoff shift", saved.population[0].cutoff - a.cutoff)
except ValueError:
    print("offset rejected")
```

The baseline returned `alias 12 ()`, `same digest True` and `cutoff shift 0:00:30`. The candidate rejected each input. The original workspace audit already refused the simple alias. The lossy-offset case could produce 24 claims for 12 observations. After the fix, the original panel stays at 12 claims and the supported +05:30 representation resolves to the same plan. The repeated-hour test also freezes a valid New York fall-back plan twice and rejects a feature from the later fold.

The [regression suite](../tests/test_assessment_engine.py) pins the report digest from the release, the digest of sorted persisted claims, and a 311-row panel with 137 unequal histories spanning two bootstrap batches. It also checks equal-entity weighting, group support, repeated freezes, privacy and an additive index upgrade. The [existing fault tests](../tests/test_m3_evaluation_parity.py) cover concurrent claims, partial overlap, substitution, interruption after commit and the CLI.

### Scheduler finding at c6fbffa

Run this historical example on that revision. The [later fix](roadmap/0.1.2.md) omits duplicate names.

This test substitutes two local providers. It performs no discovery on the host and runs no jobs. Both orders returned one entry, with the last provider winning. The test demonstrates an ambiguity when duplicate providers exist. It does not establish a duplicate in the current GTM installation.

```python
from types import SimpleNamespace
from unittest.mock import patch
from ml_delivery import scheduling

first, second = object(), object()
for a, b in ((first, second), (second, first)):
    points = [SimpleNamespace(name="same", load=lambda item=item: item) for item in (a, b)]
    with patch.object(scheduling, "entry_points", return_value=points):
        runners = scheduling.discover_job_runners()
        print(len(runners), runners.get("same") is b)
```

## Performance and scaling

### Full calculation

One fresh process per revision and panel size. Each process ran one warm-up and five timed calls on the same panel. Entries are medians in milliseconds, with peak process memory in MiB. Times include validation, loss computation, resampling and input identity construction. They exclude file I/O, database sealing and hashing the returned report. Other local workloads were active. No time here is a service objective.

| Rows | Entities | v0.1.1 ms | Candidate ms | v0.1.1 MiB | Candidate MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 50 | 9.59 | 4.86 | 49.0 | 50.7 |
| 1,000 | 500 | 47.17 | 51.32 | 54.7 | 56.3 |
| 10,000 | 5,000 | 456.70 | 513.98 | 128.6 | 125.0 |

Every matching pair produced the same report digest. For 10,000 rows, individual times ranged from 452.81 to 494.97 ms on the baseline and 484.75 to 526.06 ms on the candidate. Treat the roughly 13% higher median as a regression to investigate. A separate profile of six candidate calls recorded 3.68 seconds inside contract digest calls and 5.30 seconds inside comparison. These are nested cumulative measurements with profiler overhead. Profile revalidation and serialization before changing estimators or adding workers. Preserve canonical bytes and the validation of copied contracts.

The new sampler draws at most 65,536 values in a batch, or one complete wider draw. It preserves entity order and the random sequence. The original loop allocated one draw per call. Batching reduces Python iterations for small panels and can increase temporary memory. The complete panel and loss histories still reside in memory. This change does not make evaluation streaming.

Save the following as a temporary Python file and run it with each checkout's `.venv/bin/python -I`, passing the row count. On Linux divide the peak RSS counter by 1,024 instead of 1,048,576.

```python
from datetime import timedelta
from statistics import median
from time import perf_counter
import resource
import sys
from ml_delivery.assessment import compare, example

n = int(sys.argv[1])
plan, records = example()
m = plan.population[0]
members = tuple(
    m.model_copy(
        update={
            "key": f"k{i}",
            "entity": f"u{i // 2}",
            "outcome_at": m.outcome_at + timedelta(seconds=i % 2),
        }
    )
    for i in range(n)
)
plan = plan.model_copy(update={"population": members})
rows = tuple(records[i % 12].model_copy(update={"key": f"k{i}"}) for i in range(n))
expected = compare(plan, rows).digest()
times = []
for _ in range(5):
    start = perf_counter()
    result = compare(plan, rows)
    times.append(1000 * (perf_counter() - start))
    assert result.digest() == expected
print(n, median(times), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, expected)
```

### Claims lookup

A separate SQLite microbenchmark used 200,000 synthetic claims and 100 matching rows per plan. With two warm-ups and 20 timed iterations, the median lookup fell from 13.95 ms to 0.016 ms. The same-value update fell from 13.38 ms to 0.007 ms. The query plan changed from `SCAN claims` to a search on `claims_by_plan`. Database pages occupied 59,973,632 bytes before the index and 74,854,400 bytes afterwards, about 25% more. These measurements exclude index creation, commit, fsync, scoring and contention. They do not predict end-to-end speedup. The first successful write on a legacy workspace builds the index inside the transaction. Budget for time and free disk before that upgrade.

To reproduce, use a disposable database and the repository connection factory. The original isolated timing probe used SQLite defaults. The factory below uses the project's journal settings, so compare plans and rerun timings on the target filesystem.

```python
from contextlib import closing
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from ml_contracts.sqlite import connect_sqlite

with TemporaryDirectory() as folder, closing(connect_sqlite(Path(folder) / "claims.db")) as db:
    db.execute("CREATE TABLE claims(member TEXT PRIMARY KEY, plan TEXT NOT NULL, result TEXT)")
    db.executemany(
        "INSERT INTO claims VALUES (?,?,?)",
        ((f"{i:064x}", f"{i // 100:064x}", f"{i // 100:064x}") for i in range(200_000)),
    )
    db.commit()
    for indexed in (False, True):
        if indexed:
            db.execute("CREATE INDEX claims_by_plan ON claims(plan)")
        print(
            db.execute("PRAGMA page_count").fetchone()[0]
            * db.execute("PRAGMA page_size").fetchone()[0]
        )
        for sql in (
            "SELECT member FROM claims WHERE plan=? AND result=?",
            "UPDATE claims SET result=? WHERE plan=?",
        ):
            args = ("0" * 64,) * 2
            print(db.execute("EXPLAIN QUERY PLAN " + sql, args).fetchall())
            times = []
            for _ in range(22):
                start = perf_counter()
                cur = db.execute(sql, args)
                rows = cur.fetchall()
                assert (len(rows) or cur.rowcount) == 100
                times.append(1000 * (perf_counter() - start))
            print(median(times[2:]))
```

## Verification and scope

The five Devloop council passes covered core architecture and tests, data and statistics, operations, security, and claims and editing. Independent review caught offset loss, two missing mutation checks and an error chain that exposed private paths on a failed retry. All were reproduced and corrected. The independent reviewers cleared the resulting engine branch. A branch review is local. GitHub status publication requires an actual PR.

```sh
uv sync --locked
devloop doctor
devloop tasks verify --task engine
devloop verify --base origin/main
```

Run these from the engine branch against the reviewed baseline. For the documentation follow-up use the engine branch as base. The engine task passed 47 focused tests. The full offline suite passed 871 tests, compared with 854 on the release. The focused checks overlap the full suite. All 11 Devloop gates passed on the final engine commit. Direct and source-rebuilt wheels matched byte for byte for all five distributions. Each route passed four clean Python environments on this host. Contracts installed six distributions, the engine installed 11, tabular installed 36 and forecast installed 63. The engine ran both comparison examples with delivery, adapters, HTTP, scikit-learn and DuckDB absent. These are environment inventory counts, including transitive dependencies. The independent recovery rehearsal restored the original run at generation three.

The disposable consumer rehearsal imported the exact engine commit through GTM Toolkit's release script. The resulting lock changed just the five ML versions. All 351 selected tests passed across release checks, algorithm and forecasting catalogs, search spaces and validation. The trial changed 28 files, with 1,357 additions and 272 deletions, including accumulated upstream work since the consumer's pin at `3350a5b`. Stage a separate adoption review before updating the consumer. Reverting with the release script restored the original pin and a clean worktree. This was a focused integration test. It did not exercise live jobs, the entire GTM suite, external destinations or real financial data.
