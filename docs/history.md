# Build historical features

Supply an observation key, the complete entity key and the time of the decision.
For each feature version, record when it took effect and when it first became
available to the decision maker. Use timezone-aware times at microsecond
precision or coarser. Keep IDs as strings when leading zeros matter.

Run this example in the installed Python environment. A late correction arrives
on January 5. The January 3 observation must retain the original count.

```python
from datetime import UTC, datetime
from ml_framework.history import Fact, Query, build_history

account = ("west", "0042")
start = datetime(2025, 1, 1, tzinfo=UTC)
queries = [Query(key=(day,), entity=account, cutoff=start.replace(day=day)) for day in (3, 5)]
facts = [
    Fact(
        entity=account,
        feature="sessions",
        effective_at=start,
        known_at=start.replace(day=day),
        value=count,
    )
    for day, count in [(2, 10), (5, 18)]
]
result = build_history(queries, facts, features=("sessions",), source_revision="usage-v3")
assert [row.matches[0].value for row in result.rows] == [10, 18]
print(result.digest)
```

Both times must be at or before the cutoff. The latest effective time wins.
For that time, the latest known correction wins. Duplicate versions and
duplicate observation keys stop the build. Use the same entity fields in the
same order everywhere. The integer 1 and the string "1" identify distinct entities.

Rows follow query order. Matches follow feature order. A missing match is
`None`. A matched fact with `value=None` records an explicit null. Retain the
matched times when mapping rows to training data. Use the result digest as
the preparation revision when freezing that snapshot. It covers the complete
input, including future facts, the requested features and the source revision.
Reordering queries or facts keeps the digest unchanged.

This in-memory operation assumes the supplied history is complete and its
timestamps accurate. It cannot recover overwritten source values.
