# Compare a model with the current decision rule

If a team can make one call today, which ranking would identify more subsequent
losses at that capacity? This offline Python example uses invented scores and
outcomes. Run it in an environment with ML Delivery installed.

```python
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_delivery.business_baseline import Outcome, Ranking, Selection, freeze_selection, review

start = datetime(2025, 1, 1, tzinfo=UTC)
end = start + timedelta(days=90)
plan = Selection(
    cutoff=start,
    window_end=end,
    capacity=1,
    rule_version="existing-rule-v1",
    candidate_version="model-v1",
    rankings=tuple(
        Ranking(entity=k, available_at=start, reference=r, candidate=c)
        for k, r, c in [("a", 80.0, 20.0), ("b", 60.0, 90.0), ("c", 10.0, 30.0)]
    ),
)
with TemporaryDirectory() as directory:
    root = Path(directory)
    key = freeze_selection(root, plan)
    # In practice, lodge this digest with the reviewer before opening the outcomes.
    labels = tuple(
        Outcome(entity=k, cutoff=start, window_end=end, lost=k == "b", mature_at=end) for k in "abc"
    )
    report = review(root, key, labels, observed_through=end)
    assert report.reference.hits == 0 and report.candidate.hits == 1
    print(report.model_dump_json(indent=2))
```

The rule selected A and the model selected B. Only B experienced a loss. Each
method had one slot. Precision divides hits by slots. Loss share divides hits by
all losses and is null when no losses occurred.

For a real comparison, use a private persistent workspace. Freeze one score pair
per eligible entity before seeing labels. Record the later availability time of
the two scores. Higher scores receive priority, with ties broken by ascending
entity ID. Reverse scores that predict retention. Supply the original digest
when the full window has matured. Missing scores or outcomes require correction
before review. Check source coverage separately. The tool cannot detect entities
omitted upstream, certify timestamps or prevent repeated analyses.

This comparison describes historical rankings. It establishes neither statistical
confidence nor the effect of a call. Use independent held-out evidence for model
review. No calls, model activation or CRM writes occur.

## Audit several decision dates

Use [the capacity audit](../packages/ml_delivery/src/ml_delivery/capacity.py)
to see which outcomes are still unknown. Each date keeps its original slots.
The existing `review` function still requires every outcome.

Run this synthetic example with the development ML Delivery wheel and its
dependencies, or the project Python after `uv sync --locked`. It writes two
selections to a temporary directory. The audit reads them without changing them.

```python
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_contracts.base import canonical_digest
from ml_delivery.business_baseline import Outcome, Ranking, Selection, freeze_selection
from ml_delivery.capacity import Assignment, AuditPlan, Roster, Snapshot, audit

first = datetime(2025, 1, 1, tzinfo=UTC)
week = timedelta(days=7)
dates = (first, first + week)
rows = (("a", 8, 7), ("b", 7, 7), ("c", 1, 8), ("d", 2, 2))
members = tuple(
    Assignment(entity=k, unit="shared" if k in "ab" else k, segment="east" if k in "ab" else "west")
    for k, _, _ in rows
)


def freeze(root: Path, day: datetime) -> Roster:
    """Fix the two rankings and account assignments for this date."""
    selection = Selection(
        rule_version="rule-v1",
        candidate_version="model-v1",
        cutoff=day,
        window_end=day + week,
        capacity=2,
        rankings=tuple(
            Ranking(entity=k, available_at=day, reference=r, candidate=c) for k, r, c in rows
        ),
    )
    return Roster(selection_digest=freeze_selection(root, selection), members=members)


def snapshot(day: datetime, roster: Roster) -> Snapshot:
    """Leave d missing in the second week."""
    end = day + week
    return Snapshot(
        selection_digest=roster.selection_digest,
        source_digest=canonical_digest(["sample-v1", day.isoformat()]),
        source_complete=day == first,
        outcomes=tuple(
            Outcome(entity=k, cutoff=day, window_end=end, mature_at=end, lost=k in "ac")
            for k in ("abcd" if day == first else "abc")
        ),
    )


with TemporaryDirectory() as directory:
    root = Path(directory)
    plan = AuditPlan(
        windows=tuple(freeze(root, date) for date in dates),
        outcome_definition="weekly-loss-v1",
        segments=("east", "west", "north"),
        minimum_units=2,
    )
    key = plan.digest()
    sources = tuple(snapshot(d, w) for d, w in zip(dates, plan.windows, strict=True))
    report = audit(root, plan, key, sources, observed_through=first + 2 * week)
    print(report.units)
    for window in report.windows:
        rates = [
            side.metrics.precision if side.metrics else None
            for side in (window.reference, window.candidate)
        ]
        print(window.overlap, window.population.unknown, rates)
```

Expect three declared units across eight observations. The rule selects a and b.
The candidate selects c and a because a precedes b at the tied boundary.
Both weeks share one slot between lists. Week one prints `1 0 [0.5, 1.0]`.
Week two prints `1 1 [None, None]`. Inspect `window.blockers`. Week two has
incomplete source coverage and a missing outcome for d. Either condition
withholds both rates, even though neither list selected d. Restore d and
confirm coverage before comparing rates. Check `window.segments` for the
one-unit east group and absent north group. The example minimum applies to
group support only. It gives no statistical guarantee.

Keep the plan digest separately before opening labels. Declare all groups and
use stable opportunity and account IDs. Preserve each source revision and use
its digest in the snapshot. Confirm upstream eligibility, missing scores and
coverage independently. Use the later of window close and actual availability
for `mature_at`. Until close, every slot is open. After close, absent labels
are missing and later labels count as late. Never substitute a negative.

For a failed audit check the original selection, unit mapping, timestamps and
snapshot bindings. Preserve earlier results and review a corrected snapshot
separately. Keep even small-group counts private. A declared account count
cannot establish independence across accounts or weeks. The audit makes no
pooled estimate and authorizes no action. See the [replay tests](../tests/test_capacity.py).
