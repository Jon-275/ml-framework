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
        for k, r, c in [("a", 80., 20.), ("b", 60., 90.), ("c", 10., 30.)]
    ),
)
with TemporaryDirectory() as directory:
    root = Path(directory)
    key = freeze_selection(root, plan)
    # In practice, lodge this digest with the reviewer before opening the outcomes.
    labels = tuple(
        Outcome(entity=k, cutoff=start, window_end=end, lost=k == "b", mature_at=end)
        for k in "abc"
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
