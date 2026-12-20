# Plan work after ML Framework 1.1

The [implementation review](implementation.md) covers the four local candidate
sets. For a runnable example, use [territory and account planning](../../allocation.md)
with the matching source and the [1.4.0 checks](../releases/1.4.0.md).
The [published installation guide](../enhancements/stable.md) remains on 1.1.0.
Local completion covers source, tests, evidence and review. It confers no
permission to publish a release, update a consumer or change ownership.

Read the [original reproductions](findings.md) before migrating. Reconcile
historical keys, forecasts, temporal inputs and decision evidence. Keep affected
automation suspended until its prior state can be verified.

## Choose and verify a task

From the repository root with Python 3.12, run `uv sync --locked` to prepare a private environment. The following commands only read the plan.

```sh
.venv/bin/python scripts/roadmap.py --next --check
.venv/bin/python scripts/roadmap.py --next --batch
.venv/bin/python scripts/roadmap.py --next --ready
.venv/bin/python scripts/roadmap.py --next --task GTM-03b
.venv/bin/python scripts/roadmap.py --next
```

Expect “Roadmap records consistent.” A completed register has no further assignments. If a task reopens, compare the four-slot suggestion with all dependency-ready tasks. The example work order shows fixed-territory ownership, its first failing test and GTM-C. The summary lists open work, active owners, holds, PR members and predecessors, release review gates and elapsed scenarios. On error restore matching CSVs or repair the reported field, rerun the check and run `.venv/bin/python -m pytest -q tests/test_next_roadmap.py`. Never treat missing output as an empty queue.

| Decision | Source |
| --- | --- |
| Which behavior, owner and proof? | [Tasks and commit subjects](tasks.csv) grouped by [milestone](milestones.csv). The ID without its last letter names the milestone. |
| Where does the change belong? | [Architecture and design council decisions](architecture.md) and [verification and evidence index](verification.md) |
| How can a plan be challenged? | [Territories and assignments](territories.md) and [scenario matrix](scenarios.csv) |
| What ships together? | [PR register](prs.csv), [work sequence and release gates](delivery.md) and [planning PR draft](integration.md) |

The [M](../tasks.csv) and [N](../enhancements/tasks.csv) registers retain their original evidence. X01 revisits M03/M05/M07 and N02/N10/N11. X02–04 extend M09–17/M21–23 and N01–07/N10–11. X05–07 build on M18–27 and N04–09/N12. R gates repeat M28/N13–14 per new pair. GTM-01a through GTM-05e keep the planning brief's IDs. M25 and N04a are historical ranking controls only. No older status transfers.
