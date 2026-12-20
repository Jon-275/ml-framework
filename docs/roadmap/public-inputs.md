# Replay public reference data

Use three pinned extracts to check data intake and rehearse a weekly ranking.
The [reader](../../examples/public_inputs.py) verifies size and SHA-256 before
parsing. It reads one CSV inside the CRM archive in memory. Keep all files in
a private, ignored `work/sources` directory. Never import code or models from
a dataset.

## Obtain the files

Use a trusted checkout with `uv sync --locked`, curl and the
[Government Data CLI](https://github.com/Jon-275/government-data-pp-cli)
on your path. The automated run used the local CLI source at `dcdd069`.
These downloads contact public hosts. Start with an unused directory.
Keep earlier versions and receipts separate.

```sh
set -eu
mkdir -p work
mkdir -m 700 work/sources
curl -fsSL --proto '=https' --max-filesize 1500000 \
  'https://www.kaggle.com/api/v1/datasets/download/innocentmfa/crm-sales-opportunities?datasetVersionNumber=1' \
  -o work/sources/pipeline.zip
curl -fsSL --proto '=https' --max-filesize 5000000 \
  'https://huggingface.co/datasets/t22000t/bike-sharing-tabular/resolve/6b645e0cedbc5208fcca11ac94544b088478bf61/hour.csv' \
  -o work/sources/hour.csv
government-data-pp-cli california dataset --id a3d2acdb-38ca-4b94-a736-04f417d251df --json
government-data-pp-cli resource download --max-bytes 6000000 --json \
  --url 'https://bythenumbers.sco.ca.gov/api/v3/views/da2q-agh9/export.csv?accessType=DOWNLOAD' \
  --output work/sources/county.csv
```

Check the catalog URL and terms before downloading. The California export
can change in place. On any mismatch preserve the old copy, compare the
publisher's revision, reconcile all controls and review a new pin separately.
Do not accept a replacement by updating the checksum alone.

| File and attribution | Publisher label | Checks on December 19, 2026 UTC |
| --- | --- | --- |
| [CRM sales opportunities, innocentmfa](https://www.kaggle.com/datasets/innocentmfa/crm-sales-opportunities), Kaggle v1 | Apache 2.0 in listing | 145,940 archive bytes. 8,800 distinct opportunity IDs in `sales_pipeline.csv`. 1,425 rows lack an account. |
| [Bike sharing, t22000t](https://huggingface.co/datasets/t22000t/bike-sharing-tabular), [H. Fanaee-T, UCI (2013)](https://doi.org/10.24432/C5W894) | CC BY 4.0 | 1,156,736 bytes. 17,379 distinct hours in 2011–12. Casual plus registered counts reconcile to 3,292,679 rentals. Leave the 165 absent hours missing. |
| [County revenues per capita](https://data.ca.gov/dataset/county-revenues-per-capita), California State Controller’s Office | Creative Commons Attribution in catalog | 65,055 bytes. 57 counties with 23 fiscal years each from 2003 through 2025. All 1,311 per-capita values agree within half a dollar. |

Publisher labels describe the listings. Confirm upstream rights before redistribution.
County totals across years serve only as an arithmetic check. This extract lacks
original close vintages. The bike counts establish coverage only. Keep components
of the target out of future model inputs.

## Check the five decisions

Run from the repository root. The replay uses a temporary local workspace and
prints a single aggregate JSON report. The automated tests use generated data
and need no downloads.

```sh
uv run --locked python -m examples.replay_opportunities
devloop tasks verify --task public-replay
```

M25b uses a retrospective proxy for [the weekly question](pilots.md).
The public file lacks stage history, original ranks, the team's rule and
verified availability times. Treat each Monday as ending at 23:59:59 UTC.
Assume recorded engagement and prior closure dates were available that day.
Exclude records with no engagement by then or a close on or before that date.
Leave eligible records without accounts unscored. The remaining records form
the denominator for both rankings. Missing accounts occur only in the two
unresolved stages, so this comparison is sensitive to selection.

Freeze both simulated scores, 100 slots and account membership before deriving
the outcome. Use 0.25 for engagements aged at least 30 days and 0.15 otherwise
for the reference. The candidate assigns 0.35 to newer engagements and 0.15
otherwise. Break ties by ascending original ID. Count a dated win in the next
30 days, including day 30. The generic `lost` field carries that event flag
inside the audit. A zero means no such win recorded in this file. Historical
coverage outside the extract is unknown. Assume coverage ends December 31, 2017.

The automated run at `fdcf836` produced identical reports on repeat. Each
row covers all 8,800 records. Scored plus unscored equals eligible. Each
hit count uses 100 slots. Recall divides those hits by scored events.

| 2017 cutoff | Excluded | Eligible | Unscored | Scored | Events | Reference hits / recall | Candidate hits / recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nov 6 | 6,287 | 2,513 | 1,063 | 1,450 | 330 | 26 / 7.88% | 25 / 7.58% |
| Nov 13 | 6,387 | 2,413 | 1,069 | 1,344 | 346 | 24 / 6.94% | 35 / 10.12% |
| Nov 20 | 6,495 | 2,305 | 1,073 | 1,232 | 375 | 26 / 6.93% | 41 / 10.93% |
| Nov 27 | 6,621 | 2,179 | 1,075 | 1,104 | 397 | 26 / 6.55% | 60 / 15.11% |
| Dec 4 | 6,744 | 2,056 | 1,078 | 978 | Open | Withheld | Withheld |

All 978 scored observations in the last window are immature. For completed
windows, `calibration` lists score, count and observed rate. On November 6 the
candidate's 0.35 group recorded 53 wins among 200 opportunities (26.5%).
The scores are illustrative. The 5,130 paired observations include repeated
opportunities across overlapping windows. Average reference minus candidate
squared probability error first within each account and then across the 85
accounts. The difference was −0.003171. Removing one whole account at a time
gave −0.003771 to −0.002576. This is a sensitivity range. The framework
withheld a confidence bound because accounts may share shocks.

No ranking establishes outreach impact or authority to act. A field trial
requires the actual incumbent, independent evidence and an owner decision.
See the [M25c decision](pilots.md#application-dependencies).

## Verify the enhancement replay

With the three verified files above, run
`.venv/bin/python -m scripts.check_opportunities`. The second calculation
uses integer percentage points and exact fractions for account-level Brier
differences. It checks exclusions, calibration bins, capacity, maturity and
both rankings' aggregate counts against the example. Separately it compares
the ranking function's selected IDs against the specified tie rule in memory.
The aggregate report alone cannot identify a swap between tied non-events.
A mismatch stops the run.
Keep the input pins and reconcile the date and account filters first.

At 100 slots, the four mature lists above gained −1, 11, 15 and 34 recorded
wins, or 14.75 per list on average. The fifth remains withheld. Across
5,130 matched scores in 85 accounts, equal-account Brier gain was
−0.003171285. Finding more recorded wins on average did not improve
probability error. Repeated opportunities and overlapping windows prevent
an independent-week interpretation. No outreach was performed or evaluated.
