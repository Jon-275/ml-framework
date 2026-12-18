"""Leadforge's synthetic leads: reading the pinned tables, and what is known at day 30."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from ml_delivery.leadforge import (
    BUNDLE,
    COLUMNS,
    FEATURES,
    FRAME_COLUMNS,
    ROWS,
    block_of,
    dataset_spec,
    leadforge_frame,
    read_leadforge,
)
from ml_delivery.public_fetch import SourceDigestError

DAY0 = pd.Timestamp("2024-01-10")
#: Pinned so a change of the hash or its buckets, which would move accounts, fails here.
EXPECTED_BLOCKS = {"acct_000001": "calibrate", "acct_000002": "train", "acct_000336": "calibrate"}


def _day(offset: int) -> str:
    """The date ``offset`` days after the leads' creation day."""
    return str((DAY0 + pd.Timedelta(days=offset)).date())


def _tables(conversions: dict[str, int | None]) -> dict[str, pd.DataFrame]:
    """Made-up tables: one lead per entry, converting that many days after day 0 (or never).

    Each lead has its own account and contact. Columns the reader must never
    use are present and filled, so a test can change them.
    """
    names = list(conversions)
    leads = pd.DataFrame(
        {
            "lead_id": names,
            "contact_id": [f"cnt_{name}" for name in names],
            "account_id": [f"acct_{name}" for name in names],
            "lead_created_at": _day(0),
            "lead_source": ["inbound", "outbound"] * (len(names) // 2)
            + ["inbound"] * (len(names) % 2),
            "first_touch_channel": "web",
            "owner_rep_id": "rep_1",
            "converted_within_90_days": [days is not None for days in conversions.values()],
            "conversion_timestamp": [None if d is None else _day(d) for d in conversions.values()],
        }
    )
    accounts = pd.DataFrame(
        {
            "account_id": leads.account_id,
            "company_name": "Made Up Ltd",
            "industry": "logistics",
            "region": "UK",
            "employee_band": "200-499",
            "estimated_revenue_band": "10M-50M",
            "process_maturity_band": "high",
            "created_at": _day(-100),
        }
    )
    contacts = pd.DataFrame(
        {
            "contact_id": leads.contact_id,
            "account_id": leads.account_id,
            "job_title": "Buyer",
            "role_function": "procurement",
            "seniority": "director",
            "buyer_role": "champion",
            "email_domain_type": "corporate",
            "created_at": _day(-50),
        }
    )
    first = names[0]
    touches = pd.DataFrame(
        {
            "touch_id": ["t1", "t2", "t3", "t4"],
            "lead_id": first,
            "touch_timestamp": [_day(-1), _day(0), _day(30), _day(31)],
            "touch_type": "email",
        }
    )
    sessions = pd.DataFrame(
        {"session_id": ["s1"], "lead_id": first, "session_timestamp": [_day(5)], "page_views": 3}
    )
    activities = pd.DataFrame(
        {
            "activity_id": ["a1", "a2"],
            "lead_id": first,
            "rep_id": "rep_1",
            "activity_timestamp": [_day(29), _day(60)],
            "activity_outcome": "connected",
        }
    )
    opportunities = pd.DataFrame(
        {
            "opportunity_id": ["o1", "o2", "o3"],
            "lead_id": [first, first, names[-1]],
            "created_at": [_day(3), _day(4), _day(40)],
            "stage": "closed_won",
            "estimated_acv": 90_000,
            "close_outcome": "won",
            "closed_at": _day(80),
        }
    )
    return {
        "accounts": accounts,
        "contacts": contacts,
        "leads": leads,
        "opportunities": opportunities,
        "sales_activities": activities,
        "sessions": sessions,
        "touches": touches,
    }


def _files(tmp_path: Path, tables: dict[str, pd.DataFrame]) -> dict[str, Path]:
    """The tables written as parquet files, by file name."""
    files = {}
    for name, table in tables.items():
        files[f"{name}.parquet"] = tmp_path / f"{name}.parquet"
        table.to_parquet(files[f"{name}.parquet"])
    return files


CASES = {"a": 30, "b": 31, "c": 90, "d": 91, "e": None, "f": 0}


def test_only_the_named_columns_of_the_pinned_tables_are_read(tmp_path: Path) -> None:
    """The reader keeps the columns it names and no other, and holds the tables to their rows."""
    files = _files(tmp_path, _tables(CASES))
    tables = read_leadforge(files, rows=None)
    assert {name: tuple(table.columns) for name, table in tables.items()} == dict(COLUMNS)
    for hidden in ("process_maturity_band", "estimated_acv", "stage", "close_outcome"):
        assert all(hidden not in table.columns for table in tables.values())
    assert sorted(f"{name}.parquet" for name in COLUMNS) == sorted(f.filename for f in BUNDLE.files)
    assert sorted(ROWS) == sorted(COLUMNS) and ROWS["leads"] == 5_000
    with pytest.raises(SourceDigestError, match="accounts has 6 rows, not 1500"):
        read_leadforge(files)
    with pytest.raises(SourceDigestError, match="table touches is not among the files"):
        read_leadforge({k: v for k, v in files.items() if k != "touches.parquet"}, rows=None)
    files["sessions.parquet"].write_bytes(b"not parquet")
    with pytest.raises(SourceDigestError, match="table sessions cannot be read"):
        read_leadforge(files, rows=None)
    _tables(CASES)["leads"].drop(columns="lead_source").to_parquet(files["leads.parquet"])
    with pytest.raises(SourceDigestError, match="table leads cannot be read"):
        read_leadforge(files, rows=None)


def test_a_lead_is_scored_at_day_30_and_judged_on_days_31_to_90() -> None:
    """Converted by day 30: left out and counted. Day 31 to 90: converted. Later or never: not."""
    spec, frame, left_out = leadforge_frame(_tables(CASES))
    assert left_out == {"converted by day 30": 2}  # a (day 30) and f (day 0)
    assert dict(zip(frame.lead_id, frame.converted, strict=True)) == {
        "b": 1,
        "c": 1,
        "d": 0,
        "e": 0,
    }
    assert spec.target == "converted" and spec.features == FEATURES
    assert spec.primary_key == ("lead_id",) and spec.entity_columns == ("account_id",)
    kinds = {column.name: column.availability for column in spec.columns}
    assert kinds["converted"] == "after_outcome" and kinds["touches_to_day_30"] == "at_origin"
    assert list(frame.columns) == ["lead_id", "account_id", *FEATURES, "block", "converted"]
    assert tuple(frame.columns) == FRAME_COLUMNS and spec == dataset_spec()


def test_only_events_from_creation_to_day_30_are_counted() -> None:
    """A touch on day 30 counts; one on day 31, or before the lead existed, does not."""
    _, frame, _ = leadforge_frame(_tables({"b": 31, "z": None}))
    first = frame.set_index("lead_id").loc["b"]
    assert first.touches_to_day_30 == 2 and first.sessions_to_day_30 == 1
    assert first.activities_to_day_30 == 1 and first.opportunity_by_day_30 == 1  # two, shown as 1
    last = frame.set_index("lead_id").loc["z"]
    assert last.touches_to_day_30 == 0 and last.opportunity_by_day_30 == 0  # opened on day 40


def test_nothing_after_day_30_and_no_hidden_column_reaches_a_feature() -> None:
    """Changing later events, the outcome flag and the hidden columns changes no feature."""
    tables = _tables(CASES)
    _, before, _ = leadforge_frame(tables)
    changed = _tables(CASES)
    changed["touches"].loc[3, "touch_timestamp"] = _day(89)
    changed["sales_activities"].loc[1, "activity_timestamp"] = _day(31)
    changed["opportunities"]["stage"] = "closed_lost"
    changed["opportunities"]["estimated_acv"] = 1
    changed["accounts"]["process_maturity_band"] = "low"
    changed["leads"]["converted_within_90_days"] = False
    changed["leads"]["first_touch_channel"] = "event"
    _, after, _ = leadforge_frame(changed)
    assert before.equals(after)
    later = _tables(CASES)
    later["leads"].loc[later["leads"].lead_id == "d", "conversion_timestamp"] = _day(60)
    _, moved, _ = leadforge_frame(later)
    assert moved[["lead_id", *FEATURES]].equals(before[["lead_id", *FEATURES]])
    assert not moved.converted.equals(before.converted)


def test_an_account_s_leads_are_always_in_one_block() -> None:
    """The block comes from the account id alone, about 60/20/20."""
    assert {name: block_of(name) for name in EXPECTED_BLOCKS} == EXPECTED_BLOCKS
    blocks = [block_of(f"acct_{number:06d}") for number in range(20_000)]
    assert blocks.count("train") / 20_000 == pytest.approx(0.6, abs=0.02)
    assert blocks.count("report") / 20_000 == pytest.approx(0.2, abs=0.02)
    tables = _tables({f"lead_{n:03d}": None for n in range(60)})
    tables["leads"]["account_id"] = [f"acct_{n % 7}" for n in range(60)]
    tables["accounts"] = (
        tables["accounts"].head(7).assign(account_id=[f"acct_{n}" for n in range(7)])
    )
    _, frame, _ = leadforge_frame(tables)
    assert (frame.groupby("account_id").block.nunique() == 1).all() and len(frame) == 60
    assert frame.lead_id.tolist() == sorted(frame.lead_id)


def test_tables_that_do_not_fit_together_are_refused() -> None:
    """A repeated lead, a lead without its account, or a conversion before creation stops it."""
    doubled = _tables(CASES)
    doubled["leads"] = pd.concat([doubled["leads"], doubled["leads"].head(1)])
    with pytest.raises(SourceDigestError, match="lead id is repeated"):
        leadforge_frame(doubled)
    orphan = _tables(CASES)
    orphan["accounts"] = orphan["accounts"].iloc[1:]
    with pytest.raises(SourceDigestError, match="no account, contact or category"):
        leadforge_frame(orphan)
    early = _tables({"a": -1, "b": None})
    with pytest.raises(SourceDigestError, match="converted before it was created"):
        leadforge_frame(early)
    undated = _tables(CASES)
    undated["leads"].loc[2, "lead_created_at"] = None
    with pytest.raises(SourceDigestError, match="no creation date"):
        leadforge_frame(undated)
    for change in ({"touch_timestamp": None}, {"lead_id": "nobody"}):
        stray = _tables(CASES)
        stray["touches"].loc[0, next(iter(change))] = next(iter(change.values()))
        with pytest.raises(SourceDigestError, match="touches has no date or no lead"):
            leadforge_frame(stray)


def test_days_are_calendar_days_and_rows_come_out_in_lead_order() -> None:
    """A time of day does not move a boundary, and the frame is sorted whatever the input order."""
    timed = _tables({"b": 31, "a": 30, "c": None})
    timed["leads"]["lead_created_at"] = _day(0) + " 18:00:00"
    timed["leads"]["conversion_timestamp"] = [_day(31) + " 09:00:00", _day(30) + " 23:00:00", None]
    timed["touches"]["touch_timestamp"] = [
        *(_day(-1) + " 23:59:00", _day(0) + " 01:00:00"),
        *(_day(30) + " 23:00:00", _day(31) + " 00:30:00"),
    ]
    _, frame, left_out = leadforge_frame(timed)
    assert frame.lead_id.tolist() == ["b", "c"] and left_out == {"converted by day 30": 1}
    assert frame.converted.tolist() == [1, 0] and frame.touches_to_day_30.tolist() == [2, 0]
