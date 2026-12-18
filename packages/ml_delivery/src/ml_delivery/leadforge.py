"""Leadforge's synthetic B2B leads: the tables, and what is known about a lead at day 30.

Leadforge (leadforge-dev/leadforge-datasets, MIT) is *synthetic*: a program
generated a made-up procurement-software company's accounts, contacts, leads
and their activity. Nothing in it describes a real company or person.

:func:`read_leadforge` reads the seven pinned tables. :func:`leadforge_frame`
builds one row per lead that had not converted by day 30 after it was created
(some of those leads had already been lost by then; they stay in, as leads that
do not convert):
what was known about the lead on that day, and whether it converted between
day 31 and day 90. Counts of touches, sessions and sales activities read only
events dated up to day 30.

Never read: the lead's stage and outcome, the opportunity's value, stage and
outcome, the account's ``process_maturity_band`` (the generator's own hidden
driver) and any event after day 30.

All leads were created in one month, so this is one cohort: a frame can be
split by account, not by time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pandas as pd
from ml_contracts import DatasetSpec

from .public_fetch import BUNDLES, SourceDigestError

#: Days after a lead's creation at which it is scored, and by which it must convert.
LANDMARK_DAYS: Final = 30
HORIZON_DAYS: Final = 90
#: Rows each pinned table holds.
ROWS: Final[Mapping[str, int]] = {
    "accounts": 1_500,
    "contacts": 4_200,
    "leads": 5_000,
    "opportunities": 4_641,
    "sales_activities": 60_739,
    "sessions": 14_565,
    "touches": 54_803,
}
#: The columns read from each table. No other column is ever used.
COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "accounts": ("account_id", "industry", "region", "employee_band", "estimated_revenue_band"),
    "contacts": ("contact_id", "role_function", "seniority"),
    "leads": (
        *("lead_id", "contact_id", "account_id", "lead_created_at", "lead_source"),
        *("owner_rep_id", "conversion_timestamp"),
    ),
    "opportunities": ("lead_id", "created_at"),
    "sales_activities": ("lead_id", "activity_timestamp"),
    "sessions": ("lead_id", "session_timestamp"),
    "touches": ("lead_id", "touch_timestamp"),
}
CATEGORIES: Final[tuple[str, ...]] = (
    "lead_source",
    "owner_rep_id",
    "industry",
    "region",
    "employee_band",
    "estimated_revenue_band",
    "role_function",
    "seniority",
)
COUNTS: Final[tuple[str, ...]] = (
    "touches_to_day_30",
    "sessions_to_day_30",
    "activities_to_day_30",
    "opportunity_by_day_30",
)
#: The features, in order: eight categories and four numbers, all known at day 30.
FEATURES: Final[tuple[str, ...]] = (*CATEGORIES, *COUNTS)
_EVENTS: Final[Mapping[str, tuple[str, str]]] = {
    "touches_to_day_30": ("touches", "touch_timestamp"),
    "sessions_to_day_30": ("sessions", "session_timestamp"),
    "activities_to_day_30": ("sales_activities", "activity_timestamp"),
    "opportunity_by_day_30": ("opportunities", "created_at"),
}


def read_leadforge(
    files: Mapping[str, Path], *, rows: Mapping[str, int] | None = ROWS
) -> dict[str, pd.DataFrame]:
    """The seven tables, each with only the columns of :data:`COLUMNS`.

    ``files`` is what :func:`ml_delivery.public_fetch.verified_bundle` returns
    for the ``leadforge`` bundle: the checked files by name. ``rows`` is the
    number of rows each table must hold (``None`` for made-up tables in a test).

    Raises:
        SourceDigestError: a table is missing, cannot be read, lacks a column,
            or does not hold the pinned number of rows.
    """
    tables: dict[str, pd.DataFrame] = {}
    for name, columns in COLUMNS.items():
        path = files.get(f"{name}.parquet")
        if path is None:
            raise SourceDigestError(f"the Leadforge table {name} is not among the files")
        try:
            table = pd.read_parquet(path, columns=list(columns))
        except (OSError, ValueError, KeyError) as error:
            raise SourceDigestError(
                f"the Leadforge table {name} cannot be read: {error}"
            ) from error
        if rows is not None and len(table) != rows[name]:
            raise SourceDigestError(
                f"the Leadforge table {name} has {len(table)} rows, not {rows[name]}"
            )
        tables[name] = table
    return tables


def block_of(account: str) -> str:
    """The block an account's leads are always in: 60% train, 20% calibrate, 20% report."""
    bucket = int(hashlib.sha256(account.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 60 else "calibrate" if bucket < 80 else "report"


def _days(later: pd.Series, earlier: pd.Series) -> pd.Series:
    """Calendar days from ``earlier`` to ``later``; missing where ``later`` is missing.

    Times of day are dropped first, so a lead created in the evening and an
    event the next morning are one day apart, as they are in the day-grain source.
    """
    return (pd.to_datetime(later).dt.normalize() - pd.to_datetime(earlier).dt.normalize()).dt.days


def leadforge_frame(
    tables: Mapping[str, pd.DataFrame],
) -> tuple[DatasetSpec, pd.DataFrame, dict[str, int]]:
    """The leads still open at day 30, what was known then, and whether they converted.

    Only the columns of :data:`COLUMNS` are used, whatever else the tables hold.
    Returns the dataset contract, the frame (one row per eligible lead, in the
    order of the lead id) and how many leads were left out, by reason.
    ``converted`` is 1 when the lead converted between day 31 and day 90.

    Raises:
        KeyError: a table or one of the columns of :data:`COLUMNS` is not there.
        SourceDigestError: a lead id is repeated, a lead's account or contact
            is not in its table, a lead or an event has no date, an event's
            lead is unknown, or a conversion is dated before the lead.
    """
    tables = {name: tables[name][list(columns)] for name, columns in COLUMNS.items()}
    leads = tables["leads"].sort_values("lead_id").reset_index(drop=True)
    if leads.lead_id.duplicated().any():
        raise SourceDigestError("a Leadforge lead id is repeated")
    frame = leads.merge(tables["accounts"], on="account_id", how="left", validate="many_to_one")
    frame = frame.merge(tables["contacts"], on="contact_id", how="left", validate="many_to_one")
    if frame[list(CATEGORIES)].isna().any().any():
        raise SourceDigestError("a Leadforge lead has no account, contact or category")
    if frame.lead_created_at.isna().any():
        raise SourceDigestError("a Leadforge lead has no creation date")
    to_conversion = _days(frame.conversion_timestamp, frame.lead_created_at)
    if (to_conversion < 0).any():
        raise SourceDigestError("a Leadforge lead converted before it was created")
    for feature, (table, column) in _EVENTS.items():
        events = tables[table][["lead_id", column]].merge(
            leads[["lead_id", "lead_created_at"]], on="lead_id", how="left"
        )
        if events[[column, "lead_created_at"]].isna().any().any():
            raise SourceDigestError(f"a row of the Leadforge table {table} has no date or no lead")
        age = _days(events[column], events.lead_created_at)
        counted = events.lead_id[(age >= 0) & (age <= LANDMARK_DAYS)].value_counts()
        found = frame.lead_id.map(counted).fillna(0.0).astype("float64")
        frame[feature] = found.clip(upper=1.0) if feature == "opportunity_by_day_30" else found
    early = to_conversion <= LANDMARK_DAYS
    frame["converted"] = ((to_conversion > LANDMARK_DAYS) & (to_conversion <= HORIZON_DAYS)).astype(
        "int64"
    )
    frame["block"] = [block_of(account) for account in frame.account_id]
    kept = frame.loc[~early, list(FRAME_COLUMNS)]
    kept = kept.reset_index(drop=True)
    left_out = {"converted by day 30": int(early.sum())}
    return dataset_spec(), kept, left_out


#: The frame's columns, in order.
FRAME_COLUMNS: Final[tuple[str, ...]] = ("lead_id", "account_id", *FEATURES, "block", "converted")


def dataset_spec() -> DatasetSpec:
    """The dataset contract of the day-30 frame: accounts are the entities of the split."""
    kinds = dict.fromkeys(COUNTS, "float") | {"converted": "integer"}
    columns = [
        {
            "name": name,
            "dtype": kinds.get(name, "string"),
            "availability": "after_outcome" if name == "converted" else "at_origin",
        }
        for name in FRAME_COLUMNS
    ]
    return DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": "leadforge-leads-day-30",
                "columns": columns,
                "features": list(FEATURES),
                "target": "converted",
                "primary_key": ["lead_id"],
                "entity_columns": ["account_id"],
                "split": {"strategy": "entity", "seed": 42},
            }
        )
    )


#: The pinned files this module reads.
BUNDLE: Final = BUNDLES["leadforge"]
