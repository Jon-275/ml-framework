"""Replay one synthetic January 2025 history after a correction in a private workspace."""

import csv
import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from ml_adapters import FileSource, SnapshotStore
from ml_contracts import (
    ColumnSpec,
    DatasetSpec,
    Expectations,
    HistoryRecipe,
    SourceDeclaration,
    SplitSpec,
)
from ml_contracts.intake import ControlTotal
from ml_delivery.intake import freeze_batches
from ml_framework.data import split_dataset
from ml_framework.history import Fact, Query, RecipeHistory, build_recipe_history


def instant(day: int) -> datetime:
    """All source, effective and decision times in this fixture are midnight UTC."""
    return datetime(2025, 1, day, tzinfo=UTC)


def fact(account: str, effective: int, known: int, value: int | None) -> Fact:
    """Record one version of the account's session count."""
    return Fact(
        entity=(account,),
        feature="sessions",
        effective_at=instant(effective),
        known_at=instant(known),
        value=value,
    )


@dataclass(frozen=True)
class Revision:
    """Keep each closed source and its retained expectations separate."""

    version: str
    close: str
    facts: tuple[Fact, ...]
    matches: str
    digest: str
    logical: str


ORIGINAL = Revision(
    "usage-1",
    "close-1",
    (fact("0042", 1, 2, 10), fact("0042", 6, 6, 18), fact("0043", 4, 4, 0), fact("0043", 8, 8, 7)),
    "7",
    "2fe0495ce039bf06df14ff4d05345bd764090940abb9412f7f8bf2c48e6b4aeb",
    "beca76d16ae624da296a8953f45641f9ba72952939be8ff0e5a77c4016a77793",
)
REVISED = Revision(
    "usage-2",
    "close-2",
    (
        fact("0042", 1, 2, 10),
        fact("0042", 1, 5, 12),
        fact("0042", 6, 6, 18),
        fact("0042", 6, 7, 18),
        fact("0043", 1, 3, None),
        fact("0043", 4, 4, 0),
    ),
    "8",
    "60b0ec6e60952ab038d6e9e125eebc1f90fd2542603b321685a4772c43325440",
    "6d9105aa48ce8860da2a1deded24f08c45b5638f1c5d16e3a734a31fbc5db11d",
)


def source(revision: Revision) -> tuple[str, Iterable[Fact]]:
    """Stand in for a source that reports which closed extract it opened."""
    return revision.version, revision.facts


def prepare(revision: Revision, facts: Iterable[Fact], *, observed: str) -> RecipeHistory:
    """Rebuild the fixed panel against evidence retained before replay."""
    recipe = HistoryRecipe(
        source_revision=revision.version,
        observation_key=("string", "integer"),
        entity_key=("string",),
        features=("sessions",),
        absent="keep",
        null="keep",
    )
    queries = [
        Query(entity=(account,), key=(account, day), cutoff=instant(day))
        for account in ("0042", "0043")
        for day in (3, 5, 7, 9)
    ]
    return build_recipe_history(
        queries, facts, recipe=recipe, source_revision=observed, expected_digest=revision.digest
    )


EXPECTED_SPLIT = "7d7174ce0f23519e16f917efc4c3b9237a67dac9c66be58dae8cdb285be4e82f"
SPEC = DatasetSpec(
    dataset_id="activity",
    columns=(
        ColumnSpec(name="account", dtype="string"),
        ColumnSpec(name="cutoff", dtype="datetime"),
        ColumnSpec(name="sessions", dtype="integer", nullable=True),
        ColumnSpec(name="effective", dtype="datetime", nullable=True),
        ColumnSpec(name="known", dtype="datetime", nullable=True),
        ColumnSpec(name="matched", dtype="integer"),
    ),
    primary_key=("account", "cutoff"),
    features=("sessions",),
    time_column="cutoff",
    split=SplitSpec(strategy="temporal", label_horizon=1),
)
UNITS = {
    "account": "id",
    "cutoff": "UTC",
    "sessions": "count",
    "effective": "UTC",
    "known": "UTC",
    "matched": "indicator",
}


def declare(revision: Revision, digest: str) -> SourceDeclaration:
    """Bind the entire preparation, including unselected versions."""
    return SourceDeclaration(
        source_version=revision.version,
        preparation_revision="history-" + digest,
        close_revision=revision.close,
        units=UNITS,
    )


type Row = tuple[str, int, int | str, int | None, int | None, str]


@dataclass(frozen=True)
class View:
    """Stable identifiers and the actual partitions from the saved rows."""

    preparation: str
    logical: str
    split: str
    rows: tuple[Row, ...]


def describe(frame: pd.DataFrame, partition: str) -> Iterable[Row]:
    """Show absent matches separately from selected nulls and observed zeroes."""
    for account, cutoff, value, effective, known, matched in frame.itertuples(
        index=False, name=None
    ):
        if not matched:
            yield account, cutoff.day, "absent", None, None, partition
        else:
            yield (
                account,
                cutoff.day,
                "null" if pd.isna(value) else int(value),
                effective.day,
                known.day,
                partition,
            )


def freeze(root: Path, revision: Revision) -> tuple[View, str]:
    """Reconcile a revision, reopen the published data and compute its actual split."""
    observed, records = source(revision)
    built = prepare(revision, records, observed=observed)
    with TemporaryDirectory(dir=root) as staging:
        path = Path(staging) / "rows.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(c.name for c in SPEC.columns)
            for row in built.history.rows:
                (match,) = row.matches
                cells = (
                    (match.value, match.effective_at.isoformat(), match.known_at.isoformat(), 1)
                    if match
                    else (None, None, None, 0)
                )
                writer.writerow((row.query.entity[0], row.query.cutoff.isoformat(), *cells))
        owner = Expectations(
            dataset=SPEC,
            declaration=declare(revision, revision.digest),
            expected_rows=8,
            logical_digest=revision.logical,
            controls=(ControlTotal(column="matched", expected=revision.matches),),
        )
        published = freeze_batches(
            root,
            FileSource(path),
            declare(revision, built.digest),
            owner,
            revision.version,
            as_of=instant(10),
            batch_size=3,
        )
    manifest, frame = SnapshotStore(root / "snapshots").load(revision.version)
    if manifest.digest() != published.digest():
        raise ValueError("saved evidence changed")
    split = split_dataset(frame, manifest.spec)
    rows = tuple(
        sorted(
            (
                *describe(split.train, "train"),
                *describe(split.validation, "validation"),
                *describe(split.test, "test"),
            )
        )
    )
    if len(rows) != 8 or split.digest != EXPECTED_SPLIT:
        raise ValueError("unexpected split")
    return View(built.digest, manifest.logical_digest, split.digest, rows), manifest.digest()


def report() -> dict[str, object]:
    """Return both views after confirming the original still reproduces."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        first = freeze(root, ORIGINAL)
        second = freeze(root, REVISED)
        replay = freeze(root, ORIGINAL)
        if first != replay or first[0].split != second[0].split:
            raise ValueError("replay or partition mismatch")
        before = {row[:2]: row[2:] for row in first[0].rows}
        after = {row[:2]: row[2:] for row in second[0].rows}
        changed = sorted(
            key for key in before.keys() | after.keys() if before.get(key) != after.get(key)
        )
        return {
            "original": asdict(first[0]),
            "revised": asdict(second[0]),
            "replay": asdict(replay[0]),
            "changed": changed,
        }


def main() -> int:
    """Write the complete synthetic exercise or a single safe recovery instruction."""
    try:
        text = json.dumps(report(), indent=2)
    except (OSError, ValueError, RuntimeError, csv.Error):
        print(
            "Replay stopped. Preserve both revisions and confirm the inputs with their owner.",
            file=sys.stderr,
        )
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
