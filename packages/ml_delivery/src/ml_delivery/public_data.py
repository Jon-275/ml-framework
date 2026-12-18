"""Pinned public datasets, honest time semantics and replayable dual-source snapshots."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from ml_adapters import DuckDBSource, FileSource, SnapshotStore, replace_source
from ml_adapters.control import coordinator_lock
from ml_adapters.snapshots import sha256_file
from ml_contracts import DatasetSpec, canonical_digest
from ml_framework.data import table_digest
from ml_framework.forecasting import panel_from_dataset, validate_grid

from .forecast_demo import forecast_model

BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip"
BANK_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
BIKE_URL = "https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip"
BIKE_SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def _member(bundle: zipfile.ZipFile, name: str, maximum: int = 10_000_000) -> bytes:
    info = bundle.getinfo(name)
    if info.file_size > maximum:
        raise ValueError("public source archive member exceeds expected size")
    return bundle.read(info)


def _spec(
    dataset_id: str,
    frame: pd.DataFrame,
    features: list[str],
    target: str | None,
    split: str,
    time: str | None = None,
) -> DatasetSpec:
    columns = []
    for name in frame.columns:
        dtype = (
            "datetime"
            if name == time
            else "integer"
            if pd.api.types.is_integer_dtype(frame[name])
            else "float"
            if pd.api.types.is_float_dtype(frame[name])
            else "string"
        )
        columns.append(
            {
                "name": name,
                "dtype": dtype,
                "availability": "after_outcome" if name == target else "at_origin",
            }
        )
    return DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "columns": columns,
                "features": features,
                "target": target,
                "primary_key": [str(frame.columns[0])],
                "time_column": time,
                "split": {"strategy": split, "seed": 42},
            }
        )
    )


def bank_frame(raw: pd.DataFrame) -> tuple[DatasetSpec, pd.DataFrame]:
    required = {
        "age",
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "day_of_week",
        "duration",
        "campaign",
        "pdays",
        "previous",
        "poutcome",
        "emp.var.rate",
        "cons.price.idx",
        "cons.conf.idx",
        "euribor3m",
        "nr.employed",
        "y",
    }
    if set(raw.columns) != required or not set(raw.y.unique()) <= {"yes", "no"}:
        raise ValueError("unexpected bank-additional-full schema or target")
    # Conservative pre-call menu: omit duration and contemporaneous macro aggregates;
    # campaign includes this contact and is omitted to avoid an availability assumption.
    features = [
        "age",
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "day_of_week",
        "pdays",
        "previous",
        "poutcome",
    ]
    frame = raw[features].copy().reset_index(drop=True)
    frame.insert(0, "source_row", np.arange(len(frame), dtype=np.int64))
    frame["subscribed"] = raw.y.map({"yes": 1, "no": 0}).to_numpy(dtype=np.int64)
    return _spec("uci-bank-additional-full", frame, features, "subscribed", "ordered"), frame


def bike_frame(raw: pd.DataFrame) -> tuple[DatasetSpec, pd.DataFrame]:
    required = {
        "instant",
        "dteday",
        "season",
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "casual",
        "registered",
        "cnt",
    }
    if set(raw.columns) != required:
        raise ValueError("unexpected bike hour.csv schema")
    if raw.instant.duplicated().any() or not raw.hr.between(0, 23).all():
        raise ValueError("invalid bike source IDs or hours")
    if (raw.cnt < 0).any() or not (raw.casual + raw.registered == raw.cnt).all():
        raise ValueError("bike component counts disagree with target")
    features = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday"]
    frame = raw[features].astype(str).copy()
    frame.insert(0, "source_row", raw.instant.to_numpy(dtype=np.int64))
    # Explicit source-clock encoding, not a claim about UTC instants or DST.
    labels = pd.to_datetime(raw.dteday, format="%Y-%m-%d") + pd.to_timedelta(raw.hr, unit="h")
    frame["model_time"] = labels.dt.tz_localize("UTC")
    if frame.model_time.duplicated().any():
        raise ValueError("duplicate bike source-clock hour")
    frame["rental_count"] = raw.cnt.to_numpy(dtype=np.int64)
    spec = _spec(
        "uci-bike-hour-calendar", frame, features, "rental_count", "temporal", "model_time"
    )
    data = spec.model_dump(mode="json")
    for column in data["columns"]:
        if column["name"] in features:
            column["availability"] = "known_future"
    return DatasetSpec.model_validate_json(json.dumps(data)), frame


def freeze_public(
    workspace: Path,
    spec: DatasetSpec,
    frame: pd.DataFrame,
    recipe: dict[str, object],
    as_of: datetime,
) -> dict[str, str]:
    preparation = canonical_digest(
        json.loads(
            json.dumps(
                {
                    "recipe": recipe,
                    "parser_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                }
            )
        )
    )
    identity = spec.dataset_id + "-" + preparation[:12]
    with coordinator_lock(workspace):
        directory = workspace / "sources"
        directory.mkdir(exist_ok=True)
        csv = directory / (identity + ".csv")
        if csv.exists():
            if table_digest(FileSource(csv).read(spec), spec) != table_digest(frame, spec):
                raise ValueError("existing public CSV conflicts with source recipe")
        else:
            frame.to_csv(csv, index=False)
        database = workspace / "analytics.duckdb"
        replace_source(database, "public_dataset", frame, spec)
        store = SnapshotStore(workspace / "snapshots")
        csv_id, db_id = identity + "-csv", identity + "-db"
        first = store.freeze(
            FileSource(csv),
            spec,
            csv_id,
            source_version=identity,
            preparation_revision=preparation,
            as_of=as_of,
        )
        second = store.freeze(
            DuckDBSource(database, "public_dataset"),
            spec,
            db_id,
            source_version=identity,
            preparation_revision=preparation,
            as_of=as_of,
        )
        if first.logical_digest != second.logical_digest:
            raise ValueError("public file/database snapshots disagree")
        (directory / (identity + ".json")).write_text(json.dumps(recipe, indent=2) + "\n")
        return {
            "csv_snapshot": csv_id,
            "database_snapshot": db_id,
            "logical_digest": first.logical_digest,
            "source_manifest": str(directory / (identity + ".json")),
        }


def prepare_public(workspace: Path, dataset: str, archive: Path) -> dict[str, str]:
    if dataset not in ("bank", "bike"):
        raise ValueError("public dataset must be bank or bike")
    expected = BANK_SHA256 if dataset == "bank" else BIKE_SHA256
    if archive.stat().st_size > 5_000_000 or sha256_file(archive) != expected:
        raise ValueError("public archive does not match the registered source digest")
    with zipfile.ZipFile(archive) as bundle:
        if dataset == "bank":
            with zipfile.ZipFile(io.BytesIO(_member(bundle, "bank-additional.zip"))) as inner:
                raw = pd.read_csv(
                    io.BytesIO(_member(inner, "bank-additional/bank-additional-full.csv")), sep=";"
                )
            if len(raw) != 41188:
                raise ValueError("unexpected bank-additional-full row count")
            spec, frame = bank_frame(raw)
            recipe = {
                "dataset": "UCI 222 bank-additional-full",
                "source_url": BANK_URL,
                "archive_sha256": expected,
                "rows": len(frame),
                "license": "CC BY 4.0",
                "citation": (
                    "Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI. https://doi.org/10.24432/C5K306"
                ),
                "split": "60/20/20 source row sequence; no inferred event dates or customer IDs",
                "excluded": [
                    "duration",
                    "campaign",
                    "emp.var.rate",
                    "cons.price.idx",
                    "cons.conf.idx",
                    "euribor3m",
                    "nr.employed",
                ],
                "availability": (
                    "pre-call feature declaration; source cannot prove historical availability or customer isolation"  # noqa: E501
                ),
            }
            as_of = datetime(
                2010, 12, 1, tzinfo=UTC
            )  # upper bound of published historical coverage
        else:
            raw = pd.read_csv(io.BytesIO(_member(bundle, "hour.csv")))
            if len(raw) != 17379:
                raise ValueError("unexpected bike hour.csv row count")
            spec, frame = bike_frame(raw)
            recipe = {
                "dataset": "UCI 275 hour.csv",
                "source_url": BIKE_URL,
                "archive_sha256": expected,
                "rows": len(frame),
                "license": "CC BY 4.0",
                "citation": (
                    "Fanaee-T, H. (2013). Bike Sharing. UCI. https://doi.org/10.24432/C5W894"
                ),
                "features": (
                    "calendar only; no casual/registered component counts or observed weather"
                ),
                "time_basis": "source date/hour labels encoded as UTC, not physical UTC conversion",
                "split": (
                    "60/20/20 chronological observed hours; gaps retained, regression not panel forecasting"  # noqa: E501
                ),
            }
            as_of = frame.model_time.max().to_pydatetime()
    return freeze_public(workspace, spec, frame, recipe, as_of)


def meter_profiles(frame: pd.DataFrame, spec: DatasetSpec) -> tuple[DatasetSpec, pd.DataFrame]:
    forecast = forecast_model(spec, "seasonal-naive").forecast
    assert forecast is not None
    panel = panel_from_dataset(frame, spec, forecast)
    grid = validate_grid(panel, forecast)
    if len(grid) < 672:
        raise ValueError("meter profiles require 28 days of regular hourly history")
    early = panel[panel.ds.isin(grid[:672])]
    records = []
    for series_id, group in early.groupby("unique_id", sort=True):
        mean = float(group.y.mean())
        if mean <= 0:
            raise ValueError("meter profiles require positive mean load")
        daily = group.groupby(group.ds.dt.hour).y.mean() / mean
        record: dict[str, object] = {"series_id": str(series_id)}
        record.update({f"hour_{hour:02d}": float(daily[hour]) for hour in range(24)})
        record.update(
            mean_kw=mean,
            coefficient_variation=float(group.y.std(ddof=0) / mean),
            weekend_ratio=float(group[group.ds.dt.dayofweek >= 5].y.mean() / mean),
        )
        records.append(record)
    profiles = pd.DataFrame(records)
    features = [str(name) for name in profiles.columns if name != "series_id"]
    return _spec("electricity-meter-profiles", profiles, features, None, "random"), profiles


def prepare_profiles(workspace: Path, source_workspace: Path, snapshot_id: str) -> dict[str, str]:
    manifest, frame = SnapshotStore(source_workspace / "snapshots").load(snapshot_id)
    spec, profiles = meter_profiles(frame, manifest.spec)
    first = frame.model_time.sort_values().unique()[:672]
    as_of = pd.Timestamp(first[-1]).to_pydatetime()
    recipe = {
        "dataset": "UCI electricity training-period meter profiles",
        "source_snapshot_digest": manifest.digest(),
        "source_logical_digest": manifest.logical_digest,
        "profile_hours": 672,
        "profile_end": as_of.isoformat(),
        "rows": len(profiles),
        "features": "24 hourly relative means, mean kW, coefficient of variation, weekend ratio",
        "license": "CC BY 4.0",
        "citation": (
            "Trindade, A. (2015). ElectricityLoadDiagrams20112014. UCI. https://doi.org/10.24432/C58C86"
        ),
        "limitations": (
            "exploratory, training-period aggregates; no ground-truth segments or automatic promotion"  # noqa: E501
        ),
    }
    return freeze_public(workspace, spec, profiles, recipe, as_of)
