"""Bounded UCI 321 preparation; selection uses early training history only."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from ml_adapters import DuckDBSource, SnapshotStore, replace_source
from ml_adapters.control import coordinator_lock
from ml_adapters.snapshots import sha256_file
from ml_contracts import canonical_digest

from .forecast_demo import panel_spec

UCI_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
UCI_SHA256 = "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"


def _chunks(
    archive: Path, columns: list[str] | None, start: pd.Timestamp, end: pd.Timestamp
) -> Iterator[pd.DataFrame]:
    with zipfile.ZipFile(archive) as bundle:
        info = bundle.getinfo("LD2011_2014.txt")
        if info.file_size > 800_000_000:
            raise ValueError("electricity text member exceeds expected size bound")
        with bundle.open(info) as stream:
            reader = pd.read_csv(stream, sep=";", decimal=",", usecols=columns, chunksize=4096)
            for chunk in reader:
                time_column = chunk.columns[0]
                time = pd.to_datetime(chunk[time_column], format="%Y-%m-%d %H:%M:%S")
                chunk = chunk.drop(columns=time_column)
                chunk.index = pd.DatetimeIndex(time)
                selected = chunk.loc[(chunk.index > start) & (chunk.index <= end)]
                if not selected.empty:
                    yield selected
                if time.max() >= end:
                    break


def _hourly(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.index.has_duplicates or raw.empty or raw.isna().any().any():
        raise ValueError("electricity quarter-hour readings are missing or duplicated")
    if not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise ValueError("electricity readings must be finite")
    expected = pd.date_range(raw.index.min(), raw.index.max(), freq="15min")
    if not raw.index.equals(expected):
        raise ValueError("electricity source clock must have a complete quarter-hour grid")
    counts = raw.resample("h", label="right", closed="right").size()
    if not (counts == 4).all():
        raise ValueError("each hourly endpoint requires four quarter-hour readings")
    return raw.resample("h", label="right", closed="right").mean()


def prepare_electricity(
    workspace: Path,
    archive: Path,
    series: int = 20,
    year: int = 2013,
    expected_sha256: str = UCI_SHA256,
) -> dict[str, object]:
    if not 1 <= series <= 20 or year != 2013:
        raise ValueError("v1 electricity recipe supports 1..20 meters in 2013")
    if archive.stat().st_size > 350_000_000 or sha256_file(archive) != expected_sha256:
        raise ValueError("electricity archive does not match the registered source digest")
    start = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year + 1}-01-01")
    selection_end = start + pd.Timedelta(days=28)
    early = pd.concat(list(_chunks(archive, None, start, selection_end)))
    hourly_early = _hourly(early)
    # Choose eligible IDs using the first 28 days only, never the backtest/audit targets.
    eligible = []
    for name in sorted(hourly_early.columns):
        values = hourly_early[name].to_numpy(dtype=float)
        scale = float(np.mean(np.abs(values[24:] - values[:-24])))
        if (values > 0).mean() >= 0.95 and scale > 0:
            eligible.append(str(name))
    if len(eligible) < series:
        raise ValueError("not enough active varying meters in training-only selection period")
    chosen = eligible[:series]
    with zipfile.ZipFile(archive) as bundle:
        with bundle.open("LD2011_2014.txt") as stream:
            time_column = str(pd.read_csv(stream, sep=";", nrows=0).columns[0])
    raw = pd.concat(list(_chunks(archive, [time_column, *chosen], start, end)))
    hourly = _hourly(raw)
    expected = pd.date_range(start + pd.Timedelta(hours=1), end, freq="h")
    if not hourly.index.equals(expected) or len(hourly) != 8760:
        raise ValueError("electricity recipe requires a complete non-leap source-clock year")
    # UTC is an explicit modeling-label encoding here, not a physical UTC conversion.
    index = pd.DatetimeIndex(hourly.index).tz_localize("UTC")
    frames = [
        pd.DataFrame(
            {
                "series_id": name,
                "model_time": index,
                "load_kw": hourly[name].to_numpy(),
                "hour": index.hour,
            }
        )
        for name in chosen
    ]
    frame = pd.concat(frames, ignore_index=True)
    spec = panel_spec("uci-electricity-2013")
    recipe = {
        "source_url": UCI_URL,
        "archive_sha256": expected_sha256,
        "dataset_id": "uci-321",
        "creator": "Artur Trindade",
        "citation": (
            "Trindade, A. (2015). ElectricityLoadDiagrams20112014. "
            "UCI Machine Learning Repository. https://doi.org/10.24432/C58C86"
        ),
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "meters": chosen,
        "year": year,
        "rows": len(frame),
        "units": "hourly mean kW",
        "selection": "first 28 days only; >=95% positive hourly values; positive seasonal scale",
        "aggregation": "four quarter-hour power readings, right-closed/right-labeled hourly mean",
        "time_basis": "Regular Portuguese source-clock labels encoded as UTC; not physical UTC",
        "clock_changes": "source-encoded spring zeros and autumn combined readings retained",
    }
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
    snapshot_id = f"uci321-{year}-{series}-" + preparation[:12]
    with coordinator_lock(workspace):
        replace_source(workspace / "analytics.duckdb", "electricity_series", frame, spec)
        store = SnapshotStore(workspace / "snapshots")
        manifest = store.freeze(
            DuckDBSource(workspace / "analytics.duckdb", "electricity_series"),
            spec,
            snapshot_id,
            source_version="uci-321:" + expected_sha256,
            preparation_revision=preparation,
            as_of=index[-1].to_pydatetime(),
        )
        directory = workspace / "sources"
        directory.mkdir(exist_ok=True)
        (directory / (snapshot_id + ".json")).write_text(json.dumps(recipe, indent=2) + "\n")
    return {"snapshot_id": snapshot_id, "logical_digest": manifest.logical_digest, "recipe": recipe}
