import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_delivery.electricity import _chunks, _hourly, prepare_electricity


def readings() -> pd.DataFrame:
    """Two hours of quarter-hour readings for one meter."""
    return pd.DataFrame(
        {"MT_001": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]},
        index=pd.date_range("2013-01-01 00:15", periods=8, freq="15min"),
    )


def test_hourly_recipe_keeps_power_units_and_endpoint() -> None:
    """Hourly recipe keeps power units and endpoint."""
    hourly = _hourly(readings())
    assert hourly.MT_001.tolist() == [2.5, 6.5]
    assert hourly.index.tolist() == [
        pd.Timestamp("2013-01-01 01:00"),
        pd.Timestamp("2013-01-01 02:00"),
    ]


@pytest.mark.parametrize("issue", ["duplicate", "gap", "missing", "infinite", "partial"])
def test_hourly_recipe_rejects_bad_source(issue: str) -> None:
    """Duplicate, missing, gapped, infinite or partial readings are refused."""
    raw = readings()
    if issue == "duplicate":
        raw = pd.concat([raw, raw.iloc[[0]]])
    elif issue == "gap":
        raw = raw.drop(raw.index[3])
    elif issue == "partial":
        raw = raw.iloc[1:]
    else:
        raw.iloc[0, 0] = np.nan if issue == "missing" else np.inf
    with pytest.raises(ValueError):
        _hourly(raw)


def test_quarter_hour_parser_reads_decimal_comma_and_time_bounds(tmp_path: Path) -> None:
    """Quarter hour parser reads decimal comma and time bounds."""
    raw = readings()
    raw.index.name = "timestamp"
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("LD2011_2014.txt", raw.to_csv(sep=";", decimal=","))
    result = pd.concat(
        list(_chunks(archive, None, pd.Timestamp("2013-01-01"), pd.Timestamp("2013-01-01 01:00")))
    )
    assert result.MT_001.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert len(_hourly(result)) == 1


def test_archive_identity_is_checked_before_parsing(tmp_path: Path) -> None:
    """Archive identity is checked before parsing."""
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"not the registered dataset")
    with pytest.raises(ValueError, match="registered source digest"):
        prepare_electricity(tmp_path / "workspace", archive)
