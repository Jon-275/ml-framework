"""Read fixed public CSV snapshots from a private local directory without network access."""

import csv
import hashlib
import io
from datetime import date
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("work/sources")
CRM = "825ce8f6c32d4009548b468df3173d55a46fd73f2531f532c5459371dc52adf2"


def pinned(path: Path, size: int, digest: str) -> bytes:
    """Check the same bounded bytes the parser will consume."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a local file")
    with path.open("rb") as source:
        data = source.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected file revision")
    return data


def pipeline(data: bytes) -> bytes:
    """Read one known member in memory. Never extract provider files."""
    with ZipFile(io.BytesIO(data)) as archive:
        members = [m for m in archive.infolist() if m.filename == "sales_pipeline.csv"]
        if len(members) != 1 or members[0].file_size != 637773:
            raise ValueError("unexpected pipeline archive")
        with archive.open(members[0]) as source:
            payload = source.read(637774)
    if hashlib.sha256(payload).hexdigest() != CRM:
        raise ValueError("unexpected pipeline revision")
    return payload


def _table(data: bytes, header: str, count: int) -> list[list[str]]:
    """Refuse column shifts and incomplete records before calculating controls."""
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    fields = header.split(",")
    if next(reader, []) != fields:
        raise ValueError("unexpected header")
    rows = list(reader)
    if len(rows) != count or any(len(row) != len(fields) for row in rows):
        raise ValueError("incomplete records")
    return rows


def counties(data: bytes) -> dict[str, int]:
    """Recompute the per-resident dollar figures without floating point rounding."""
    rows = _table(
        data,
        "Entity Name,Fiscal Year,Total Revenues,Estimated Population,Revenues Per Capita",
        1311,
    )
    pairs = set()
    total = 0
    for name, year, amount, population, reported in rows:
        dollars, people, rate = (int(v.replace(",", "")) for v in (amount, population, reported))
        if people <= 0 or abs(2 * (dollars - rate * people)) > people:
            raise ValueError("per capita totals differ")
        total += dollars
        pairs.add((name, int(year)))
    names = {name for name, _ in pairs}
    if (
        len(names) != 57
        or pairs != {(name, year) for name in names for year in range(2003, 2026)}
        or total != 1753235591845
    ):
        raise ValueError("county coverage differs")
    return {"county_years": len(rows), "counties": len(names), "dollar_checksum": total}


def bikes(data: bytes) -> dict[str, int]:
    """Reconcile demand from components without filling absent hours."""
    rows = _table(
        data,
        "instant,dteday,season,yr,mnth,hr,holiday,weekday,workingday,weathersit,temp,atemp,hum,windspeed,casual,registered,cnt",
        17379,
    )
    hours = set()
    total = 0
    for row in rows:
        day, hour = date.fromisoformat(row[1]), int(row[5])
        if (
            day.year not in (2011, 2012)
            or hour not in range(24)
            or int(row[-1]) != int(row[-2]) + int(row[-3])
        ):
            raise ValueError("hourly controls differ")
        hours.add((day, hour))
        total += int(row[-1])
    if len(hours) != len(rows) or total != 3292679:
        raise ValueError("bike coverage differs")
    return {"observed_hours": len(hours), "absent_hours": 731 * 24 - len(hours), "rentals": total}


def read() -> tuple[list[list[str]], dict[str, int], dict[str, int]]:
    """Return the CRM records and reconciled controls for the other studies."""
    if ROOT.is_symlink():
        raise ValueError("expected a private directory")
    archive = pinned(
        ROOT / "pipeline.zip",
        145940,
        "ae54b46d9100a0c0897af0f5844daa243f882a297166666e55f1678e30775056",
    )
    county = pinned(
        ROOT / "county.csv",
        65055,
        "3cf53c53fb5a9107145dc1a7107f4f911a286aae46634d96775744698e2ba373",
    )
    payload = hourly()
    columns = (
        "opportunity_id,sales_agent,product,account,deal_stage,engage_date,close_date,close_value"
    )
    return _table(pipeline(archive), columns, 8800), counties(county), bikes(payload)


def hourly() -> bytes:
    """Read only the pinned bike file for a separate calendar study."""
    if ROOT.is_symlink():
        raise ValueError("expected a private directory")
    return pinned(
        ROOT / "hour.csv",
        1156736,
        "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
    )
