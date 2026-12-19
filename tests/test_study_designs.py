"""Check the predeclared local comparisons independently of any score."""

import csv
import hashlib
import io
from pathlib import Path

import pytest

DESIGNS = Path(__file__).parent / "fixtures/studies.csv"
EXPECTED = "f1d7431ecfee3144e955878b6799d43171f53e154b36046347a57a1d4ff61956"


def frozen(data: bytes) -> list[dict[str, str]]:
    """Refuse changed questions, including an extra endpoint or review."""
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("study design changed")
    return list(csv.DictReader(io.StringIO(data.decode())))


def test_one_primary_question_per_replay() -> None:
    """Each comparison names a complete decision rule before running it."""
    rows = frozen(DESIGNS.read_bytes())
    names = {"bike", "forecast", "groups", "gtm", "finance", "statistics"}
    assert len(rows) == len(names) and {r["study"] for r in rows} == names
    assert all(all(row.values()) and row["looks"] == "1" for row in rows)


def test_refuse_changed_question() -> None:
    """A different incumbent, weighting or additional look requires a new study."""
    data = DESIGNS.read_bytes()
    for changed in (
        data.replace(b"Ridge", b"forest"),
        data.replace(b"equal entity", b"equal row"),
        data + data.splitlines(keepends=True)[1],
        data.replace(b",1\n", b",2\n"),
    ):
        with pytest.raises(ValueError, match="design changed"):
            frozen(changed)
