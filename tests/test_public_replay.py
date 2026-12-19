"""No provider calls or public downloads in CI."""

import hashlib
import io
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import pytest
from examples import public_inputs as inputs
from examples import replay_opportunities as trial

D = date(2017, 11, 6)
DAY = timedelta(days=1)
Deal = trial.Deal


def deals() -> list[Deal]:
    return [
        Deal("a", "shared", D - 30 * DAY, D + 30 * DAY, True),
        Deal("b", "another", D, D + 31 * DAY, True),
        Deal("c", "shared", D, D + DAY, True),
        Deal("d", "shared", D - DAY, D, True),
        Deal("e", None, D, None, False),
        Deal("f", "private", None, None, False),
        Deal("g", "other", D + DAY, None, False),
        Deal("h", "third", D - 45 * DAY, D + DAY, False),
    ]


def test_repeated_accounts_and_exact_windows() -> None:
    rows = deals()
    result = trial.replay(rows, capacity=1)
    assert result == trial.replay(rows[::-1], capacity=1)
    assert not result["authorized"] and "shared" not in json.dumps(result)
    assert [week["day"] for week in result["weeks"]] == [
        "2017-11-06",
        "2017-11-13",
        "2017-11-20",
        "2017-11-27",
        "2017-12-04",
    ]
    first, *_, last = result["weeks"]
    assert (first["eligible"], first["excluded"], first["unscored"], first["scored"]) == (
        5,
        3,
        1,
        4,
    )
    assert first["accounts"] == 3 and first["events"] == 2
    assert first["reference"]["hits"] == 1 and first["reference"]["recall"] == 0.5
    assert first["candidate"]["hits"] == 0 and first["candidate"]["recall"] == 0
    assert first["candidate"]["calibration"] == [[0.15, 2, 0.5], [0.35, 2, 0.5]]
    assert last["immature"] == last["scored"] and last["immature"] > 0
    assert last["events"] is last["candidate"] is last["reference"] is None
    uncertainty = result["paired_brier"]
    assert uncertainty["pairs"] == 13 == sum(w["scored"] for w in result["weeks"][:-1])
    assert uncertainty["accounts"] == 4
    assert "unsupported dependence" in uncertainty["blockers"] and uncertainty["lower_95"] is None
    # Reference minus candidate, averaged within account before giving each one vote.
    assert uncertainty["mean"] == pytest.approx(0.018, abs=1e-14)
    assert uncertainty["leave_one_out"] == pytest.approx([-0.128 / 3, 0.172 / 3], abs=1e-14)
    empty = trial.replay([replace(r, won=False) for r in rows], capacity=1)
    assert empty["plan"] == result["plan"]
    assert empty["weeks"][0]["candidate"]["recall"] is None


def test_time_and_identity() -> None:
    rows = deals()
    first = trial.freeze(rows, D, 1)
    rows[0] = replace(rows[0], closed=D + DAY, won=False)
    assert first == trial.freeze(rows, D, 1)
    with pytest.raises(ValueError):
        trial.replay(rows + rows[:1], capacity=1)
    with pytest.raises(ValueError):
        trial.replay(rows, capacity=5)
    with pytest.raises(ValueError):
        trial.replay([replace(rows[0], closed=D - 50 * DAY), *rows[1:]], capacity=1)


def test_pinned_bytes_before_parsing(tmp_path: Path) -> None:
    source = tmp_path / "opaque"
    marker = b"PRIVATE"
    pin = hashlib.sha256(marker).hexdigest()
    source.write_bytes(marker)
    assert inputs.pinned(source, len(marker), pin) == marker
    for wrong in (b"private", marker + b"x", marker[:-1]):
        source.write_bytes(wrong)
        with pytest.raises(ValueError):
            inputs.pinned(source, len(marker), pin)
    other = tmp_path / "copy"
    other.write_bytes(marker)
    source.unlink()
    source.symlink_to(other)
    with pytest.raises(ValueError):
        inputs.pinned(source, len(marker), pin)


@pytest.mark.parametrize("names", [("wrong",), ("sales_pipeline.csv",) * 2])
def test_bad_archive(names: tuple[str, ...]) -> None:
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr(names[0], b"wrong")
        if len(names) > 1:
            with pytest.warns(UserWarning):
                archive.writestr(names[1], b"duplicate")
    with pytest.raises(ValueError):
        inputs.pipeline(stream.getvalue())


def test_private_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fault() -> None:
        raise OSError("PRIVATE")

    monkeypatch.setattr(inputs, "read", fault)
    assert trial.main() == 2
    assert capsys.readouterr() == (
        "",
        "Public replay stopped. Check the pinned files and controls.\n",
    )


def test_public_controls_on_generated_data() -> None:
    header = "Entity Name,Fiscal Year,Total Revenues,Estimated Population,Revenues Per Capita\n"
    county = [f"unit{n},{year},0,1,0\n" for n in range(57) for year in range(2003, 2026)]
    county[-1] = "unit56,2025,1753235591845,1,1753235591845\n"
    amount = inputs.counties((header + "".join(county)).encode())
    assert amount == {"county_years": 1311, "counties": 57, "dollar_checksum": 1753235591845}
    for first in [county[1], "unit0,2003,0,1,1\n", "unit0,2003,0,0,0\n"]:
        with pytest.raises(ValueError):
            inputs.counties((header + first + "".join(county[1:])).encode())

    header = (
        "instant,dteday,season,yr,mnth,hr,holiday,weekday,workingday,"
        "weathersit,temp,atemp,hum,windspeed,casual,registered,cnt\n"
    )
    hours = [
        f"{i},{date(2011, 1, 1) + DAY * (i // 24)},0,0,0,{i % 24},0,0,0,0,0,0,0,0,0,0,0\n"
        for i in range(17379)
    ]
    hours[-1] = hours[-1][:-6] + "1,3292678,3292679\n"
    assert inputs.bikes((header + "".join(hours)).encode()) == {
        "observed_hours": 17379,
        "absent_hours": 165,
        "rentals": 3292679,
    }
    for first in [hours[1], hours[0][:-2] + "1\n", "bad\n"]:
        with pytest.raises(ValueError):
            inputs.bikes((header + first + "".join(hours[1:])).encode())


def test_missing_source_and_private_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(inputs, "ROOT", tmp_path / "PRIVATE")
    assert trial.main() == 2
    assert "PRIVATE" not in capsys.readouterr().err
    seen = []

    def interrupt(root: Path, *_: object) -> None:
        seen.append(root)
        raise TimeoutError("PRIVATE")

    monkeypatch.setattr(trial, "freeze_selection", interrupt)
    with pytest.raises(TimeoutError):
        trial.replay(deals(), capacity=1)
    assert len(seen) == 1 and not seen[0].exists()


def test_independent_rank_replay() -> None:
    """A metric mismatch or disclosure from the fifth week fails reconciliation."""
    from scripts.check_opportunities import reconcile

    rows = deals()
    result = trial.replay(rows, capacity=1)
    assert reconcile(rows, result, 1) == pytest.approx(0.018)
    result["weeks"][0]["candidate"]["hits"] = 1
    with pytest.raises(ValueError):
        reconcile(rows, result, 1)
    result = trial.replay(rows, capacity=1)
    result["weeks"][-1]["events"] = 0
    with pytest.raises(ValueError):
        reconcile(rows, result, 1)


def test_reconcile_tied_identities_even_when_hits_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swapping equally scored non-events must fail even if every aggregate is unchanged."""
    from typing import Literal

    from ml_delivery import business_baseline
    from ml_delivery.business_baseline import Selection, _List
    from scripts.check_opportunities import reconcile

    rows = [Deal(key, key, D - 45 * DAY, None, False) for key in ("a", "b")]
    rank = business_baseline._rank

    def swapped(plan: Selection, method: Literal["reference", "candidate"]) -> _List:
        return replace(rank(plan, method), selected=frozenset([rows[1].entity]))

    monkeypatch.setattr(business_baseline, "_rank", swapped)
    with pytest.raises(ValueError, match="disagrees"):
        reconcile(rows, trial.replay(rows, 1), 1)
