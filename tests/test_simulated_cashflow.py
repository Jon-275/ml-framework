"""Replay a consumer's synthetic ledger against independently checked cash flows."""

import csv
import io
import traceback
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest
from examples.simulated_cashflow import main, reconcile
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import SimulationInputs, load_contract

ROOT = Path(__file__).with_name("fixtures")
SCENARIO = (ROOT / "simulation.json").read_bytes()
LEDGER = (ROOT / "simulated-cashflow.csv").read_bytes()


@settings(max_examples=15, deadline=None)
@given(
    st.lists(
        st.sampled_from(
            ["reverse", "interrupted", "compensate", "duplicate", "missing", "revision", "retry"]
        ),
        min_size=1,
        max_size=7,
    )
)
def test_replay_preserves_original_comparison(actions: list[str]) -> None:
    baseline = reconcile(SCENARIO, LEDGER)
    assert [(r.path_id, r.ticks) for r in baseline.deltas] == [("a", 8), ("b", 7)]
    for action in actions:
        header, *rows = LEDGER.splitlines()
        scenario = SCENARIO
        if action == "reverse":
            rows.reverse()
        elif action == "interrupted":
            rows[-1] = rows[-1][:-2]
        elif action == "compensate":
            rows[0] = rows[0].replace(b",250,250,250,10020", b",250,251,250,10021")
            rows[1] = rows[1].replace(b",10020,250,250,250,", b",10021,250,249,250,")
        elif action == "duplicate":
            rows[1] = rows[0]
        elif action == "missing":
            rows = [r for r in rows if b",a,2," not in r]
        elif action == "revision":
            scenario = scenario.replace(b'"r1"', b'"r2"')
            rows = [r.replace(b",r1,", b",r2,") for r in rows]
        ledger = b"\n".join([header, *rows])
        if action in ("retry", "reverse"):
            assert reconcile(scenario, ledger) == baseline
        else:
            with pytest.raises(ValueError):
                reconcile(scenario, ledger)
    assert reconcile(SCENARIO, LEDGER) == baseline


def test_every_credit_and_carry_against_decimal_oracle() -> None:
    scenario = load_contract("simulation", SCENARIO)
    assert isinstance(scenario, SimulationInputs)
    rows = list(csv.DictReader(io.StringIO(LEDGER.decode())))
    assert len(rows) == 12
    by_key = {(r["policy"], r["path_id"], int(r["year"])): r for r in rows}
    balances = {}
    for policy in ("fixed-v1", "indexed-v1"):
        for path in scenario.paths:
            cash = 10020
            for point in path.inputs:
                row = by_key[policy, path.path_id, point.period]
                rate = 250 + (point.value if policy == "indexed-v1" else 0)
                credit = int(
                    (Decimal(cash) * rate / 10000).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)
                )
                assert int(row["opening_cents"]) == cash
                assert int(row["rate_bp"]) == rate and int(row["interest_cents"]) == credit
                assert int(row["withdrawal_cents"]) == 250
                cash += credit - 250
                assert int(row["closing_cents"]) == cash
            balances[policy, path.path_id] = cash
    assert balances == {
        ("fixed-v1", "a"): 10020,
        ("fixed-v1", "b"): 10020,
        ("indexed-v1", "a"): 10028,
        ("indexed-v1", "b"): 10027,
    }
    result = reconcile(SCENARIO, LEDGER).report
    assert (result.paths, result.path_periods, result.excluded) == (2, 6, 0)
    assert result.mean_delta_ticks == Fraction(15, 2)
    assert (result.reference_tail, result.candidate_tail) == (2, 1)
    assert result.plan.lower_tail_ticks == 10027 and result.plan.endpoint.ticks_per_unit == 100


def test_field_and_scenario_substitutions() -> None:
    header, *rows = LEDGER.splitlines()
    for i in range(len(header.split(b","))):
        fields = rows[0].split(b",")
        fields[i] = b"999"
        with pytest.raises(ValueError):
            reconcile(SCENARIO, b"\n".join([header, b",".join(fields), *rows[1:]]))
    for bad in (
        LEDGER + rows[0],
        LEDGER.replace(b"year", b"path_id"),
        LEDGER.replace(b",usd,", b",eur,"),
        LEDGER.replace(b",250,", b",0250,"),
        LEDGER + b"\xff",
        LEDGER.replace(b"10020", b"=PRIVATE_MARKER()"),
        LEDGER.replace(b",a,", b",a,,", 1),
    ):
        with pytest.raises(ValueError) as exc:
            reconcile(SCENARIO, bad)
        assert "PRIVATE_MARKER" not in "".join(traceback.format_exception(exc.value))
    for changed in (
        SCENARIO.replace(b'"simulated"', b'"observed"'),
        SCENARIO.replace(b'"seed": 17', b'"seed": 1,"seed": 17'),
        SCENARIO.replace(b'"value": 10', b'"value": 11'),
        SCENARIO.replace(b'"88f881', b'"98f881'),
    ):
        with pytest.raises(ValueError):
            reconcile(changed, LEDGER)


def test_read_failure_issues_no_figures(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main() == 0
    original = capsys.readouterr()
    assert original.out.splitlines() == [
        "Synthetic paths 2, path-years 6, excluded 0",
        "Indexed minus fixed in cents [8, 7], mean 15/2",
        "At or below 10027 cents, fixed 2/2, indexed 1/2",
        "Sampling error unestimated. Predictive accuracy was not assessed.",
    ]
    assert not original.err
    with patch.object(Path, "read_bytes", side_effect=PermissionError("PRIVATE_MARKER")):
        assert main() == 1
    out, err = capsys.readouterr()
    assert not out and "withheld" in err and "PRIVATE_MARKER" not in err
    assert main() == 0
    assert capsys.readouterr() == original

    monkeypatch.setattr("examples.simulated_cashflow.FIXTURES", tmp_path)
    (tmp_path / "simulation.json").write_bytes(SCENARIO)
    ledger = tmp_path / "simulated-cashflow.csv"
    invalid = LEDGER.replace(b",usd,", b",PRIVATE_MARKER,")
    ledger.write_bytes(invalid)
    assert main() == 1
    out, err = capsys.readouterr()
    assert not out and "withheld" in err and "PRIVATE_MARKER" not in err
    assert ledger.read_bytes() == invalid
    ledger.write_bytes(LEDGER)
    assert main() == 0
    assert capsys.readouterr() == original


def test_refuse_revised_assumptions_even_when_both_policies_agree() -> None:
    revised = SCENARIO.replace(b'"r1"', b'"r2"')
    altered = load_contract("simulation", revised)
    ledger = LEDGER.replace(b",r1,", b",r2,").replace(
        load_contract("simulation", SCENARIO).digest().encode(), altered.digest().encode()
    )
    with pytest.raises(ValueError, match="frozen scenario"):
        reconcile(revised, ledger)
    assert reconcile(SCENARIO, LEDGER).report.assumptions_revision == "r1"


def test_refuse_compensating_errors_with_unchanged_terminal_cash() -> None:
    bad = LEDGER.replace(b"260,261,250,10031", b"260,262,250,10032").replace(
        b"10031,250,251,250,10032", b"10032,250,250,250,10032"
    )
    assert bad != LEDGER
    with pytest.raises(ValueError, match="interest"):
        reconcile(SCENARIO, bad)
