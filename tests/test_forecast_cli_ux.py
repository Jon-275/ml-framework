"""The forecasting CLI names its forecaster and says what to do (Phase 2 UX exit review).

- P2-8: a forecast result names the catalog id of the forecaster that produced
  it, a dotted alias still loads but is reported as deprecated with its catalog
  id, and the committed contracts are written under catalog ids. A result
  recorded before those fields existed keeps its digest, so saved runs and
  releases bound to it still verify.
- P2-9: an unknown forecaster offers only the forecasters ``forecast-run``
  builds, and ``prophet`` says how to use it instead of naming Python
  internals.
- P2-14: an unknown run is ``RUN_NOT_FOUND`` (field ``run-id``), the code
  ``gtm`` uses, with exit code 2.
- P3-9, P3-10, P3-11 and raw validation text: the demo saves its contracts,
  an old spelling on the command line names its catalog id, a missing file or
  snapshot is named in words, and an unknown contract field lists the known
  ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ml_adapters import SnapshotStore
from ml_adapters.control import RunJournal, RunNotFoundError
from ml_contracts import AlgorithmSpec, Contract, ForecastSpec, ModelContract
from ml_contracts.cli_convention import ExitCode, envelope_for
from ml_contracts.errors import ErrorEnvelope
from ml_delivery import cli as delivery_cli
from ml_delivery.forecast_demo import forecast_model, forecast_policy, prepare_forecast_demo
from ml_delivery.forecast_runner import ForecastRunResult, run_forecast
from ml_framework import algorithm_catalog as catalog
from ml_framework.forecast_models import (
    FORECASTER_ALGORITHMS,
    UnknownForecasterError,
    alias_warning,
    forecaster_id,
    make_forecaster,
)
from ml_framework.forecasting import BacktestPlan
from pydantic import create_model

REPO = Path(__file__).resolve().parents[1]


def _forecast() -> ForecastSpec:
    """A small hourly forecast contract with a daily season."""
    return ForecastSpec(
        series_column="series_id",
        time_column="model_time",
        target="load_kw",
        frequency="hourly",
        horizon=24,
        seasonal_periods=(24,),
        backtest_windows=2,
    )


def _algorithm(algorithm_id: str, version: str = "1") -> AlgorithmSpec:
    """A forecasting algorithm spec for ``algorithm_id`` (any spelling)."""
    return AlgorithmSpec(
        algorithm_id=algorithm_id,
        implementation_version=version,
        task="forecasting",
        capabilities=("forecast",),
    )


def _envelope(err: str) -> ErrorEnvelope:
    """The one error envelope a command wrote on stderr."""
    (line,) = err.strip().splitlines()
    return ErrorEnvelope.model_validate_json(line)


def _main(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    """Run ``ml-delivery`` with ``argv``; the exit code, stdout and stderr."""
    try:
        code = delivery_cli.main(list(argv))
    except SystemExit as stop:  # argparse usage errors exit
        code = int(stop.code or 0)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A workspace holding a small two-meter demo panel."""
    return tmp_path, prepare_forecast_demo(tmp_path, 2, 336)


def _contract(root: Path, snapshot: str, algorithm_id: str) -> ModelContract:
    """A naive-family model contract for ``snapshot`` whose id is spelled ``algorithm_id``."""
    spec = SnapshotStore(root / "snapshots").load(snapshot)[0].spec
    model = forecast_model(spec, catalog.canonical_id(algorithm_id, "forecasting") or "", windows=2)
    return model.model_copy(
        update={"algorithm": model.algorithm.model_copy(update={"algorithm_id": algorithm_id})}
    )


# --- P2-8: results name the forecaster; aliases warn ------------------------------


def test_a_forecast_result_names_its_catalog_id(workspace: tuple[Path, dict[str, str]]) -> None:
    """``forecast-run`` results carry ``algorithm_id``; a catalog id gives no warning."""
    root, prepared = workspace
    snapshot = prepared["database_snapshot"]
    result = run_forecast(
        root,
        _contract(root, snapshot, "seasonal-naive"),
        forecast_policy(),
        snapshot,
        "canonical",
        BacktestPlan(audit_steps=24),
    )
    assert result.algorithm_id == "seasonal-naive"
    assert result.warnings == ()
    assert json.loads(result.model_dump_json())["algorithm_id"] == "seasonal-naive"


def test_a_dotted_alias_runs_names_its_catalog_id_and_warns(
    workspace: tuple[Path, dict[str, str]],
) -> None:
    """``native.seasonal-naive`` still runs; the result names the catalog id and warns."""
    root, prepared = workspace
    snapshot = prepared["database_snapshot"]
    plan = BacktestPlan(audit_steps=24)
    old = run_forecast(
        root,
        _contract(root, snapshot, "native.seasonal-naive"),
        forecast_policy(),
        snapshot,
        "dotted",
        plan,
    )
    new = run_forecast(
        root,
        _contract(root, snapshot, "seasonal-naive"),
        forecast_policy(),
        snapshot,
        "canonical",
        plan,
    )
    assert old.algorithm_id == new.algorithm_id == "seasonal-naive"
    (warning,) = old.warnings
    assert '"native.seasonal-naive"' in warning and '"seasonal-naive"' in warning
    assert "deprecated" in warning and "digest" in warning
    # Same forecaster, same forecasts; only the contract digest differs.
    assert old.prediction_digest == new.prediction_digest
    assert old.model_contract_digest != new.model_contract_digest


@pytest.mark.parametrize(
    ("dotted", "canonical"),
    [
        ("statsforecast.autoets", "autoets"),
        ("mlforecast.random-forest", "mlforecast-random-forest"),
        ("native.naive", "naive"),
    ],
)
def test_alias_warning_names_the_catalog_id(dotted: str, canonical: str) -> None:
    """An alias is reported as deprecated with its catalog id; a catalog id is silent."""
    warning = alias_warning(dotted)
    assert warning is not None
    assert f'"{dotted}"' in warning and f'write "{canonical}"' in warning
    assert alias_warning(canonical) is None
    assert forecaster_id(dotted) == canonical


def test_a_result_recorded_before_the_new_fields_keeps_its_digest(
    workspace: tuple[Path, dict[str, str]],
) -> None:
    """A saved result without ``algorithm_id``/``warnings`` loads with the digest it had.

    Releases bind ``result.digest()``; adding fields must not change the digest
    of runs recorded before them.
    """
    root, prepared = workspace
    snapshot = prepared["database_snapshot"]
    result = run_forecast(
        root,
        _contract(root, snapshot, "naive"),
        forecast_policy(),
        snapshot,
        "old",
        BacktestPlan(audit_steps=24),
    )
    recorded = json.loads(result.model_dump_json())
    del recorded["algorithm_id"], recorded["warnings"]
    old = ForecastRunResult.model_validate_json(json.dumps(recorded))
    assert old.algorithm_id is None and old.warnings == ()

    # The result contract as it was: the same fields, without the new ones.
    fields: dict[str, Any] = {
        name: (info.annotation, info)
        for name, info in ForecastRunResult.model_fields.items()
        if name not in ("schema_version", "algorithm_id", "warnings")
    }
    before: type[Contract] = create_model("Before", __base__=Contract, **fields)
    assert old.digest() == before.model_validate_json(json.dumps(recorded)).digest()
    assert result.digest() != old.digest()


def test_unset_fields_outside_the_digest_are_only_dropped_at_their_default() -> None:
    """``DIGEST_OMITS_WHEN_UNSET`` drops a field from the digest only while it is unset."""

    class Old(Contract):
        """A contract before a field was added."""

        value: int

    class New(Contract):
        """The same contract with an added, optional field."""

        DIGEST_OMITS_WHEN_UNSET = frozenset({"note"})
        value: int
        note: str | None = None

    assert New(value=1).digest() == Old(value=1).digest()
    assert New(value=1, note="x").digest() != Old(value=1).digest()
    assert ForecastRunResult.DIGEST_OMITS_WHEN_UNSET == {"algorithm_id", "warnings"}
    # Only an optional field can be left out; a typo or a required field is refused.
    with pytest.raises(TypeError, match="'missing', which is not an optional field"):

        class Typo(Contract):
            """A contract naming a field it does not have."""

            DIGEST_OMITS_WHEN_UNSET = frozenset({"missing"})
            value: int

    with pytest.raises(TypeError, match="'value', which is not an optional field"):

        class Required(Contract):
            """A contract naming a required field."""

            DIGEST_OMITS_WHEN_UNSET = frozenset({"value"})
            value: int


def test_status_names_the_forecaster_of_a_completed_run(
    workspace: tuple[Path, dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """``ml-delivery status`` shows the catalog id of a completed forecast run."""
    root, prepared = workspace
    snapshot = prepared["database_snapshot"]
    run_forecast(
        root,
        _contract(root, snapshot, "native.naive"),
        forecast_policy(),
        snapshot,
        "named",
        BacktestPlan(audit_steps=24),
    )
    code, out, _ = _main(capsys, "--workspace", str(root), "status", "--run-id", "named")
    assert code == ExitCode.OK
    status = json.loads(out)
    assert status["state"] == "succeeded" and status["algorithm_id"] == "naive"
    assert status["kind"] == "forecast-run"


# --- P2-8: committed contracts use catalog ids -------------------------------------


def _committed_forecasting_contracts() -> list[Path]:
    """Every committed forecasting model contract."""
    # The example contract leaves out ``kind`` (its default); the models/ ones write it.
    found = [REPO / "examples/contracts/electricity-model.json"]
    for path in (REPO / "models").glob("*/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") == "model" and data["algorithm"]["task"] == "forecasting":
            found.append(path)
    return sorted(found)


def test_committed_forecasting_contracts_are_written_under_catalog_ids() -> None:
    """The shipped contracts teach the catalog ids, not the deprecated dotted aliases."""
    paths = _committed_forecasting_contracts()
    assert len(paths) == 5
    for path in paths:
        algorithm_id = json.loads(path.read_text(encoding="utf-8"))["algorithm"]["algorithm_id"]
        assert algorithm_id in FORECASTER_ALGORITHMS, (path, algorithm_id)
        assert alias_warning(algorithm_id) is None


# --- P2-9: offer only what works; say how to use prophet ----------------------------


def test_unknown_forecaster_offers_only_the_forecasters_that_run() -> None:
    """A typo lists the adapter's forecasters, not prophet, and names the field."""
    with pytest.raises(UnknownForecasterError) as raised:
        make_forecaster(_algorithm("auto-ets"), _forecast())
    message = str(raised.value)
    assert message.startswith("unknown forecasting algorithm 'auto-ets'; choose one of: ")
    choices = message.split("choose one of: ", 1)[1].split(" (", 1)[0]
    assert choices == ", ".join(FORECASTER_ALGORITHMS)
    assert raised.value.field == "algorithm.algorithm_id"
    envelope, code = envelope_for(raised.value)
    assert code == ExitCode.BLOCKED
    assert envelope.code == "INVALID_INPUT" and envelope.field == "algorithm.algorithm_id"


@pytest.mark.parametrize("name", ["prophet", "prophet.prophet"])
def test_prophet_says_where_it_runs(name: str) -> None:
    """``prophet`` is refused in words: what to use here and where prophet runs."""
    with pytest.raises(UnknownForecasterError) as raised:
        forecaster_id(name)
    message = str(raised.value)
    assert "make_forecaster" not in message
    assert message.startswith("prophet cannot be run by ml-delivery forecast-run")
    assert "use naive, seasonal-naive, autoets, autoarima or mlforecast-random-forest" in message
    assert "ml_framework.model_registry.make_model" in message
    assert raised.value.field == "algorithm.algorithm_id"


def test_forecast_run_refuses_prophet_before_touching_the_workspace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``forecast-run`` on a prophet contract: one envelope naming the contract field."""
    contract = json.loads((REPO / "models/electricity/autoets-24h.json").read_text())
    contract["algorithm"]["algorithm_id"] = "prophet"
    model = tmp_path / "prophet.json"
    model.write_text(json.dumps(contract))
    code, out, err = _main(
        capsys,
        "--workspace",
        str(tmp_path / "ws"),
        "forecast-run",
        "--snapshot",
        "any",
        "--model",
        str(model),
        "--policy",
        str(REPO / "models/electricity/policy.json"),
        "--run-id",
        "p",
    )
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED and out == ""
    assert envelope.code == "INVALID_INPUT"
    assert envelope.field == "model.algorithm.algorithm_id"
    assert envelope.message.startswith("prophet cannot be run by ml-delivery forecast-run")
    assert not (tmp_path / "ws" / "control.sqlite").exists()


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("statsforecast.autoets", "statsforecast.autoets is now autoets"),
        ("prophet", "prophet cannot be run by ml-delivery"),
    ],
)
def test_forecast_demo_names_the_catalog_id_of_an_old_spelling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], given: str, expected: str
) -> None:
    """``forecast-demo --algorithms statsforecast.autoets`` says what to write instead."""
    code, _, err = _main(
        capsys, "--workspace", str(tmp_path), "forecast-demo", "--algorithms", given
    )
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED and envelope.code == "USAGE_ERROR"
    assert expected in envelope.message


# --- P2-14: an unknown run is RUN_NOT_FOUND ----------------------------------------


def test_an_unknown_run_is_run_not_found_and_lists_the_saved_runs(
    workspace: tuple[Path, dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """``status`` of an unknown run: ``RUN_NOT_FOUND``, field ``run-id``, exit 2."""
    root, prepared = workspace
    snapshot = prepared["database_snapshot"]
    run_forecast(
        root,
        _contract(root, snapshot, "naive"),
        forecast_policy(),
        snapshot,
        "saved-run",
        BacktestPlan(audit_steps=24),
    )
    code, out, err = _main(capsys, "--workspace", str(root), "status", "--run-id", "nope")
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED and out == ""
    assert envelope.code == "RUN_NOT_FOUND" and envelope.field == "run-id"
    assert envelope.message.startswith(f"no run 'nope' in {root}")
    assert "saved-run" in envelope.message


def test_the_journal_raises_a_typed_run_not_found(tmp_path: Path) -> None:
    """``RunJournal.status`` raises ``RunNotFoundError``, which carries its own envelope."""
    journal = RunJournal(tmp_path / "control.sqlite")
    with pytest.raises(RunNotFoundError) as raised:
        journal.status("nope")
    assert raised.value.run_id == "nope"
    envelope, code = envelope_for(raised.value)
    assert code == ExitCode.BLOCKED
    assert envelope.code == "RUN_NOT_FOUND" and envelope.field == "run-id"
    assert journal.run_ids() == ()


# --- P3: missing files, snapshots and fields are named in words ---------------------


def test_a_missing_model_file_is_named_in_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing ``--model`` says ``no model contract at PATH`` with ``field: model``."""
    missing = tmp_path / "missing.json"
    code, _, err = _main(
        capsys,
        "--workspace",
        str(tmp_path / "ws"),
        "forecast-run",
        "--snapshot",
        "s",
        "--model",
        str(missing),
        "--policy",
        str(REPO / "models/electricity/policy.json"),
        "--run-id",
        "r",
    )
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED
    assert envelope.code == "IO_ERROR" and envelope.field == "model"
    assert envelope.message == f"no model contract at {missing}"
    assert "Errno" not in envelope.message


def test_an_unknown_snapshot_is_named_and_the_saved_ones_listed(
    workspace: tuple[Path, dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """``--snapshot nope``: ``SNAPSHOT_NOT_FOUND`` naming the snapshots that exist."""
    root, prepared = workspace
    model = root / "model.json"
    model.write_text(_contract(root, prepared["database_snapshot"], "naive").model_dump_json())
    policy = root / "policy.json"
    policy.write_text(forecast_policy().model_dump_json())
    code, _, err = _main(
        capsys,
        "--workspace",
        str(root),
        "forecast-run",
        "--snapshot",
        "nope",
        "--model",
        str(model),
        "--policy",
        str(policy),
        "--run-id",
        "r",
    )
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED
    assert envelope.code == "SNAPSHOT_NOT_FOUND" and envelope.field == "snapshot"
    assert "Errno" not in envelope.message and "no snapshot 'nope'" in envelope.message
    assert prepared["database_snapshot"] in envelope.message


def test_an_unknown_contract_field_lists_the_known_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An extra key reads ``unknown field``, not pydantic's ``Extra inputs`` text."""
    contract = json.loads((REPO / "models/electricity/autoets-24h.json").read_text())
    contract["algorithm"]["bogus"] = 1
    model = tmp_path / "model.json"
    model.write_text(json.dumps(contract))
    code, _, err = _main(
        capsys,
        "--workspace",
        str(tmp_path / "ws"),
        "forecast-run",
        "--snapshot",
        "s",
        "--model",
        str(model),
        "--policy",
        str(REPO / "models/electricity/policy.json"),
        "--run-id",
        "r",
    )
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED and envelope.field == "model.algorithm.bogus"
    assert "Extra inputs" not in envelope.message
    assert "unknown field bogus in model.algorithm; known fields: " in envelope.message
    assert "algorithm_id" in envelope.message and "parameters" in envelope.message


def test_a_schema_mismatch_names_the_differing_dataset_fields(
    workspace: tuple[Path, dict[str, str]],
) -> None:
    """The committed electricity contract on the demo panel names what differs."""
    root, prepared = workspace
    model = ModelContract.model_validate_json(
        (REPO / "models/electricity/autoets-24h.json").read_bytes()
    )
    with pytest.raises(ValueError) as raised:
        run_forecast(
            root,
            model,
            forecast_policy(model.model_id),
            prepared["database_snapshot"],
            "mismatch",
            BacktestPlan(audit_steps=24),
        )
    message = str(raised.value)
    assert message.startswith(
        f"snapshot {prepared['database_snapshot']} does not match the model's dataset: "
    )
    assert message.endswith(
        "dataset_id ('synthetic-panel' in the snapshot, 'uci-electricity-2013' in the model)"
    )
    # A column declared differently is named, and no record value is quoted.
    demo = _contract(root, prepared["database_snapshot"], "naive")
    data = json.loads(demo.model_dump_json())
    for column in data["dataset"]["columns"]:
        if column["name"] == "hour":
            column["dtype"] = "float"
    changed = ModelContract.model_validate_json(json.dumps(data))
    with pytest.raises(ValueError, match=r"columns \(declared differently: hour\)$"):
        run_forecast(
            root,
            changed,
            forecast_policy(),
            prepared["database_snapshot"],
            "mismatch-column",
            BacktestPlan(audit_steps=24),
        )


def test_forecast_demo_saves_contracts_that_forecast_run_replays(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The demo writes each contract and the policy; ``forecast-run`` replays them."""
    code, out, _ = _main(
        capsys,
        "--workspace",
        str(tmp_path),
        "forecast-demo",
        "--algorithms",
        "naive",
        "--series",
        "2",
        "--periods",
        "336",
        "--windows",
        "3",
        "--run-prefix",
        "demo",
    )
    assert code == ExitCode.OK
    (demo,) = json.loads(out)
    assert demo["algorithm_id"] == "naive"
    model = tmp_path / "contracts" / "demo-naive.model.json"
    policy = tmp_path / "contracts" / "electricity-forecast-accuracy-v1.policy.json"
    assert model.is_file() and policy.is_file()
    code, out, err = _main(
        capsys,
        "--workspace",
        str(tmp_path),
        "forecast-run",
        "--snapshot",
        demo["snapshot"]["snapshot_id"],
        "--model",
        str(model),
        "--policy",
        str(policy),
        "--run-id",
        "demo-naive",
        "--audit-steps",
        "24",
    )
    assert code == ExitCode.OK, err
    replayed: dict[str, Any] = json.loads(out)
    assert replayed == demo


def _demo(capsys: pytest.CaptureFixture[str], root: Path, *extra: str) -> tuple[int, str, str]:
    """``forecast-demo`` of the naive forecaster on a small panel in ``root``."""
    return _main(
        capsys,
        "--workspace",
        str(root),
        "forecast-demo",
        "--algorithms",
        "naive",
        "--series",
        "2",
        "--periods",
        "336",
        *extra,
    )


def test_a_rejected_demo_retry_keeps_the_saved_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reusing a prefix with other settings is refused and leaves the saved contract alone."""
    code, _, err = _demo(capsys, tmp_path, "--windows", "3", "--run-prefix", "demo")
    assert code == ExitCode.OK, err
    saved = tmp_path / "contracts" / "demo-naive.model.json"
    before = saved.read_bytes()
    code, _, err = _demo(capsys, tmp_path, "--windows", "4", "--run-prefix", "demo")
    assert code == ExitCode.BLOCKED and "already binds" in _envelope(err).message
    assert saved.read_bytes() == before


@pytest.mark.parametrize("prefix", ["../outside", "/srv/outside", "Demo"])
def test_a_demo_prefix_that_is_no_run_id_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], prefix: str
) -> None:
    """``--run-prefix ../outside`` is refused before any file is written."""
    workspace = tmp_path / "ws"
    code, _, err = _demo(capsys, workspace, "--run-prefix", prefix)
    envelope = _envelope(err)
    assert code == ExitCode.BLOCKED
    assert envelope.code == "INVALID_INPUT" and envelope.field == "run-prefix"
    assert not any(tmp_path.iterdir()), "nothing, not even the workspace, was written"


def test_a_demo_panel_too_small_for_the_promotion_test_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gemini on #218: 2 series x 2 windows x 24 hours = 96 rows < 100 events; nothing saved."""
    code, _, err = _demo(capsys, tmp_path, "--windows", "2", "--run-prefix", "small")
    assert code == ExitCode.BLOCKED
    envelope = _envelope(err)
    assert envelope.code == "FORECAST_DEMO_TOO_SMALL"
    assert "96 rows" in envelope.message and "--windows" in envelope.message
    assert not (tmp_path / "contracts").exists()


def test_the_default_demo_can_promote_a_better_forecaster(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gemini on #218: at the defaults (216 rows) a clearly better forecaster is eligible."""
    code, out, err = _main(
        capsys,
        "--workspace",
        str(tmp_path),
        "forecast-demo",
        "--algorithms",
        "mlforecast-random-forest",
        "--run-prefix",
        "default",
    )
    assert code == ExitCode.OK, err
    (result,) = json.loads(out)
    decision = result["decision"]
    assert (decision["status"], decision["reason"]) == ("eligible", "better_candidate")
    assert decision["gain"]["events"] == 216
    assert decision["gain"]["units"] == 3
    assert len(result["candidate"]["folds"]) == 3
    assert (
        sum(series["rows"] for fold in result["candidate"]["folds"] for series in fold["series"])
        == 216
    )
    saved = json.loads(
        (tmp_path / "contracts" / "electricity-forecast-accuracy-v1.policy.json").read_text()
    )
    assert (saved["min_events"], saved["minimum_improvement"]) == (100, 0.05)
    # A cache replay in the same generation must preserve the entire original receipt.
    code, replayed, err = _main(
        capsys,
        "--workspace",
        str(tmp_path),
        "forecast-demo",
        "--algorithms",
        "mlforecast-random-forest",
        "--run-prefix",
        "default",
    )
    assert code == ExitCode.OK, err
    assert replayed == out
