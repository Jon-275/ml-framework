"""The ``ml-delivery`` command line: local model workflows, scheduling and active batch scoring.

Convention (the same as ``gtm`` and ``gtm-models``; see
:mod:`ml_contracts.cli_convention`):

- **Flag order:** ``ml-delivery [global options] COMMAND [options]``. The global
  options (``--workspace``, ``--verbose``) come before the command.
- **Output:** workflow prints a summary unless given --json. The report command
  prints Markdown. Most other results are JSON.
- **Errors:** one JSON ``ErrorEnvelope`` line on stderr, usage errors included.
- **Exit codes:** 0 ok; 2 blocked (usage, invalid input or contracts, a missing
  file, a busy workspace). 1, 3, 4 and 5 are not used by ``ml-delivery``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from ml_adapters import SnapshotStore
from ml_adapters.control import RunJournal
from ml_contracts import ModelContract, PromotionPolicy, load_contract
from ml_contracts.cli_convention import (
    CLIError,
    EnvelopeArgumentParser,
    ExitCode,
    emit,
    envelope_for,
)
from ml_contracts.errors import ErrorEnvelope
from ml_framework import algorithm_catalog
from ml_framework.forecast_models import (
    FORECASTER_ALGORITHMS,
    UnknownForecasterError,
    forecaster_id,
)
from pydantic import BaseModel, ValidationError

from .automation_cli import COMMANDS as AUTOMATION_COMMANDS
from .automation_cli import add_commands, execute
from .demo import DEMO_ROWS, demo_model, demo_policy, prepare_demo
from .intake_cli import COMMANDS as INTAKE_COMMANDS
from .intake_cli import add_intake_commands, execute_intake
from .runner import RunIdentity, run_experiment
from .workflow_cli import add_workflow, execute_workflow

__all__ = ["build_parser", "load_model_contract", "load_policy_contract", "main"]

# Forecasting choices are the catalog forecasters the forecast adapter builds.
_FORECAST_ALGORITHMS = FORECASTER_ALGORITHMS
# Algorithm choices come from the catalog; the demos train scikit-learn models.
_DEMO_CLASSIFIERS = algorithm_catalog.algorithm_ids("classification", library="scikit-learn")
_PUBLIC_REGRESSORS = algorithm_catalog.algorithm_ids("regression", library="scikit-learn")
_CLUSTERERS = algorithm_catalog.algorithm_ids("clustering", library="scikit-learn")

_EPILOG = """\
local data and offline decisions:
  workflow, init, inspect-data, freeze-data, profile-data, plan, export-scores
classification and tabular runs:
  prepare-demo, demo, run, status, tabular-run, prepare-public, public-demo, cluster-demo
forecasting:
  forecast-demo, forecast-run, prepare-electricity
scheduling, releases and active scoring:
  schedule-add, schedule-tick, schedule-run, schedule-start, schedule-stop,
  schedule-status, schedule-pause, schedule-resume, activate, active-model,
  rollback, score-active

exit codes:
  0 ok   2 blocked (usage, invalid input or contract, missing file, busy workspace)
  (1, 3, 4 and 5 are shared with gtm and gtm-models and not used here)

errors are one JSON ErrorEnvelope on stderr: {"kind": "error", "code": ..., "message": ...}
"""


_CONTRACT_NAMES = {"model": "model contract", "policy": "promotion policy"}


def _model_at(root: type[BaseModel], location: tuple[str | int, ...]) -> type[BaseModel] | None:
    """The contract class found at ``location`` below ``root``, or ``None``.

    Integer steps (list items) are skipped; a field whose type is not one
    contract class (a union, a mapping) ends the walk.
    """
    current: type[BaseModel] = root
    for step in location:
        if isinstance(step, int):
            continue
        field = current.model_fields.get(step)
        if field is None:
            return None
        found = _contract_class(field.annotation)
        if found is None:
            return None
        current = found
    return current


def _contract_class(annotation: object) -> type[BaseModel] | None:
    """The one contract class ``annotation`` holds (``X``, ``X | None``, ``tuple[X, ...]``)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    found = {each for arg in get_args(annotation) if (each := _contract_class(arg)) is not None}
    return found.pop() if len(found) == 1 else None


def _validation_error(error: ValidationError, path: Path, kind: str, option: str) -> CLIError:
    """The first problem in ``error`` as a CLI error naming ``option`` and the field.

    An unknown key names the known fields at that level instead of pydantic's
    "Extra inputs are not permitted". No value from the file is quoted.
    """
    first = ErrorEnvelope.from_validation_error(error)[0]
    where = option + (f".{first.field}" if first.field else "")
    problem = next(iter(error.errors(include_input=False, include_url=False)), None)
    if problem is not None and problem["type"] == "extra_forbidden" and problem["loc"]:
        *parents, name = problem["loc"]
        parent = option + "".join(f".{p}" for p in parents if not isinstance(p, int))
        root: type[BaseModel] = ModelContract if kind == "model" else PromotionPolicy
        known = _model_at(root, tuple(parents))
        listed = (
            "; known fields: " + ", ".join(f for f in known.model_fields if f != "schema_version")
            if known is not None
            else ""
        )
        return CLIError(
            first.code, f"{path}: unknown field {name} in {parent}{listed}", field=where
        )
    return CLIError(first.code, f"{path}: {where}: {first.message}", field=where)


def _load(path: Path, kind: str, option: str) -> object:
    """The ``kind`` contract in ``path``; an invalid one names ``--option`` and the field.

    Raises:
        CLIError: the file is missing or unreadable (``IO_ERROR``), or the
            contract does not validate (the value is not quoted).
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise CLIError("IO_ERROR", f"no {_CONTRACT_NAMES[kind]} at {path}", field=option) from None
    except OSError as error:
        reason = error.strerror or type(error).__name__
        raise CLIError(
            "IO_ERROR", f"cannot read {_CONTRACT_NAMES[kind]} {path}: {reason}", field=option
        ) from None
    try:
        return load_contract(kind, raw)
    except ValidationError as error:
        raise _validation_error(error, path, kind, option) from None


def load_model_contract(path: Path) -> ModelContract:
    """The model contract in ``path``.

    Raises:
        CLIError: the file holds another kind of contract (``INVALID_CONTRACT``).
    """
    model = _load(path, "model", "model")
    if not isinstance(model, ModelContract):
        raise CLIError("INVALID_CONTRACT", f"{path} is not a model contract", field="model")
    return model


def load_policy_contract(path: Path) -> PromotionPolicy:
    """The promotion policy in ``path``.

    Raises:
        CLIError: the file holds another kind of contract (``INVALID_CONTRACT``).
    """
    policy = _load(path, "policy", "policy")
    if not isinstance(policy, PromotionPolicy):
        raise CLIError("INVALID_CONTRACT", f"{path} is not a promotion policy", field="policy")
    return policy


def _positive(text: str) -> int:
    """A whole number of at least 1 (argparse type)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _demo_forecaster(text: str) -> str:
    """A ``forecast-demo`` forecaster id (argparse type); an old spelling names its id.

    Catalog ids and unknown names pass through to the ``choices`` check. An old
    spelling (``statsforecast.autoets``) and ``prophet`` are refused with what
    to write instead.
    """
    if text in _FORECAST_ALGORITHMS:
        return text
    try:
        canonical = forecaster_id(text)
    except UnknownForecasterError as error:
        if algorithm_catalog.canonical_id(text, "forecasting") == "prophet":
            raise argparse.ArgumentTypeError(error.message) from None
        return text  # the choices check lists the forecasters
    raise argparse.ArgumentTypeError(f"{text} is now {canonical}; write --algorithms {canonical}")


def _add_run_commands(sub: argparse._SubParsersAction[EnvelopeArgumentParser]) -> None:
    """The classification, tabular and forecasting commands."""
    for name, summary in (
        ("prepare-demo", "freeze the synthetic renewal dataset as database and CSV snapshots"),
        ("demo", "prepare the synthetic renewal data and run one classifier on it"),
    ):
        command = sub.add_parser(name, help=summary, description=summary + ".")
        command.add_argument(
            "--rows",
            type=_positive,
            default=DEMO_ROWS,
            help=f"synthetic rows (default {DEMO_ROWS})",
        )
        command.add_argument("--seed", type=int, default=7, help="dataset seed (default 7)")
        if name == "demo":
            command.add_argument(
                "--algorithm",
                choices=_DEMO_CLASSIFIERS,
                default="logistic-regression",
                help="the classifier (default logistic-regression)",
            )
            command.add_argument(
                "--source",
                choices=("database", "csv"),
                default="database",
                help="which snapshot to train on (default database)",
            )
            command.add_argument("--run-id", required=True, help="id of the run to record")
    command = sub.add_parser(
        "run",
        help="run a classification experiment from a model contract and policy",
        description="Train, evaluate and record a classifier on a frozen snapshot.",
    )
    command.add_argument("--model", type=Path, required=True, help="model contract (JSON)")
    command.add_argument("--policy", type=Path, required=True, help="promotion policy (JSON)")
    command.add_argument("--snapshot", required=True, help="the snapshot id to train on")
    command.add_argument("--run-id", required=True, help="id of the run to record")
    command = sub.add_parser(
        "status",
        help="show a recorded run's state and attempts",
        description="Show a recorded run's state and attempts from the run journal.",
    )
    command.add_argument("--run-id", required=True, help="the run to show")
    command = sub.add_parser(
        "forecast-demo",
        help="prepare a synthetic hourly panel and backtest forecasters on it",
        description="Prepare a synthetic hourly panel and backtest each forecaster on it.",
    )
    command.add_argument(
        "--algorithms",
        nargs="+",
        default=[a for a in _FORECAST_ALGORITHMS if a != "naive"],
        choices=_FORECAST_ALGORITHMS,
        type=_demo_forecaster,
        help="forecasters to backtest (default: all but naive); each contract is saved as "
        "WORKSPACE/contracts/PREFIX-ALGORITHM.model.json, beside the policy",
    )
    command.add_argument("--series", type=_positive, default=3, help="series (default 3)")
    command.add_argument(
        "--periods", type=_positive, default=1008, help="hours per series (default 1008)"
    )
    command.add_argument(
        "--horizon",
        type=int,
        choices=[24, 168],
        default=24,
        help="forecast horizon in hours: 24 (day ahead) or 168 (week ahead)",
    )
    command.add_argument(
        "--windows", type=_positive, default=3, help="backtest windows (default 3)"
    )
    command.add_argument(
        "--source",
        choices=["database", "csv"],
        default="database",
        help="which snapshot to forecast (default database)",
    )
    command.add_argument(
        "--run-prefix",
        default="forecast-demo",
        help="run ids are PREFIX-ALGORITHM (default forecast-demo)",
    )
    command = sub.add_parser(
        "forecast-run",
        help="backtest a forecasting model contract on a snapshot",
        description="Backtest one forecasting model contract on a frozen snapshot.",
    )
    command.add_argument("--snapshot", required=True, help="the snapshot id to forecast")
    command.add_argument("--model", type=Path, required=True, help="model contract (JSON)")
    command.add_argument("--policy", type=Path, required=True, help="promotion policy (JSON)")
    command.add_argument("--run-id", required=True, help="id of the run to record")
    command.add_argument(
        "--audit-steps", type=_positive, default=168, help="steps audited (default 168)"
    )
    command.add_argument(
        "--training-window",
        type=_positive,
        default=672,
        help="hours of history per fit (default 672)",
    )
    command = sub.add_parser(
        "prepare-electricity",
        help="freeze the UCI electricity archive as hourly snapshots",
        description="Freeze the UCI ElectricityLoadDiagrams archive as hourly snapshots.",
    )
    command.add_argument("--archive", type=Path, required=True, help="the downloaded zip")
    command.add_argument("--series", type=_positive, default=20, help="meters to keep (default 20)")
    for name, summary in (
        ("prepare-public", "freeze a public dataset (bank or bike) as snapshots"),
        ("public-demo", "freeze a public dataset and run one model on it"),
    ):
        command = sub.add_parser(name, help=summary, description=summary + ".")
        command.add_argument(
            "--dataset",
            choices=["bank", "bike"],
            required=True,
            help="bank marketing (classification) or bike sharing (regression)",
        )
        command.add_argument("--archive", type=Path, required=True, help="the downloaded zip")
        if name == "public-demo":
            command.add_argument(
                "--algorithm",
                metavar="ALGORITHM",
                help="the model: for bank one of "
                + ", ".join(_DEMO_CLASSIFIERS)
                + " (default logistic-regression); for bike one of "
                + ", ".join(_PUBLIC_REGRESSORS)
                + " (default random-forest)",
            )
            command.add_argument(
                "--source",
                choices=["database", "csv"],
                default="database",
                help="which snapshot to train on (default database)",
            )
            command.add_argument("--run-id", required=True, help="id of the run to record")
    command = sub.add_parser(
        "cluster-demo",
        help="cluster meter load profiles from an electricity snapshot",
        description="Build load profiles from an electricity snapshot and cluster them.",
    )
    command.add_argument(
        "--source-workspace",
        type=Path,
        required=True,
        help="the workspace holding the electricity snapshot",
    )
    command.add_argument("--source-snapshot", required=True, help="the electricity snapshot id")
    command.add_argument(
        "--algorithm",
        choices=_CLUSTERERS,
        default="kmeans",
        help="the clustering algorithm (default kmeans)",
    )
    command.add_argument(
        "--source",
        choices=["database", "csv"],
        default="database",
        help="which profile snapshot to cluster (default database)",
    )
    command.add_argument("--run-id", required=True, help="id of the run to record")
    command = sub.add_parser(
        "tabular-run",
        help="run a regression or clustering model contract on a snapshot",
        description="Train, evaluate and record a tabular model contract on a snapshot.",
    )
    command.add_argument("--model", type=Path, required=True, help="model contract (JSON)")
    command.add_argument("--policy", type=Path, help="promotion policy (JSON; optional)")
    command.add_argument("--snapshot", required=True, help="the snapshot id to train on")
    command.add_argument("--run-id", required=True, help="id of the run to record")


def build_parser() -> argparse.ArgumentParser:
    """The ``ml-delivery`` argument parser (every command and option has help text)."""
    parser = EnvelopeArgumentParser(
        prog="ml-delivery",
        description=(
            "Local model workflows on frozen snapshots, durable scheduling, releases and "
            "active batch scoring. "
            "Flag order: ml-delivery [global options] COMMAND [options]."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="directory holding this workspace's snapshots, runs, schedules and releases",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print a traceback to stderr for an unexpected error",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    report = sub.add_parser("report", help="print a Markdown review without raw predictions")
    report.add_argument("--candidate", required=True, help="result digest from evaluate")
    report.add_argument("--previous", help="prior result digest")
    report.add_argument("--format", choices=["markdown"], default="markdown", help="output format")
    add_intake_commands(sub)
    add_workflow(sub)
    for name, summary in (
        ("freeze-plan", "save an immutable audit plan"),
        ("evaluate", "evaluate a sealed panel once"),
        ("recover-assessment", "restore a sealed report by frozen plan digest"),
        ("inspect", "check a saved assessment and its plan"),
    ):
        cmd = sub.add_parser(name, help=summary)
        if name == "freeze-plan":
            cmd.add_argument("--input", type=Path, required=True, help="audit plan JSON file")
        elif name == "recover-assessment":
            cmd.add_argument("--plan", required=True, help="digest from freeze-plan")
        elif name == "evaluate":
            cmd.add_argument("--plan", required=True, help="digest from freeze-plan")
            cmd.add_argument(
                "--panel", type=Path, required=True, help="matched audit predictions JSON"
            )
        else:
            cmd.add_argument("--candidate", required=True, help="result digest from evaluate")
    _add_run_commands(sub)
    add_commands(sub)
    return parser


def _public(args: argparse.Namespace) -> None:
    """``prepare-public`` and ``public-demo``."""
    from .models import public_model, public_policy
    from .public_data import prepare_public
    from .tabular_runner import run_tabular

    expected_task = "classification" if args.dataset == "bank" else "regression"
    allowed = _DEMO_CLASSIFIERS if expected_task == "classification" else _PUBLIC_REGRESSORS
    algorithm = getattr(args, "algorithm", None) or (
        "logistic-regression" if args.dataset == "bank" else "random-forest"
    )
    # Old spellings (random-forest-regressor) are read here, once, as their canonical id.
    if algorithm_catalog.canonical_id(algorithm, expected_task) not in allowed:
        raise CLIError(
            "INVALID_ALGORITHM",
            f"{algorithm} does not fit the {args.dataset} dataset ({expected_task}); "
            "choose one of: " + ", ".join(allowed),
            field="algorithm",
        )
    prepared = prepare_public(args.workspace, args.dataset, args.archive)
    if args.command == "prepare-public":
        print(json.dumps(prepared, indent=2))
        return
    snapshot = prepared["csv_snapshot" if args.source == "csv" else "database_snapshot"]
    spec = SnapshotStore(args.workspace / "snapshots").load(snapshot)[0].spec
    contract = public_model(spec, algorithm, task=expected_task)
    if expected_task == "classification":
        experiment = run_experiment(
            args.workspace, contract, public_policy(contract), snapshot, args.run_id
        )
        print(experiment.model_dump_json(indent=2))
    else:
        tabular = run_tabular(
            args.workspace, contract, snapshot, args.run_id, public_policy(contract)
        )
        print(tabular.model_dump_json(indent=2))


def _save_contract(path: Path, contract: BaseModel) -> None:
    """Write ``contract`` as indented JSON to ``path``, atomically (replacing any old copy)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _forecast(args: argparse.Namespace) -> None:
    """``forecast-demo`` and ``forecast-run``.

    ``forecast-demo`` saves each contract it builds, and the policy, under
    ``WORKSPACE/contracts`` so that ``forecast-run`` can replay or vary them.

    Raises:
        CLIError: the model contract names a forecaster ``forecast-run`` does
            not build (field ``model.algorithm.algorithm_id``).
    """
    from ml_framework.forecasting import BacktestPlan

    from .forecast_runner import run_forecast

    if args.command == "forecast-run":
        model = load_model_contract(args.model)
        policy = load_policy_contract(args.policy)
        try:
            forecaster_id(model.algorithm.algorithm_id)
        except UnknownForecasterError as error:
            raise CLIError(
                error.envelope.code, error.message, field=f"model.{error.field}"
            ) from None
        result = run_forecast(
            args.workspace,
            model,
            policy,
            args.snapshot,
            args.run_id,
            BacktestPlan(audit_steps=args.audit_steps, training_window=args.training_window),
        )
        print(result.model_dump_json(indent=2))
        return
    from .forecast_demo import demo_forecast_policy, forecast_model, prepare_forecast_demo

    # Run ids name the saved contract files, so check them all before any write.
    run_ids = [_demo_run_id(args.run_prefix, algorithm) for algorithm in args.algorithms]
    # Sized to the panel before anything is written: a panel too small for the
    # promotion test is refused rather than saving a policy that never passes.
    try:
        demo_policy = demo_forecast_policy(args.series, args.windows, args.horizon)
    except ValueError as error:
        raise CLIError("FORECAST_DEMO_TOO_SMALL", str(error), field="windows") from None
    prepared = prepare_forecast_demo(args.workspace, args.series, args.periods)
    snapshot = prepared["database_snapshot" if args.source == "database" else "csv_snapshot"]
    manifest, _ = SnapshotStore(args.workspace / "snapshots").load(snapshot)
    contracts = args.workspace / "contracts"
    results = []
    for algorithm, run_id in zip(args.algorithms, run_ids, strict=True):
        demo_model = forecast_model(manifest.spec, algorithm, args.horizon, args.windows)
        forecast_result = run_forecast(
            args.workspace,
            demo_model,
            demo_policy,
            snapshot,
            run_id,
            BacktestPlan(audit_steps=args.horizon),
        )
        # Saved only once the journal accepted it: a rejected retry with other
        # settings never replaces the contract a recorded run was made from.
        _save_contract(contracts / f"{demo_policy.policy_id}.policy.json", demo_policy)
        _save_contract(contracts / f"{run_id}.model.json", demo_model)
        results.append(forecast_result.model_dump(mode="json"))
    print(json.dumps(results, indent=2))


def _demo_run_id(prefix: str, algorithm: str) -> str:
    """The ``forecast-demo`` run id ``PREFIX-ALGORITHM``, checked as a run id.

    Raises:
        CLIError: the id is not a run id (lower-case letters, digits, ``.``,
            ``_`` and ``-``, starting with a letter), so it could not name a
            file inside ``WORKSPACE/contracts`` either (field ``run-prefix``).
    """
    run_id = f"{prefix}-{algorithm}"
    try:
        return RunIdentity(run_id=run_id, snapshot_id="unchecked").run_id
    except ValidationError:
        raise CLIError(
            "INVALID_INPUT",
            f"--run-prefix {prefix!r} gives the run id {run_id!r}; a run id is lower-case "
            "letters, digits, '.', '_' and '-', starts with a letter and has at most 128 "
            "characters",
            field="run-prefix",
        ) from None


def _status(workspace: Path, run_id: str) -> dict[str, object]:
    """The journal status of ``run_id``, plus its kind and forecaster once it succeeded.

    Raises:
        RunNotFoundError: no run ``run_id`` is recorded (``RUN_NOT_FOUND``).
    """
    journal = RunJournal(workspace / "control.sqlite")
    status = journal.status(run_id)
    if status["state"] == "succeeded":
        recorded = json.loads(journal.completed(run_id))
        if isinstance(recorded, dict):
            status["kind"] = recorded.get("kind", "run")
            if recorded.get("algorithm_id"):
                status["algorithm_id"] = recorded["algorithm_id"]
    return status


def _dispatch(args: argparse.Namespace) -> None:
    """Run the command in ``args`` and print the selected result format on stdout."""
    if args.command == "workflow":
        execute_workflow(args)
    elif args.command == "report":
        import sqlite3

        from .brief import audit_brief

        try:
            text = audit_brief(args.workspace, args.candidate, args.previous)
        except (OSError, sqlite3.Error):
            raise CLIError(
                "IO_ERROR", "Check the report files and audit workspace access."
            ) from None
        except (ValueError, RecursionError, OverflowError):
            raise CLIError(
                "INVALID_INPUT",
                "Check report identities, seals and compatibility. Review each result separately.",
            ) from None
        print(text, end="")
    elif args.command in INTAKE_COMMANDS:
        execute_intake(args)
    elif args.command in ("freeze-plan", "evaluate", "inspect", "recover-assessment"):
        from .assessment import audit_command

        print(json.dumps(audit_command(args), indent=2))
    elif args.command in AUTOMATION_COMMANDS:
        execute(args)
    elif args.command in ("prepare-public", "public-demo"):
        _public(args)
    elif args.command in ("forecast-demo", "forecast-run"):
        _forecast(args)
    elif args.command == "cluster-demo":
        from .models import public_model
        from .public_data import prepare_profiles
        from .tabular_runner import run_tabular

        prepared = prepare_profiles(args.workspace, args.source_workspace, args.source_snapshot)
        snapshot = prepared["csv_snapshot" if args.source == "csv" else "database_snapshot"]
        spec = SnapshotStore(args.workspace / "snapshots").load(snapshot)[0].spec
        print(
            run_tabular(
                args.workspace, public_model(spec, args.algorithm), snapshot, args.run_id
            ).model_dump_json(indent=2)
        )
    elif args.command == "tabular-run":
        from .tabular_runner import run_tabular

        model = load_model_contract(args.model)
        policy = load_policy_contract(args.policy) if args.policy else None
        print(
            run_tabular(args.workspace, model, args.snapshot, args.run_id, policy).model_dump_json(
                indent=2
            )
        )
    elif args.command == "prepare-electricity":
        from .electricity import prepare_electricity

        print(json.dumps(prepare_electricity(args.workspace, args.archive, args.series), indent=2))
    elif args.command == "status":
        print(json.dumps(_status(args.workspace, args.run_id)))
    elif args.command == "prepare-demo":
        print(json.dumps(prepare_demo(args.workspace, args.rows, args.seed)))
    elif args.command == "demo":
        prepared = prepare_demo(args.workspace, args.rows, args.seed)
        snapshot_id = prepared["database_snapshot" if args.source == "database" else "csv_snapshot"]
        manifest, _ = SnapshotStore(args.workspace / "snapshots").load(snapshot_id)
        result = run_experiment(
            args.workspace,
            demo_model(manifest.spec, args.algorithm),
            demo_policy(),
            snapshot_id,
            args.run_id,
        )
        print(result.model_dump_json(indent=2))
    else:  # run
        print(
            run_experiment(
                args.workspace,
                load_model_contract(args.model),
                load_policy_contract(args.policy),
                args.snapshot,
                args.run_id,
            ).model_dump_json(indent=2)
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ml-delivery`` with ``argv`` (default: the process arguments); returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        _dispatch(args)
    except Exception as error:  # every failure is reported as one envelope
        if args.verbose and not isinstance(error, CLIError):
            traceback.print_exc(file=sys.stderr)
        envelope, code = envelope_for(error)
        emit(envelope)
        return int(code)
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
