"""Private serial development search. One trusted directory and operator per search."""

import json
import math
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from ml_adapters.control import coordinator_lock, model_job_lock
from ml_contracts import Contract, DatasetSpec, ModelContract, canonical_digest
from ml_contracts.base import Digest, PositiveInt
from ml_contracts.development import FoldAttempt, Selection, best_parameter
from ml_contracts.workflow import Search
from ml_framework import Model, algorithm_catalog, training_steps, validation
from ml_framework.algorithms import check_implementation_version, contract_overrides
from ml_framework.data import Member, keys, normalize, table_digest
from ml_framework.history import Time
from ml_framework.promotion_evidence import score
from ml_framework.tabular import REGRESSION_PARAMETERS, Regressor, make_regressor, regression_values
from numpy.typing import NDArray
from pydantic import Field

from .runner import factory_built, runtime_digest

type Clock = Callable[[], int]
type Predictions = tuple[tuple[int, float], ...]
type State = Literal["started", "completed", "interrupted", "failed", "timed_out"]
_SECOND = 1_000_000_000


class Plan(Contract):
    """Reviewed temporal regression candidates in dispatch order, one start each."""

    candidates: Annotated[tuple[ModelContract, ...], Field(min_length=1)]
    folds: Annotated[int, Field(ge=2)]
    seconds: PositiveInt
    seed: int
    mature: tuple[Time, ...]
    as_of: Time
    outer: Digest
    source: Digest
    lock: Digest


@dataclass(frozen=True)
class _Panel:
    data: pd.DataFrame
    folds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    truth: dict[int, float]
    baseline: float
    pin: str


def _alpha(model: ModelContract) -> float:
    """Admit only the deterministic built-in solver qualified by the search protocol."""
    algorithm = model.algorithm
    if (
        model.lifecycle == "paused"
        or algorithm.task != "regression"
        or set(algorithm.capabilities) != {"predict"}
        or factory_built(model)
    ):
        raise ValueError("ineligible development model")
    entry, _ = algorithm_catalog.resolve(algorithm.algorithm_id, "regression")
    if entry.id != "ridge":
        raise ValueError("only the built-in ridge grid is supported")
    check_implementation_version(algorithm, entry.id)
    params = contract_overrides(algorithm, entry.id, "regression", REGRESSION_PARAMETERS)
    if params.get("solver") != "lsqr":
        raise ValueError("require an explicit deterministic lsqr solver")
    return float(params.get("alpha", entry.defaults["regression"]["alpha"]))


def _prepare(plan: Plan, rows: pd.DataFrame) -> _Panel:
    """Require the original key order and rebuild the purged folds from development only."""
    spec = plan.candidates[0].dataset
    if (
        not spec.target
        or not spec.time_column
        or spec.split.strategy != "temporal"
        or not spec.split.label_horizon
        or spec.primary_key != (spec.time_column,)
        or any(m.dataset != spec or m.algorithm.task != "regression" for m in plan.candidates)
        or len({_alpha(m) for m in plan.candidates}) != len(plan.candidates)
    ):
        raise ValueError("require distinct temporal regression configurations")
    if rows.attrs or type(rows.columns) is not pd.Index or rows.columns.name is not None:
        raise ValueError("remove unrelated table metadata before selection")
    # A coercion to binary64 must not let different source labels share a pin.
    if (
        not rows.columns.is_unique
        or spec.target not in rows
        or any(
            not isinstance(v, (int, float, np.integer, np.floating))
            or isinstance(v, (bool, np.bool_))
            or (isinstance(v, np.floating) and v.dtype.itemsize > 8)
            for v in rows[spec.target]
        )
    ):
        raise ValueError("supply native numeric targets")
    data = normalize(rows, spec)
    target = data[spec.target]
    if target.isna().any() or any(
        isinstance(value, (int, np.integer)) and int(value) != float(value)
        for series in (rows[spec.target], target)
        for value in series
    ):
        raise ValueError("require complete targets without integer precision loss")
    times = data[spec.time_column].tolist()
    if (
        keys(rows, spec) != keys(data, spec)
        or len(plan.mature) != len(times)
        or any(not t < label <= plan.as_of for t, label in zip(times, plan.mature, strict=True))
    ):
        raise ValueError("check development order and label times")
    folds = tuple(
        (tuple(map(int, f.train)), tuple(map(int, f.test)))
        for f in validation.splits(
            len(data),
            time=times,
            label_horizon=spec.split.label_horizon,
            n_folds=plan.folds,
            random_state=plan.seed,
        )
    )
    truth = {}
    errors = []
    for train, test in folds:
        if max(plan.mature[i] for i in train) >= times[min(test)]:
            raise ValueError("training outcome was not yet available")
        typical = median(float(data[spec.target].iloc[i]) for i in train)
        for i in test:
            if i in truth:
                raise ValueError("overlapping validation keys")
            truth[i] = float(data[spec.target].iloc[i])
            errors.append(abs(truth[i] - typical))
    baseline = math.fsum(errors) / len(errors)
    if not math.isfinite(baseline):
        raise ValueError("invalid development baseline")
    pin = canonical_digest(
        {
            "rule": "pooled-mae-median-first-v1",
            "plan": plan.digest(),
            "runtime": runtime_digest(),
            "data": table_digest(data, spec),
            "keys": [k for k in keys(data, spec)],
            "folds": [[list(train), list(test)] for train, test in folds],
        }
    )
    return _Panel(data, folds, truth, baseline, pin)


def freeze(plan: Plan, rows: pd.DataFrame) -> str:
    """Return the pin to retain independently before allocating a trial directory."""
    return _prepare(Plan.model_validate(plan), rows).pin


class Attempt(Contract):
    """One charged start. Predictions use positions in the pinned development table."""

    ordinal: int
    state: State
    predictions: Predictions = ()
    score: float | None = None


class _Ledger(Contract):
    pin: Digest
    first: int
    updated: int
    attempts: tuple[Attempt, ...]


@dataclass(frozen=True)
class Result:
    """Final development selection. No selected configuration when all starts failed."""

    pin: str
    attempts: tuple[Attempt, ...]
    ordinal: int | None
    winner: ModelContract | None
    baseline: float
    completed: int
    failed: int
    interrupted: int
    timed_out: int
    unused: int


def _clock() -> Clock:
    """Charge downtime by wall time and guard process elapsed time with a monotonic clock."""
    start = time.time_ns()
    origin = time.monotonic_ns()
    last = start

    def now() -> int:
        nonlocal last
        wall = time.time_ns()
        if wall < last:
            raise RuntimeError("clock moved backwards")
        last = wall
        return max(wall, start + time.monotonic_ns() - origin)

    return now


def _score(panel: _Panel, predictions: Predictions) -> float:
    """Validate the complete keyed result before allowing it to rank."""
    if [i for i, _ in predictions] != list(panel.truth):
        raise ValueError("validation keys differ")
    value = math.fsum(abs(panel.truth[i] - y) for i, y in predictions) / len(predictions)
    if not math.isfinite(value):
        raise ValueError("nonfinite validation loss")
    return value


def _trial(model: ModelContract, panel: _Panel, now: Clock, deadline: int) -> Predictions:
    """Train on fold-local copies and give the predictor validation features only."""
    spec = model.dataset
    predictions: list[tuple[int, float]] = []
    for train, test in panel.folds:
        if now() >= deadline:
            raise TimeoutError
        pipeline = make_regressor(model.algorithm, spec)
        rows = panel.data.iloc[list(train)].copy()
        labels = rows[spec.target].to_numpy(dtype=np.float64)

        def fit(
            features: pd.DataFrame,
            estimator: Regressor = pipeline,
            target: NDArray[np.float64] = labels,
        ) -> None:
            """Recheck time immediately before fitting."""
            if now() >= deadline:
                raise TimeoutError
            estimator.fit(features, target)

        training_steps.fit_features(training_steps.features(rows, spec), fit)
        inputs = training_steps.features(panel.data.iloc[list(test)], spec).copy()
        if now() >= deadline:
            raise TimeoutError
        values = regression_values(pipeline, inputs)
        predictions.extend((i, float(y)) for i, y in zip(test, values, strict=True))
    return tuple(predictions)


class _Record(Contract):
    ledger: _Ledger
    checksum: Digest


def _save(path: Path, ledger: _Ledger) -> None:
    """Publish the complete prefix atomically and sync its directory entry."""
    payload = _Record(ledger=ledger, checksum=ledger.digest()).model_dump_json().encode()
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
        output.close()
        os.replace(output.name, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _read(path: Path, plan: Plan, panel: _Panel) -> _Ledger:
    """Validate every saved result before recovery or returning a cached winner."""
    raw = path.read_bytes()
    try:
        record = _Record.model_validate_json(raw)
        ledger = record.ledger
        if (
            ledger.digest() != record.checksum
            or record.model_dump_json().encode() != raw
            or ledger.pin != panel.pin
            or ledger.first > ledger.updated
            or not 1 <= len(ledger.attempts) <= len(plan.candidates)
        ):
            raise ValueError
        for ordinal, a in enumerate(ledger.attempts):
            if a.ordinal != ordinal or (
                a.state == "started" and ordinal != len(ledger.attempts) - 1
            ):
                raise ValueError
            if a.state == "completed":
                if a.score != _score(panel, a.predictions):
                    raise ValueError
            elif a.score is not None or a.predictions:
                raise ValueError
    except (ValueError, ArithmeticError):
        raise ValueError("cannot resume search. Preserve the ledger and check the inputs") from None
    return ledger


def _result(plan: Plan, panel: _Panel, ledger: _Ledger) -> Result:
    """Derive the winner from persisted, verified trials with ordinal tie breaking."""
    attempts = ledger.attempts
    states = [a.state for a in attempts]
    best = min(((a.score, a.ordinal) for a in attempts if a.score is not None), default=None)
    return Result(
        panel.pin,
        attempts,
        best[1] if best else None,
        plan.candidates[best[1]] if best else None,
        panel.baseline,
        states.count("completed"),
        states.count("failed"),
        states.count("interrupted"),
        states.count("timed_out"),
        len(plan.candidates) - len(attempts),
    )


def run(
    workspace: Path, plan: Plan, rows: pd.DataFrame, pin: str, *, resume: bool = False
) -> Result:
    """Run a pinned plan once or recover it explicitly. Only trusted local inputs are supported.

    A charged start is never retried. Storage and unexpected estimator failures propagate.
    The deadline disqualifies late results but cannot preempt an in-process estimator.
    """
    plan = Plan.model_validate(plan)
    panel = _prepare(plan, rows)
    if panel.pin != pin:
        raise ValueError("development identity differs")
    path = workspace / "search.json"
    with model_job_lock(workspace), coordinator_lock(workspace):
        if path.is_symlink():
            raise ValueError("invalid ledger path")
        now = _clock()
        if resume:
            ledger = _read(path, plan, panel)
            if now() < ledger.updated:
                raise ValueError("clock precedes ledger")
        else:
            if path.exists():
                raise FileExistsError("search already exists")
            first = now()
            ledger = _Ledger(pin=pin, first=first, updated=first, attempts=())
        deadline = ledger.first + plan.seconds * _SECOND

        def commit(attempts: tuple[Attempt, ...], instant: int) -> _Ledger:
            """Persist a single transition before starting any more work."""
            changed = _Ledger(pin=pin, first=ledger.first, updated=instant, attempts=attempts)
            _save(path, changed)
            return changed

        prior = ledger.attempts
        if prior and prior[-1].state == "started":
            interrupted = Attempt(ordinal=len(prior) - 1, state="interrupted")
            ledger = commit((*prior[:-1], interrupted), now())
        for ordinal in range(len(ledger.attempts), len(plan.candidates)):
            stamp = now() if ledger.attempts else ledger.first
            if stamp >= deadline:
                if ledger.updated < deadline:
                    ledger = commit(ledger.attempts, stamp)
                break
            charged = Attempt(ordinal=ordinal, state="started")
            ledger = commit((*ledger.attempts, charged), stamp)
            try:
                predictions = _trial(plan.candidates[ordinal], panel, now, deadline)
                score = _score(panel, predictions)
                end = Attempt(
                    ordinal=ordinal, state="completed", predictions=predictions, score=score
                )
            except InterruptedError:
                end = Attempt(ordinal=ordinal, state="interrupted")
            except TimeoutError:
                end = Attempt(ordinal=ordinal, state="timed_out")
            except (ValueError, ArithmeticError):
                end = Attempt(ordinal=ordinal, state="failed")
            finished = now()
            if finished >= deadline:
                end = Attempt(ordinal=ordinal, state="timed_out")
            ledger = commit((*ledger.attempts[:-1], end), finished)
        return _result(plan, panel, _read(path, plan, panel))


class IncompleteSearch(ValueError):
    """Expose the unfinished private ledger only to the committing coordinator."""

    def __init__(self, search: Search, attempts: list[FoldAttempt]) -> None:
        """Keep private exception payloads out of stored failures."""
        super().__init__("INCOMPLETE_SEARCH")
        self.ledger = json.dumps(
            {
                "plan": search.model_dump(mode="json"),
                "attempts": [a.model_dump(mode="json") for a in attempts],
            },
            sort_keys=True,
            allow_nan=False,
        ).encode()


@dataclass(frozen=True)
class Development:
    """Only development features, clocks and outcomes may enter the search."""

    model: Model
    dataset: DatasetSpec
    train: pd.DataFrame
    labels: dict[str, int]
    members: tuple[Member, ...]
    gap_hours: int


def _blocks(data: Development, folds: int) -> list[tuple[list[int], list[int], str]]:
    """Divide whole origins into expanding folds and remove immature training rows."""
    members = data.members
    ordered = [m.key for m in members]
    if (
        ordered != keys(data.train, data.dataset)
        or set(ordered) != data.labels.keys()
        or len(set(ordered)) != len(ordered)
        or any(m.stage != "train" for m in members)
        or sorted(members, key=lambda m: (m.observed, m.key)) != list(members)
    ):
        raise ValueError("invalid development membership")
    origins = list(dict.fromkeys(m.observed for m in members))
    if len(origins) <= folds:
        raise ValueError("insufficient development origins")
    parts = np.array_split(np.arange(len(origins)), folds + 1)
    blocks = []
    for part in parts[1:]:
        first, last = origins[int(part[0])], origins[int(part[-1])]
        train = [
            i
            for i, m in enumerate(members)
            if m.observed < first and (first - m.mature) // timedelta(hours=1) >= data.gap_hours
        ]
        valid = [i for i, m in enumerate(members) if first <= m.observed <= last]
        if (
            not train
            or not valid
            or {members[i].unit for i in train}.intersection(members[i].unit for i in valid)
        ):
            raise ValueError("empty or overlapping search fold")
        identity = canonical_digest(
            {"train": [ordered[i] for i in train], "validation": [ordered[i] for i in valid]}
        )
        blocks.append((train, valid, identity))
    return blocks


def _fold_auc(data: Development, c: float, train: list[int], valid: list[int]) -> float:
    """Refit all learned state for this fold and score the withheld block only."""
    rows = data.train.iloc[train].copy()
    labels = {data.members[i].key: data.labels[data.members[i].key] for i in train}
    fitted = data.model.fit(rows, labels, data.dataset, regularization=c)
    predictions = data.model.predict(fitted, data.train.iloc[valid].copy(), data.dataset)
    if [p.key for p in predictions] != [data.members[i].key for i in valid]:
        raise ValueError("unmatched fold")
    value = score(
        "roc_auc",
        np.asarray([data.labels[p.key] for p in predictions], dtype=float),
        np.asarray([p.candidate for p in predictions], dtype=float),
    )
    if not math.isfinite(value):
        raise ValueError("undefined trial score")
    return value


def select(data: Development, search: Search) -> Selection:
    """Run the entire declared grid once. Never select a partial or late result."""
    search = Search.model_validate(search)
    name = data.model.descriptor.algorithm
    if name != "logistic-regression" or data.dataset.split.strategy != "temporal":
        raise ValueError("unsupported search")
    (axis,) = algorithm_catalog.search_space(name, "classification").params
    if (
        not isinstance(axis, algorithm_catalog.FloatParam)
        or axis.name != "C"
        or any(not axis.low <= c <= axis.high for c in search.space.C)
    ):
        raise ValueError("unsupported grid")
    now = _clock()
    start = now()
    deadline = start + search.timeout_seconds * _SECOND
    attempts: list[FoldAttempt] = []
    blocks = _blocks(data, search.folds)
    for c in search.space.C:
        for fold, (train, valid, identity) in enumerate(blocks, 1):
            began = now()
            status: Literal["completed", "failed", "timed_out"] = "completed"
            auc = None
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                try:
                    if began >= deadline:
                        raise TimeoutError
                    auc = _fold_auc(data, c, train, valid)
                except TimeoutError:
                    status = "timed_out"
                except (ValueError, ArithmeticError, RuntimeError, TypeError):
                    status = "failed"
            end = now()
            if end >= deadline:
                status = "timed_out"
                auc = None
            attempts.append(
                FoldAttempt(
                    C=c,
                    fold=fold,
                    membership=identity,
                    train=len(train),
                    validation=len(valid),
                    status=status,
                    auc=auc,
                    elapsed_ns=end - began,
                    warnings=tuple(w.category.__name__ for w in seen),
                )
            )
            if status != "completed":
                raise IncompleteSearch(search, attempts)
    winner = best_parameter(search, tuple(attempts))
    elapsed = now() - start
    if elapsed >= deadline - start:
        raise IncompleteSearch(search, attempts)
    return Selection(plan=search, attempts=tuple(attempts), winner=winner, elapsed_ns=elapsed)
