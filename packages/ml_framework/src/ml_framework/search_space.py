"""Parameter domains and deterministic search renderers, independent of registration."""

from __future__ import annotations

import importlib
import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

#: A value a categorical hyperparameter can take (what Optuna accepts, minus None).
ChoiceValue = str | int | float | bool


class ParamSuggester(Protocol):
    """The part of ``optuna.Trial`` that :meth:`SearchSpace.suggest` uses."""

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int:
        """An integer in ``[low, high]``."""
        ...

    def suggest_float(
        self, name: str, low: float, high: float, *, step: float | None = None, log: bool = False
    ) -> float:
        """A float in ``[low, high]``."""
        ...

    def suggest_categorical(self, name: str, choices: Sequence[ChoiceValue]) -> object:
        """One of ``choices``."""
        ...


def _check_range(name: str, low: float, high: float, default: float, log: bool) -> None:
    """Refuse an empty range, a default outside it, or a log scale that reaches 0."""
    if not low < high:
        raise ValueError(f"{name}: low {low} must be below high {high}")
    if not low <= default <= high:
        raise ValueError(f"{name}: default {default} is outside [{low}, {high}]")
    if log and low <= 0:
        raise ValueError(f"{name}: a log scale needs low > 0, not {low}")


@dataclass(frozen=True)
class IntParam:
    """An integer hyperparameter searched in ``[low, high]`` (both inclusive).

    Attributes:
        name: The estimator's constructor argument.
        low: The smallest value searched.
        high: The largest value searched.
        default: Where a search starts (FLAML's ``init_value``, AutoML's baseline).
        log: Search on a log scale.
    """

    name: str
    low: int
    high: int
    default: int
    log: bool = False

    def __post_init__(self) -> None:
        """Validate the range."""
        _check_range(self.name, self.low, self.high, self.default, self.log)


@dataclass(frozen=True)
class FloatParam:
    """A real hyperparameter searched in ``[low, high]``.

    Attributes:
        name: The estimator's constructor argument.
        low: The smallest value searched.
        high: The largest value searched.
        default: Where a search starts.
        log: Search on a log scale.
    """

    name: str
    low: float
    high: float
    default: float
    log: bool = False

    def __post_init__(self) -> None:
        """Validate the range."""
        _check_range(self.name, self.low, self.high, self.default, self.log)


@dataclass(frozen=True)
class ChoiceParam:
    """A categorical hyperparameter; the first option is the default.

    A single option keeps the parameter fixed: it is in every configuration
    but nothing is searched.

    Attributes:
        name: The estimator's constructor argument.
        options: The distinct values searched, default first.
    """

    name: str
    options: tuple[ChoiceValue, ...]

    def __post_init__(self) -> None:
        """Validate the options."""
        if not self.options or len({repr(o) for o in self.options}) != len(self.options):
            raise ValueError(f"{self.name}: needs one or more distinct options")

    @property
    def default(self) -> ChoiceValue:
        """Where a search starts."""
        return self.options[0]


HyperParam = IntParam | FloatParam | ChoiceParam


def _axis(param: IntParam | FloatParam, points: int) -> list[float]:
    """``points`` values from ``low`` to ``high``, evenly spaced on the parameter's scale."""
    if points < 2:
        raise ValueError(f"a grid needs at least 2 points per range, not {points}")
    if param.log:
        lo, hi = math.log(param.low), math.log(param.high)
        values = [math.exp(lo + (hi - lo) * i / (points - 1)) for i in range(points)]
    else:
        values = [param.low + (param.high - param.low) * i / (points - 1) for i in range(points)]
    # Exact endpoints, whatever the floating-point round trip did.
    values[0], values[-1] = float(param.low), float(param.high)
    return values


def _draw(param: HyperParam, rng: random.Random) -> ChoiceValue:
    """One value of ``param``, drawn uniformly on its scale."""
    if isinstance(param, ChoiceParam):
        return rng.choice(param.options)
    if param.log:
        value = math.exp(rng.uniform(math.log(param.low), math.log(param.high)))
    else:
        value = rng.uniform(param.low, param.high)
    if isinstance(param, IntParam):
        return min(param.high, max(param.low, round(value)))
    return min(param.high, max(param.low, value))


@dataclass(frozen=True)
class SearchSpace:
    """One hyperparameter search space, rendered for every tuner.

    :func:`search_space` returns the catalog's spaces with ``prefix`` set to
    :data:`PIPELINE_PREFIX`, so every name a renderer emits is a parameter of
    the deployed pipeline. A space for your own ``train_fn``
    (:meth:`from_choices`) usually has no prefix.

    Attributes:
        params: The hyperparameters, in search order.
        prefix: Put before each parameter's name in everything rendered.
    """

    params: tuple[HyperParam, ...]
    prefix: str = ""

    def __post_init__(self) -> None:
        """Refuse an empty space or a name used twice."""
        names = [p.name for p in self.params]
        if not names:
            raise ValueError("a search space needs at least one parameter")
        if len(names) != len(set(names)):
            raise ValueError(f"a search space names a parameter twice: {names}")

    @classmethod
    def from_choices(
        cls, choices: Mapping[str, Sequence[ChoiceValue]], prefix: str = ""
    ) -> SearchSpace:
        """A space of categorical parameters, one per name (a plain grid)."""
        return cls(tuple(ChoiceParam(n, tuple(v)) for n, v in choices.items()), prefix)

    def names(self) -> tuple[str, ...]:
        """The parameter names every renderer emits (prefixed)."""
        return tuple(self.prefix + p.name for p in self.params)

    def defaults(self) -> dict[str, object]:
        """The starting configuration: each parameter at its default."""
        return {self.prefix + p.name: p.default for p in self.params}

    def suggest(self, trial: ParamSuggester) -> dict[str, object]:
        """One configuration suggested by an Optuna ``trial``."""
        config: dict[str, object] = {}
        for p in self.params:
            name = self.prefix + p.name
            if isinstance(p, IntParam):
                config[name] = trial.suggest_int(name, p.low, p.high, log=p.log)
            elif isinstance(p, FloatParam):
                config[name] = trial.suggest_float(name, p.low, p.high, log=p.log)
            else:
                config[name] = trial.suggest_categorical(name, list(p.options))
        return config

    def flaml(self) -> dict[str, dict[str, Any]]:
        """The space as a FLAML learner ``search_space`` (``domain`` and ``init_value``).

        FLAML's integer domains exclude their upper bound, so ``high + 1`` is
        passed to search ``[low, high]``.
        """
        # FLAML ships no type information; its domains are opaque objects.
        tune: Any = importlib.import_module("flaml.tune")
        rendered: dict[str, dict[str, Any]] = {}
        for p in self.params:
            if isinstance(p, IntParam):
                domain = (tune.lograndint if p.log else tune.randint)(p.low, p.high + 1)
            elif isinstance(p, FloatParam):
                domain = (tune.loguniform if p.log else tune.uniform)(p.low, p.high)
            else:
                domain = tune.choice(list(p.options))
            rendered[self.prefix + p.name] = {"domain": domain, "init_value": p.default}
        return rendered

    def grid_values(self, points: int = 3) -> dict[str, list[ChoiceValue]]:
        """The values grid search tries for each parameter.

        A range gets ``points`` values from ``low`` to ``high`` (both included),
        evenly spaced on its scale; integers are rounded and deduplicated. A
        categorical parameter gets every option.
        """
        grid: dict[str, list[ChoiceValue]] = {}
        for p in self.params:
            name = self.prefix + p.name
            if isinstance(p, ChoiceParam):
                grid[name] = list(p.options)
            elif isinstance(p, IntParam):
                grid[name] = list(dict.fromkeys(round(v) for v in _axis(p, points)))
            else:
                grid[name] = list(_axis(p, points))
        return grid

    def grid(self, points: int = 3) -> list[dict[str, object]]:
        """Every combination of :meth:`grid_values`: the configurations grid search runs."""
        values = self.grid_values(points)
        keys = list(values)
        return [
            dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values.values())
        ]

    def random(self, n_trials: int = 20, seed: int | None = None) -> list[dict[str, object]]:
        """Up to ``n_trials`` distinct configurations drawn within the bounds (seeded)."""
        rng = random.Random(seed)
        seen: set[tuple[tuple[str, str], ...]] = set()
        configs: list[dict[str, object]] = []
        for _ in range(n_trials):
            config: dict[str, object] = {self.prefix + p.name: _draw(p, rng) for p in self.params}
            key = tuple(sorted((k, repr(v)) for k, v in config.items()))
            if key not in seen:
                seen.add(key)
                configs.append(config)
        return configs

    def describe(self) -> str:
        """The parameters as Markdown, for the docs table."""
        parts = []
        for p in self.params:
            if isinstance(p, ChoiceParam):
                parts.append(f"`{p.name}` one of {', '.join(map(repr, p.options))}")
            else:
                scale = ", log" if p.log else ""
                parts.append(f"`{p.name}` {p.low}..{p.high}{scale}")
        return "; ".join(parts)


@dataclass(frozen=True)
class NotTuned:
    """The declaration that no tuner searches an algorithm for a task.

    Attributes:
        reason: Why nothing is searched (shown in the docs and in errors).
    """

    reason: str

    def __post_init__(self) -> None:
        """Refuse a declaration without a reason."""
        if not self.reason.strip():
            raise ValueError("a NotTuned declaration needs a reason")


class NotTunedError(ValueError):
    """Raised when a search space is asked for an algorithm that is not tuned."""


#: What an entry declares for each task: the hyperparameters searched, or why none are.
Tuning = tuple[HyperParam, ...] | NotTuned
