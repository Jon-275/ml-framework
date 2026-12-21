"""Private, single-row diagnostics for a trusted built-in Ridge fit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ml_contracts import ModelContract

from .algorithm_catalog import ESTIMATOR_STEP, has_factory, resolve
from .tabular import make_regressor, regression_values

_DIAGNOSTIC_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    ArithmeticError,
    RuntimeError,
    OSError,
)

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class Term:
    """One transformed position in this fit, without the training category."""

    name: str
    source: str
    value: float


@dataclass(frozen=True)
class Explanation:
    """An additive decomposition in prediction units, with no causal interpretation."""

    intercept: float
    terms: tuple[Term, ...]
    prediction: float

    def names(self, field: str) -> tuple[str, ...]:
        """Return every transformed name for a field, including inactive positions."""
        names = tuple(t.name for t in self.terms if t.source == field)
        if not names:
            raise KeyError("unknown source")
        return names

    def source(self, name: str) -> str:
        """Look up one fit-local transformed name without parsing a category label."""
        for term in self.terms:
            if term.name == name:
                return term.source
        raise KeyError("unknown position")

    def total(self, field: str) -> float:
        """Sum signed terms for a known field, never substituting zero for absence."""
        self.names(field)
        return math.fsum(t.value for t in self.terms if t.source == field)


@dataclass(frozen=True)
class Withheld:
    """A single refusal without input values or partial contributions."""

    reason: Literal[
        "unsupported_model",
        "private_scope_required",
        "invalid_row",
        "unverified_mapping",
        "calculation_failed",
        "prediction_mismatch",
    ]


def explain_verified(
    *,
    algorithm: str,
    features: tuple[str, ...],
    intercept: float,
    weights: tuple[float, ...],
    reference: tuple[float, ...],
    observed: tuple[float, ...],
    prediction: float,
    tolerance: float,
    private_scope: bool = False,
) -> Explanation | Withheld:
    """Reconcile one verified Ridge prediction on the identity scale.

    The caller supplies authorized transformed values from the restored model.
    The private result uses the prediction at the training mean as its intercept.
    """
    if private_scope is not True:
        return Withheld("private_scope_required")
    if algorithm != "ridge":
        return Withheld("unsupported_model")
    if not features or len(set(features)) != len(features):
        return Withheld("unverified_mapping")
    try:
        if not 0 < tolerance <= 1e-8 or not all(
            math.isfinite(v) for v in (intercept, prediction, *weights, *reference, *observed)
        ):
            return Withheld("invalid_row")
        base = intercept + math.fsum(w * m for w, m in zip(weights, reference, strict=True))
        terms = tuple(
            Term(name, name, w * (x - m))
            for name, w, m, x in zip(features, weights, reference, observed, strict=True)
        )
        total = math.fsum((base, *(term.value for term in terms)))
        if not math.isfinite(total) or abs(total - prediction) > tolerance:
            return Withheld("prediction_mismatch")
        return Explanation(base, terms, prediction)
    except (TypeError, ValueError, ArithmeticError):
        return Withheld("calculation_failed")


def _positions(features: Any, expected: Any) -> list[str]:
    """Check each fitted branch against the canonical builder before calling it."""
    from sklearn.pipeline import Pipeline

    if type(features) is not type(expected):
        raise ValueError
    controls = features.get_params(deep=False)
    defaults = expected.get_params(deep=False)
    # Inspect the fitted branches below, not the unfitted constructor templates.
    del controls["transformers"], defaults["transformers"]
    if controls != defaults:
        raise ValueError
    positions: list[str] = []
    for actual, planned in zip(features.transformers_, expected.transformers, strict=True):
        name, branch, columns = actual
        label, template, fields = planned
        if (
            name != label
            or type(branch) is not Pipeline
            or branch.memory is not None
            or branch.verbose
            or columns != fields
            or list(branch.feature_names_in_) != fields
        ):
            raise ValueError
        for (key, step), (wanted, reference) in zip(branch.steps, template.steps, strict=True):
            if (
                key != wanted
                or type(step) is not type(reference)
                or step.get_params(deep=False) != reference.get_params(deep=False)
            ):
                raise ValueError
        start = len(positions)
        if name == "numeric":
            positions.extend(fields)
        else:
            encoder = branch.named_steps["encode"]
            if encoder.drop_idx_ is not None:
                raise ValueError
            # The fitted block widths determine actual offsets. Checking only the
            # total would let one source silently take a position from another.
            for field, levels, width in zip(
                fields, encoder.categories_, encoder._n_features_outs, strict=True
            ):
                if not len(levels) or len(levels) != width:
                    raise ValueError
                positions.extend([field] * len(levels))
        if features.output_indices_[name] != slice(start, len(positions)):
            raise ValueError
    return positions


def _layout(model: Any, contract: ModelContract) -> list[str]:
    """Verify fitted input order, estimator parameters and output width."""
    import numpy as np
    from sklearn.linear_model import Ridge

    template: Any = make_regressor(contract.algorithm, contract.dataset)
    features, ridge = model[0], model[1]
    if (
        type(ridge) is not Ridge
        or ridge.get_params() != template[1].get_params()
        or tuple(features.feature_names_in_) != contract.dataset.features
    ):
        raise ValueError
    positions = _positions(features, template[0])
    if (
        ridge.n_features_in_ != len(positions)
        or ridge.coef_.shape != (len(positions),)
        or not np.isfinite(ridge.coef_).all()
        or np.ndim(ridge.intercept_) != 0
        or not math.isfinite(ridge.intercept_)
    ):
        raise ValueError
    return positions


def explain(contract: ModelContract, model: Any, row: pd.DataFrame) -> Explanation | Withheld:
    """Check a trusted fit and one normalized, feature-only row.

    The caller verifies the original contract and model provenance. This check
    cannot authenticate code. Keep individual terms private. A refusal does
    not invalidate or replace any existing prediction.
    """
    import numpy as np
    import pandas as pd
    from scipy.sparse import issparse
    from sklearn.pipeline import Pipeline

    try:
        contract = ModelContract.model_validate(contract)
        algorithm = contract.algorithm
        if (
            algorithm.task != "regression"
            or resolve(algorithm.algorithm_id, algorithm.task)[0].id != "ridge"
            or has_factory("ridge", "regression")
            or contract.lifecycle == "paused"
            or type(model) is not Pipeline
            or [key for key, _ in model.steps] != ["features", ESTIMATOR_STEP]
        ):
            return Withheld("unsupported_model")
    except (ValueError, KeyError, TypeError, AttributeError):
        return Withheld("unsupported_model")
    fields = contract.dataset.features
    if (
        type(row) is not pd.DataFrame
        or len(row) != 1
        or row.attrs
        or type(row.columns) is not pd.Index
        or not all(type(label) is str for label in row.columns)
        or not row.columns.is_unique
        or set(row.columns) != set(fields)
    ):
        return Withheld("invalid_row")
    try:
        sources = _layout(model, contract)
    except _DIAGNOSTIC_ERRORS:
        return Withheld("unverified_mapping")
    try:
        inputs = row[list(fields)]
        matrix = model[0].transform(inputs)
        if matrix.shape != (1, len(sources)):
            return Withheld("unverified_mapping")
        values = matrix.toarray()[0] if issparse(matrix) else np.asarray(matrix)[0]
        terms = tuple(
            Term(f"x[{i}]", field, float(value) * float(weight))
            for i, (field, value, weight) in enumerate(
                zip(sources, values, model[1].coef_, strict=True)
            )
        )
        intercept = float(model[1].intercept_)
        prediction = float(regression_values(model, inputs)[0])
        total = math.fsum([intercept, *(t.value for t in terms)])
        if not math.isclose(total, prediction, rel_tol=1e-10, abs_tol=1e-10):
            return Withheld("prediction_mismatch")
        return Explanation(intercept, terms, prediction)
    except _DIAGNOSTIC_ERRORS:
        return Withheld("calculation_failed")


@dataclass(frozen=True)
class TailRate:
    """Observed fraction outside a declared absolute tolerance, without a verdict."""

    threshold: float
    rows: int
    above: int
    rate: float | None
    reason: Literal["empty_panel"] | None


def tail_rate(residuals: tuple[float, ...], threshold: float) -> TailRate:
    """Count strict exceedances in the supplied residuals' original units."""
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("require a finite, nonnegative absolute tolerance")
    n = len(residuals)
    if not n:
        return TailRate(threshold, 0, 0, None, "empty_panel")
    above = 0
    for error in residuals:
        if isinstance(error, bool) or not math.isfinite(error):
            raise ValueError("require finite residuals")
        above += int(abs(error) > threshold)
    return TailRate(threshold, n, above, above / n, None)
