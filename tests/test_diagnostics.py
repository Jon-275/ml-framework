"""Recover source positions and independently known signed Ridge terms."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from ml_contracts import (
    ColumnSpec,
    DatasetSpec,
    FeatureSchema,
    FeatureSpec,
    ModelContract,
    SplitSpec,
)
from ml_delivery.models import public_model
from ml_framework import diagnostics as d
from ml_framework.tabular import make_regressor
from sklearn.preprocessing import FunctionTransformer


def fit(
    frame: pd.DataFrame, y: list[int], spec: DatasetSpec | None = None
) -> tuple[ModelContract, Any]:
    if spec is None:
        columns = tuple(
            ColumnSpec(
                name=str(name),
                dtype="float" if pd.api.types.is_numeric_dtype(frame[name]) else "string",
            )
            for name in frame
        )
        spec = DatasetSpec(
            dataset_id="terms",
            columns=(
                ColumnSpec(name="id", dtype="integer"),
                *columns,
                ColumnSpec(name="y", dtype="float", availability="after_outcome"),
            ),
            primary_key=("id",),
            features=tuple(frame.columns),
            target="y",
            split=SplitSpec(strategy="ordered"),
        )
    contract = public_model(spec, "ridge")
    model = make_regressor(contract.algorithm, spec)
    model.fit(frame, np.array(y, dtype=float))
    return contract, model


MIX = pd.DataFrame({"group": ["A", "B", "A", "B"], "x": [0.0, 0.0, 2.0, 2.0]})
Y = [8, 2, 18, 12]


@pytest.mark.parametrize(
    "x,group,terms,prediction",
    [
        (2.0, "A", (4.0, 2.0, 0.0), 16.0),
        (np.nan, "B", (0.0, 0.0, -2.0), 8.0),
        (0.0, "PRIVATE_UNKNOWN", (-4.0, 0.0, 0.0), 6.0),
    ],
)
def test_mixed(x: float, group: str, terms: tuple[float, ...], prediction: float) -> None:
    contract, model = fit(MIX, Y)
    row = pd.DataFrame({"x": [x], "group": [group]})
    copy = row.copy()
    result = d.explain(contract, model, row)
    assert isinstance(result, d.Explanation)
    assert result.intercept == pytest.approx(10.0)
    assert result.prediction == pytest.approx(prediction)
    assert [t.value for t in result.terms] == pytest.approx(terms)
    assert result.names("group") == ("x[1]", "x[2]")
    assert result.names("x") == ("x[0]",)
    assert result.total("group") == pytest.approx(terms[1] + terms[2])
    for term in result.terms:
        assert result.source(term.name) == term.source
    for fn in (result.names, result.total, result.source):
        with pytest.raises(KeyError):
            fn("unknown")
    assert "PRIVATE" not in repr(result)
    assert result == d.explain(contract, model, row)
    pd.testing.assert_frame_equal(row, copy)


def test_collision() -> None:
    frame = pd.DataFrame({"a": ["b_c", "=PRIVATE", "b_c", "=PRIVATE"], "a_b": ["c", "c", "d", "d"]})
    contract, model = fit(frame, Y)
    names = model[0].get_feature_names_out().tolist()
    assert names.count("categorical__a_b_c") == 2
    result = d.explain(contract, model, frame.iloc[:1])
    assert isinstance(result, d.Explanation)
    assert result.names("a") == ("x[0]", "x[1]")
    assert result.names("a_b") == ("x[2]", "x[3]")
    assert result.total("a") == pytest.approx(2)
    assert result.total("a_b") == pytest.approx(-10 / 3)
    assert "PRIVATE" not in repr(result)


def test_dense_and_empty_feature() -> None:
    contract, model = fit(pd.DataFrame({"x": [1.0, 3.0], "empty": [np.nan, np.nan]}), [1, 7])
    for x, pred in [(5.0, 10.0), (np.nan, 4.0)]:
        result = d.explain(contract, model, pd.DataFrame({"x": [x], "empty": [np.nan]}))
        assert isinstance(result, d.Explanation)
        assert result.prediction == pytest.approx(pred)
        assert result.intercept == pytest.approx(4.0)
        assert result.total("x") == pytest.approx(pred - 4)
        assert result.total("empty") == 0


def test_embedded_rules() -> None:
    schema = FeatureSchema(
        schema_id="groups",
        entity_key="id",
        event_time="at",
        features=(
            FeatureSpec(
                name="group", dtype="categorical", allowed_values=("A", "B"), aliases={"first": "A"}
            ),
            FeatureSpec(name="x", dtype="float", missing="fill", fill_value=2.0),
        ),
    )
    spec = DatasetSpec.from_feature_schema(
        schema,
        dataset_id="terms",
        split=SplitSpec(strategy="temporal", label_horizon=2),
        columns=(ColumnSpec(name="y", dtype="float", availability="after_outcome"),),
        target="y",
    )
    contract, model = fit(MIX, Y, spec)
    row = pd.DataFrame({"x": [np.nan], "group": ["first"]})
    result = d.explain(contract, model, row)
    assert isinstance(result, d.Explanation) and result.prediction == pytest.approx(16.0)
    assert isinstance(d.explain(contract, model, row.assign(group="PRIVATE")), d.Withheld)


def test_no_extension_or_unfitted_model() -> None:
    contract, model = fit(MIX, Y)
    row = MIX.iloc[:1]
    assert isinstance(
        d.explain(contract, make_regressor(contract.algorithm, contract.dataset), row), d.Withheld
    )
    assert isinstance(
        d.explain(public_model(contract.dataset, "linear-regression"), model, row), d.Withheld
    )
    with (
        patch.object(d, "has_factory", return_value=True),
        patch.object(d, "make_regressor", side_effect=AssertionError),
    ):
        assert d.explain(contract, model, row) == d.Withheld("unsupported_model")
    with patch.object(model, "predict", side_effect=AssertionError):
        assert d.explain(contract, object(), row) == d.Withheld("unsupported_model")
    called = []
    model[0].named_transformers_["numeric"].steps[1] = (
        "scale",
        FunctionTransformer(lambda x: called.append(x)),
    )
    assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")
    assert not called


def test_refuse_inconsistent_mapping() -> None:
    frame = MIX.assign(z=[1.0, 2.0, 3.0, 4.0])
    contract, model = fit(frame, Y)
    row = frame.iloc[:1]
    branch = model[0].named_transformers_["categorical"]
    with patch.object(branch[-1], "drop", "first"):
        assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")
    model[0].transformers_[0][2].reverse()
    assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")


def test_no_partial_terms_or_sensitive_errors(caplog: pytest.LogCaptureFixture) -> None:
    contract, model = fit(MIX, Y)
    row = MIX.iloc[:1]
    expected = d.explain(contract, model, row)
    for bad in (
        MIX.iloc[:0],
        MIX,
        row[["x"]],
        row.assign(y=0),
        row[["group", "x", "x"]],
        row.assign(x="PRIVATE"),
    ):
        assert isinstance(d.explain(contract, model, bad), d.Withheld)
    for obj, method in ((model, "predict"), (model[0], "transform")):
        with patch.object(obj, method, side_effect=RuntimeError("PRIVATE")):
            assert d.explain(contract, model, row) == d.Withheld("calculation_failed")
    with patch.object(model, "predict", return_value=np.array([42.0])):
        assert d.explain(contract, model, row) == d.Withheld("prediction_mismatch")
    for bad_coef in (np.zeros(2), np.zeros((1, 3)), np.full(3, np.inf)):
        with patch.object(model[-1], "coef_", bad_coef):
            assert isinstance(d.explain(contract, model, row), d.Withheld)
    assert "PRIVATE" not in caplog.text
    assert d.explain(contract, model, row) == expected


def test_reject_unverified_execution_settings() -> None:
    contract, model = fit(MIX, Y)
    row = MIX.iloc[:1]
    with patch.object(model[0], "n_jobs", 1):
        assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")
    with patch.object(model[0], "verbose", True):
        assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")
    with patch.object(model[-1], "alpha", 2.0):
        assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")
    row.attrs["PRIVATE"] = True
    assert d.explain(contract, model, row) == d.Withheld("invalid_row")


def test_distinct_fitted_widths_cannot_trade_a_position() -> None:
    frame = pd.DataFrame({"a": ["a", "b", "a", "b"], "b": ["x", "x", "y", "y"]})
    contract, model = fit(frame, Y)
    row = frame.iloc[:1]
    encoder = model[0].named_transformers_["categorical"][-1]
    expected = d.explain(contract, model, row)
    assert isinstance(expected, d.Explanation)
    altered = [np.array(["a", "b", "c"], dtype=object), np.array(["x"], dtype=object)]
    with patch.object(encoder, "categories_", altered):
        assert d.explain(contract, model, row) == d.Withheld("unverified_mapping")
    assert d.explain(contract, model, row) == expected


def test_unhashable_labels_are_refused() -> None:
    contract, model = fit(MIX, Y)
    row = MIX.iloc[:1].copy()
    row.columns = pd.Index([["group"], ["x"]], dtype=object)
    assert d.explain(contract, model, row) == d.Withheld("invalid_row")
