"""Training transforms must learn from eligible observations only."""

import traceback
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from ml_contracts import (
    AlgorithmSpec,
    ColumnSpec,
    DatasetSpec,
    FeatureSchema,
    FeatureSpec,
    SplitSpec,
)
from ml_contracts.base import Task
from ml_delivery.models import public_model
from ml_framework import algorithm_catalog, validation
from ml_framework.algorithms import make_classifier
from ml_framework.model_registry import AlgorithmRegistration, make_model, register_algorithm
from ml_framework.preprocessing import make_preprocessor
from ml_framework.tabular import (
    ClusterTraining,
    RegressionTraining,
    fit_clustering,
    fit_regression,
    make_clusterer,
    make_regressor,
)
from ml_framework.training import BinaryTraining, fit_binary
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

SCHEMA = FeatureSchema(
    schema_id="panel",
    entity_key="account",
    event_time="time",
    features=(
        FeatureSpec(name="amount", dtype="float", missing="keep"),
        FeatureSpec(name="segment", dtype="string", missing="keep"),
        FeatureSpec(name="holiday", dtype="integer", availability="known_future"),
    ),
)
START = pd.Timestamp("2025-01-01", tz="UTC")


def dataset(*, labeled: bool = True) -> DatasetSpec:
    return DatasetSpec.from_feature_schema(
        SCHEMA,
        dataset_id="panel",
        split=SplitSpec(strategy="temporal", label_horizon=3),
        columns=(ColumnSpec(name="outcome", dtype="integer", availability="after_outcome"),)
        if labeled
        else (),
        target="outcome" if labeled else None,
    )


def change_availability(spec: DatasetSpec, value: str) -> DatasetSpec:
    columns = tuple(
        c.model_copy(update={"availability": value}) if c.name == "segment" else c
        for c in spec.columns
    )
    return spec.model_copy(update={"columns": columns})


@pytest.mark.parametrize("embedded", [True, False])
def test_recheck_copied_contracts_before_creating_transformers(embedded: bool) -> None:
    spec = dataset() if embedded else dataset().without_feature_schema()
    invalid = [
        change_availability(spec, "after_outcome"),
        spec.model_copy(update={"target": "amount"}),
        change_availability(spec, "private_marker"),
    ]
    if embedded:
        invalid.append(change_availability(spec, "known_future"))
        features = (
            *SCHEMA.features[:2],
            SCHEMA.features[2].model_copy(update={"availability": "after_outcome"}),
        )
        invalid.append(
            spec.model_copy(
                update={"feature_schema": SCHEMA.model_copy(update={"features": features})}
            )
        )
    for copied in invalid:
        with pytest.raises(ValueError, match="Invalid training dataset") as err:
            make_preprocessor(copied)
        assert "private_marker" not in "".join(traceback.format_exception(err.value))
    fitted = make_preprocessor(spec).fit(panel())
    assert list(fitted.transformers_[0][2]) == ["amount", "holiday"]


@pytest.mark.parametrize(
    ("task", "builder"),
    [
        ("classification", make_model),
        ("classification", make_classifier),
        ("regression", make_regressor),
        ("clustering", make_clusterer),
    ],
)
def test_factory_never_receives_rejected_inputs(
    task: Task, builder: Callable[[AlgorithmSpec, DatasetSpec], object]
) -> None:
    calls: list[DatasetSpec | None] = []

    def factory(spec: AlgorithmSpec, data: DatasetSpec | None) -> DummyClassifier:
        calls.append(data)
        return DummyClassifier()

    name = "test-training-guard"
    with pytest.deprecated_call():
        register_algorithm(AlgorithmRegistration(algorithm_id=name, task=task, factory=factory))
    try:
        algorithm = AlgorithmSpec(
            algorithm_id=name,
            implementation_version=algorithm_catalog.library_version(name),
            task=task,
            capabilities=("cluster",)
            if task == "clustering"
            else ("predict", "predict_proba")
            if builder is make_classifier
            else ("predict",),
        )
        spec = dataset(labeled=task != "clustering")
        for invalid in [
            change_availability(spec, "after_outcome"),
            spec.model_copy(update={"target": "amount"}),
        ]:
            with pytest.raises(ValueError, match="Invalid training dataset"):
                builder(algorithm, invalid)
            assert calls == []
        valid = builder(algorithm, spec)
        assert calls == [spec]
        assert isinstance(valid, DummyClassifier)
        valid.fit([[0], [1]], [0, 1])
        if builder is make_model:
            make_model(algorithm, None)
            assert calls == [spec, None]
    finally:
        algorithm_catalog.unregister(name)


def panel() -> pd.DataFrame:
    """Shuffle the panel so positions, accounts and times are not interchangeable."""
    frame = pd.DataFrame(
        [
            (
                f"a{n:02}",
                START + pd.Timedelta(days=t),
                None if (t + n) % 7 == 0 else float(10 * t + n),
                "AB"[n % 2],
                int(t % 7 == 0),
                (n + t) % 2,
            )
            for n in range(12)
            for t in range(24)
        ],
        columns=["account", "time", "amount", "segment", "holiday", "outcome"],
    )
    return frame.sample(frac=1, random_state=224).reset_index(drop=True)


def perturb(frame: pd.DataFrame, mask: pd.Series, *, labels: bool = False) -> pd.DataFrame:
    altered = frame.copy()
    if labels:
        altered.loc[mask, "outcome"] = 1 - frame.loc[mask, "outcome"]
    else:
        altered.loc[mask, "amount"] = np.where(frame.loc[mask, "amount"].isna(), 1e6, np.nan)
        altered.loc[mask, "segment"] = "sentinel"
    return altered


def check_learned(model: object, expected: pd.DataFrame) -> None:
    """Compute medians, population moments and encoded rows outside the pipeline."""
    assert isinstance(model, Pipeline)
    pre = model.named_steps["features"]
    numeric = pre.named_transformers_["numeric"].named_steps
    encoder = pre.named_transformers_["categorical"].named_steps["encode"]
    values = expected[["amount", "holiday"]].to_numpy(dtype=float)
    medians = np.nanmedian(values, axis=0)
    filled = np.where(np.isnan(values), medians, values)
    scale = numeric["scale"]
    np.testing.assert_allclose(numeric["impute"].statistics_, medians)
    assert scale.n_samples_seen_ == len(expected)
    np.testing.assert_allclose(scale.mean_, filled.mean(axis=0))
    np.testing.assert_allclose(scale.var_, filled.var(axis=0))
    divisor = filled.std(axis=0)
    divisor[divisor == 0] = 1
    np.testing.assert_allclose(scale.scale_, divisor)
    levels = sorted(set(expected.segment))
    assert encoder.categories_[0].tolist() == levels
    # Include an unseen category and a missing amount in a fixed probe.
    probe = pd.DataFrame({"amount": [np.nan], "holiday": [1], "segment": ["novel"]})
    rows = pd.concat([expected[["amount", "holiday", "segment"]], probe], ignore_index=True)
    raw = np.vstack([filled, [medians[0], 1]])
    want = np.column_stack(
        [(raw - filled.mean(axis=0)) / divisor, *(rows.segment.eq(level) for level in levels)]
    )
    actual = pre.transform(rows)
    np.testing.assert_allclose(
        actual.toarray() if hasattr(actual, "toarray") else actual, want, atol=1e-12
    )


def fit_fold(frame: pd.DataFrame, split: validation.Split, spec: DatasetSpec) -> Pipeline:
    """Fit and score a fresh catalog pipeline on one set of row positions."""
    contract = public_model(spec, "logistic-regression")
    result = cross_validate(
        make_classifier(contract.algorithm, spec),
        frame[list(spec.features)],
        frame.outcome,
        cv=[split],
        return_estimator=True,
        error_score="raise",
    )
    assert len(result["estimator"]) == 1
    return result["estimator"][0]


@pytest.mark.parametrize("grouped", [False, True])
def test_temporal_fold_transforms(grouped: bool) -> None:
    frame = panel()
    spec = dataset()
    period = (frame.time - START).dt.days
    folds = validation.splits(
        len(frame),
        time=frame.time.to_numpy(),
        label_horizon=3,
        n_folds=3,
        groups=frame.account.to_numpy() if grouped else None,
    )
    # Seed 42 assigns each account to one of three disjoint test blocks.
    blocks = ((0, 9, 5, 10), (7, 11, 2, 1), (6, 3, 4, 8))
    for split, start, accounts in zip(folds, (6, 12, 18), blocks, strict=True):
        train = period < start - 2
        test = period.between(start, start + 5)
        if grouped:
            held = frame.account.isin([f"a{n:02}" for n in accounts])
            train &= ~held
            test &= held
        np.testing.assert_array_equal(split.train, np.flatnonzero(train))
        np.testing.assert_array_equal(split.test, np.flatnonzero(test))
        expected = frame[train]
        for changed in (frame, perturb(frame, ~train), perturb(frame, ~train, labels=True)):
            check_learned(fit_fold(changed, split, spec), expected)
        control = frame.copy()
        control.loc[train, "amount"] += 500
        control.loc[control.index[train][0], "segment"] = "training_only"
        assert control[train].amount.median() != expected.amount.median()
        check_learned(fit_fold(control, split, spec), control[train])


@pytest.mark.parametrize("algorithm", ["logistic-regression", "ridge", "kmeans"])
def test_holdout_trainers_use_only_the_training_periods(algorithm: str) -> None:
    spec = dataset(labeled=algorithm != "kmeans")
    frame = panel()
    if spec.target is None:
        frame = frame.drop(columns=["outcome"])
    contract = public_model(spec, algorithm)
    period = (frame.time - START).dt.days
    train = period < 12
    variants = [frame, perturb(frame, ~train)]
    if spec.target:
        variants.append(perturb(frame, ~train, labels=True))
    identities = set()
    result: BinaryTraining | RegressionTraining | ClusterTraining
    for variant in variants:
        if algorithm == "logistic-regression":
            result = fit_binary(variant, contract)
        elif algorithm == "ridge":
            result = fit_regression(variant, contract)
        else:
            result = fit_clustering(variant, contract)
        split = result.split
        identities.add(split.digest)
        for actual, mask in [
            (split.train, train),
            (split.validation, period.between(14, 16)),
            (split.test, period >= 19),
        ]:
            assert sorted(zip(actual.account, actual.time, strict=True)) == sorted(
                zip(frame[mask].account, frame[mask].time, strict=True)
            )
        check_learned(result.model, frame[train])
    assert len(identities) == 1


def test_refitting_grouped_time_holdout_after_permuting_test_labels() -> None:
    frame = panel()
    period = (frame.time - START).dt.days
    held = frame.account.isin(["a00", "a06", "a07"])
    train = ~held & (period < 16)
    test = held & (period >= 18)
    assert train.sum() == 144 and test.sum() == 18
    changed = frame.copy()
    changed.loc[test, "outcome"] = np.random.default_rng(0).permutation(frame.loc[test, "outcome"])
    assert not changed.outcome.equals(frame.outcome)
    spec = dataset()
    # Recompute the split each time so reuse cannot hide a change in membership.
    for variant in (frame, changed, perturb(changed, ~train)):
        (fold,) = validation.splits(
            len(variant),
            y=variant.outcome.to_numpy(),
            groups=variant.account.to_numpy(),
            time=variant.time.to_numpy(),
            label_horizon=3,
            test_size=6,
            random_state=42,
        )
        np.testing.assert_array_equal(fold.train, np.flatnonzero(train))
        np.testing.assert_array_equal(fold.test, np.flatnonzero(test))
        check_learned(fit_fold(variant, fold, spec), frame[train])
