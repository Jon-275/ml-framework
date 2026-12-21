"""Training-only numeric/categorical preprocessing shared across tabular tasks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from ml_contracts import DatasetSpec, FeatureSpec
from pydantic import ValidationError

if TYPE_CHECKING:
    import pandas as pd
    from sklearn.compose import ColumnTransformer


def _feature_value(spec: FeatureSpec, value: object) -> object:
    """``value`` after ``spec``'s missing policy and category mapping, as serving applies them.

    A missing value is filled (``"fill"``), passed on as missing (``"keep"``)
    or refused (``"reject"``); a present categorical becomes its declared
    spelling. Other present values are already typed by
    :func:`ml_framework.data.normalize` and pass unchanged.

    Raises:
        ValueError: a required value is missing, or a category is undeclared
            and the feature has no ``unknown_value``. The message names the
            feature, never the value.
    """
    import pandas as pd

    # ``FeatureSpec.is_missing`` is serving's rule: None, NaN of any width
    # (numpy float16/32/64 scalars included) and blank text for any dtype but
    # ``string``. pandas adds its own markers, which serving never receives.
    if value is pd.NA or value is pd.NaT or spec.is_missing(value):
        if spec.missing == "reject":
            raise ValueError(f"{spec.name}: a value is required")
        if spec.missing == "fill":
            return spec.coerce(spec.fill_value)
        return None
    if spec.dtype == "categorical":
        try:
            return spec.coerce(value)
        except ValueError:
            raise ValueError(f"{spec.name}: a value is not a declared category") from None
    return value


def apply_feature_rules(frame: pd.DataFrame, specs: tuple[FeatureSpec, ...]) -> pd.DataFrame:
    """``frame`` with each spec's missing policy and category mapping applied.

    This is the value half of :meth:`ml_contracts.FeatureSchema.validate_rows`
    for a training frame, so a model learns the fill values and category
    spellings it is later served. Numeric columns stay ``float64`` (a kept gap
    is NaN, for the model's own imputer); text columns are ``object`` with
    ``None`` for a kept gap.

    Raises:
        ValueError: see :func:`_feature_value`.
    """
    import pandas as pd

    result = frame.copy()
    for spec in specs:
        values = [_feature_value(spec, value) for value in frame[spec.name]]
        if spec.dtype in ("integer", "float"):
            result[spec.name] = pd.Series(values, index=frame.index, dtype="float64")
        else:
            result[spec.name] = pd.Series(values, index=frame.index, dtype="object")
    return result


@lru_cache(maxsize=64)
def _specs_from_json(specs_json: str) -> tuple[FeatureSpec, ...]:
    """The specs a :func:`_rules` step carries, parsed once per distinct JSON text."""
    return tuple(
        FeatureSpec.model_validate_json(json.dumps(item)) for item in json.loads(specs_json)
    )


def _apply_feature_rules_json(frame: pd.DataFrame, specs_json: str) -> pd.DataFrame:
    """:func:`apply_feature_rules` with the specs given as their JSON array."""
    return apply_feature_rules(frame, _specs_from_json(specs_json))


def _rules(specs: tuple[FeatureSpec, ...]) -> list[tuple[str, Any]]:
    """The pipeline step that applies ``specs``' value rules, as a one-item list.

    The step carries the specs as JSON text, not objects: a spec's aliases
    are a read-only mapping, which neither pickles nor deep-copies, and a
    fitted pipeline is both cloned and stored.
    """
    from sklearn.preprocessing import FunctionTransformer

    specs_json = json.dumps([spec.model_dump(mode="json") for spec in specs], sort_keys=True)
    return [
        (
            "schema",
            FunctionTransformer(
                _apply_feature_rules_json,
                kw_args={"specs_json": specs_json},
                validate=False,
                feature_names_out="one-to-one",
            ),
        )
    ]


def validated_training_dataset(dataset: DatasetSpec) -> DatasetSpec:
    """Recheck copied contracts before building a transformer or tabular plug-in.

    A model_copy update can bypass validation, including agreement between the
    embedded feature schema and its projected availability declarations.
    """
    try:
        return DatasetSpec.model_validate(dataset)
    except ValidationError:
        raise ValueError(
            "Invalid training dataset. Check feature availability, target separation "
            "and schema agreement."
        ) from None


def make_preprocessor(dataset: DatasetSpec) -> ColumnTransformer:
    """Scale numeric features and one-hot encode text features, for training.

    Feature types come from :meth:`DatasetSpec.feature_specs`, the same
    :class:`~ml_contracts.FeatureSpec` objects serving validates with: the
    embedded feature schema, or the one derived from the columns.
    ``categorical`` and ``string`` features are one-hot encoded.

    With an embedded schema, each branch starts with a ``schema`` step
    (:func:`apply_feature_rules`): the declared fill values and category
    spellings replace the training median and the raw spelling, so training
    sees the values serving gives the model. Without one the transforms are
    unchanged.

    Raises:
        ValueError: the dataset is invalid or a feature is neither numeric nor text.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    dataset = validated_training_dataset(dataset)
    specs = dataset.feature_specs()
    embedded = dataset.feature_schema is not None
    numeric = tuple(spec for spec in specs if spec.dtype in ("integer", "float"))
    categorical = tuple(spec for spec in specs if spec.dtype in ("categorical", "string"))
    if len(numeric) + len(categorical) != len(dataset.features):
        raise ValueError("tabular preprocessing currently supports numeric and string features")
    transforms = []
    if numeric:
        transforms.append(
            (
                "numeric",
                Pipeline(
                    [
                        *(_rules(numeric) if embedded else []),
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                [spec.name for spec in numeric],
            )
        )
    if categorical:
        transforms.append(
            (
                "categorical",
                Pipeline(
                    [
                        *(_rules(categorical) if embedded else []),
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant", fill_value="__missing__", missing_values=None
                            ),
                        ),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                    ]
                ),
                [spec.name for spec in categorical],
            )
        )
    return ColumnTransformer(transforms, remainder="drop", sparse_threshold=1.0)


def _ordered(frame: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Allow only the declared features and restore the order used at fit."""
    if frame.empty or not frame.columns.is_unique or set(frame.columns) != set(features):
        raise ValueError("FEATURE_MISMATCH: provide every declared feature exactly once")
    return frame[list(features)]


def _state_digest(pipeline: ColumnTransformer, schema: str) -> str:
    """Bind the fitted statistics, learned categories and column layout to the recipe."""
    from ml_contracts import canonical_digest

    state: dict[str, Any] = {
        "schema": schema,
        "inputs": pipeline.feature_names_in_.tolist(),
        "outputs": pipeline.get_feature_names_out().tolist(),
        "sparse": bool(pipeline.sparse_output_),
    }
    branches = pipeline.named_transformers_
    if "numeric" in branches:
        numeric = branches["numeric"]
        state.update(
            medians=numeric["impute"].statistics_.tolist(),
            means=numeric["scale"].mean_.tolist(),
            scales=numeric["scale"].scale_.tolist(),
        )
    if "categorical" in branches:
        encoder = branches["categorical"]["encode"]
        state.update(
            categories=[items.tolist() for items in encoder.categories_],
            unknown=encoder.handle_unknown,
        )
    return canonical_digest(state)


@dataclass(frozen=True)
class FittedTransform:
    """The training-only transformer and its reproducible feature provenance."""

    pipeline: ColumnTransformer
    features: tuple[str, ...]
    schema: str
    digest: str

    def _inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Reject changed learned values or a different input schema."""
        if (
            self.digest != _state_digest(self.pipeline, self.schema)
            or tuple(self.pipeline.feature_names_in_) != self.features
        ):
            raise ValueError("FEATURE_MISMATCH: learned state changed")
        return _ordered(frame, self.features)

    def transform(self, frame: pd.DataFrame) -> Any:
        """Apply the saved fold pipeline without refitting or extending its categories."""
        from .threads import single_threaded

        with single_threaded():
            return self.pipeline.transform(self._inputs(frame))

    def unknown_counts(self, frame: pd.DataFrame) -> dict[str, int]:
        """Count ignored categorical levels after the same schema rules and imputation."""
        import numpy as np

        inputs = self._inputs(frame)
        counts = {}
        for name, branch, columns in self.pipeline.transformers_:
            if name == "categorical":
                encoded = branch[:-1].transform(inputs[columns])
                levels = branch["encode"].categories_
                for i, (column, known) in enumerate(zip(columns, levels, strict=True)):
                    counts[column] = int((~np.isin(encoded[:, i], known)).sum())
        return counts


def fit_fold(train: pd.DataFrame, dataset: DatasetSpec) -> FittedTransform:
    """Learn a new transformation from the authorized fold's projected features only."""
    from .training_steps import fit_features

    dataset = validated_training_dataset(dataset)
    features = dataset.features
    pipeline = make_preprocessor(dataset)
    fit_features(_ordered(train, features), pipeline.fit)
    schema = dataset.digest()
    return FittedTransform(pipeline, features, schema, _state_digest(pipeline, schema))
