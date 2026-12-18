"""One feature schema for training and serving: DatasetSpec and FeatureSchema (P2-5).

``FeatureSchema`` is the one contract for what a model reads: each feature's
name, dtype, categories, missing-input policy and when it is known
(``availability``). A ``DatasetSpec`` either embeds one (``feature_schema``),
which is then the source of truth its feature columns must match, or derives
one from its columns with :meth:`DatasetSpec.to_feature_schema`. These tests
pin the conversions both ways and the digests of every committed contract.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import (
    ColumnSpec,
    DatasetSpec,
    FeatureSchema,
    FeatureSpec,
    ModelContract,
    SplitSpec,
    column_spec_for,
    feature_spec_for,
    load_contract,
    normalise_category,
)
from ml_contracts.features import FeatureAvailability, FeatureDtype, MissingPolicy
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]

#: The digest of every committed dataset contract as main computes it, before this
#: change. Adding ``DatasetSpec.feature_schema`` and ``FeatureSpec.availability``
#: must not change any of them.
COMMITTED_DATASET_DIGESTS = {
    "examples/contracts/electricity-dataset.json": (
        "e74895c7d6a0260816c08209848aa0ce4c5ed88781c3b0ba8dc0b1b7233f3495"
    ),
    "models/synthetic-renewal/dataset.json": (
        "66713320f4b17e41c1bf3bcd6d1a23a3b13b4db146602920835f5abe93e944a6"
    ),
}

#: The digest of every committed model contract as main computes it, before this change.
#: The bank, bike and synthetic-renewal contracts were rewritten by the one
#: estimator builder (Phase 2 P2-1) to state their published parameters; their
#: digests changed then, as the CHANGELOG lists, and are pinned at the new values.
COMMITTED_MODEL_DIGESTS = {
    "examples/contracts/electricity-model.json": (
        "ef80feb1830335512667a973cd3eea9064410e5fe329ea8737a6553a8481a7ae"
    ),
    "models/bank/logistic-regression.json": (
        "a18c18147b185b9dafa764d91ddca4acfe6372d6271617453f9fb24744d1f2aa"
    ),
    "models/bank/random-forest.json": (
        "87a46cadeecd6431179608b9834031c874b2d7f4d599e864c057b67643757ac9"
    ),
    "models/bike/random-forest-regressor.json": (
        "46221ab98f90dac541d6edb6a5491e5a4941078fa499726fe568656dfabf0a32"
    ),
    "models/bike/ridge.json": "6792f3f7aefebda405a344b4ef5aa6bb7acc0d7803b752c3c2faaa0242d3b994",
    "models/electricity/autoets-168h.json": (
        "e7b2af3f3c2fe7162a6391a3c41a3d068708d2edd75260e7e2b377bbe792586b"
    ),
    "models/electricity/autoets-24h.json": (
        "ab30ed4f9e77ec5d5aed44f3c1f15a4abb0e623955318684b26f8eaf3dd379f2"
    ),
    "models/electricity/mlforecast-random-forest-168h.json": (
        "041994617cb5751207c2c6b5dbce52826c1138ffffa133284c535090aa4ab110"
    ),
    "models/electricity/mlforecast-random-forest-24h.json": (
        "780f8c047a37734c804349d60059323e23742b05fc15d25174f92b0240726b8a"
    ),
    "models/profiles/kmeans.json": (
        "c5ed7a6f7a2e70e9e4f40a217875e35edfb259e2b8666b51d3885ed53c39911e"
    ),
    "models/profiles/minibatch-kmeans.json": (
        "2927e8cd71fca76043150ded44521193cd8d4dbceba71107fbbd0d6bd1633f8c"
    ),
    "models/synthetic-renewal/logistic-regression.json": (
        "374518a6daaa0f316b72a6aa0d61f2047f11cd9360e9c4de94a4d2783bddab82"
    ),
    "models/synthetic-renewal/random-forest.json": (
        "c0d17847ab74115932dfe28c0b8bf6febd40b7a5da7602e7f1e72259a7e377d9"
    ),
}

#: A feature schema's digest before ``FeatureSpec.availability`` existed.
LEGACY_SCHEMA_DIGEST = "bab73d1d6ba12e64ef3d6014b65addb973358592e3a74d35a7706eb2caed0fb8"

SPLIT = SplitSpec(strategy="random")


def use(schema: FeatureSchema) -> None:
    """Coerce a value through every categorical spec, so each builds its private cache."""
    for spec in schema.features:
        if spec.dtype == "categorical":
            spec.coerce(spec.allowed_values[0])


def legacy_schema() -> FeatureSchema:
    """A feature schema written before ``availability`` was added."""
    return FeatureSchema(
        schema_id="account-scoring.v1",
        entity_key="account_id",
        event_time="as_of",
        features=(
            FeatureSpec(
                name="industry",
                dtype="categorical",
                allowed_values=("software", "other"),
                aliases={"SaaS": "software"},
                unknown_value="other",
            ),
            FeatureSpec(
                name="employees", dtype="integer", unit="employees", missing="fill", fill_value=250
            ),
            FeatureSpec(name="fit", dtype="float", missing="keep"),
        ),
    )


def renewal_dataset(**overrides: Any) -> DatasetSpec:
    """A small account dataset whose feature columns match :func:`legacy_schema`."""
    values: dict[str, Any] = {
        "dataset_id": "renewal",
        "columns": (
            ColumnSpec(name="account_id", dtype="string"),
            ColumnSpec(name="as_of", dtype="datetime"),
            ColumnSpec(name="industry", dtype="string"),
            ColumnSpec(name="employees", dtype="integer", nullable=True),
            ColumnSpec(name="fit", dtype="float", nullable=True),
            ColumnSpec(name="renewed", dtype="boolean", availability="after_outcome"),
        ),
        "features": ("industry", "employees", "fit"),
        "target": "renewed",
        "primary_key": ("account_id", "as_of"),
        "entity_columns": ("account_id",),
        "time_column": "as_of",
        "split": SPLIT,
    }
    values.update(overrides)
    return DatasetSpec(**values)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_NAMES = st.from_regex(r"f_[a-z][a-z0-9_]{0,8}", fullmatch=True)
_CATEGORY = st.from_regex(r"[a-z][a-z0-9]{0,6}", fullmatch=True)
_FINITE = st.floats(allow_nan=False, allow_infinity=False, width=64)
_INT = st.integers(min_value=-(2**53), max_value=2**53)
_DTYPES: tuple[FeatureDtype, ...] = (
    "float",
    "integer",
    "boolean",
    "categorical",
    "string",
    "datetime",
)
_AVAILABILITY: tuple[FeatureAvailability, ...] = ("at_origin", "known_future")
_MISSING: tuple[MissingPolicy, ...] = ("reject", "fill", "keep")


@st.composite
def feature_specs(draw: st.DrawFn, name: str) -> FeatureSpec:
    """Any valid :class:`FeatureSpec` named ``name``."""
    dtype = draw(st.sampled_from(_DTYPES))
    availability = draw(st.sampled_from(_AVAILABILITY))
    unit = draw(st.none() | st.sampled_from(("usd", "ratio", "employees")))
    allowed: tuple[str, ...] = ()
    unknown: str | None = None
    if dtype == "categorical":
        values = draw(st.lists(_CATEGORY, min_size=1, max_size=5, unique_by=normalise_category))
        allowed = tuple(values)
        unknown = draw(st.none() | st.sampled_from(allowed))
    missing = draw(st.sampled_from(_MISSING))
    fill: bool | int | float | str | None = None
    if missing == "fill":
        fills: dict[FeatureDtype, st.SearchStrategy[bool | int | float | str]] = {
            "float": _FINITE,
            "integer": _INT,
            "boolean": st.booleans(),
            "categorical": st.sampled_from(allowed or ("x",)),
            "string": st.text(min_size=0, max_size=8),
            "datetime": st.just("2026-01-01T00:00:00+00:00"),
        }
        fill = draw(fills[dtype])
    return FeatureSpec(
        name=name,
        dtype=dtype,
        allowed_values=allowed,
        unknown_value=unknown,
        unit=unit,
        missing=missing,
        fill_value=fill,
        availability=availability,
    )


@st.composite
def feature_schemas(draw: st.DrawFn) -> FeatureSchema:
    """Any valid :class:`FeatureSchema` keyed by ``account_id`` at ``as_of``."""
    names = draw(st.lists(_NAMES, min_size=1, max_size=6, unique=True))
    return FeatureSchema(
        schema_id=draw(st.from_regex(r"[a-z][a-z0-9_.-]{0,12}", fullmatch=True)),
        entity_key="account_id",
        event_time="as_of",
        features=tuple(draw(feature_specs(name)) for name in names),
        extra_columns=draw(st.sampled_from(("reject", "ignore"))),
    )


@st.composite
def column_specs(draw: st.DrawFn, name: str) -> ColumnSpec:
    """Any :class:`ColumnSpec` named ``name`` that a feature may have."""
    return ColumnSpec(
        name=name,
        dtype=draw(st.sampled_from(("integer", "float", "string", "boolean", "datetime"))),
        nullable=draw(st.booleans()),
        availability=draw(st.sampled_from(("at_origin", "known_future"))),
    )


@st.composite
def datasets(draw: st.DrawFn) -> DatasetSpec:
    """Any :class:`DatasetSpec` with no embedded schema, features in any column order."""
    names = draw(st.lists(_NAMES, min_size=1, max_size=6, unique=True))
    feature_columns = [draw(column_specs(name)) for name in names]
    others = [
        ColumnSpec(name="account_id", dtype=draw(st.sampled_from(("string", "integer")))),
        ColumnSpec(name="as_of", dtype="datetime"),
        ColumnSpec(name="label", dtype="float", availability="after_outcome"),
    ]
    columns = draw(st.permutations(feature_columns + others))
    return DatasetSpec(
        dataset_id="drawn",
        columns=tuple(columns),
        features=tuple(draw(st.permutations(names))),
        target="label",
        primary_key=("account_id", "as_of"),
        entity_columns=("account_id",),
        time_column="as_of",
        split=SplitSpec(strategy="temporal"),
    )


# ---------------------------------------------------------------------------
# Committed contracts keep their digests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(COMMITTED_DATASET_DIGESTS))
def test_committed_dataset_contracts_keep_their_digests(path: str) -> None:
    """A dataset written before this change loads with the same digest."""
    dataset = load_contract("dataset", (ROOT / path).read_text())
    assert isinstance(dataset, DatasetSpec)
    assert dataset.feature_schema is None
    assert dataset.digest() == COMMITTED_DATASET_DIGESTS[path]
    assert "feature_schema" not in dataset.model_dump()


@pytest.mark.parametrize("path", sorted(COMMITTED_MODEL_DIGESTS))
def test_committed_model_contracts_keep_their_digests(path: str) -> None:
    """A model contract written before this change loads with the same digest."""
    model = load_contract("model", (ROOT / path).read_text())
    assert isinstance(model, ModelContract)
    assert model.digest() == COMMITTED_MODEL_DIGESTS[path]
    # Every committed dataset derives a feature schema without loss.
    derived = model.dataset.to_feature_schema(
        event_time=model.dataset.time_column or "as_of", extra_columns="ignore"
    )
    assert [column_spec_for(spec) for spec in derived.features] == [
        column
        for name in model.dataset.features
        for column in model.dataset.columns
        if column.name == name
    ]


def test_every_committed_contract_is_pinned() -> None:
    """A new committed dataset or model contract must be added to the digest pins."""
    committed: set[str] = set()
    for path in [*ROOT.glob("models/*/*.json"), *ROOT.glob("examples/contracts/*.json")]:
        data = json.loads(path.read_text())
        nested = data.get("dataset")
        if "columns" in data or (isinstance(nested, dict) and "columns" in nested):
            committed.add(str(path.relative_to(ROOT)))
    assert committed == set(COMMITTED_DATASET_DIGESTS) | set(COMMITTED_MODEL_DIGESTS)


def test_a_feature_spec_at_the_default_availability_keeps_its_digest() -> None:
    """``availability`` is left out of dumps at its default, so old digests hold."""
    schema = legacy_schema()
    assert schema.digest() == LEGACY_SCHEMA_DIGEST
    assert all("availability" not in spec for spec in schema.model_dump()["features"])
    future = schema.features[0].model_copy(update={"availability": "known_future"})
    assert FeatureSpec.model_validate(future.model_dump()).availability == "known_future"
    assert future.model_dump()["availability"] == "known_future"


def test_a_feature_cannot_be_known_only_after_the_outcome() -> None:
    """A model input is known at the origin or in the future, never after the outcome."""
    with pytest.raises(ValidationError):
        FeatureSpec.model_validate(
            {"name": "renewed", "dtype": "boolean", "availability": "after_outcome"}
        )


# ---------------------------------------------------------------------------
# FeatureSchema -> DatasetSpec -> FeatureSchema
# ---------------------------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(feature_schemas())
def test_a_schema_survives_a_dataset_round_trip(schema: FeatureSchema) -> None:
    """``from_feature_schema`` then ``to_feature_schema`` gives the same schema back.

    The schema is used first, so its specs hold their category caches while
    the dataset's revalidated copies do not; the objects must still be equal.
    """
    use(schema)
    dataset = DatasetSpec.from_feature_schema(
        schema,
        dataset_id="drawn",
        split=SplitSpec(strategy="temporal"),
        columns=(ColumnSpec(name="label", dtype="float", availability="after_outcome"),),
        target="label",
    )
    assert dataset.feature_schema == schema
    assert dataset.to_feature_schema() == schema
    assert dataset.to_feature_schema().digest() == schema.digest()
    assert dataset.features == tuple(spec.name for spec in schema.features)
    assert dataset.time_column == "as_of"
    assert dataset.primary_key == ("account_id", "as_of")
    # The dataset's feature columns are the schema's projection.
    columns = {column.name: column for column in dataset.columns}
    assert [columns[spec.name] for spec in schema.features] == [
        column_spec_for(spec) for spec in schema.features
    ]
    # The embedded schema survives JSON, and the digest covers it.
    reloaded = load_contract("dataset", dataset.model_dump_json())
    assert reloaded == dataset
    assert reloaded.digest() == dataset.digest()
    assert dataset.digest() != dataset.without_feature_schema().digest()


def test_a_model_contract_carries_an_embedded_schema() -> None:
    """A model contract whose dataset embeds a schema reloads it; detaching restores the pin."""
    path = "examples/contracts/electricity-model.json"
    data = json.loads((ROOT / path).read_text())
    model = ModelContract.model_validate_json(json.dumps(data))
    schema = model.dataset.to_feature_schema(extra_columns="ignore")
    data["dataset"] = json.loads(model.dataset.with_feature_schema(schema).model_dump_json())
    enriched = ModelContract.model_validate_json(json.dumps(data))
    assert enriched.dataset.feature_schema == schema
    assert enriched.dataset.to_feature_schema() == schema
    assert enriched.digest() != COMMITTED_MODEL_DIGESTS[path]
    data["dataset"] = json.loads(enriched.dataset.without_feature_schema().model_dump_json())
    assert (
        ModelContract.model_validate_json(json.dumps(data)).digest()
        == (COMMITTED_MODEL_DIGESTS[path])
    )


# ---------------------------------------------------------------------------
# DatasetSpec -> FeatureSchema -> DatasetSpec
# ---------------------------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(datasets())
def test_a_dataset_survives_a_schema_round_trip(dataset: DatasetSpec) -> None:
    """Deriving a schema and attaching it keeps every column; detaching restores the spec."""
    derived = dataset.to_feature_schema()
    use(derived)
    assert derived.entity_key == "account_id"
    assert derived.event_time == "as_of"
    assert derived.schema_id == dataset.dataset_id
    assert tuple(spec.name for spec in derived.features) == dataset.features
    attached = dataset.with_feature_schema(derived)
    assert attached.columns == dataset.columns
    assert attached.features == dataset.features
    assert attached.to_feature_schema() == derived
    assert attached.without_feature_schema() == dataset
    assert attached.without_feature_schema().digest() == dataset.digest()
    assert attached.feature_specs() == dataset.feature_specs() == derived.features


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_a_feature_column_survives_a_spec_round_trip(data: st.DataObject) -> None:
    """``feature_spec_for`` then ``column_spec_for`` gives the same column back."""
    column = data.draw(column_specs("f_x"))
    assert column_spec_for(feature_spec_for(column)) == column


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_a_plain_feature_spec_survives_a_column_round_trip(data: st.DataObject) -> None:
    """A spec with nothing a column cannot hold round-trips through ``ColumnSpec``.

    A column has no categories, unit or fill value, so only a spec without
    them comes back unchanged; the others need the embedded schema.
    """
    spec = data.draw(feature_specs("f_x"))
    plain = spec.dtype != "categorical" and spec.unit is None and spec.missing != "fill"
    assert (feature_spec_for(column_spec_for(spec)) == spec) is plain


def test_the_projection_maps_each_setting() -> None:
    """Categoricals are string columns; any missing policy but reject is nullable."""
    category = FeatureSpec(
        name="industry", dtype="categorical", allowed_values=("a",), availability="known_future"
    )
    assert column_spec_for(category) == ColumnSpec(
        name="industry", dtype="string", availability="known_future"
    )
    filled = FeatureSpec(name="n", dtype="integer", missing="fill", fill_value=1)
    assert column_spec_for(filled).nullable is True
    assert column_spec_for(FeatureSpec(name="n", dtype="integer", missing="keep")).nullable
    assert not column_spec_for(FeatureSpec(name="n", dtype="integer")).nullable
    assert feature_spec_for(ColumnSpec(name="n", dtype="float", nullable=True)).missing == "keep"
    with pytest.raises(ValueError, match="after the outcome"):
        feature_spec_for(ColumnSpec(name="y", dtype="float", availability="after_outcome"))


# ---------------------------------------------------------------------------
# The embedded schema is the source of truth
# ---------------------------------------------------------------------------


def test_an_embedded_schema_enriches_matching_columns() -> None:
    """Categories, units and fill values attach to the columns that carry them."""
    dataset = renewal_dataset()
    attached = dataset.with_feature_schema(legacy_schema())
    assert attached.to_feature_schema() == legacy_schema()
    assert attached.feature_specs() == legacy_schema().features
    assert attached.columns == dataset.columns


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"features": ("industry", "employees")}, "features"),
        ({"features": ("employees", "industry", "fit")}, "features"),
        (
            {
                "columns": (
                    ColumnSpec(name="account_id", dtype="string"),
                    ColumnSpec(name="as_of", dtype="datetime"),
                    ColumnSpec(name="industry", dtype="integer"),
                    ColumnSpec(name="employees", dtype="integer", nullable=True),
                    ColumnSpec(name="fit", dtype="float", nullable=True),
                    ColumnSpec(name="renewed", dtype="boolean", availability="after_outcome"),
                )
            },
            "industry",
        ),
        (
            {
                "columns": (
                    ColumnSpec(name="account_id", dtype="string"),
                    ColumnSpec(name="as_of", dtype="datetime"),
                    ColumnSpec(name="industry", dtype="string"),
                    ColumnSpec(name="employees", dtype="integer"),
                    ColumnSpec(name="fit", dtype="float", nullable=True),
                    ColumnSpec(name="renewed", dtype="boolean", availability="after_outcome"),
                )
            },
            "employees",
        ),
        (
            {
                "columns": (
                    ColumnSpec(name="account_id", dtype="string"),
                    ColumnSpec(name="as_of", dtype="datetime"),
                    ColumnSpec(name="industry", dtype="string", availability="known_future"),
                    ColumnSpec(name="employees", dtype="integer", nullable=True),
                    ColumnSpec(name="fit", dtype="float", nullable=True),
                    ColumnSpec(name="renewed", dtype="boolean", availability="after_outcome"),
                )
            },
            "industry",
        ),
    ],
)
def test_columns_that_disagree_with_the_embedded_schema_are_refused(
    change: dict[str, Any], message: str
) -> None:
    """A feature column must be exactly the embedded schema's projection."""
    with pytest.raises(ValidationError, match=message):
        renewal_dataset(feature_schema=legacy_schema(), **change)


def test_the_entity_key_must_be_a_non_null_id_column() -> None:
    """The schema's entity key is a declared, non-nullable string or integer column."""
    other_key = legacy_schema().model_copy(update={"entity_key": "contact_id"})
    with pytest.raises(ValidationError, match="entity_key"):
        renewal_dataset(feature_schema=FeatureSchema.model_validate(other_key.model_dump()))
    float_key = renewal_dataset(
        columns=(
            ColumnSpec(name="account_id", dtype="float"),
            *renewal_dataset().columns[1:],
        )
    )
    with pytest.raises(ValidationError, match="entity_key"):
        float_key.with_feature_schema(legacy_schema())


def test_a_declared_event_time_must_be_a_datetime_column() -> None:
    """An event time the dataset declares must be a datetime column."""
    dataset = renewal_dataset(
        columns=(
            *renewal_dataset().columns,
            ColumnSpec(name="snapshot", dtype="string"),
        )
    )
    moved = FeatureSchema.model_validate({**legacy_schema().model_dump(), "event_time": "snapshot"})
    with pytest.raises(ValidationError, match="event_time"):
        dataset.with_feature_schema(moved)


def test_an_event_time_the_rows_do_not_carry_is_allowed() -> None:
    """A dataset with no timestamps can name an event time that serving supplies."""
    bank = load_contract("model", (ROOT / "models/bank/random-forest.json").read_text())
    assert isinstance(bank, ModelContract)
    derived = bank.dataset.to_feature_schema(event_time="as_of", extra_columns="ignore")
    attached = bank.dataset.with_feature_schema(derived)
    assert attached.to_feature_schema() == derived
    assert derived.entity_key == "source_row"


def test_deriving_needs_an_unambiguous_entity_and_an_event_time() -> None:
    """With no single entity column or no time column, the caller must name them."""
    bank = load_contract("model", (ROOT / "models/bank/random-forest.json").read_text())
    assert isinstance(bank, ModelContract)
    with pytest.raises(ValueError, match="event_time"):
        bank.dataset.to_feature_schema()
    two_keys = renewal_dataset(entity_columns=(), primary_key=("account_id", "industry"))
    with pytest.raises(ValueError, match="entity_key"):
        two_keys.to_feature_schema()
    assert two_keys.to_feature_schema(entity_key="account_id").entity_key == "account_id"


def test_an_embedded_schema_is_not_overridden_by_arguments() -> None:
    """Arguments that disagree with the embedded schema are an error, not a silent swap."""
    attached = renewal_dataset(feature_schema=legacy_schema())
    assert attached.to_feature_schema(entity_key="account_id") == legacy_schema()
    with pytest.raises(ValueError, match="embedded"):
        attached.to_feature_schema(event_time="other_time")
    with pytest.raises(ValueError, match="embedded"):
        attached.to_feature_schema(schema_id="other")
    with pytest.raises(ValueError, match="embedded"):
        attached.to_feature_schema(extra_columns="ignore")


def test_from_feature_schema_declares_keys_and_refuses_clashes() -> None:
    """Missing key columns are declared; a column that is also a feature is refused."""
    schema = legacy_schema()
    dataset = DatasetSpec.from_feature_schema(schema, dataset_id="renewal", split=SPLIT)
    assert [column.name for column in dataset.columns] == [
        "account_id",
        "as_of",
        "industry",
        "employees",
        "fit",
    ]
    assert dataset.target is None
    keyed = DatasetSpec.from_feature_schema(
        schema,
        dataset_id="renewal",
        split=SplitSpec(strategy="entity"),
        columns=(ColumnSpec(name="account_id", dtype="integer"),),
        primary_key=("account_id",),
        entity_columns=("account_id",),
        time_column=None,
    )
    assert keyed.columns[0] == ColumnSpec(name="account_id", dtype="integer")
    assert keyed.time_column is None
    # No time column: the event time is neither declared nor in the key.
    assert "as_of" not in {column.name for column in keyed.columns}
    timeless = DatasetSpec.from_feature_schema(
        schema, dataset_id="renewal", split=SPLIT, time_column=None
    )
    assert timeless.primary_key == ("account_id",)
    assert [column.name for column in timeless.columns] == [
        "account_id",
        "industry",
        "employees",
        "fit",
    ]
    assert timeless.to_feature_schema() == schema
    # A declared event-time column is kept even without a time column.
    declared = DatasetSpec.from_feature_schema(
        schema,
        dataset_id="renewal",
        split=SPLIT,
        columns=(ColumnSpec(name="as_of", dtype="datetime"),),
        time_column=None,
    )
    assert declared.primary_key == ("account_id",)
    assert declared.columns[0] == ColumnSpec(name="as_of", dtype="datetime")
    with pytest.raises(ValueError, match="feature"):
        DatasetSpec.from_feature_schema(
            schema,
            dataset_id="renewal",
            split=SPLIT,
            columns=(ColumnSpec(name="fit", dtype="float"),),
        )


def test_a_time_column_other_than_the_event_time_is_refused() -> None:
    """``from_feature_schema`` keys a timed dataset on the schema's event time, only.

    PR #213, thread 4608434110: a custom ``time_column`` was still declared
    and keyed as ``event_time``. The event time is the row's time in serving,
    so a dataset built from the schema splits on that same column; a dataset
    whose time column differs is built directly and attached with
    :meth:`DatasetSpec.with_feature_schema`.
    """
    schema = legacy_schema()
    with pytest.raises(ValueError, match="time_column must be the schema's event_time"):
        DatasetSpec.from_feature_schema(
            schema, dataset_id="renewal", split=SPLIT, time_column="snapshot_at"
        )
    with pytest.raises(ValueError, match="time_column must be the schema's event_time"):
        DatasetSpec.from_feature_schema(
            schema,
            dataset_id="renewal",
            split=SPLIT,
            columns=(ColumnSpec(name="snapshot_at", dtype="datetime"),),
            time_column="snapshot_at",
        )
    named = DatasetSpec.from_feature_schema(
        schema, dataset_id="renewal", split=SPLIT, time_column="as_of"
    )
    assert named == DatasetSpec.from_feature_schema(schema, dataset_id="renewal", split=SPLIT)
    assert named.to_feature_schema() == schema


# ---------------------------------------------------------------------------
# Equality ignores private caches
# ---------------------------------------------------------------------------


def test_a_used_spec_equals_a_fresh_one_and_hashes_alike() -> None:
    """Building a spec's category cache changes neither its equality nor its hash."""
    used, fresh = legacy_schema().features[0], legacy_schema().features[0]
    assert used.coerce("SaaS") == "software"
    assert used == fresh and fresh == used
    assert hash(used) == hash(fresh)
    assert used != fresh.model_copy(update={"unit": "sector"})
    assert {used, fresh} == {fresh}
    # Equal specs that differ only in alias order are equal and hash alike.
    one = FeatureSpec(
        name="x", dtype="categorical", allowed_values=("a", "b"), aliases={"p": "a", "q": "b"}
    )
    two = FeatureSpec(
        name="x", dtype="categorical", allowed_values=("a", "b"), aliases={"q": "b", "p": "a"}
    )
    assert one == two and hash(one) == hash(two)


def test_a_used_schema_equals_its_dataset_round_trip() -> None:
    """A schema used for validation still equals the copy a dataset embeds and returns."""
    schema = legacy_schema()
    schema.validate_rows(
        [{"account_id": "a", "industry": "SaaS", "employees": 3, "fit": 0.5}],
        as_of=datetime(2026, 11, 1, tzinfo=UTC),
    )
    dataset = DatasetSpec.from_feature_schema(schema, dataset_id="renewal", split=SPLIT)
    assert dataset.to_feature_schema() == schema
    assert hash(dataset.to_feature_schema()) == hash(schema) == hash(legacy_schema())
    again = DatasetSpec.from_feature_schema(legacy_schema(), dataset_id="renewal", split=SPLIT)
    dataset.to_feature_schema().validate_rows(
        [{"account_id": "b", "industry": "other", "employees": 1, "fit": None}],
        as_of=datetime(2026, 11, 1, tzinfo=UTC),
    )
    assert dataset == again and hash(dataset) == hash(again)
    assert dataset != dataset.without_feature_schema()
