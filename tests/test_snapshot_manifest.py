"""Snapshot evidence, immutable retries and the original reader's identities."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest
from jsonschema import Draft202012Validator
from ml_adapters import DuckDBSource, FileSource, SnapshotManifest, SnapshotStore
from ml_contracts import (
    ColumnSpec,
    DatasetSpec,
    DataSnapshotRef,
    FeatureSchema,
    FeatureSpec,
    SplitSpec,
    load_contract,
    schema_document,
)
from ml_contracts.cli import main
from ml_contracts.intake import ControlTotal
from ml_delivery.intake import freeze_batches
from ml_framework.reconciliation import Expectations, SourceDeclaration

SPEC = DatasetSpec(
    dataset_id="orders",
    columns=(ColumnSpec(name="id", dtype="string"), ColumnSpec(name="amount", dtype="integer")),
    primary_key=("id",),
    features=("amount",),
    split=SplitSpec(strategy="random"),
)
DECL = SourceDeclaration(
    source_version="close-1",
    preparation_revision="import-1",
    units={"id": "id", "amount": "usd-cent"},
)
OWNER = Expectations(
    dataset=SPEC,
    declaration=DECL,
    expected_rows=2,
    controls=(ControlTotal(column="amount", expected="250"),),
)
CUTOFF = datetime(2026, 1, 1, tzinfo=UTC)
KIND = "snapshot-manifest"
CSV = "id,amount\n002,200\n001,50\n"


def test_original_identities_and_missing_version() -> None:
    assert OWNER.digest() == "6ed642cfbed1e9ba51ba857c3ccb9307f5c5a69c2edbd0b4c4e1af5291607013"
    ref = DataSnapshotRef(
        snapshot_id="orders-1",
        dataset_digest=SPEC.digest(),
        content_sha256="a" * 64,
        artifact_ref="data.parquet",
        source_version="close-1",
        preparation_revision="batch-v1:" + OWNER.digest(),
        as_of=CUTOFF,
        extracted_at=datetime(2026, 1, 2, tzinfo=UTC),
        row_count=2,
    )
    assert ref.digest() == "bc1a8bf6b266f8b9775e76ada1354fa79ff26b98e130e238b95241ecf4c71e7b"
    old = SnapshotManifest(spec=SPEC, reference=ref, logical_digest="b" * 64)
    assert old.digest() == "2f2234d219d67040c8be7db9ba933569f9b3ed3149b4516cdf3dd22bf4afadae"
    assert "expectations" not in old.model_dump()
    assert "close_revision" not in DECL.model_dump()
    archived = Draft202012Validator(json.loads(schema_document(KIND, "0.1.0")))
    doc = json.loads(old.model_dump_json())
    for explicit in (True, False):
        if not explicit:
            del doc["schema_version"]
        archived.validate(doc)
        restored = load_contract(KIND, json.dumps(doc))
        assert isinstance(restored, SnapshotManifest)
        assert restored.model_dump_json() == old.model_dump_json()
        assert restored.unknown_fields == (
            "preparation_revision",
            "units",
            "controls",
            "close_revision",
        )


def approved() -> Expectations:
    return OWNER.model_copy(
        update={"declaration": DECL.model_copy(update={"close_revision": "ledger-7"})}
    )


def freeze(root: Path, owner: Expectations, size: int = 1, text: str = CSV) -> SnapshotManifest:
    path = root / "orders.csv"
    path.write_text(text)
    return freeze_batches(
        root, FileSource(path), owner.declaration, owner, "orders-1", as_of=CUTOFF, batch_size=size
    )


def saved(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in (root / "snapshots").rglob("*")
        if p.is_file()
    }


def test_trace_and_replay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    owner = approved()
    result = freeze(tmp_path, owner)
    assert result.schema_version == "0.2.0"
    assert result.unknown_fields == ()
    assert result.expectations == owner
    assert result.reference.preparation_revision == "batch-v1:" + owner.digest()
    assert result.spec.split == SPEC.split and result.spec.columns[1].availability == "at_origin"
    store = SnapshotStore(tmp_path / "snapshots")
    original = saved(tmp_path)
    assert len(original) == 2
    db = tmp_path / "source.db"
    with duckdb.connect(str(db)) as con:
        con.execute(
            "CREATE TABLE orders AS SELECT * FROM (VALUES ('001',50), ('002',200)) r(id, amount)"
        )
    for size in (2, 1):
        assert (
            freeze_batches(
                tmp_path,
                DuckDBSource(db, "orders"),
                owner.declaration,
                owner,
                "orders-1",
                as_of=CUTOFF,
                batch_size=size,
            )
            == result
        )
        manifest, frame = store.load("orders-1")
        assert manifest == result and list(frame.itertuples(index=False, name=None)) == [
            ("001", 50),
            ("002", 200),
        ]
        assert saved(tmp_path) == original
    path = store.root / "orders-1" / "manifest.json"
    Draft202012Validator(json.loads(schema_document(KIND))).validate(json.loads(path.read_bytes()))
    assert main(["validate", KIND, str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["digest"] == result.digest()


def test_no_change_of_lineage_or_version(tmp_path: Path) -> None:
    owner = approved()
    expected = freeze(tmp_path, owner)
    original = saved(tmp_path)
    store = SnapshotStore(tmp_path / "snapshots")
    for change in (
        {"close_revision": "ledger-8"},
        {"preparation_revision": "import-2"},
        {"units": {"id": "id", "amount": "eur-cent"}},
    ):
        changed = owner.declaration.model_copy(update=change)
        with pytest.raises(ValueError, match="different data or lineage"):
            freeze(tmp_path, owner.model_copy(update={"declaration": changed}))
    future = SPEC.columns[1].model_copy(update={"availability": "known_future"})
    for spec_change in (
        {"split": SplitSpec(strategy="random", seed=2)},
        {"columns": (SPEC.columns[0], future)},
    ):
        with pytest.raises(ValueError, match="different data or lineage"):
            freeze(
                tmp_path, owner.model_copy(update={"dataset": SPEC.model_copy(update=spec_change)})
            )
    with pytest.raises(ValueError, match="different data or lineage"):
        freeze(tmp_path, OWNER)
    with pytest.raises(ValueError, match="different data or lineage"):
        store.freeze(
            FileSource(tmp_path / "orders.csv"),
            SPEC,
            "orders-1",
            source_version=DECL.source_version,
            preparation_revision=expected.reference.preparation_revision,
            as_of=CUTOFF,
        )
    assert saved(tmp_path) == original
    older = tmp_path / "older"
    older.mkdir()
    old = freeze(older, OWNER)
    assert old.schema_version == "0.1.0"
    with pytest.raises(ValueError, match="different data or lineage"):
        freeze(older, owner)
    assert freeze(older, OWNER) == old


def test_check_targets_and_pinned_rows(tmp_path: Path) -> None:
    owner = approved()
    baseline = freeze(tmp_path, owner)
    pinned = owner.model_copy(update={"logical_digest": baseline.logical_digest})
    compensated = tmp_path / "balanced"
    compensated.mkdir()
    altered = freeze(compensated, owner, text="id,amount\n002,201\n001,49\n")
    assert altered.logical_digest != baseline.logical_digest
    for amount, controls in (("49", pinned), ("50", owner)):
        root = tmp_path / amount
        root.mkdir()
        with pytest.raises(ValueError, match="validation failed"):
            freeze(root, controls, text=f"id,amount\n002,201\n001,{amount}\n")
        (root / "orders.csv").write_text(CSV)
        with pytest.raises(ValueError, match="validation failed"):
            freeze_batches(
                root,
                FileSource(root / "orders.csv"),
                DECL,
                pinned,
                "orders-1",
                as_of=CUTOFF,
                batch_size=1,
            )
        assert not saved(root)
        assert freeze(root, pinned).expectations == pinned


@pytest.mark.parametrize("fault", ["flush", "before", "after"])
def test_interrupted_publication(tmp_path: Path, fault: str) -> None:
    owner = approved()
    rename = os.rename

    def interrupt(src: Path, dst: Path) -> None:
        if fault == "after":
            rename(src, dst)
        raise OSError("PRIVATE")

    error = (
        patch("os.fsync", side_effect=OSError("PRIVATE"))
        if fault == "flush"
        else patch("os.rename", interrupt)
    )
    with error, pytest.raises(ValueError) as caught:
        freeze(tmp_path, owner)
    assert "PRIVATE" not in str(caught.value) and caught.value.__context__ is None
    before = saved(tmp_path)
    assert len(before) == (2 if fault == "after" else 0)
    first = freeze(tmp_path, owner)
    original = saved(tmp_path)
    if before:
        assert before == original
    assert freeze(tmp_path, owner, 2) == first
    assert saved(tmp_path) == original and len(original) == 2


def test_untrusted_documents_fail_before_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    owner = approved()
    result = freeze(tmp_path, owner)
    store = SnapshotStore(tmp_path / "snapshots")
    path = store.root / "orders-1" / "manifest.json"
    doc = json.loads(path.read_bytes())
    ref = doc["reference"]
    exp = doc["expectations"]
    for change in (
        {"schema_version": "0.1.0"},
        {"schema_version": "0.8.0"},
        {"expectations": None},
        {"expectations": {**exp, "declaration": {**exp["declaration"], "close_revision": None}}},
        {"expectations": {**exp, "controls": [{"column": "amount", "expected": "251"}]}},
        {"reference": {**ref, "snapshot_id": "other"}},
        {"reference": {**ref, "artifact_ref": "../PRIVATE"}},
        {"reference": {**ref, "row_count": 5}},
        {"reference": {**ref, "source_version": "v2"}},
        {"reference": {**ref, "dataset_digest": "a" * 64}},
        {"PRIVATE": True},
    ):
        path.write_text(json.dumps({**doc, **change}))
        with (
            patch("ml_adapters.snapshots.sha256_file", side_effect=AssertionError),
            pytest.raises(ValueError) as error,
        ):
            store.load("orders-1")
        assert "PRIVATE" not in str(error.value)
    assert main(["validate", KIND, str(path)]) == 1
    assert "PRIVATE" not in capsys.readouterr().err
    path.write_text('{"kind":"snapshot-manifest",' + result.model_dump_json()[1:])
    with pytest.raises(ValueError):
        store.load("orders-1")


def test_must_supply_complete_matching_evidence(tmp_path: Path) -> None:
    original = freeze(tmp_path, approved())
    legacy = SnapshotManifest(
        spec=SPEC, reference=original.reference, logical_digest=original.logical_digest
    )
    archived = json.loads(legacy.model_dump_json())
    doc = json.loads(original.model_dump_json())
    assert SnapshotManifest.model_validate(legacy) == legacy
    assert SnapshotManifest.model_validate(original) == original
    schema = Draft202012Validator(json.loads(schema_document(KIND)))
    for invalid in (
        {**archived, "expectations": None},
        {**archived, "schema_version": "0.2.0"},
        {**doc, "schema_version": "0.1.0"},
        {k: v for k, v in doc.items() if k != "schema_version"},
        {**doc, "expectations": json.loads(OWNER.model_dump_json())},
    ):
        assert not schema.is_valid(invalid)
        with pytest.raises(ValueError):
            load_contract(KIND, json.dumps(invalid))
    other = approved().model_copy(update={"logical_digest": "c" * 64})
    wrong_dataset = SPEC.model_copy(update={"split": SplitSpec(strategy="random", seed=24)})
    for changed in (other, approved().model_copy(update={"dataset": wrong_dataset})):
        changed_ref = original.reference.model_copy(
            update={"preparation_revision": changed.batch_revision}
        )
        with pytest.raises(ValueError):
            SnapshotManifest(
                schema_version="0.2.0",
                spec=SPEC,
                reference=changed_ref,
                logical_digest=original.logical_digest,
                expectations=changed,
            )


def test_nested_dataset_must_match_by_digest(tmp_path: Path) -> None:
    def controls(fill: int | float) -> Expectations:
        feature = FeatureSpec(name="amount", dtype="float", missing="fill", fill_value=fill)
        schema = FeatureSchema(schema_id="fs", entity_key="id", event_time="t", features=(feature,))
        spec = DatasetSpec.from_feature_schema(
            schema, dataset_id="orders", split=SPEC.split, time_column=None
        )
        return approved().model_copy(update={"dataset": spec})

    first, second = controls(1), controls(1.0)
    assert first.dataset == second.dataset
    assert first.dataset.digest() != second.dataset.digest()
    manifest = freeze(tmp_path, first)
    doc = json.loads(manifest.model_dump_json())
    doc["expectations"] = json.loads(second.model_dump_json())
    doc["reference"]["preparation_revision"] = second.batch_revision
    payload = json.dumps(doc)
    store = SnapshotStore(tmp_path / "snapshots")
    (store.root / "orders-1" / "manifest.json").write_text(payload)
    with pytest.raises(ValueError, match="invalid snapshot manifest"):
        load_contract(KIND, payload)
    with pytest.raises(ValueError, match="invalid snapshot manifest"):
        store.load("orders-1")


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize(
    "field, value",
    [
        ("as_of", "0001-01-01T00:00:00+01:00"),
        ("as_of", "2026-01-01T00:00:00.000000999Z"),
        ("extracted_at", "9999-12-31T23:59:59-01:00"),
    ],
)
def test_unsafe_instants_rejected_before_hash(
    legacy: bool, field: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = freeze(tmp_path, OWNER if legacy else approved())
    doc = json.loads(manifest.model_dump_json())
    doc["reference"][field] = value
    store = SnapshotStore(tmp_path / "snapshots")
    path = store.root / "orders-1" / "manifest.json"
    path.write_text(json.dumps(doc))
    with (
        patch("ml_adapters.snapshots.sha256_file", side_effect=AssertionError),
        pytest.raises(ValueError),
    ):
        store.load("orders-1")
    assert main(["validate", KIND, str(path)]) == 1
    assert json.loads(capsys.readouterr().err) == {
        "valid": False,
        "error": "invalid snapshot manifest",
    }
