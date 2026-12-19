"""Prove local recovery across process exits with disposable synthetic data."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from ml_adapters import SnapshotManifest, SnapshotStore
from ml_adapters.control import RunJournal
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import SplitSpec
from ml_delivery.models import public_model

WRITER = Path(__file__).parent / "fixtures" / "snapshot_writer.py"
BIN = Path(sys.executable).parent


def invoke(root: Path, script: Path, *args: str, code: int = 0) -> bytes:
    """Run a child without parent credentials or unfiltered error output."""
    process = subprocess.run(
        [sys.executable, "-BI", str(script), *args],
        cwd=root,
        env={
            "HOME": str(root),
            "TMPDIR": str(root),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
    )
    if process.returncode != code or process.stderr:
        pytest.fail(f"unexpected child status or diagnostics (exit {process.returncode})")
    return process.stdout


def verify_pair(root: Path) -> tuple[SnapshotManifest, bytes, bytes]:
    """Verify actual keys, canonical row bytes and both saved files."""
    store = SnapshotStore(root / "lab" / "snapshots")
    assert store.snapshot_ids() == ("orders",)
    directory = store.root / "orders"
    assert sorted(p.name for p in directory.iterdir()) == ["data.parquet", "manifest.json"]
    manifest, frame = store.load("orders")
    rows = [(f"{i:03}", i) for i in range(1, 21)]
    assert list(frame.itertuples(index=False, name=None)) == rows
    expected = hashlib.sha256(f"ml-logical-rows-v1\n{manifest.spec.digest()}\n".encode())
    for key, amount in rows:
        expected.update(f'["{key}",{amount}]\n'.encode())
    assert manifest.logical_digest == expected.hexdigest()
    assert manifest.schema_version == "0.2.0" and manifest.reference.row_count == 20
    assert manifest.spec.primary_key == ("id",)
    assert manifest.spec.features == ("amount",)
    assert manifest.spec.split == SplitSpec(strategy="random")
    assert manifest.reference.snapshot_id == "orders"
    assert manifest.reference.as_of.isoformat() == "2026-01-01T00:00:00+00:00"
    assert manifest.expectations is not None
    assert manifest.expectations.logical_digest is None
    declaration = manifest.expectations.declaration
    assert declaration.close_revision == "ledger-7"
    assert declaration.source_version == "source-1"
    assert declaration.preparation_revision == "import-1"
    assert declaration.units == {"id": "id", "amount": "usd-cent"}
    assert manifest.reference.preparation_revision == manifest.expectations.batch_revision
    assert manifest.expectations.controls[0].column == "amount"
    assert manifest.expectations.controls[0].expected == "210"
    payload = (directory / "data.parquet").read_bytes()
    assert manifest.reference.content_sha256 == hashlib.sha256(payload).hexdigest()
    path = directory / "manifest.json"
    assert json.loads(
        invoke(root, BIN / "ml-contracts", "validate", "snapshot-manifest", str(path))
    ) == {"valid": True, "kind": "snapshot-manifest", "digest": manifest.digest()}
    return manifest, path.read_bytes(), payload


def experiment(root: Path, manifest: SnapshotManifest) -> str:
    """Compare an actual tabular command with the single completed journal receipt."""
    workspace = root / "lab"
    model = public_model(manifest.spec, "kmeans")
    (root / "model.json").write_text(model.model_dump_json())
    cli = BIN / "ml-delivery"
    result = json.loads(
        invoke(
            root,
            cli,
            "--workspace",
            "lab",
            "tabular-run",
            "--model",
            "model.json",
            "--snapshot",
            "orders",
            "--run-id",
            "check",
        )
    )
    assert result["snapshot"] == manifest.reference.model_dump(mode="json")
    assert result["snapshot_manifest_digest"] == manifest.digest()
    assert result["model_contract_digest"] == model.digest()
    assert result["selection_status"] == "disabled"
    database = workspace / "control.sqlite"
    assert database.is_file()
    journal = RunJournal(database)
    assert journal.run_ids() == ("check",)
    receipt = journal.completed("check")
    assert json.loads(receipt) == result
    status = json.loads(invoke(root, cli, "--workspace", "lab", "status", "--run-id", "check"))
    assert status == {
        "run_id": "check",
        "kind": "tabular-run",
        "state": "succeeded",
        "attempts": 1,
        "error": None,
    }
    assert ReleaseRegistry(database).active(model.model_id) is None
    return receipt


@pytest.mark.parametrize(("fault", "exit_code"), [("batch", 71), ("before", 72), ("after", 73)])
def test_two_fresh_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, exit_code: int
) -> None:
    """Keep the earliest published pair and downstream receipt across each restart."""
    monkeypatch.setenv("PARENT_TEST_MARKER", "unavailable")
    workspace = tmp_path / "lab"
    workspace.mkdir(mode=0o700)
    signal = invoke(tmp_path, WRITER, fault, code=exit_code)
    assert signal == (b"staged=3\n" if fault == "batch" else b"")
    store = SnapshotStore(workspace / "snapshots")
    published = fault == "after"
    assert store.snapshot_ids() == (("orders",) if published else ())
    assert (store.root / "orders").exists() == published
    assert not (workspace / "control.sqlite").exists()
    # Abrupt process exit leaves private work behind, outside the visible catalog.
    abandoned = set(store.root.glob(".snapshot-*"))
    assert abandoned
    initial = verify_pair(tmp_path) if published else None
    receipt = experiment(tmp_path, initial[0]) if initial else None
    for action in ("reverse", "repeat"):
        response = invoke(tmp_path, WRITER, action)
        current = verify_pair(tmp_path)
        assert response.strip().decode() == current[0].digest()
        if initial is None:
            initial = current
        assert current == initial
        assert set(store.root.glob(".snapshot-*")) == abandoned
        assert list(store.root.glob("*/manifest.json")) == [store.root / "orders/manifest.json"]
    assert initial is not None
    assert invoke(tmp_path, WRITER, "changed", code=74) == b""
    assert verify_pair(tmp_path) == initial
    if receipt is not None:
        assert experiment(tmp_path, initial[0]) == receipt
    else:
        assert not (workspace / "control.sqlite").exists()
