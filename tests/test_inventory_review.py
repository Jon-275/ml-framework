"""A dependency review needs its own grant and the original successful receipt."""

import shutil
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import joblib
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_adapters import SnapshotStore, control
from ml_adapters.run_inventory import (
    AttemptInventory,
    RuntimeInventory,
    capture_inventory,
    reviewed_lock,
)
from ml_contracts.sqlite import connect_sqlite
from ml_delivery import demo, review_access, run_evidence
from ml_delivery.review_access import Grant, Request, review
from ml_delivery.run_evidence import Receipt
from ml_delivery.runner import run_experiment

NOW = datetime(2026, 12, 19, tzinfo=UTC)


def test_inventory_replay(
    demo_workspace: tuple[Path, dict[str, str]], tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A cache hit must preserve the original evidence across qualified and drifted reads."""
    workspace, prepared = demo_workspace
    root = workspace.resolve()
    database = root / "control.sqlite"
    snapshot = prepared["database_snapshot"]
    manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
    args = (root, demo.demo_model(manifest.spec), demo.demo_policy(min_events=10), snapshot, "run")
    lock = "a" * 64
    with reviewed_lock(lock):
        approved = capture_inventory().digest()
        result = run_experiment(*args)
    saved = control.saved_run(database, "run")
    original = control.saved_inventory(database, "run", 1)
    assert original is not None
    pin = Receipt("run", 1, saved.binding, result.digest())
    request = Request(root, "auditor", "replay", "inventory", pin)
    grant = review_access.InventoryGrant(
        request,
        NOW + timedelta(hours=1),
        NOW + timedelta(days=1),
        attempt_inventory_digest=original.digest(),
        qualified_inventory_digest=approved,
    )
    counts = replace(request, action="inspect")
    with patch.object(review_access, "inspect_inventory", side_effect=AssertionError):
        for denied in (
            replace(grant, expires=NOW),
            replace(grant, retain_until=NOW),
            replace(grant, allowed=counts),
            replace(grant, attempt_inventory_digest="PRIVATE"),
            replace(grant, qualified_inventory_digest="PRIVATE"),
            replace(grant, allowed=replace(request, reader="other")),
            replace(grant, allowed=replace(request, action="export")),
        ):
            with pytest.raises(PermissionError):
                review_access.review_inventory(denied, request, NOW)
        with pytest.raises(PermissionError):
            review_access.review_inventory(replace(grant, allowed=counts), counts, NOW)
        with pytest.raises(PermissionError):
            review(grant, request, NOW)
        with pytest.raises(PermissionError):
            review_access.review_inventory(
                Grant(request, grant.expires, grant.retain_until), request, NOW
            )

    with (
        patch("ml_delivery.execution.capture_inventory", side_effect=AssertionError),
        patch("ml_delivery.runner.fit_binary", side_effect=AssertionError),
    ):
        assert run_experiment(*args) == result
    assert control.saved_inventory(database, "run", 1) == original
    before = database.read_bytes()
    with reviewed_lock(lock), patch.object(joblib, "load", side_effect=AssertionError):
        assert review_access.review_inventory(grant, request, NOW).status == "qualified"
        observed = dict(original.inventory.distributions)
        retired, updated = sorted(observed)[:2]
        retired_version, prior_version = observed.pop(retired), observed[updated]
        observed["fixture-added"] = "2"
        observed[updated] = "9999.1"
        drift = original.inventory.model_copy(
            update={"distributions": tuple(sorted(observed.items()))}
        )
        with patch.object(run_evidence, "capture_inventory", return_value=drift):
            report = review_access.review_inventory(grant, request, NOW)
            assert report.status == "different"
            assert report.removed == ((retired, retired_version),)
            assert report.added == (("fixture-added", "2"),)
            assert report.changed == ((updated, prior_version, "9999.1"),)
        for partial in (
            replace(grant, qualified_inventory_digest=None),
            replace(grant, qualified_inventory_digest="0" * 64),
            replace(grant, attempt_inventory_digest=None),
        ):
            assert review_access.review_inventory(partial, request, NOW).status == "unqualified"
        with patch.object(run_evidence, "runtime_digest", return_value="b" * 64):
            altered = review_access.review_inventory(grant, request, NOW)
            assert altered.status == "different" and altered.environment == ("runtime",)
    changed = review_access.review_inventory(grant, request, NOW)
    assert changed.status == "different" and changed.environment == ("lock_sha256",)
    assert database.read_bytes() == before

    for fault in (
        "legacy",
        "missing",
        "artifact",
        "raw",
        "checksum",
        "swap",
        "substitute",
        "format",
        "extra",
    ):
        copy = shutil.copytree(root, tmp_path_factory.mktemp(fault).resolve() / "copy")
        query = replace(request, root=copy)
        permit = replace(grant, allowed=query)
        path = copy / "control.sqlite"
        if fault == "artifact":
            (copy / "artifacts" / f"{result.baseline_sha256}.joblib").unlink()
        else:
            with closing(connect_sqlite(path)) as db, db:
                if fault == "legacy":
                    db.execute("DROP TABLE run_inventories")
                elif fault == "missing":
                    db.execute("DELETE FROM run_inventories")
                elif fault == "format":
                    db.execute("UPDATE run_inventories SET payload=payload || ' '")
                elif fault == "extra":
                    db.execute("CREATE TABLE tmp AS SELECT * FROM run_inventories")
                    db.execute("INSERT INTO tmp SELECT * FROM run_inventories")
                    db.execute("DROP TABLE run_inventories")
                    db.execute("ALTER TABLE tmp RENAME TO run_inventories")
                elif fault == "raw":
                    db.execute("UPDATE run_inventories SET payload='PRIVATE'")
                elif fault == "checksum":
                    db.execute("UPDATE run_inventories SET digest='PRIVATE'")
                else:
                    other = original.model_copy(
                        update={"result_digest": "0" * 64}
                        if fault == "swap"
                        else {
                            "inventory": original.inventory.model_copy(update={"lock_sha256": None})
                        }
                    )
                    db.execute(
                        "UPDATE run_inventories SET payload=?, digest=?",
                        (other.model_dump_json(), other.digest()),
                    )
        damaged = path.read_bytes()
        with pytest.raises(ValueError, match="withheld") as error:
            review_access.review_inventory(permit, query, NOW)
        assert "PRIVATE" not in str(error.value)
        if fault in ("legacy", "missing"):
            legacy = replace(permit, attempt_inventory_digest=None)
            report = review_access.review_inventory(legacy, query, NOW)
            assert report.status == "unknown" and not report.added
            old = replace(query, action="inspect")
            assert review(Grant(old, legacy.expires, legacy.retain_until), old, NOW) == {
                "training": 108,
                "validation": 36,
                "reserved": 36,
            }
        assert path.read_bytes() == damaged


def environment(packages: dict[str, str]) -> RuntimeInventory:
    """Build a fixed platform with a synthetic approved lock."""
    return RuntimeInventory(
        implementation="cpython",
        python="3.12.16",
        platform="darwin",
        machine="arm64",
        lock_sha256="a" * 64,
        distributions=tuple(sorted(packages.items())),
    )


@settings(max_examples=35, deadline=None)
@given(st.lists(st.sampled_from(["remove", "add", "upgrade", "restore"]), max_size=15))
def test_inventory_changes_reconcile(steps: list[str]) -> None:
    """Reconcile the final observed subset, including changes undone before review."""
    baseline = {"keep": "1", "update": "2", "retire": "1"}
    observed = baseline.copy()
    for step in ["remove", "add", "upgrade", *steps]:
        if step == "remove":
            observed.pop("retire", None)
        elif step == "add":
            observed["new"] = "4"
        elif step == "upgrade":
            observed["update"] = "3"
        else:
            observed = baseline.copy()
    saved = AttemptInventory(
        run_id="run",
        attempt=1,
        binding="a" * 64,
        result_digest="b" * 64,
        inventory=environment(baseline),
    )
    report = run_evidence.compare_inventory(
        saved,
        environment(observed),
        runtime_matches=True,
        attempt_inventory_digest=saved.digest(),
        qualified_inventory_digest=saved.inventory.digest(),
    )
    if observed == baseline:
        assert report.status == "qualified"
    else:
        assert report.status == "different"
    assert report.added == ((("new", "4"),) if "new" in observed else ())
    assert report.removed == ((("retire", "1"),) if "retire" not in observed else ())
    assert report.changed == ((("update", "2", "3"),) if observed["update"] == "3" else ())


def test_unlocked_and_changed_platforms() -> None:
    """Matching dependency names alone cannot qualify a replay."""
    unpinned = environment({"example": "1"}).model_copy(update={"lock_sha256": None})
    saved = AttemptInventory(
        run_id="run",
        attempt=1,
        binding="a" * 64,
        result_digest="b" * 64,
        inventory=unpinned,
    )
    for field, value in (
        ("python", "3.12.17"),
        ("platform", "linux"),
        ("machine", "x86_64"),
        ("implementation", "other"),
        ("", ""),
    ):
        observed = unpinned.model_copy(update={field: value}) if field else unpinned
        report = run_evidence.compare_inventory(
            saved,
            observed,
            runtime_matches=True,
            attempt_inventory_digest=saved.digest(),
            qualified_inventory_digest=unpinned.digest(),
        )
        if field:
            assert report.environment == (field,)
            assert report.status == "different"
        else:
            assert report.status == "unqualified"
