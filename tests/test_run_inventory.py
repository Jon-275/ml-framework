"""Characterize the gap between selected runtime identity and installed metadata."""

import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

from ml_adapters import SnapshotStore
from ml_adapters.control import saved_run
from ml_adapters.run_inventory import reviewed_lock
from ml_contracts.sqlite import connect_sqlite
from ml_delivery import demo, runner
from ml_framework.training import fit_binary
from packaging.utils import canonicalize_name

ORIGINAL = {"packaging": "24.2", "python-dateutil": "2.8.2", "typing-inspection": "0.4.0"}
DRIFTED = {
    "packaging": "25.0",
    "python-dateutil": "2.9.0.post0",
    "typing-inspection": "0.4.1",
    "tzdata": "2025.2",
}


@contextmanager
def _inventory(root: Path, versions: dict[str, str]) -> Iterator[None]:
    """Expose the same synthetic metadata to single lookups and full enumeration."""
    for name, version in versions.items():
        folder = root / f"{name.replace('-', '_')}-{version}.dist-info"
        folder.mkdir(parents=True)
        (folder / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
    discover = metadata.Distribution.discover

    def installed(*, name: str | None = None) -> Iterator[metadata.Distribution]:
        """Exclude the fixture names from the host, including any preinstalled tzdata."""
        for dist in discover(name=name):
            if canonicalize_name(dist.name) not in DRIFTED:
                yield dist
        yield from discover(path=[str(root)], name=name)

    with patch.object(metadata.Distribution, "discover", new=installed):
        assert {
            dist.name: dist.version for dist in metadata.distributions() if dist.name in DRIFTED
        } == versions
        for name, version in versions.items():
            assert metadata.version(name) == version
        yield


def test_transitive_drift_on_cache_hit_and_fresh_fit(
    demo_workspace: tuple[Path, dict[str, str]],
) -> None:
    """Prediction parity and cache reuse can both coexist with dependency drift."""
    assert DRIFTED.keys() - ORIGINAL.keys() == {"tzdata"}
    assert {key for key in ORIGINAL if ORIGINAL[key] != DRIFTED[key]} == {
        "packaging",
        "python-dateutil",
        "typing-inspection",
    }
    root, prepared = demo_workspace
    snapshot = prepared["database_snapshot"]
    manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
    inputs = (root, demo.demo_model(manifest.spec), demo.demo_policy(min_events=10), snapshot)
    journal = root / "control.sqlite"

    with _inventory(root / "before", ORIGINAL), reviewed_lock("a" * 64):
        original = runner.run_experiment(*inputs, "original")
        receipt = saved_run(journal, "original")

    with (
        _inventory(root / "after", DRIFTED),
        patch.object(runner, "fit_binary", wraps=fit_binary) as fit,
    ):
        assert runner.runtime_digest() == original.runtime_digest
        cached = runner.run_experiment(*inputs, "original")
        fit.assert_not_called()
        assert saved_run(journal, "original") == receipt
        assert cached == original

        fresh = runner.run_experiment(*inputs, "fresh")
        fit.assert_called_once()
        assert fresh.runtime_digest == original.runtime_digest
        assert fresh.prediction_rows == original.prediction_rows == 180
        assert fresh.prediction_digest == original.prediction_digest
        assert fresh.candidate.score == original.candidate.score
        assert fresh.baseline.score == original.baseline.score

    fresh_receipt = saved_run(journal, fresh.run_id)
    with closing(connect_sqlite(journal, read_only=True)) as db:
        records = {
            key: json.loads(payload)
            for key, payload in db.execute("SELECT run_id, payload FROM run_inventories")
        }
    assert set(records) == {"original", "fresh"}
    assert records["original"]["inventory"]["lock_sha256"] == "a" * 64
    assert records["fresh"]["inventory"]["lock_sha256"] is None
    for run, saved, expected in ((original, receipt, ORIGINAL), (fresh, fresh_receipt, DRIFTED)):
        record = records[run.run_id]
        assert record["result_digest"] == run.digest()
        assert record["binding"] == saved.binding
        assert run.model_dump_json() == saved.result_json
        packages = dict(record["inventory"]["distributions"])
        assert {k: packages[k] for k in packages.keys() & DRIFTED.keys()} == expected
