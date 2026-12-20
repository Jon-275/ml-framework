"""Prove that listing and refusals precede any provider import."""

import builtins
import importlib
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_framework import algorithm_catalog as catalog
from ml_framework import model_registry as registry

NAME = "local-ridge"
TARGET = "sklearn.linear_model:Ridge"
ENTRY = registry.AlgorithmRegistration(algorithm_id=NAME, task="regression", estimator=TARGET)


@given(st.lists(st.sampled_from(["add", "remove", "broken", "reserved"]), max_size=8))
@settings(deadline=None, max_examples=20)
def test_registration_recovery(steps: list[str]) -> None:
    baseline = catalog.runtime_entries(), registry.artifact_classes()
    installed = False
    try:
        for step in steps:
            if step == "remove":
                if installed:
                    registry.unregister_algorithm(NAME)
                    installed = False
            elif step == "reserved" or installed:
                conflict = "linear" if step == "reserved" else NAME
                with patch.object(
                    importlib, "import_module", side_effect=AssertionError("early import")
                ) as load:
                    with pytest.raises(ValueError, match="already"):
                        registry.register_algorithm(replace(ENTRY, algorithm_id=conflict))
                    load.assert_not_called()
            elif step == "broken":
                with patch.object(importlib, "import_module", side_effect=ImportError) as load:
                    with pytest.raises(ImportError):
                        registry.register_algorithm(ENTRY)
                    assert load.call_count == 1
            else:
                registry.register_algorithm(ENTRY)
                installed = True
            if installed:
                assert catalog.canonical_id(NAME, "regression") == NAME
                assert catalog.estimator_class(NAME, "regression") in registry.artifact_classes()
                assert catalog.runtime_entries()[-1].fingerprints["regression"]
            else:
                assert catalog.canonical_id(NAME) is None
                assert (catalog.runtime_entries(), registry.artifact_classes()) == baseline
    finally:
        if catalog.canonical_id(NAME):
            registry.unregister_algorithm(NAME)
    assert (catalog.runtime_entries(), registry.artifact_classes()) == baseline


def test_conflicts_and_missing_distribution_precede_fingerprinting() -> None:
    with (
        patch.object(catalog, "factory_fingerprint") as fingerprint,
        patch.object(
            importlib, "import_module", side_effect=AssertionError("early import")
        ) as load,
    ):
        for name in ("linear", "random_forest", "sklearn.ridge", "ridge"):
            with pytest.raises(ValueError, match="already"):
                catalog.register(replace(ENTRY.to_algorithm(), id=name))
        with pytest.raises(metadata.PackageNotFoundError):
            catalog.register(
                replace(ENTRY, distributions=("absent-synthetic-library",)).to_algorithm()
            )
        load.assert_not_called()
        fingerprint.assert_not_called()


def test_alias_cannot_switch_task_during_merge() -> None:
    first = replace(ENTRY.to_algorithm(), aliases={"old-ridge": "regression"})
    other = replace(
        ENTRY, task="classification", estimator="sklearn.linear_model:LogisticRegression"
    )
    catalog.register(first)
    try:
        with patch.object(
            importlib, "import_module", side_effect=AssertionError("early import")
        ) as load:
            with pytest.raises(ValueError, match="alias"):
                catalog.register(
                    replace(other.to_algorithm(), aliases={"old-ridge": "classification"})
                )
            load.assert_not_called()
        registry.register_algorithm(other)
        assert catalog.resolve("old-ridge")[1] == "regression"
        assert catalog.resolve(NAME)[0].tasks == ("regression", "classification")
        assert registry.AlgorithmRegistry(_warn=False).get(NAME) is None
    finally:
        catalog.unregister(NAME)


def test_concurrent_claim_cannot_start_a_second_import() -> None:
    started, release = Event(), Event()
    original = importlib.import_module

    def pause(name: str) -> object:
        started.set()
        assert release.wait(5)
        return original(name)

    try:
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            patch.object(importlib, "import_module", side_effect=pause) as load,
        ):
            pending = pool.submit(registry.register_algorithm, ENTRY)
            try:
                assert started.wait(5)
                with pytest.raises(ValueError, match="pending"):
                    registry.register_algorithm(ENTRY)
                assert load.call_count == 1 and catalog.canonical_id(NAME) is None
            finally:
                release.set()
            pending.result(timeout=5)
    finally:
        if catalog.canonical_id(NAME):
            registry.unregister_algorithm(NAME)


def test_dependency_alternatives_before_constructor() -> None:
    original = metadata.version

    def version(name: str) -> str:
        if name == "xgboost-cpu":
            return "3"
        if name in {"xgboost", "scikit-learn"}:
            raise metadata.PackageNotFoundError(name)
        return original(name)

    with patch.object(metadata, "version", version):
        assert catalog.library_version("xgboost") == "3"
        with pytest.raises(metadata.PackageNotFoundError):
            catalog.build_pipeline("ridge", "regression", [])
        with patch.object(metadata, "version", side_effect=metadata.PackageNotFoundError):
            with patch.object(
                importlib, "import_module", side_effect=AssertionError("early import")
            ) as load:
                with pytest.raises(metadata.PackageNotFoundError):
                    catalog.estimator_class("xgboost", "classification")
                load.assert_not_called()


def test_passive_inventory_in_clean_interpreter() -> None:
    code = """
import sys
blocked = set("sklearn joblib xgboost catboost lightgbm mlforecast statsforecast".split())
blocked.update("prophet optuna flaml ml_delivery".split())
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in blocked:
            raise AssertionError(name)
sys.meta_path.insert(0,Block())
from ml_framework import algorithm_catalog as catalog, estimator_providers as points
assert len(catalog.algorithm_ids()) == 16
assert catalog.resolve("sklearn.random-forest-regressor")[1] == "regression"
points.inspect_providers()
assert not catalog.runtime_entries()
assert not blocked.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-BI", "-c", code], check=True)


def distribution(
    name: str = NAME, target: str = TARGET, owner: str = "scikit-learn", task: str = "regression"
) -> SimpleNamespace:
    point = metadata.EntryPoint(
        name=f"{task}.{name}", value=target, group="ml_framework.estimators"
    )
    from ml_framework.estimator_providers import _LocalDistribution

    files = metadata.files("scikit-learn")
    assert files
    folder = next(Path(f.locate()).parent for f in files if f.name == "RECORD")
    return SimpleNamespace(
        folder=folder,
        present=_LocalDistribution(folder).present,
        name=owner,
        version=metadata.version("scikit-learn"),
        entry_points=(point,),
    )


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "rival",
    [
        distribution(),
        distribution(target="PRIVATE\n"),
        distribution(owner="elsewhere", task="classification"),
    ],
)
def test_duplicate_claims_do_not_mask_a_healthy_peer(reverse: bool, rival: SimpleNamespace) -> None:
    from ml_framework import estimator_providers as points

    healthy = distribution(name="other")
    entries = [distribution(), healthy, rival]
    if reverse:
        entries.reverse()
    with (
        patch.object(points, "distributions", side_effect=lambda: iter(entries)),
        patch.object(metadata.EntryPoint, "load", side_effect=AssertionError),
    ):
        with patch.object(
            importlib, "import_module", side_effect=AssertionError("early import")
        ) as load:
            offers = points.inspect_providers()
            assert len(offers) == 3 and sum(bool(o.reason) for o in offers) == 2
            assert "PRIVATE" not in repr(offers)
            wanted = points.Provider(NAME, "regression", "scikit-learn", healthy.version, TARGET)
            with pytest.raises(ValueError, match="2 providers"):
                points.register_provider(wanted)
            load.assert_not_called()
        points.register_provider(replace(wanted, algorithm_id="other"))
        try:
            assert catalog.build_estimator("other", "regression").get_params()["alpha"] == 1
        finally:
            registry.unregister_algorithm("other")


def test_stale_selection_and_incomplete_discovery_fail_closed() -> None:
    from ml_framework import estimator_providers as points

    entry = distribution()

    def interrupted() -> Iterator[SimpleNamespace]:
        yield entry
        raise OSError("PRIVATE")

    selection = points.Provider(NAME, "regression", "scikit-learn", entry.version, TARGET)
    with patch.object(points, "distributions", side_effect=interrupted):
        with pytest.raises(ValueError, match="discovery") as error:
            points.register_provider(selection)
        assert "PRIVATE" not in str(error.value)
    with patch.object(points, "distributions", return_value=[entry]):
        assert points.inspect_providers()[0].provider == selection
        with patch.object(
            importlib, "import_module", side_effect=AssertionError("early import")
        ) as load:
            for changed in (
                replace(selection, version="wrong"),
                replace(selection, owner="other"),
                replace(selection, target="different:Class"),
            ):
                with pytest.raises(ValueError):
                    points.register_provider(changed)
            load.assert_not_called()
        before = catalog.runtime_entries(), registry.artifact_classes()
        for failure in (ImportError("PRIVATE"), RuntimeError("PRIVATE")):
            with patch.object(importlib, "import_module", side_effect=failure) as load:
                with pytest.raises(ValueError, match="registration") as error:
                    points.register_provider(selection)
                assert load.call_count == 1 and "PRIVATE" not in str(error.value)
        with patch.object(importlib, "import_module", return_value=SimpleNamespace(Ridge=1)):
            with pytest.raises(ValueError):
                points.register_provider(selection)
        assert (catalog.runtime_entries(), registry.artifact_classes()) == before
        assert catalog.canonical_id(NAME) is None


def test_incomplete_or_incompatible_environment_is_reported_before_load() -> None:
    from ml_framework import estimator_providers as points

    entry = distribution()
    expected = points.Provider(NAME, "regression", "scikit-learn", entry.version, TARGET)
    with (
        patch.object(points, "distributions", return_value=[entry]),
        patch.object(
            importlib, "import_module", side_effect=AssertionError("early import")
        ) as load,
    ):
        for missing in ("joblib", "threadpoolctl", "scikit-learn"):

            def version(package: str, missing: str = missing) -> str:
                if package == missing:
                    raise metadata.PackageNotFoundError(package)
                return metadata.version(package)

            with patch.object(points, "version", version):
                with pytest.raises(ValueError, match="Missing"):
                    points.register_provider(expected)
        with patch.object(points, "version", return_value="changed"):
            with pytest.raises(ValueError, match="version changed"):
                points.register_provider(expected)
        load.assert_not_called()


def test_unusable_declarations_never_become_selections() -> None:
    from ml_framework import estimator_providers as points

    invalid = [
        distribution(name="1numeric"),
        distribution(name="x" * 129),
        distribution(target="pkg:Class [unknown]"),
        distribution(task="forecasting"),
    ]
    with patch.object(points, "distributions", return_value=invalid):
        assert all(o.reason and not o.provider for o in points.inspect_providers())


def test_preflight_checks_pooled_forest_and_preserves_native_version() -> None:
    original = metadata.version

    def version(package: str) -> str:
        if package == "scikit-learn":
            raise metadata.PackageNotFoundError(package)
        return original(package)

    with patch.object(metadata, "version", version):
        assert catalog.library_version("seasonal-naive")
        with pytest.raises(metadata.PackageNotFoundError):
            catalog.library_version("mlforecast-random-forest")


def test_unreadable_rival_and_missing_dependency_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml_framework import estimator_providers as points

    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("demo", "rival"):
        folder = tmp_path / f"{name}-1.0.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
        (folder / "entry_points.txt").write_text(
            f"[{points.GROUP}]\nregression.{NAME} = {TARGET}\n"
        )
    rival = tmp_path / "rival-1.0.dist-info/entry_points.txt"
    expected = points.Provider(NAME, "regression", "demo", "1.0", TARGET)
    original = Path.read_text

    def denied(path: Path, *args: object, **kwargs: object) -> str:
        if path == rival:
            raise PermissionError("PRIVATE")
        return original(path, encoding="utf-8")

    with patch.object(Path, "read_text", denied):
        with pytest.raises(ValueError, match="discovery") as failure:
            points.inspect_providers()
        assert "PRIVATE" not in str(failure.value)
    with pytest.raises(ValueError, match="2 providers"):
        points.register_provider(expected)
    rival.unlink()
    (tmp_path / "joblib-1.0.dist-info").mkdir()
    with pytest.raises(ValueError, match="Missing"):
        points.register_provider(expected)


def test_empty_versions_are_not_available() -> None:
    for value in (None, "", "  "):
        with patch.object(metadata, "version", return_value=value):
            with pytest.raises(metadata.PackageNotFoundError):
                catalog.library_version("ridge")


def test_failed_publication_preserves_sibling_and_retry() -> None:
    sibling = replace(
        ENTRY, task="classification", estimator="sklearn.linear_model:LogisticRegression"
    )
    registry.register_algorithm(ENTRY)
    original = catalog._install

    def interrupted(entry: catalog.Algorithm) -> None:
        original(entry)
        raise MemoryError("after install")

    try:
        before = catalog.runtime_entries(), registry.artifact_classes()
        for fault in (MemoryError, interrupted):
            with patch.object(catalog, "_install", side_effect=fault):
                with pytest.raises(MemoryError):
                    registry.register_algorithm(replace(sibling, capabilities=("predict",)))
            assert catalog.canonical_id(NAME, "classification") is None
            assert (catalog.runtime_entries(), registry.artifact_classes()) == before
        registry.register_algorithm(sibling)
        retry = registry.AlgorithmRegistry(_warn=False).get(NAME, "classification")
        assert retry and retry.capabilities == ("predict", "predict_proba")
    finally:
        registry.unregister_algorithm(NAME)


def test_pipeline_preflight_precedes_sklearn_import() -> None:
    original = metadata.version

    def missing(name: str) -> str:
        if name == "scikit-learn":
            raise metadata.PackageNotFoundError(name)
        return original(name)

    with (
        patch.object(metadata, "version", missing),
        patch.object(builtins, "__import__", wraps=builtins.__import__) as imports,
    ):
        with pytest.raises(metadata.PackageNotFoundError):
            catalog.build_pipeline("catboost", "regression", [])
    assert not any(call.args[0] == "sklearn.pipeline" for call in imports.call_args_list)


def test_unpacked_egg_cannot_hide_a_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml_framework import estimator_providers as points

    egg = tmp_path / "legacy-1.0.egg"
    for folder, metadata_file, name in (
        (tmp_path / "example-1.0.dist-info", "METADATA", "example"),
        (egg / "EGG-INFO", "PKG-INFO", "legacy"),
    ):
        folder.mkdir(parents=True)
        (folder / metadata_file).write_text(f"Name: {name}\nVersion: 1.0\n")
        (folder / "entry_points.txt").write_text(
            f"[{points.GROUP}]\nregression.local-ridge = {name}:Ridge\n"
        )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.syspath_prepend(str(egg))
    requested = points.Provider("local-ridge", "regression", "example", "1.0", "example:Ridge")
    with pytest.raises(ValueError, match="2 providers"):
        points.register_provider(requested)


@pytest.mark.parametrize("filename", ["entry_points.txt", "METADATA", "PKG-INFO"])
def test_special_metadata_is_refused_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    from ml_framework import estimator_providers as points

    folder = tmp_path / "joblib-1.0.dist-info"
    folder.mkdir()
    (folder / filename).mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    original = Path.read_text

    def guarded(path: Path, *args: object, **kwargs: object) -> str:
        if path == folder / filename:
            pytest.fail("attempted to read a special file")
        return original(path, encoding="utf-8")

    with patch.object(Path, "read_text", guarded), pytest.raises(ValueError, match="discovery"):
        points.inspect_providers()


@given(
    st.lists(
        st.sampled_from(["reorder", "missing", "escape", "duplicate", "altered"]),
        min_size=1,
        max_size=5,
    )
)
@settings(deadline=None, max_examples=10)
def test_wheel_identity_recovers_after_faults(steps: list[str]) -> None:
    """Registration reads the declaring payload completely or leaves no trace."""
    import tempfile

    with tempfile.TemporaryDirectory() as temp:
        exercise_manifest(Path(temp), steps)


@pytest.mark.parametrize(
    "fault",
    [
        "directory",
        "link",
        "pipe",
        "record-link",
        "shadow",
        "external",
        "denied",
        "malformed",
        "omitted",
    ],
)
def test_wheel_identity_refuses_unsafe_files(tmp_path: Path, fault: str) -> None:
    exercise_manifest(tmp_path, [fault])


def exercise_manifest(root: Path, steps: list[str]) -> None:
    """Keep the provider in a private installation and retry after each fault."""
    import base64
    import hashlib
    import os

    from ml_framework import estimator_providers as points

    info = root / "synthetic-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: synthetic\nVersion: 1.0\n")
    module = root / "synthetic_provider.py"
    module.write_text("class Demo:\n    pass\n")
    helper = root / "PRIVATE"
    record = info / "RECORD"
    target = "synthetic_provider:Demo"
    (info / "entry_points.txt").write_text(f"[{points.GROUP}]\nregression.{NAME} = {target}\n")
    expected = points.Provider(NAME, "regression", "synthetic", "1.0", target)
    before = catalog.runtime_entries(), registry.artifact_classes()

    def row(path: Path) -> str:
        value = path.read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b"=").decode()
        return f"{path.name},sha256={digest},{len(value)}\n"

    def check() -> str:
        points.register_provider(expected)
        try:
            return catalog.registered_fingerprint(NAME, "regression")
        finally:
            registry.unregister_algorithm(NAME)

    helper.write_text("123")
    opened = Path.open
    original = row(module) + row(helper)
    with pytest.MonkeyPatch.context() as env:
        env.syspath_prepend(str(root))
        env.setattr(points, "distributions", lambda: iter([points._LocalDistribution(info)]))
        try:
            record.write_text(original)
            fingerprint = check()
            for fault in steps:
                with pytest.MonkeyPatch.context() as case:
                    if fault == "reorder":
                        record.write_text(row(helper) + row(module))
                        assert check() == fingerprint
                    elif fault == "missing":
                        helper.unlink()
                    elif fault == "escape":
                        record.write_text(original.replace("PRIVATE", "../PRIVATE"))
                    elif fault == "duplicate":
                        record.write_text(original + row(helper))
                    elif fault == "altered":
                        helper.write_text("321")
                    elif fault == "directory":
                        helper.unlink()
                        helper.mkdir()
                    elif fault == "link":
                        other = root / "other"
                        helper.rename(other)
                        helper.symlink_to(other)
                    elif fault == "pipe":
                        helper.unlink()
                        os.mkfifo(helper)
                    elif fault == "record-link":
                        record.rename(root / "copy")
                        record.symlink_to(root / "copy")
                    elif fault == "shadow":
                        case.setattr(sys.modules[module.stem], "__file__", str(root / "shadow.py"))
                    elif fault == "external":
                        from sklearn.linear_model import Ridge

                        case.setattr(sys.modules[module.stem], "Demo", Ridge)
                    elif fault == "denied":

                        def denied(path: Path, *args: Any, **kwargs: Any) -> object:
                            if path == helper:
                                raise PermissionError("PRIVATE")
                            return opened(path, *args, **kwargs)

                        case.setattr(Path, "open", denied)
                    elif fault == "malformed":
                        record.write_text(original + "PRIVATE\n")
                    elif fault == "omitted":
                        record.write_text(row(helper))
                    if fault != "reorder":
                        with pytest.raises(ValueError, match="registration") as error:
                            check()
                        assert "PRIVATE" not in str(error.value)
                assert (catalog.runtime_entries(), registry.artifact_classes()) == before
                record.unlink()
                record.write_text(original)
                if helper.is_dir():
                    helper.rmdir()
                else:
                    helper.unlink(missing_ok=True)
                helper.write_text("123")
                assert check() == fingerprint
        finally:
            sys.modules.pop(module.stem, None)
    assert (catalog.runtime_entries(), registry.artifact_classes()) == before


@pytest.mark.parametrize(
    "filename", ["top_level.txt", "RECORD", "installed-files.txt", "SOURCES.txt"]
)
def test_inventory_files_are_safe_before_class_fingerprinting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    """Python scans metadata of unrelated dependencies when mapping classes to wheels."""
    import os

    from ml_framework import estimator_providers as points

    folder = tmp_path / "unrelated-1.0.dist-info"
    folder.mkdir()
    path = folder / filename
    os.mkfifo(path)
    monkeypatch.syspath_prepend(str(tmp_path))
    expected = points.Provider(NAME, "regression", "demo", "1.0", TARGET)
    assert not points.inspect_providers()
    with pytest.raises(ValueError, match="discovery"):
        points.register_provider(expected)
    path.unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        points.register_provider(expected)


@pytest.mark.parametrize("first", ["classification", "regression"])
def test_reinstall_one_provider_task(first: str) -> None:
    """Removing a sibling must preserve the other task and its artifact identity."""
    entries = {
        "classification": replace(
            ENTRY, task="classification", estimator="sklearn.linear_model:LogisticRegression"
        ),
        "regression": ENTRY,
    }
    (other,) = entries.keys() - {first}
    before = catalog.runtime_entries(), registry.artifact_classes()
    original_alias = catalog.resolve("sklearn.ridge")
    try:
        for task in (first, other):
            registry.register_algorithm(entries[task])
        pinned = {task: catalog.registered_fingerprint(NAME, task) for task in entries}
        for task in (first, other):
            (peer,) = entries.keys() - {task}
            registry.unregister_algorithm(NAME, task)
            assert catalog.canonical_id(NAME, task) is None
            assert catalog.registered_fingerprint(NAME, peer) == pinned[peer]
            with pytest.raises(ValueError):
                registry.register_algorithm(entries[peer])
            registry.register_algorithm(entries[task])
            assert catalog.registered_fingerprint(NAME, task) == pinned[task]
            assert catalog.resolve(NAME, task)[1] == task
            assert catalog.resolve("sklearn.ridge") == original_alias
    finally:
        if catalog.canonical_id(NAME):
            registry.unregister_algorithm(NAME)
    assert (catalog.runtime_entries(), registry.artifact_classes()) == before
