"""Portable catalog and provider identity checks before the identity extraction."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_contracts import canonical_digest
from ml_delivery.runner import runtime_digest
from ml_framework import algorithm_catalog as catalog
from ml_framework.model_registry import AlgorithmRegistration
from pydantic import JsonValue, TypeAdapter

PROBE = """
import json
from dataclasses import replace
from ml_framework import algorithm_catalog as c, model_registry as r

def make(x):
    def factory(a=4):
        return x+a if x in {1,2,3} else 0
    return factory

entry = r.AlgorithmRegistration(algorithm_id="probe-ridge",task="regression",
                                estimator="sklearn.linear_model:Ridge")
r.register_algorithm(entry)
first = make(1)
plugin = r.AlgorithmRegistration(algorithm_id="probe-build", task="regression",factory=first)
c.register(replace(plugin.to_algorithm(), aliases={"old-build":"regression"}))
baseline = c.registered_fingerprint("old-build", "regression")
first.__defaults__ = (7,)
print(json.dumps([c.registered_fingerprint("probe-ridge","regression"),baseline,
                  c.factory_fingerprint(first),c.factory_fingerprint(make(2))]))
"""


def test_canonical_inventory() -> None:
    """Preserve every historical name and task, including unavailable providers."""
    inventory: list[JsonValue] = []
    for entry in catalog._KNOWN:
        for task, path in entry.estimators.items():
            if entry.id in catalog.ISOLATED_PROVIDERS:
                with pytest.raises(ValueError, match="unavailable"):
                    catalog.resolve(entry.id, task)
            else:
                assert catalog.resolve(entry.id, task) == (entry, task)
            inventory.append([entry.id, task, path])
        for alias, implied in entry.aliases.items():
            assert catalog.canonical_id(alias) == entry.id
            assert catalog.implied_task(alias) == implied
            inventory.append([alias, implied, entry.id])
    assert (
        canonical_digest(inventory)
        == "d1ad5ffc428495c782273ea5917ff5dd279b8dd26f1adc612cf5b107a95576d2"
    )


def test_provider_identity_across_processes() -> None:
    """Pin ordinary callables on the supported interpreter and vary defaults and closures."""

    def probe(code: str, seed: int) -> list[str]:
        return TypeAdapter(list[str]).validate_json(
            subprocess.check_output(
                [sys.executable, "-c", code],
                env=dict(os.environ, PYTHONHASHSEED=str(seed)),
                timeout=45,
            )
        )

    exact = probe(PROBE, 1)
    assert exact == probe(PROBE, 2)
    changed = probe(PROBE.replace("x+a", "x-a"), 3)
    assert changed[0] == exact[0]
    assert len(set(exact + changed)) == 7
    assert exact[1:] == [
        "578b9f2b5318d35d6e4a4631f35700f94ce3741770ca64fb084650c4eebf5f92",
        "0d3604100c0bb4e637c75f13a5f2b93ec9aa8f8f95ec65116448991fb9c13736",
        "e1b53bde8cb30cdb3a1bde6ef1dfaced08e4e6297c3d12f96140cf6266d91ed1",
    ]


def test_source_identity_does_not_execute_module(tmp_path: Path) -> None:
    """A sibling setting changes local identity even with identical callable bytecode."""
    import types

    from ml_framework import provider_source

    source = tmp_path / "definitions.py"
    source.write_text("raise AssertionError('must not execute')\n")
    module = types.ModuleType("definitions")
    module.__file__ = str(source)
    a = provider_source.source_digest(module)
    assert len(a) == 64
    source.write_text(source.read_text() + "SETTING=1\n")
    assert provider_source.source_digest(module) != a
    assert provider_source.source_digest(str) == ""


def test_factory_replacement_at_same_alias() -> None:
    """A claimed alias rejects rivals before loading and never reuses a replaced factory."""
    alias = "old-steps"
    name = "probe-steps"

    def entry(offset: int) -> catalog.Algorithm:
        def build(spec: object, dataset: object) -> int:
            from math import floor

            return floor(offset)

        registration = AlgorithmRegistration(algorithm_id=name, task="regression", factory=build)
        return replace(registration.to_algorithm(), aliases={alias: "regression"})

    original = entry(1)
    changed = entry(2)
    assert original.estimators == changed.estimators
    catalog.register(original)
    try:
        initial = catalog.registered_fingerprint(alias, "regression")
        runtime = runtime_digest()
        with (
            patch("importlib.import_module", side_effect=AssertionError("early load")) as load,
            pytest.raises(ValueError, match="alias"),
        ):
            catalog.register(replace(changed, id="rival-steps"))
        load.assert_not_called()
        assert catalog.resolve(alias) == (original, "regression")
        assert catalog.registered_fingerprint(alias, "regression") == initial
    finally:
        catalog.unregister(name)

    catalog.register(changed)
    try:
        assert catalog.resolve(alias) == (changed, "regression")
        assert catalog.registered_fingerprint(alias, "regression") != initial
        assert runtime_digest() != runtime
    finally:
        catalog.unregister(name)


def test_unavailable_factory_import(tmp_path: Path) -> None:
    """Distinguish an absent extra from changes in a present but unloadable helper."""
    from importlib.machinery import ModuleSpec

    def build() -> int:
        from math import floor

        return floor(1.5)

    loaded = catalog.factory_fingerprint(build)
    helper = tmp_path / "extra.py"
    with (
        patch(
            "importlib.util.find_spec", return_value=ModuleSpec("math", None, origin=str(helper))
        ),
        patch("importlib.import_module", side_effect=ImportError),
    ):
        absent = catalog.factory_fingerprint(build)
        helper.write_text("raise ImportError('one')\n")
        first = catalog.factory_fingerprint(build)
        helper.write_text("raise ImportError('two')\n")
        second = catalog.factory_fingerprint(build)
    assert len({loaded, absent, first, second}) == 4
    assert catalog.factory_fingerprint(build) == loaded
