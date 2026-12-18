"""``ml_framework.threads.single_threaded``: the limits of ``threadpool_limits(limits=1)``, cached.

Per-account scoring enters the limit once per account; re-walking every loaded
shared library each time cost more than the prediction (PR #228's shadow tests
spent ~60% of their time there). These tests pin the behaviour that must not
change (every pool at one thread inside, restored after) and the caching that
makes it cheap (no rebuild without a new import, a rebuild after one).
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import numpy as np
import pytest
import sklearn.linear_model  # noqa: F401  (loads the native pools the limit acts on)
from ml_framework import threads
from threadpoolctl import threadpool_info, threadpool_limits


@pytest.fixture
def fresh_controller() -> Iterator[None]:
    """Each test starts with no cached controller and leaves none behind."""
    threads._controller = None
    threads._modules_seen = -1
    yield
    threads._controller = None
    threads._modules_seen = -1


def _thread_counts() -> list[int]:
    return [pool["num_threads"] for pool in threadpool_info()]


def test_every_pool_is_at_one_thread_inside_and_restored_after(fresh_controller: None) -> None:
    before = _thread_counts()
    assert before, "no native thread pool found; the test cannot check anything"
    with threads.single_threaded():
        assert _thread_counts() == [1] * len(before)
        np.dot(np.ones((64, 64)), np.ones((64, 64)))
    assert _thread_counts() == before


def test_it_limits_the_same_pools_as_threadpool_limits(fresh_controller: None) -> None:
    with threadpool_limits(limits=1):
        reference = sorted((p["internal_api"], p["num_threads"]) for p in threadpool_info())
    with threads.single_threaded():
        cached = sorted((p["internal_api"], p["num_threads"]) for p in threadpool_info())
    assert cached == reference


def test_the_controller_is_reused_while_no_module_is_imported(fresh_controller: None) -> None:
    with threads.single_threaded():
        pass
    first = threads._controller
    with threads.single_threaded():
        pass
    assert threads._controller is first


def test_a_new_import_rebuilds_the_controller(
    fresh_controller: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with threads.single_threaded():
        pass
    first = threads._controller
    monkeypatch.setitem(sys.modules, "_single_threaded_probe", types.ModuleType("probe"))
    with threads.single_threaded():
        pass
    assert threads._controller is not first


def test_a_base_install_imports_without_threadpoolctl() -> None:
    """threadpoolctl ships with the extras only; importing the module must not need it."""
    import subprocess

    code = (
        "import sys; sys.modules['threadpoolctl'] = None\n"
        "import ml_framework.threads, ml_framework.forecast_models\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
