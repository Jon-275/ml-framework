"""Repository-wide pytest fixtures."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import pytest
from hypothesis import settings as hypothesis_settings

#: The Hypothesis profile every test runs under (``HYPOTHESIS_PROFILE`` picks another).
#: It is the profile Hypothesis would load on its own, ``ci`` when it detects a
#: CI environment (reproducible: no example database, derandomized) and
#: ``default`` elsewhere, with no per-example deadline: the deadline is
#: wall-clock time, which a loaded ``pytest -n auto`` worker exceeds on correct
#: code. Example counts and health checks are unchanged. A test about speed
#: asserts its own limit instead of relying on the deadline.
HYPOTHESIS_PROFILE = "repository"
#: The profile :data:`HYPOTHESIS_PROFILE` is built on: Hypothesis's own choice.
HYPOTHESIS_BASE_PROFILE = (
    "ci" if hypothesis_settings.get_current_profile_name() == "ci" else "default"
)
hypothesis_settings.register_profile(
    HYPOTHESIS_PROFILE,
    parent=hypothesis_settings.get_profile(HYPOTHESIS_BASE_PROFILE),
    deadline=None,
)
#: The soak run of the CRM rollback property test (3,000 examples, 600 threaded
#: rounds; test_rollback_whole_update_property.py): ``HYPOTHESIS_PROFILE=
#: rollback-soak`` or ``--hypothesis-profile=rollback-soak``. Built on the
#: repository profile; registered here so either way finds it.
ROLLBACK_SOAK_PROFILE = "rollback-soak"
hypothesis_settings.register_profile(
    ROLLBACK_SOAK_PROFILE,
    parent=hypothesis_settings.get_profile(HYPOTHESIS_PROFILE),
    max_examples=3000,
)
hypothesis_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", HYPOTHESIS_PROFILE))


class UntypedCall(Protocol):
    """The type of the :func:`call_untyped` fixture."""

    def __call__[T](self, function: Callable[..., T], /, *args: object, **kwargs: object) -> T:
        """Call ``function`` with arguments the type checker does not check."""
        ...


def _call_untyped[T](function: Callable[..., T], /, *args: object, **kwargs: object) -> T:
    """Call ``function`` as untyped code can: its arguments are not checked statically."""
    return function(*args, **kwargs)


@pytest.fixture
def call_untyped() -> UntypedCall:
    """The one declared seam for calls that the type annotations rule out.

    Some tests check a runtime guard against input the types already forbid: a
    wrong argument type, a deprecated call form, assigning a frozen field, or
    reading a name a module does not export. Such a call is written
    ``call_untyped(function, *args)`` (``setattr`` and ``getattr`` included), so
    every place the type checker is deliberately bypassed goes through here and
    can be found by this name. Annotate the parameter as :class:`UntypedCall`
    (imported from this conftest under ``TYPE_CHECKING``).
    """
    return _call_untyped


#: The ``ML_JOB_LOCK_DIR`` this pytest process inherited, and the one it uses instead.
_PROCESS_LOCK_DIR = pytest.StashKey[tuple[str | None, str]]()


def pytest_configure(config: pytest.Config) -> None:
    """Give this pytest process its own host-wide job cap directory.

    Module- and session-scoped fixtures are set up before the per-test
    :func:`isolated_job_lock_dir`, so a module fixture that runs a model job
    would otherwise take the cap in the directory the run inherited. Under
    ``pytest -n auto`` every worker inherits the same one (``check_quality.py``
    sets it), and two workers' jobs fail with "another job owns ...". Each
    process, and so each xdist worker, gets a fresh directory named after its
    process id; it is removed when the process ends.
    """
    lock_dir = tempfile.mkdtemp(prefix=f"pytest-job-locks-{os.getpid()}-")
    config.stash[_PROCESS_LOCK_DIR] = (os.environ.get("ML_JOB_LOCK_DIR"), lock_dir)
    os.environ["ML_JOB_LOCK_DIR"] = lock_dir


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the inherited ``ML_JOB_LOCK_DIR`` and remove this process's directory."""
    if _PROCESS_LOCK_DIR not in config.stash:
        return
    inherited, lock_dir = config.stash[_PROCESS_LOCK_DIR]
    if inherited is None:
        os.environ.pop("ML_JOB_LOCK_DIR", None)
    else:
        os.environ["ML_JOB_LOCK_DIR"] = inherited
    shutil.rmtree(lock_dir, ignore_errors=True)


#: The hang guard for tests marked ``network``, which CI never runs (they download real data
#: and run whole pipelines; test_real_data_proof takes about 8 minutes). The suite's 300 s
#: guard (pyproject.toml) is for the offline tests the budget covers.
NETWORK_TEST_TIMEOUT = 1800


#: CI's test shards (``GTM_TEST_SHARD``) are split by this script beside this file.
_TEST_SHARDS = Path(__file__).resolve().parent / "scripts" / "test_shards.py"


def _test_shards() -> ModuleType | None:
    """Import ``scripts/test_shards.py``, or ``None`` when this conftest is not the repo's.

    Tests that check conftest behaviour copy this file into a temporary directory and run
    pytest there. Those inner runs are not the suite and are never sharded, even though
    they inherit the shard's ``GTM_TEST_SHARD``.
    """
    if not _TEST_SHARDS.is_file():
        return None
    spec = importlib.util.spec_from_file_location("test_shards", _TEST_SHARDS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep only this shard's tests, then give ``network`` tests the network hang guard.

    With ``GTM_TEST_SHARD=I/N`` set (CI's two test jobs), the tests of every other shard
    are deselected and reported as deselected (``scripts/test_shards.py`` assigns whole
    files). Unset, every test runs, as locally.

    Once this process has chosen its shard, the variable is removed from its environment,
    so a pytest that a test starts itself (in a subprocess or with ``pytester``) runs all
    the tests it names: a shard of a two-file run could otherwise select none.
    """
    shards = _test_shards()
    shard = shards.shard_from_environment() if shards is not None else None
    if shards is not None and shard is not None:
        os.environ.pop(shards.SHARD_ENV, None)
        keep = shards.select([item.nodeid for item in items], shard, shards.load_weights())
        deselected = [item for item, kept in zip(items, keep, strict=True) if not kept]
        items[:] = [item for item, kept in zip(items, keep, strict=True) if kept]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
    for item in items:
        if item.get_closest_marker("network") and not item.get_closest_marker("timeout"):
            item.add_marker(pytest.mark.timeout(NETWORK_TEST_TIMEOUT))


@pytest.fixture(autouse=True)
def isolated_job_lock_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """Give every test its own host-wide job cap directory.

    ``ml_adapters.control.model_job_lock`` locks the job's workspace and, when
    ``ML_JOB_LOCK_DIR`` is set (as in a developer shell or the container
    image), also a host-wide cap lock in that directory. A test that inherited
    a shared cap would contend with every other test process on the machine
    and fail with "another job owns ...". Setting a private ``ML_JOB_LOCK_DIR``
    per test keeps each test's cap to itself; subprocesses inherit it.
    """
    lock_dir = tmp_path_factory.mktemp("job-locks")
    monkeypatch.setenv("ML_JOB_LOCK_DIR", str(lock_dir))
    yield lock_dir


# --------------------------------------------------------------------------- #
# Threads a test leaves running
# --------------------------------------------------------------------------- #

#: Process-wide worker pools that by design outlive the test that first needed
#: them: joblib/loky's reusable executor and the feeder of a multiprocessing queue.
_POOL_THREAD_NAMES = ("ExecutorManagerThread", "QueueFeederThread")

#: How long a test's own threads get to finish once its fixtures are torn down.
_THREAD_GRACE_SECONDS = 1.0


def leaked_threads(
    threads: list[threading.Thread], grace: float = _THREAD_GRACE_SECONDS
) -> list[threading.Thread]:
    """The ``threads`` still running after ``grace`` seconds, pool threads excluded."""
    own = [t for t in threads if not t.name.startswith(_POOL_THREAD_NAMES)]
    deadline = time.monotonic() + grace
    for thread in own:
        thread.join(max(0.0, deadline - time.monotonic()))
    return [t for t in own if t.is_alive()]


@pytest.fixture(autouse=True)
def _no_leaked_threads(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test that leaves a thread it started running, daemon or not.

    A thread that outlives its test runs on into the next test of the same
    process (one xdist worker runs many), and what it writes to ``sys.stderr``
    lands in that test's ``capsys`` capture: a fake HTTP handler that replied
    after its client timed out printed socketserver's dashed error block into
    an unrelated CLI test that parses stderr. Fixtures of a wider scope are set
    up before this one and are not counted; this is the first function-scoped
    fixture (autouse in the root conftest, and first by name), so its teardown
    runs after the test's other fixtures have stopped their threads. It costs
    one ``threading.enumerate()`` per test, plus a wait of at most
    :data:`_THREAD_GRACE_SECONDS` only while a new thread is still running.
    """
    before = set(threading.enumerate())
    yield
    started = [t for t in threading.enumerate() if t not in before]
    leaked = leaked_threads(started) if started else []
    if leaked:
        _REPORTED_THREADS.update(leaked)
        pytest.fail(
            f"{request.node.nodeid} left threads running: {_describe(leaked)}. Stop and "
            "join them in the test or in its fixture's teardown.",
            pytrace=False,
        )


#: Threads a test was already failed for, so the session check does not repeat them.
_REPORTED_THREADS: weakref.WeakSet[threading.Thread] = weakref.WeakSet()


def _describe(threads: list[threading.Thread]) -> str:
    """``name (daemon=...)`` of each of ``threads``, comma-separated."""
    return ", ".join(f"{t.name} (daemon={t.daemon})" for t in threads)


@pytest.fixture(scope="session", autouse=True)
def _no_threads_left_by_the_session() -> Iterator[None]:
    """Report threads still running when the session (or xdist worker) ends.

    :func:`_no_leaked_threads` does not count threads started by module- or
    session-scoped fixtures, which may run for many tests. This check covers
    them: once every other fixture of the run is torn down (it is the first
    session-scoped fixture, so its teardown is last), a thread started during
    the run and still running is reported as an error at the last test's
    teardown. Threads a test was already failed for are not reported again.
    """
    before = set(threading.enumerate())
    yield
    started = [t for t in threading.enumerate() if t not in before and t not in _REPORTED_THREADS]
    leaked = leaked_threads(started) if started else []
    if leaked:
        pytest.fail(
            f"threads still running at the end of the run: {_describe(leaked)}. A "
            "module- or session-scoped fixture must stop and join its threads.",
            pytrace=False,
        )


# --------------------------------------------------------------------------- #
# Loopback HTTP fakes
# --------------------------------------------------------------------------- #

#: How long a fake server's handlers get to finish when it is closed.
_HANDLER_JOIN_SECONDS = 10.0


class LoopbackHTTPServer(ThreadingHTTPServer):
    """A threaded loopback HTTP fake whose handler threads are all joined on close.

    ``ThreadingHTTPServer`` runs each handler in a daemon thread that
    ``server_close`` never joins, so a handler still working when its test ends
    (one replying after its client timed out, say) runs on into the next test
    and its ``BrokenPipeError`` report lands in that test's stderr. This server
    keeps every handler thread, and :meth:`close` waits for them.
    """

    def __init__(
        self, handler: type[BaseHTTPRequestHandler], on_close: Callable[[], None] | None = None
    ) -> None:
        """Bind ``handler`` on a free loopback port; ``on_close`` runs first on close.

        ``on_close`` is where a fake releases the handlers it holds back (an
        injected delay, say), so closing does not wait the delay out.
        """
        super().__init__(("127.0.0.1", 0), handler)
        self.on_close = on_close
        self.handler_threads: list[threading.Thread] = []
        self._serve_thread: threading.Thread | None = None
        self._closed = False

    @property
    def base_url(self) -> str:
        """``http://127.0.0.1:<port>``."""
        return f"http://127.0.0.1:{self.server_address[1]}"

    def start(self) -> None:
        """Serve requests on a background thread."""
        self._serve_thread = threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._serve_thread.start()

    def process_request(self, request: Any, client_address: Any) -> None:
        """Handle the connection on a new thread, kept for :meth:`close` to join."""
        thread = threading.Thread(
            target=self.process_request_thread, args=(request, client_address), daemon=True
        )
        self.handler_threads.append(thread)
        thread.start()

    def close(self, timeout: float = _HANDLER_JOIN_SECONDS) -> None:
        """Stop serving, then wait up to ``timeout`` seconds for every handler.

        Closing again does nothing.

        Raises:
            AssertionError: a handler is still running after the wait.
        """
        if self._closed:
            return
        self._closed = True
        if self.on_close is not None:
            self.on_close()
        if self._serve_thread is not None:
            self.shutdown()
            self._serve_thread.join(timeout)
        self.server_close()
        deadline = time.monotonic() + timeout
        for thread in self.handler_threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        running = [t.name for t in self.handler_threads if t.is_alive()]
        assert not running, f"fake HTTP handlers still running when closed: {running}"


class LoopbackHTTP(Protocol):
    """The type of the :func:`loopback_http` fixture."""

    def __call__(
        self, handler: type[BaseHTTPRequestHandler], on_close: Callable[[], None] | None = None
    ) -> LoopbackHTTPServer:
        """Start a :class:`LoopbackHTTPServer` for ``handler``; it closes with the test."""
        ...


@pytest.fixture
def loopback_http() -> Iterator[LoopbackHTTP]:
    """Start loopback HTTP fakes that are closed, handlers joined, when the test ends."""
    servers: list[LoopbackHTTPServer] = []

    def start(
        handler: type[BaseHTTPRequestHandler], on_close: Callable[[], None] | None = None
    ) -> LoopbackHTTPServer:
        """Start a fake for ``handler`` and register it for closing."""
        server = LoopbackHTTPServer(handler, on_close=on_close)
        servers.append(server)
        server.start()
        return server

    yield start
    for server in reversed(servers):
        server.close()


# --------------------------------------------------------------------------- #
# Git isolation
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _no_inherited_git_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop inherited ``GIT_*`` variables, so a test's git never reaches the real repository.

    A git hook that runs the tests runs them with ``GIT_DIR`` and
    ``GIT_INDEX_FILE`` set for the commit in progress. Left in place, a test's
    ``git init`` in a temporary directory re-initialises that repository instead;
    from a worktree it writes ``core.bare = true`` into the shared ``.git/config``
    and breaks the main checkout. A test that needs a ``GIT_*`` variable sets it
    itself.
    """
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)


def _load_lock_order_recorder() -> ModuleType | None:
    """Import ``tests/lock_order_recorder.py`` by path (test directories are not packages).

    ``None`` when this conftest is a copy running outside the repository (tests of the fixtures
    here copy it into a temporary directory), where there is no recorder to load. In the
    repository itself ``tests/test_lock_order_recorder.py`` fails if the recorder is not active.
    """
    path = Path(__file__).resolve().parent / "tests" / "lock_order_recorder.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("lock_order_recorder", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


_LOCK_ORDER = _load_lock_order_recorder()
_LOCK_RECORDER = None if _LOCK_ORDER is None else _LOCK_ORDER.Recorder()


def _fail_on_lock_order(violations: list[str]) -> None:
    """Fail the current test or teardown if any lock-order violation was recorded."""
    if violations:
        pytest.fail("lock order:\n" + "\n".join(violations), pytrace=False)


@pytest.fixture(scope="session", autouse=True)
def _lock_order_installed() -> Iterator[None]:
    """Record every write transaction and repository thread lock for the whole run."""
    if _LOCK_ORDER is None or _LOCK_RECORDER is None:
        yield
        return
    patch = pytest.MonkeyPatch()
    _LOCK_ORDER.install(_LOCK_RECORDER, patch)
    yield
    patch.undo()
    # What a module or session fixture did while being torn down after the last test.
    _fail_on_lock_order(_LOCK_RECORDER.take_violations())


@pytest.fixture(autouse=True)
def _lock_order_held(_lock_order_installed: None) -> Iterator[None]:
    """Fail a test in which a thread took write locks in a forbidden or an opposite order.

    See ``tests/lock_order_recorder.py`` for what is recorded and the two rules. The check
    runs at teardown, from what was recorded, because package code may catch broadly. It also
    reports what a module or session fixture did during its setup for this test, or during
    its teardown after the test before; nothing recorded is discarded unreported.
    """
    if _LOCK_RECORDER is None:
        yield
        return
    _LOCK_RECORDER.start_test()
    yield
    _fail_on_lock_order(_LOCK_RECORDER.take_violations())
