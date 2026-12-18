"""Native thread pools held at one thread, without rescanning the process on every call.

Fitting and predicting run with every BLAS and OpenMP pool limited to one
thread, so results do not depend on the machine's core count or on
``n_jobs`` (tests/test_one_algorithm_catalog.py and the determinism checks
rely on it).

``threadpoolctl.threadpool_limits`` finds those pools by walking every
shared library loaded in the process, each time it is entered. On macOS that
walk costs about 2 ms, and per-account scoring enters it once per account:
scoring 900 accounts spent more time finding the pools than predicting.
:func:`single_threaded` keeps one :class:`threadpoolctl.ThreadpoolController`
and only walks the libraries again when the set of imported modules has
changed, because a native library normally arrives with the import of the
extension module that needs it. A library loaded some other way (``ctypes``
with no new import) is picked up at the next import anywhere in the process.

``threadpoolctl`` comes with the ``tabular`` and ``forecast`` extras, not the
base install, so it is imported on first use: a base install can still import
the modules that use this (``forecast_models``'s seasonal forecaster needs
neither extra).
"""

from __future__ import annotations

import sys
import threading
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from threadpoolctl import ThreadpoolController

_lock = threading.Lock()
_controller: ThreadpoolController | None = None
_modules_seen = -1


def _controller_now() -> ThreadpoolController:
    """The controller for the libraries loaded now, rebuilt after any new import."""
    global _controller, _modules_seen
    with _lock:
        modules = len(sys.modules)
        if _controller is None or modules != _modules_seen:
            from threadpoolctl import ThreadpoolController

            _controller = ThreadpoolController()
            _modules_seen = modules
        return _controller


def single_threaded() -> AbstractContextManager[object]:
    """Limit every native thread pool to one thread for the ``with`` block, then restore it.

    The same limits as ``threadpool_limits(limits=1)``, found from a cached
    controller.
    """
    limiter: AbstractContextManager[object] = _controller_now().limit(limits=1)
    return limiter
