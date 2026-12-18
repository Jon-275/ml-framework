"""CLI surface for foreground scheduling, releases and pinned active batch scoring.

``schedule-start`` is a daemon loop. A tick that meets a busy workspace job
lock, or any other transient error, is skipped and retried with a bounded,
jittered backoff; the loop keeps running and the first failure of a streak is
notified as ``tick_failed``. The loop turns itself off (``daemon_enabled``
false) only on an operator's stop (``schedule-stop``, SIGTERM, Ctrl-C,
``--max-ticks``) or a fatal error (:func:`classify_tick_error`), which it
notifies as ``scheduler_stopped`` before it exits.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import signal
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Literal

from ml_adapters.control import LockBusyError, coordinator_lock
from ml_adapters.registry import ReleaseRegistry
from ml_contracts import (
    ModelContract,
    PromotionPolicy,
    RetrainingNotice,
    RetrainingNotifier,
    canonical_digest,
)
from ml_contracts.cli_convention import CLIError, EnvelopeArgumentParser
from ml_contracts.retraining import deliver

from .notifiers import build_notifier, delivery_timeout, load_notifier_config
from .releases import freeze_reference, promote_run, rollback
from .scheduling import Lease, Scheduler, load_schedule, safe_text
from .serving import score_active

logger = logging.getLogger(__name__)

#: Longest wait between daemon ticks while ticks keep failing, in seconds.
TICK_BACKOFF_MAX_SECONDS = 300.0
#: Exit status of a daemon that ended a hung job (``max_runtime_seconds``), so
#: its supervisor restarts it; the loop stays enabled (``EX_TEMPFAIL``).
TIMEOUT_EXIT_STATUS = 75

#: The commands that run jobs, and so send notices through the configured notifiers.
NOTIFYING_COMMANDS = frozenset({"schedule-tick", "schedule-run", "schedule-start"})

#: Primary SQLite result codes a retry cannot fix: SQLITE_PERM, SQLITE_READONLY,
#: SQLITE_CORRUPT, SQLITE_CANTOPEN, SQLITE_NOTADB.
_PERMANENT_SQLITE_CODES = frozenset({3, 8, 11, 14, 26})

#: Tries of the daemon's shutdown write (turning its switch off).
SHUTDOWN_WRITE_TRIES = 3
#: Seconds between those tries: with the database's busy timeout per try, a
#: stop stays well inside a supervisor's stop timeout (systemd: 90 s).
SHUTDOWN_RETRY_PAUSE_SECONDS = 0.5

#: How a tick error is handled: wait and retry, or stop the daemon.
TickErrorClass = Literal["busy", "transient", "fatal"]

#: Each command and its one-line help.
COMMANDS: dict[str, str] = {
    "schedule-add": "register a schedule from a JSON schedule spec",
    "schedule-tick": "run every schedule occurrence that is due, once",
    "schedule-run": "run the due occurrences of one schedule, once",
    "schedule-start": "run the scheduler in the foreground until stopped",
    "schedule-stop": "ask a running scheduler to stop after its current tick",
    "schedule-status": "show every schedule and its recent occurrences",
    "schedule-pause": "pause one schedule (its occurrences are not run)",
    "schedule-resume": "resume a paused schedule",
    "freeze-reference": "print a development contract pinned to a reviewed draft baseline",
    "activate": "promote a finished training run to the model's active release",
    "active-model": "show the active release of a model",
    "rollback": "make the model's previous release active again",
    "score-active": "score a snapshot with the model's active release",
}


def aware(text: str) -> datetime:
    """An ISO 8601 timestamp with its timezone (argparse type)."""
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include its timezone")
    return value


def _seconds(text: str) -> float:
    """A poll interval of 0.1 to 60 seconds (argparse type)."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, got {text!r}") from None
    if not 0.1 <= value <= 60:
        raise argparse.ArgumentTypeError(f"must be 0.1 to 60 seconds, got {text}")
    return value


def _positive(text: str) -> int:
    """A whole number of at least 1 (argparse type)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def add_commands(sub: argparse._SubParsersAction[EnvelopeArgumentParser]) -> None:
    """Add the scheduling, release and active-scoring commands to ``sub``."""
    for name in sorted(COMMANDS):
        parser = sub.add_parser(name, help=COMMANDS[name], description=COMMANDS[name] + ".")
        if name == "schedule-add":
            parser.add_argument(
                "--config",
                type=Path,
                required=True,
                help="schedule spec (JSON ScheduleSpec or JobScheduleSpec)",
            )
            parser.add_argument(
                "--replace",
                action="store_true",
                help="replace a schedule with the same id (its pending occurrences are dropped)",
            )
        if name in {"schedule-tick", "schedule-run", "schedule-start"}:
            parser.add_argument(
                "--notifier-config",
                type=Path,
                help=(
                    "notifier settings (JSON NotifierConfig; default: the ML_DELIVERY_NOTIFY_* "
                    "environment variables, else the log only)"
                ),
            )
        if name in {"schedule-tick", "schedule-run"}:
            parser.add_argument(
                "--at",
                type=aware,
                help="the time to run as of (ISO 8601 with timezone; default now)",
            )
        if name in {"schedule-run", "schedule-pause", "schedule-resume"}:
            parser.add_argument("--schedule-id", required=True, help="the schedule's id")
        if name == "schedule-start":
            parser.add_argument(
                "--poll-seconds",
                type=_seconds,
                default=5,
                help="seconds between ticks, 0.1 to 60 (default 5)",
            )
            parser.add_argument(
                "--max-ticks", type=_positive, help="stop after this many ticks (default: never)"
            )
        if name in {"activate", "freeze-reference"}:
            parser.add_argument(
                "--model", type=Path, required=True, help="model contract (JSON) of the run"
            )
            parser.add_argument(
                "--policy", type=Path, required=True, help="promotion policy (JSON)"
            )
            parser.add_argument("--run-id", required=True, help="the finished training run")
            if name == "activate":
                parser.add_argument(
                    "--operation-id", help="idempotency id of this activation (default: derived)"
                )
        if name in {"active-model", "rollback", "score-active"}:
            parser.add_argument("--model-id", required=True, help="the model's id")
        if name == "rollback":
            parser.add_argument(
                "--operation-id", required=True, help="idempotency id of this rollback"
            )
        if name == "score-active":
            parser.add_argument("--snapshot", required=True, help="the snapshot to score")
            parser.add_argument("--run-id", required=True, help="id of the new scoring batch")
            parser.add_argument(
                "--origin",
                type=aware,
                help="forecast origin (ISO 8601 with timezone; forecasting models only)",
            )


def _contracts(args: argparse.Namespace) -> tuple[ModelContract, PromotionPolicy]:
    """The ``--model`` and ``--policy`` contracts.

    Raises:
        CLIError: a file holds another kind of contract.
    """
    from .cli import load_model_contract, load_policy_contract

    return load_model_contract(args.model), load_policy_contract(args.policy)


def execute(args: argparse.Namespace) -> None:
    """Run one of :data:`COMMANDS` and print its JSON result."""
    name = args.command
    workspace = args.workspace
    if name == "freeze-reference":
        model, policy = _contracts(args)
        print(freeze_reference(workspace, model, policy, args.run_id).model_dump_json(indent=2))
    elif name == "activate":
        model, policy = _contracts(args)
        print(
            promote_run(workspace, model, policy, args.run_id, args.operation_id).model_dump_json(
                indent=2
            )
        )
    elif name == "rollback":
        print(rollback(workspace, args.model_id, args.operation_id).model_dump_json(indent=2))
    elif name == "active-model":
        registry = ReleaseRegistry(workspace / "control.sqlite")
        active = registry.active(args.model_id)
        output: dict[str, object] = {"active": active.model_dump(mode="json") if active else None}
        if active:
            try:
                registry.authorized_release(args.model_id, active.release_id)
            except (ValueError, OSError):
                output["warning"] = (
                    "Scoring blocked. Review the release or restore a verified version."
                )
        print(json.dumps(output, indent=2))
    elif name == "score-active":
        print(
            score_active(
                workspace, args.model_id, args.snapshot, args.run_id, args.origin
            ).model_dump_json(indent=2)
        )
    else:
        scheduler = _scheduler(args)
        if name == "schedule-add":
            spec = load_schedule(args.config.read_bytes())
            scheduler.register(spec, replace=args.replace)
            print(json.dumps({"registered": spec.schedule_id}))
        elif name == "schedule-stop":
            scheduler.running(False)
            print(json.dumps({"daemon_enabled": False, "enabled": False}))
        elif name == "schedule-status":
            print(json.dumps(scheduler.status(), indent=2))
        elif name in {"schedule-pause", "schedule-resume"}:
            scheduler.enable(args.schedule_id, name == "schedule-resume")
            print(
                json.dumps({"schedule_id": args.schedule_id, "enabled": name == "schedule-resume"})
            )
        elif name in {"schedule-run", "schedule-tick"}:
            print(json.dumps(scheduler.tick(args.at, getattr(args, "schedule_id", None)), indent=2))
        elif name == "schedule-start":
            _configure_logging()
            _run_scheduler(scheduler, workspace, args.poll_seconds, args.max_ticks)
        else:
            raise CLIError("USAGE_ERROR", f"unknown command {name!r}")


def _scheduler(args: argparse.Namespace) -> Scheduler:
    """The workspace's scheduler with the configured notifiers (and, for the daemon, timeouts).

    Raises:
        CLIError: ``NOTIFIER_CONFIG_INVALID``, the notifier settings do not load.
    """
    if args.command not in NOTIFYING_COMMANDS:
        # Control commands send no notices, so a broken notifier setting must
        # not stop an operator from inspecting, pausing or stopping the work.
        return Scheduler(args.workspace)
    path = getattr(args, "notifier_config", None)
    try:
        config = load_notifier_config(path)
        notifier = build_notifier(config)
    except (OSError, ValueError) as error:
        raise CLIError(
            "NOTIFIER_CONFIG_INVALID", safe_text(error), field="notifier_config"
        ) from None
    try:
        return Scheduler(
            args.workspace,
            notifier=notifier,
            notify_timeout=delivery_timeout(config),
            # A one-shot tick or run is hung the same way the daemon is: its job
            # thread holds the workspace lock, so it exits 75 too.
            on_timeout=_exit_for_supervisor,
        )
    except Exception as error:  # nothing can run without the control database
        raise _unusable_control_database(error, notifier, delivery_timeout(config)) from None


def _unusable_control_database(
    error: Exception, notifier: RetrainingNotifier, timeout: float
) -> CLIError:
    """Notify ``scheduler_stopped`` straight to the receivers; the error to exit 2 with.

    The control database (corrupt, unreadable, too new) could not be opened,
    so the notice cannot be stored first: it is delivered directly, with the
    configured delivery timeout, before the command stops.
    """
    text = safe_text(error)
    logger.critical("the control database could not be opened: %s", text)
    notice = RetrainingNotice(
        event="failed",
        code="scheduler_stopped",
        job_id="scheduler",
        message=(
            f"the scheduler could not open its control database and did not start: {text}; "
            "fix or restore control.sqlite, then start it again"
        ),
    )
    undelivered = deliver(notifier, notice, timeout=timeout)
    if undelivered is not None:
        logger.critical("the scheduler_stopped notice was not delivered: %s", undelivered)
    return CLIError("CONTROL_DATABASE_UNUSABLE", text, field="workspace")


def _exit_for_supervisor(lease: Lease) -> None:
    """End the daemon after a hung job was timed out, so the job lock is freed.

    The hung job's thread cannot be stopped from Python, and while it lives it
    holds the workspace job lock, so no tick can run. The timeout is already
    recorded and its notice stored (and delivery attempted), so the process
    exits at once with :data:`TIMEOUT_EXIT_STATUS`; the loop stays enabled and
    a supervisor (systemd, Kubernetes) starts it again.
    """
    logger.error(
        "occurrence %s attempt %d ran past max_runtime_seconds; exiting with status %d so "
        "the supervisor restarts the scheduler",
        lease.occurrence_id,
        lease.attempt,
        TIMEOUT_EXIT_STATUS,
    )
    logging.shutdown()
    os._exit(TIMEOUT_EXIT_STATUS)


def _configure_logging() -> None:
    """Send INFO and above to standard error, unless logging is already configured."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            stream=sys.stderr,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )


def classify_tick_error(error: BaseException) -> TickErrorClass:
    """How the daemon handles an error raised by a tick.

    - ``busy``: another job holds the workspace job lock (or the host-wide
      cap). Nothing ran; wait and tick again.
    - ``fatal``: retrying cannot help and an operator must act: the control
      database is corrupt, not a database, read-only or cannot be opened, or
      the process lacks permission to its files.
    - ``transient``: anything else (a locked database, a full disk, a network
      error, a bug in one job): back off, notify, and tick again.
    """
    if isinstance(error, LockBusyError):
        return "busy"
    if isinstance(error, PermissionError):
        return "fatal"
    if isinstance(error, sqlite3.DatabaseError):
        if not isinstance(error, sqlite3.OperationalError):
            return "fatal"
        # An OperationalError is transient when the database is busy or
        # locked, but not when SQLite refuses the file for good.
        code = getattr(error, "sqlite_errorcode", None)
        if isinstance(code, int) and code & 0xFF in _PERMANENT_SQLITE_CODES:
            return "fatal"
    return "transient"


def tick_backoff(
    failures: int, poll_seconds: float, draw: float, ceiling: float = TICK_BACKOFF_MAX_SECONDS
) -> float:
    """The wait after ``failures`` failed ticks in a row: doubling from the poll, capped, jittered.

    The wait lies in ``[0.8 d, d]`` with
    ``d = min(max(ceiling, poll_seconds), poll_seconds * 2 ** (failures - 1))``.

    Raises:
        ValueError: ``failures`` is below 1 or ``draw`` is outside ``[0, 1)``.
    """
    if failures < 1:
        raise ValueError("failures start at 1")
    if not 0.0 <= draw < 1.0:
        raise ValueError("draw must be in [0, 1)")
    cap = max(ceiling, poll_seconds)
    delay = min(cap, poll_seconds * 2.0 ** min(failures - 1, 32))
    return delay * (1.0 - 0.2 * draw)


def _run_scheduler(
    scheduler: Scheduler,
    workspace: Path,
    poll_seconds: float,
    max_ticks: int | None,
    *,
    sleep: Callable[[float], None] | None = None,
    rng: random.Random | None = None,
) -> None:
    """Tick ``scheduler`` every ``poll_seconds`` until stopped, SIGTERM or ``max_ticks``.

    A busy job lock or a transient error skips that tick and backs off (see
    :func:`tick_backoff`); a fatal error stops the loop, turns it off and
    notifies ``scheduler_stopped``. The wait between ticks (up to
    :data:`TICK_BACKOFF_MAX_SECONDS`) ends at once on SIGTERM, so a
    supervisor's stop never waits out a backoff; the final delivery pass still
    runs. ``sleep`` (replacing that wait) and ``rng`` are for tests.

    Every control-database write the daemon makes outside a tick (turning
    its switch on at start and off at a normal stop) is classified the same
    way: a lock backs off and retries, a fatal failure notifies
    ``scheduler_stopped`` (directly when it cannot be stored) and exits 2.

    Raises:
        CLIError: a fatal failure (exit 2), after ``scheduler_stopped`` was notified.
    """
    draw = (rng or random.Random()).random
    with coordinator_lock(workspace / "daemon"):
        stopping = False
        # time.sleep resumes after a signal handler runs; an event wait does
        # not outlast the handler that sets it.
        wake = threading.Event()

        def request_stop(signum: int, frame: FrameType | None) -> None:
            """Stop after the current tick, waking the wait between ticks (SIGTERM handler)."""
            nonlocal stopping
            stopping = True
            wake.set()

        def pause(seconds: float) -> None:
            """Wait ``seconds``, or less once a stop is requested."""
            if sleep is not None:
                sleep(seconds)
            else:
                wake.wait(seconds)

        def control(
            what: str,
            write: Callable[[], object],
            tries: int | None,
            *,
            respect_stop: bool = True,
        ) -> bool:
            """Make one control-database write outside a tick, classified like a tick.

            A busy or transient failure retries with the tick backoff (for ever
            when ``tries`` is None, until a stop is requested); a fatal one
            notifies ``scheduler_stopped`` and ends the daemon with exit 2.
            With ``respect_stop=False`` (the shutdown write, made after a stop
            was requested) a stop does not end the retries, and each pause is a
            real :data:`SHUTDOWN_RETRY_PAUSE_SECONDS` sleep, not the wake event
            the stop already set, so all ``tries`` run within a bounded time.
            Returns whether the write succeeded.

            Raises:
                CLIError: the failure is fatal.
            """
            attempt = 0
            while True:
                try:
                    write()
                    return True
                except Exception as error:  # classified like a tick error
                    if classify_tick_error(error) == "fatal":
                        _stop_on_fatal(scheduler, error)
                        raise _fatal_exit(error) from None
                    attempt += 1
                    wait = tick_backoff(attempt, poll_seconds, draw())
                    logger.warning(
                        "%s failed (%s); retrying in %.1f s", what, safe_text(error), wait
                    )
                    if (respect_stop and stopping) or (tries is not None and attempt >= tries):
                        logger.error("%s gave up after %d tries", what, attempt)
                        return False
                    if respect_stop:
                        pause(wait)
                    elif sleep is not None:
                        sleep(SHUTDOWN_RETRY_PAUSE_SECONDS)
                    else:
                        time.sleep(SHUTDOWN_RETRY_PAUSE_SECONDS)

        previous_handler = signal.signal(signal.SIGTERM, request_stop)
        owed: list[tuple[str, RetrainingNotice]] = []
        try:
            # Read the switch once, then claim it only if nothing changed it:
            # a schedule-stop while the start waits for the database wins.
            seen: list[int] = []
            if not control(
                "reading the daemon switch", lambda: seen.append(scheduler.switch()[1]), None
            ):
                return
            claimed: list[bool] = []
            if not control(
                "turning the daemon switch on",
                lambda: claimed.append(scheduler.claim_running(seen[0])),
                None,
            ):
                return
            if not claimed[0]:
                logger.warning(
                    "schedule-stop was requested while the scheduler was starting; "
                    "it ran no job and stays stopped"
                )
                print(json.dumps({"tick": "not-started", "reason": "stopped"}), flush=True)
                return
            ticks = 0
            failures = 0
            streak: str | None = None
            noticed = False
            while not stopping:
                wait = poll_seconds
                try:
                    # Reading the switch touches control.sqlite too, so it is
                    # guarded like the tick: a locked database backs off.
                    if not scheduler.running():
                        break
                    outcomes = scheduler.tick(
                        stop_when_disabled=True, stop_requested=lambda: stopping
                    )
                except Exception as error:  # classified: skip and retry, or stop
                    kind = classify_tick_error(error)
                    if kind == "fatal":
                        _stop_on_fatal(scheduler, error)
                        raise _fatal_exit(error) from None
                    failures += 1
                    if streak is None:
                        streak, noticed = datetime.now(UTC).isoformat(), False
                    wait = tick_backoff(failures, poll_seconds, draw())
                    text = _tick_failed(error, kind, failures, wait)
                    if kind != "busy" and not noticed:
                        noticed = True
                        notice = RetrainingNotice(
                            event="failed",
                            code="tick_failed",
                            job_id="scheduler",
                            final=False,
                            message=(
                                f"scheduler tick failed: {text}; the daemon retries with backoff"
                            ),
                        )
                        owed.append(
                            ("ntc-tick-" + canonical_digest({"streak": streak})[:32], notice)
                        )
                else:
                    if failures:
                        logger.info("scheduler tick succeeded after %d failed tick(s)", failures)
                    failures, streak = 0, None
                    print(json.dumps({"outcomes": outcomes}), flush=True)
                owed = _settle_notices(scheduler, owed, delivered=failures == 0)
                ticks += 1
                if stopping or (max_ticks is not None and ticks >= max_ticks):
                    break
                pause(wait)
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            # One last delivery of anything still pending (an owed notice is
            # stored first), each send bounded by the notifier timeout, so a
            # --max-ticks, a stop or a fatal error does not strand a notice.
            _settle_notices(scheduler, owed, delivered=False)
        # A normal stop turns the switch off, classified like any other write:
        # a fatal failure here is notified and exits 2; a lock is retried a
        # few times, then the daemon exits leaving the switch as it was.
        control(
            "turning the daemon switch off",
            lambda: scheduler.running(False),
            SHUTDOWN_WRITE_TRIES,
            respect_stop=False,
        )


def _fatal_exit(error: BaseException) -> CLIError:
    """The exit-2 error a fatal daemon failure ends with (``scheduler_stopped`` was notified)."""
    code = (
        "CONTROL_DATABASE_UNUSABLE"
        if isinstance(error, sqlite3.DatabaseError)
        else "SCHEDULER_STOPPED"
    )
    return CLIError(code, f"the scheduler stopped on a fatal error: {safe_text(error)}")


def _tick_failed(error: Exception, kind: TickErrorClass, failures: int, wait: float) -> str:
    """Print and log a skipped tick; return the error as text safe to notify.

    A busy lock is normal contention and is only logged (its message is fixed
    text naming the holder: pid, host, lock file).
    """
    text = str(error) if isinstance(error, LockBusyError) else safe_text(error)
    print(
        json.dumps({"tick": "skipped", "reason": kind, "failures": failures, "retry_in": wait}),
        flush=True,
    )
    if kind == "busy":
        logger.warning("scheduler tick skipped (%s); retrying in %.1f s", text, wait)
    else:
        logger.error("scheduler tick failed (%s); retrying in %.1f s", text, wait)
    return text


def _settle_notices(
    scheduler: Scheduler,
    owed: list[tuple[str, RetrainingNotice]],
    *,
    delivered: bool,
) -> list[tuple[str, RetrainingNotice]]:
    """Store the owed ``tick_failed`` notices, and deliver pending notices after a failed tick.

    Storing can fail for the same reason the tick did (a locked database, a
    full disk); that must not end the daemon, so the notice stays owed and is
    retried after the next tick, under the same id. Pending notices are then
    delivered here (delivery needs no job lock) after a failed or busy tick,
    which delivered none, and whenever this call stored a notice, so a
    recovery tick never leaves it waiting for the next one; a good tick
    (``delivered``) that stored nothing already delivered.

    Returns:
        The notices still owed, oldest first (one per failure streak).
    """
    stored = False
    try:
        while owed:
            notice_id, notice = owed[0]
            scheduler.notify(notice, notice_id=notice_id)
            owed = owed[1:]
            stored = True
        if stored or not delivered:
            scheduler.deliver_notices()
    except Exception as error:  # retried after the next tick
        logger.error("the tick_failed notice was not stored or sent: %s", safe_text(error))
    return owed


def _stop_on_fatal(scheduler: Scheduler, error: Exception) -> None:
    """Turn the loop off and notify ``scheduler_stopped`` before a fatal error ends the daemon.

    The fatal error is often the control database itself (read-only, corrupt,
    gone), so turning the switch off and storing the notice are attempted
    separately, and a notice that cannot be stored is delivered straight to
    the receivers, with the scheduler's delivery timeout, rather than lost.
    """
    text = safe_text(error)
    logger.critical("scheduler stopped on a fatal error: %s", text)
    notice = RetrainingNotice(
        event="failed",
        code="scheduler_stopped",
        job_id="scheduler",
        message=(
            f"the scheduler daemon stopped on a fatal error and turned itself off: "
            f"{text}; fix the cause, then run schedule-start again"
        ),
    )
    try:
        scheduler.running(False)
    except Exception as switch_error:  # the notice below must still go out
        logger.critical("the daemon switch could not be turned off: %s", safe_text(switch_error))
    try:
        scheduler.notify(notice)
    except Exception as store_error:  # the control database itself may be the problem
        logger.critical(
            "the scheduler_stopped notice could not be stored (%s); delivering it directly",
            safe_text(store_error),
        )
        undelivered = deliver(scheduler.notifier, notice, timeout=scheduler.notify_timeout)
        if undelivered is not None:
            logger.critical("the scheduler_stopped notice was not delivered: %s", undelivered)
