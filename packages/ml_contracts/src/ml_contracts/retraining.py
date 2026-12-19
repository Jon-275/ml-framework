"""The one retraining policy, its failure codes and the notifier every retraining path uses.

:class:`RetrainingConfig` says when a retrain may run (``min_samples`` new
labelled rows), what counts as drift (``drift_psi_threshold``,
``drift_share_threshold`` and ``drift_alpha``, read by every drift check through
``gtm_models.drift_stats.DriftPolicy``), how a failed attempt retries (bounded
exponential backoff with jitter, then stop), how long a worker owns a claimed
job (``lease_seconds``), how long one attempt may run (``max_runtime_seconds``)
and how many missed occurrences one catch-up may record
(``max_catch_up_occurrences``).
``ml_delivery.scheduling.Scheduler`` and ``gtm_models.retraining`` both take it;
there is no other retraining configuration in ``ml_contracts`` or
``ml_delivery``. (``gtm_models.closed_loop`` and ``gtm_models.sla`` still set
their own gates; they move here in a later change.)

Every skip and failure is reported as a :class:`RetrainingNotice` with a
:data:`RetrainingCode` to a :class:`RetrainingNotifier`. The default notifier,
:class:`LogNotifier`, writes it to the ``ml_contracts.retraining`` logger;
the scheduler also keeps every attempt and its code in ``control.sqlite``.
"""

from __future__ import annotations

import logging
import threading
from typing import Annotated, ClassVar, Literal, Protocol, Self

from pydantic import AwareDatetime, Field, model_validator

from .base import Contract, NonEmpty, SafeValueError

logger = logging.getLogger(__name__)

#: Why a retrain did not complete.
#:
#: - ``min_samples``: skipped; fewer new labelled rows than ``min_samples``.
#: - ``no_new_data``: skipped; no released observations, or the same rows,
#:   configuration and runtime as the last completed retrain. A healthy skip,
#:   still notified, so a notifier that hears nothing knows the scheduler stalled.
#: - ``train_failed``: the attempt raised; it retries after a backoff.
#: - ``record_failed``: the attempt ran but its result could not be recorded;
#:   it retries after a backoff.
#: - ``lease_expired``: the worker holding the job stopped renewing its lease
#:   (it crashed or hung); another worker takes the job over.
#: - ``lease_lost``: this worker found its lease taken over and stopped
#:   before writing anything more.
#: - ``attempts_exhausted``: the last of ``max_attempts`` failed; no retry follows.
#: - ``timeout``: the attempt ran longer than ``max_runtime_seconds``; it is
#:   failed and its lease released, and it retries after a backoff.
#: - ``job_failed``: a scheduled job that is not a retrain (an SLA check, an
#:   outbox drain) raised or reported a failure; it retries after a backoff.
#: - ``schedule_invalid``: a stored schedule could not be planned (it no longer
#:   validates, or its catch-up is too long); the other schedules still run.
#: - ``tick_failed``: a whole scheduler tick raised an unexpected error; the
#:   daemon backs off and ticks again.
#: - ``scheduler_stopped``: the daemon met a fatal error and turned itself off;
#:   an operator must fix the cause and start it again.
RetrainingCode = Literal[
    "min_samples",
    "no_new_data",
    "train_failed",
    "record_failed",
    "lease_expired",
    "lease_lost",
    "attempts_exhausted",
    "timeout",
    "job_failed",
    "schedule_invalid",
    "tick_failed",
    "scheduler_stopped",
]


class RetrainingConfig(Contract):
    """When a retrain runs, how it retries, and how long a worker owns it.

    Attributes:
        min_samples: Fewest new labelled rows since the last completed retrain.
            With fewer the retrain is skipped with code ``min_samples``.
        max_attempts: Attempts per scheduled job, the first included. After the
            last failure the job stops with code ``attempts_exhausted``.
        backoff_initial_seconds: Delay after the first failed attempt.
        backoff_multiplier: Growth of the delay per further failure.
        backoff_max_seconds: Ceiling of the delay.
        backoff_jitter: Share of the delay drawn at random, below 1: the delay
            after attempt ``n`` lies in ``[d * (1 - jitter), d]`` with
            ``d = min(max, initial * multiplier ** (n - 1))``, so it is never 0.
        lease_seconds: How long a worker owns a claimed job without renewing
            it. A running worker renews every third of it; a crashed worker's
            job is taken over once it lapses.
        max_runtime_seconds: Longest one attempt may run. A live but hung
            job keeps renewing its lease, so the lease alone never frees it;
            past this the attempt is failed with code ``timeout``, notified,
            and retried after a backoff. It is checked at every lease renewal,
            so it takes effect within a third of ``lease_seconds``.
        max_catch_up_occurrences: Most missed occurrences one schedule may
            record in a single catch-up. A schedule whose start lies further
            back is refused with code ``schedule_invalid`` (narrow its start).
        drift_psi_threshold: Smallest PSI of a feature or of the scores that
            counts as drift (0.1, the conventional "moderate shift"). The PSI
            must also be significant against its permutation null.
        drift_share_threshold: Smallest absolute change of a share (a
            feature's missing share, a positive rate) that counts as drift.
            It must also be significant in a two-proportion test.
        drift_alpha: Family-wise significance level of one model's drift
            tests, Holm-corrected across its features, their missing shares
            and its scores.
        drift_min_samples: Fewest rows on each side of a drift window (present
            values, for PSI) before drift is tested. It is the drift window's
            own minimum, never ``min_samples`` (the retrain label minimum): a
            book scoring 60 accounts a run is still watched. Below it a window
            is reported as too few decisions to test, never as no drift; a
            dead feed is reported at any size.
        drift_reference_wait_days: How long a run may hold back a version's
            drift reference with decisions still queued in the CRM outbox
            before a data-pipeline warning names it. The reference is the
            version's first qualifying window by serve order, so it waits for
            every run served before it to deliver; drift is not judged
            meanwhile.
    """

    #: The drift fields came after schedules were saved: at their defaults they
    #: are left out of :meth:`digest`, so an unchanged schedule keeps the
    #: config digest it was registered under (``Scheduler.register`` refuses a
    #: changed one). A drift field that is set is digested.
    DIGEST_OMITS_WHEN_UNSET: ClassVar[frozenset[str]] = frozenset(
        {
            "drift_psi_threshold",
            "drift_share_threshold",
            "drift_alpha",
            "drift_min_samples",
            "drift_reference_wait_days",
        }
    )

    kind: Literal["retraining"] = "retraining"
    min_samples: Annotated[int, Field(ge=0)] = 100
    max_attempts: Annotated[int, Field(ge=1, le=10)] = 3
    backoff_initial_seconds: Annotated[float, Field(gt=0, le=86_400)] = 60.0
    backoff_multiplier: Annotated[float, Field(ge=1, le=10)] = 2.0
    backoff_max_seconds: Annotated[float, Field(gt=0, le=604_800)] = 3_600.0
    backoff_jitter: Annotated[float, Field(ge=0, lt=1)] = 0.2
    lease_seconds: Annotated[int, Field(ge=10, le=86_400)] = 900
    max_runtime_seconds: Annotated[int, Field(ge=60, le=604_800)] = 14_400
    max_catch_up_occurrences: Annotated[int, Field(ge=1, le=100_000)] = 10_000
    drift_psi_threshold: Annotated[float, Field(ge=0, le=10)] = 0.1
    drift_share_threshold: Annotated[float, Field(ge=0, lt=1)] = 0.1
    drift_alpha: Annotated[float, Field(gt=0, lt=1)] = 0.05
    drift_min_samples: Annotated[int, Field(ge=1, le=1_000_000)] = 30
    drift_reference_wait_days: Annotated[float, Field(gt=0, le=365)] = 7.0

    @model_validator(mode="after")
    def bounded_backoff(self) -> Self:
        """The ceiling is at least the first delay."""
        if self.backoff_max_seconds < self.backoff_initial_seconds:
            raise SafeValueError("backoff_max_seconds must be at least backoff_initial_seconds")
        return self

    def backoff_seconds(self, attempt: int, draw: float) -> float:
        """The delay before the attempt after failed attempt ``attempt``.

        Args:
            attempt: The number of the attempt that failed, from 1.
            draw: A uniform random number in ``[0, 1)``; the caller owns the
                random source, so a test can fix it.

        Raises:
            ValueError: ``attempt`` is below 1 or ``draw`` is outside ``[0, 1)``.
        """
        if attempt < 1:
            raise SafeValueError("attempt numbers start at 1")
        if not 0.0 <= draw < 1.0:
            raise SafeValueError("draw must be in [0, 1)")
        exponent = min(attempt - 1, 64)
        ceiling = min(
            self.backoff_max_seconds,
            self.backoff_initial_seconds * self.backoff_multiplier**exponent,
        )
        return ceiling * (1.0 - self.backoff_jitter * draw)


class RetrainingNotice(Contract):
    """One retraining event a notifier is told about.

    Attributes:
        event: ``completed``, ``skipped`` (a gate stopped it) or ``failed``.
        code: Why it did not complete; ``None`` only for ``completed``.
        job_id: The schedule or model being retrained.
        run_id: The scheduled occurrence or run, when there is one.
        attempt: The attempt number (0 for a skip before any attempt).
        final: No retry follows this notice.
        next_attempt_at: When the next attempt may start, for a failure that retries.
        message: What happened, in words.
        metrics: Numbers behind the event (scores, row counts).
        notice_id: The id the scheduler's durable notice outbox gave it. A
            notice can be delivered more than once (at-least-once), so a
            receiver drops repeats by this id; ``None`` for a notice that was
            never stored.
    """

    kind: Literal["retraining-notice"] = "retraining-notice"
    event: Literal["completed", "skipped", "failed"]
    code: RetrainingCode | None = None
    job_id: NonEmpty
    run_id: NonEmpty | None = None
    attempt: Annotated[int, Field(ge=0)] = 0
    final: bool = True
    next_attempt_at: AwareDatetime | None = None
    message: NonEmpty
    metrics: dict[NonEmpty, float] = Field(default_factory=dict)
    notice_id: NonEmpty | None = None

    @model_validator(mode="after")
    def coded_unless_completed(self) -> Self:
        """A skip or failure always carries a code; a completion carries none."""
        if (self.event == "completed") != (self.code is None):
            raise SafeValueError("skipped and failed notices need a code; completed has none")
        if self.final and self.next_attempt_at is not None:
            raise SafeValueError("a final notice has no next attempt")
        return self


class RetrainingNotifier(Protocol):
    """Where retraining notices go: logs, a pager, a chat channel or a test fake."""

    def notify(self, notice: RetrainingNotice) -> None:
        """Deliver ``notice``; raising is allowed and is recorded by the caller."""
        ...


class LogNotifier:
    """The default notifier: failures at ERROR, skips at INFO, completions at INFO."""

    def __init__(self, log: logging.Logger | None = None) -> None:
        """Log to ``log``, or to the ``ml_contracts.retraining`` logger."""
        self.log = log or logger

    def notify(self, notice: RetrainingNotice) -> None:
        """Write ``notice`` as one log line with its code and job."""
        level = logging.ERROR if notice.event == "failed" else logging.INFO
        self.log.log(
            level,
            "retraining %s [%s] job=%s run=%s attempt=%d final=%s next=%s notice=%s: %s",
            notice.event,
            notice.code or "-",
            notice.job_id,
            notice.run_id or "-",
            notice.attempt,
            notice.final,
            notice.next_attempt_at.isoformat() if notice.next_attempt_at else "-",
            notice.notice_id or "-",
            notice.message,
        )


#: How long :func:`deliver` waits for a notifier by default, in seconds.
DEFAULT_NOTIFY_TIMEOUT_SECONDS = 30.0


def deliver(
    notifier: RetrainingNotifier,
    notice: RetrainingNotice,
    *,
    timeout: float | None = DEFAULT_NOTIFY_TIMEOUT_SECONDS,
) -> str | None:
    """Send ``notice``; return the notifier's error as text instead of raising it.

    A notifier that fails must not undo or hide the retraining decision, so the
    caller records the returned error next to the decision. The error is also
    logged, so a broken notifier is never silent.

    A notifier that hangs must not hold the scheduler (and its workspace job
    lock) either, so with a ``timeout`` the call runs on a daemon thread and is
    abandoned after ``timeout`` seconds, reported as a ``TimeoutError``. The
    abandoned call may still complete later; a durable caller therefore keeps
    the notice and may send it again (at-least-once). ``None`` waits forever.

    Raises:
        ValueError: ``timeout`` is not positive.
    """
    if timeout is not None and not timeout > 0:
        raise SafeValueError("timeout must be positive")
    if timeout is None:
        try:
            notifier.notify(notice)
        except Exception as error:  # recorded by the caller and logged here
            return _undelivered(notice, error)
        return None
    errors: list[Exception] = []
    completed = False

    def send() -> None:
        """Call the notifier, keeping any error for the waiting caller."""
        nonlocal completed
        try:
            notifier.notify(notice)
        except Exception as error:  # handed to the caller below
            errors.append(error)
        except BaseException:
            # Only the child thread translates abnormal exits. Caller interrupts propagate.
            errors.append(RuntimeError("notifier thread exited without completing"))
        else:
            completed = True

    worker = threading.Thread(target=send, name=f"notify-{notice.job_id}", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return _undelivered(
            notice, TimeoutError(f"the notifier did not return within {timeout:g} s")
        )
    if completed:
        return None
    failure = errors[0] if errors else RuntimeError("notifier thread exited without completing")
    return _undelivered(notice, failure)


def _undelivered(notice: RetrainingNotice, error: BaseException) -> str:
    """Log a failed delivery of ``notice`` and return it as bounded text."""
    message = f"{type(error).__name__}: {error}"[:2048]
    logger.error("retraining notifier failed for job %s: %s", notice.job_id, message)
    return message
