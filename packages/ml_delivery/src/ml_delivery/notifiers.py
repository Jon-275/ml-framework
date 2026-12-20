"""Where scheduler notices go: the log, a webhook and a command, set in a file or the environment.

The scheduler keeps every notice in its durable outbox (``control.sqlite``)
and hands it to the notifier built here; a notice that fails to deliver stays
queued and is retried. Each notifier has its own timeout, and the scheduler
also abandons any notifier call that outlasts its delivery timeout, so a hung
receiver never holds a tick.

Configuration, in order (the first one found wins; giving both a file and
notifier variables is refused as ambiguous):

1. ``--notifier-config FILE`` on the ``schedule-*`` commands, or the
   :data:`NOTIFY_CONFIG_ENV` variable naming that file: a JSON
   :class:`NotifierConfig`.
2. The variables :data:`NOTIFY_WEBHOOK_URL_ENV`, :data:`NOTIFY_COMMAND_ENV` and
   :data:`NOTIFY_TIMEOUT_ENV`.

The webhook bearer token is read only from :data:`NOTIFY_WEBHOOK_TOKEN_ENV`, never
from a file or the command line. The log notifier always runs, first, so a
notice is in the log even when every other receiver is down.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess  # nosec B404 - argv list, never a shell
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from ml_adapters.control import RunJournal
from ml_contracts import Contract, LogNotifier, RetrainingNotice, RetrainingNotifier
from ml_contracts.base import NonEmpty, SafeValueError
from ml_http import HTTPClient, RetryPolicy
from ml_http.transport import Response, Transport, UrllibTransport
from ml_http.urls import require_secure_url
from pydantic import Field

from .leases import _stamp

logger = logging.getLogger(__name__)

#: Most delivery attempts of one notice before it is kept as ``dead``.
MAX_NOTICE_ATTEMPTS = 50
#: Delay before the first redelivery of a notice; it doubles per attempt.
NOTICE_RETRY_INITIAL_SECONDS = 30.0
#: Longest delay between redeliveries of a notice.
NOTICE_RETRY_MAX_SECONDS = 3_600.0
#: Most notices one delivery pass sends.
NOTICE_BATCH = 100


#: A JSON :class:`NotifierConfig` file.
NOTIFY_CONFIG_ENV = "ML_DELIVERY_NOTIFY_CONFIG"
#: The webhook URL: ``https``, or ``http`` to a loopback host.
NOTIFY_WEBHOOK_URL_ENV = "ML_DELIVERY_NOTIFY_WEBHOOK_URL"
#: The webhook's bearer token (a secret: only ever from the environment).
NOTIFY_WEBHOOK_TOKEN_ENV = "ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN"  # nosec B105 - a variable name
#: The command, as a JSON array of arguments (no shell).
NOTIFY_COMMAND_ENV = "ML_DELIVERY_NOTIFY_COMMAND"
#: Seconds each receiver may take, for the variables above (default 10).
NOTIFY_TIMEOUT_ENV = "ML_DELIVERY_NOTIFY_TIMEOUT_SECONDS"

#: Seconds a receiver may take when no timeout is configured.
DEFAULT_TIMEOUT_SECONDS = 10.0

Timeout = Annotated[float, Field(gt=0, le=300)]


class WebhookSettings(Contract):
    """POST each notice as JSON to ``url``; a non-2xx answer is a failed delivery."""

    kind: Literal["webhook"] = "webhook"
    url: NonEmpty
    timeout_seconds: Timeout = DEFAULT_TIMEOUT_SECONDS


class CommandSettings(Contract):
    """Run ``argv`` with the notice as JSON on standard input; a nonzero exit is a failure."""

    kind: Literal["command"] = "command"
    argv: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    timeout_seconds: Timeout = DEFAULT_TIMEOUT_SECONDS


class NotifierConfig(Contract):
    """The notifiers a scheduler sends to, besides the log."""

    kind: Literal["notifier-config"] = "notifier-config"
    webhooks: tuple[WebhookSettings, ...] = ()
    commands: tuple[CommandSettings, ...] = ()


class WebhookNotifier:
    """Sends a notice to a webhook with the platform's HTTP client.

    The body is the notice's JSON; ``Idempotency-Key`` is its ``notice_id``,
    so a receiver can drop a repeat (delivery is at-least-once). A token is
    sent as ``Authorization: Bearer``, and then redirects are not followed.
    """

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: Transport[Response] | None = None,
    ) -> None:
        """Check ``url`` and build the client.

        Raises:
            InsecureURLError: ``url`` is not https (or http to a loopback host).
        """
        require_secure_url(url)
        self.url = url
        self._token = token
        self._client: HTTPClient[Response] = HTTPClient(
            transport or UrllibTransport(),
            retry=RetryPolicy(max_retries=1, deadline=timeout_seconds, backoff_base=0.25),
            timeout=timeout_seconds,
            max_bytes=64 * 1024,
        )

    def notify(self, notice: RetrainingNotice) -> None:
        """POST ``notice``.

        Raises:
            HTTPStatusError: the webhook answered with a non-2xx status (a
                redirect included: it is never followed).
            HTTPClientError: the call could not be completed in time.
        """
        headers = {"Content-Type": "application/json"}
        if notice.notice_id:
            headers["Idempotency-Key"] = notice.notice_id
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        response = self._client.send(
            "POST",
            self.url,
            headers=headers,
            body=notice.model_dump_json().encode(),
            idempotent=notice.notice_id is not None,
            credentials=self._token is not None,
            # A followed 301/302/303 turns the POST into a body-less GET whose
            # 200 would look delivered: a redirect is a failed delivery.
            follow_redirects=False,
        )
        response.raise_for_status()


class _PathRequired(RuntimeError):
    """The receiver must name its executable by absolute path."""


class CommandNotifier:
    """Runs a command for each notice, the notice's JSON on its standard input."""

    def __init__(self, argv: Sequence[str], *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS):
        """Keep the command; it runs without a shell, so arguments are never reparsed.

        Raises:
            ValueError: ``argv`` is empty.
        """
        if not argv:
            raise SafeValueError("a notify command needs at least the program")
        self.argv = tuple(argv)
        self.timeout_seconds = timeout_seconds

    def notify(self, notice: RetrainingNotice) -> None:
        """Run the command once.

        Raises:
            RuntimeError: the approved command failed or timed out.
        """
        if not os.path.isabs(self.argv[0]):
            raise _PathRequired("Notify command requires an absolute executable path")
        try:
            completed = subprocess.run(  # nosec B603 - operator-configured argv, no shell
                self.argv,
                env={"PATH": "/usr/bin:/bin"},
                input=notice.model_dump_json().encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Notify command timed out") from None
        except (OSError, ValueError):
            raise RuntimeError("Notify command could not start") from None
        if completed.returncode != 0:
            raise RuntimeError("Notify command failed")


class FanoutNotifier:
    """Sends each notice to every receiver; fails if any one of them failed.

    Every receiver is tried even when an earlier one fails. A retried notice
    goes to all of them again, so receivers see it at least once.
    """

    def __init__(self, receivers: Sequence[RetrainingNotifier]) -> None:
        """Send to ``receivers``, in order."""
        self.receivers = tuple(receivers)

    def notify(self, notice: RetrainingNotice) -> None:
        """Send ``notice`` to each receiver.

        Raises:
            RuntimeError: one or more receivers failed; only positions and categories
                are safe to log or persist.
        """
        failures = []
        for position, receiver in enumerate(self.receivers, 1):
            try:
                receiver.notify(notice)
            except _PathRequired:
                failures.append(f"Command receiver {position} requires an absolute executable path")
            except Exception:  # every receiver is tried; reported together
                kind = {
                    CommandNotifier: "Command",
                    WebhookNotifier: "Webhook",
                    LogNotifier: "Log",
                }.get(type(receiver), "Custom")
                failures.append(f"{kind} receiver {position} failed")
        if failures:
            # Leave room for the exception prefix in the scheduler's bounded message.
            shown = failures[:20]
            if len(failures) > len(shown):
                shown.append(f"{len(failures) - len(shown)} more failures omitted")
            raise RuntimeError("; ".join(shown))


def _timeout(text: str | None) -> float:
    """The receiver timeout from :data:`NOTIFY_TIMEOUT_ENV`.

    Raises:
        ValueError: it is not a number of seconds in (0, 300].
    """
    if text is None or not text.strip():
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(text)
    except ValueError:
        raise SafeValueError(f"{NOTIFY_TIMEOUT_ENV} must be a number of seconds") from None
    if not 0 < value <= 300:
        raise SafeValueError(f"{NOTIFY_TIMEOUT_ENV} must be above 0 and at most 300 seconds")
    return value


def _command(text: str) -> tuple[str, ...]:
    """The command argv from :data:`NOTIFY_COMMAND_ENV`, a JSON array of strings.

    Raises:
        ValueError: it is not a non-empty JSON array of non-empty strings.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        raise SafeValueError(
            f'{NOTIFY_COMMAND_ENV} must be a JSON array such as ["/opt/bin/notify", "arg"]'
        ) from None
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise SafeValueError(f"{NOTIFY_COMMAND_ENV} must be a non-empty JSON array of strings")
    return tuple(value)


def load_notifier_config(
    path: Path | None = None, environ: Mapping[str, str] | None = None
) -> NotifierConfig:
    """The notifier configuration from ``path``, :data:`NOTIFY_CONFIG_ENV` or the variables.

    Args:
        path: A ``--notifier-config`` file; wins over :data:`NOTIFY_CONFIG_ENV`.
        environ: The environment to read (default ``os.environ``).

    Raises:
        ValueError: the file and the notifier variables are both given, or a
            value is invalid.
        OSError: the file cannot be read.
    """
    env = os.environ if environ is None else environ
    file = path or (Path(env[NOTIFY_CONFIG_ENV]) if env.get(NOTIFY_CONFIG_ENV) else None)
    url = env.get(NOTIFY_WEBHOOK_URL_ENV) or None
    command = env.get(NOTIFY_COMMAND_ENV) or None
    if file is not None:
        if url or command:
            raise SafeValueError(
                f"give the notifiers in a config file or in "
                f"{NOTIFY_WEBHOOK_URL_ENV}/{NOTIFY_COMMAND_ENV}, "
                "not both"
            )
        return NotifierConfig.model_validate_json(file.read_bytes())
    timeout = _timeout(env.get(NOTIFY_TIMEOUT_ENV))
    return NotifierConfig(
        webhooks=(WebhookSettings(url=url, timeout_seconds=timeout),) if url else (),
        commands=(CommandSettings(argv=_command(command), timeout_seconds=timeout),)
        if command
        else (),
    )


def build_notifier(
    config: NotifierConfig, environ: Mapping[str, str] | None = None
) -> RetrainingNotifier:
    """The log notifier, then every configured webhook and command, as one notifier.

    Raises:
        InsecureURLError: a webhook URL is not https (or http to loopback).
    """
    env = os.environ if environ is None else environ
    token = env.get(NOTIFY_WEBHOOK_TOKEN_ENV) or None
    receivers: list[RetrainingNotifier] = [LogNotifier()]
    receivers.extend(
        WebhookNotifier(hook.url, token=token, timeout_seconds=hook.timeout_seconds)
        for hook in config.webhooks
    )
    receivers.extend(
        CommandNotifier(command.argv, timeout_seconds=command.timeout_seconds)
        for command in config.commands
    )
    if len(receivers) == 1:
        return receivers[0]
    return FanoutNotifier(receivers)


def delivery_timeout(config: NotifierConfig) -> float:
    """How long the scheduler waits for one notice: every receiver's timeout, plus slack."""
    total = sum(hook.timeout_seconds for hook in config.webhooks) + sum(
        command.timeout_seconds for command in config.commands
    )
    return max(DEFAULT_TIMEOUT_SECONDS, total + 5.0)


class NoticeRecord(NamedTuple):
    """Persisted delivery state, including the immutable message bytes."""

    created_at: str
    payload: str
    state: str = "pending"
    attempts: int = 0
    next_attempt_at: str | None = None
    claimed_until: str | None = None
    last_error: str | None = None
    sent_at: str | None = None

    def verify(self, conn: sqlite3.Connection, notice_id: str) -> None:
        """Reject dropped writes and changes made after the statement matched a row."""
        if read_notice(conn, notice_id) != self:
            raise sqlite3.IntegrityError("notice transition was not stored")


def read_notice(conn: sqlite3.Connection, notice_id: str) -> NoticeRecord | None:
    """Read the durable message and claim in the caller's transaction."""
    row = conn.execute(
        "SELECT created_at,payload,state,attempts,next_attempt_at,claimed_until,last_error,sent_at "
        "FROM notices WHERE notice_id=?",
        [notice_id],
    ).fetchone()
    return NoticeRecord(*row) if row is not None else None


def dispatch_notice(
    journal: RunJournal,
    notice_id: str,
    clock: Callable[[], datetime],
    timeout: float,
    send: Callable[[RetrainingNotice], str | None],
) -> str | None:
    """Claim a due notice and send outside the transaction. Settle only the same claim."""
    if not timeout > 0:
        raise ValueError("notification timeout must be positive")
    claim = timedelta(seconds=timeout + 30)
    with journal._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        now = clock()
        # The earlier scan may predate another sender's failure and backoff.
        row = read_notice(conn, notice_id)
        if (
            row is None
            or row.state != "pending"
            or (row.next_attempt_at is not None and row.next_attempt_at > _stamp(now))
            or (row.claimed_until is not None and row.claimed_until > _stamp(now))
        ):
            return None
        notice = RetrainingNotice.model_validate_json(row.payload)
        if notice.notice_id != notice_id:
            raise ValueError("Invalid notice identity. Restore the original outbox.")
        deadline = _stamp(now + claim)
        claimed = row._replace(claimed_until=deadline)
        conn.execute("UPDATE notices SET claimed_until=? WHERE notice_id=?", [deadline, notice_id])
        claimed.verify(conn, notice_id)
    error = send(notice)
    number = row.attempts + 1
    dead = error is not None and number >= MAX_NOTICE_ATTEMPTS
    with journal._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        settled = clock()
        retry = None
        if error is not None and not dead:
            delay = min(
                NOTICE_RETRY_MAX_SECONDS,
                NOTICE_RETRY_INITIAL_SECONDS * 2.0 ** min(number - 1, 32),
            )
            retry = _stamp(settled + timedelta(seconds=delay))
        # Reclaiming an abandoned send strictly advances its deadline.
        # A settled retry increments attempts, even if the clock later moves back.
        current = read_notice(conn, notice_id)
        if current is None or current.payload != claimed.payload:
            raise sqlite3.IntegrityError("claimed notice was lost or changed")
        if (current.state, current.attempts, current.claimed_until) != (
            "pending",
            row.attempts,
            deadline,
        ):
            return None
        if current != claimed:
            raise sqlite3.IntegrityError("notice changed during delivery")
        state = "sent" if error is None else "dead" if dead else "pending"
        sent = _stamp(settled) if error is None else None
        recorded = conn.execute(
            "UPDATE notices SET state=?,attempts=?,last_error=?,claimed_until=NULL,"
            "next_attempt_at=?,sent_at=? WHERE notice_id=? AND state='pending' "
            "AND attempts=? AND claimed_until=?",
            [state, number, error, retry, sent, notice_id, row.attempts, deadline],
        ).rowcount
        if recorded != 1:
            raise sqlite3.IntegrityError("notice settlement was not stored")
        claimed._replace(
            state=state,
            attempts=number,
            last_error=error,
            next_attempt_at=retry,
            sent_at=sent,
            claimed_until=None,
        ).verify(conn, notice_id)
    if dead:
        logger.error(
            "notice %s for job %s was not delivered after %d attempts; it is kept as dead "
            "in control.sqlite (schedule-status shows it)",
            notice_id,
            notice.job_id,
            number,
        )
    return error


def dispatch_due(
    journal: RunJournal,
    now: datetime,
    limit: int,
    send: Callable[[str], str | None],
) -> dict[str, str]:
    """Drain up to the requested count, stopping at the first settled failure."""
    # A negative SQLite LIMIT silently selects the entire backlog.
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("notice limit must be a nonnegative integer")
    at = _stamp(now)
    with journal._connect() as conn:
        due = [
            row[0]
            for row in conn.execute(
                "SELECT notice_id FROM notices WHERE state='pending' AND "
                "(next_attempt_at IS NULL OR next_attempt_at<=?) AND "
                "(claimed_until IS NULL OR claimed_until<=?) ORDER BY created_at,notice_id "
                "LIMIT ?",
                [at, at, limit],
            )
        ]
    errors: dict[str, str] = {}
    for key in due:
        error = send(key)
        if error is not None:
            # The receiver is likely down: stop, rather than wait out the
            # timeout once per queued notice. The rest wait for the next pass.
            errors[key] = error
            break
    return errors
