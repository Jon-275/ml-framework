"""Scheduled jobs that are not a model retrain: their contracts, runner protocol and errors.

``ml_delivery.scheduling`` schedules a model retrain (``ScheduleSpec``) or one
of the jobs here (``JobScheduleSpec``): an SLA check or a CRM outbox drain.
Both kinds get the same lease, backoff, maximum runtime and durable notices.

The scheduler does not import the code that runs these jobs, since
``ml_delivery`` sits below the GTM packages. A package that can run a job
registers a :class:`ScheduledJobRunner` under the entry-point group
:data:`JOB_RUNNER_GROUP`, named by the job's ``kind``; ``gtm-models``
registers ``sla-check`` and ``outbox-drain``. A test or an embedding
application passes runners to ``Scheduler(job_runners=...)`` instead.

A closed-loop retrain joins the union as a third member once it has a
scheduled entry point; see ``docs/repo/operations/local-automation.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import Field, JsonValue

from .base import Contract, Identifier, NonEmpty, PositiveInt

#: The entry-point group a package registers its job runners under.
JOB_RUNNER_GROUP = "ml_delivery.scheduled_jobs"


class SlaCheckJob(Contract):
    """Check one model's SLA against its latest measurements.

    Attributes:
        sla_path: JSON file of the model's SLA (``gtm_models.sla.ModelSLA``
            fields: ``model_id``, ``ownership``, ``retraining``,
            ``monitoring``, ``uptime_target``...). Relative to the workspace.
        measurements_path: JSON file of the latest measurements, keyed by the
            ``SLAComplianceChecker.full_check`` arguments
            (``days_since_last_train``, ``current_accuracy``...), written by
            whatever monitors the model. Relative to the workspace.
        tenant_id: The tenant the model belongs to, when it has one.
    """

    kind: Literal["sla-check"] = "sla-check"
    sla_path: NonEmpty
    measurements_path: NonEmpty
    tenant_id: Identifier | None = None


class OutboxDrainJob(Contract):
    """Send every due write in a CRM outbox (the scheduled background drain).

    Attributes:
        outbox_path: The outbox database. Relative to the workspace.
        tenant_id: The outbox tenant whose writes are sent.
        provider: The CRM to send to; credentials come from the environment.
        connector_config: Optional JSON file of connector settings (never
            secrets), as ``gtm-models outbox drain --config`` takes.
        limit: Most writes sent per drain (default: every due write).
        audit_log_path: Optional JSON-lines audit log (relative to the
            workspace) that records every write the drain sends, a retry
            included, so a rollback from it knows the retry.
    """

    kind: Literal["outbox-drain"] = "outbox-drain"
    outbox_path: NonEmpty
    tenant_id: NonEmpty = "default"
    provider: Literal["salesforce", "hubspot"]
    connector_config: NonEmpty | None = None
    limit: PositiveInt | None = None
    audit_log_path: NonEmpty | None = None


#: Every job a ``JobScheduleSpec`` can hold, told apart by ``kind``.
ScheduledJob = Annotated[SlaCheckJob | OutboxDrainJob, Field(discriminator="kind")]


@dataclass(frozen=True)
class ScheduledJobContext:
    """What a runner is told about the occurrence it runs.

    Attributes:
        workspace: The automation workspace; relative job paths resolve here.
        schedule_id: The schedule the occurrence belongs to.
        occurrence_id: The occurrence being run.
        due: When the occurrence was due (UTC).
        attempt: The attempt number, from 1.
        checkpoint: Call between steps with a stage name. It renews and checks
            the lease, and raises ``LeaseLostError`` once another worker has
            taken the job over (or it timed out): stop then, writing nothing.
    """

    workspace: Path
    schedule_id: str
    occurrence_id: str
    due: datetime
    attempt: int
    checkpoint: Callable[[str], None]

    def resolve(self, path: str) -> Path:
        """``path`` itself when absolute, otherwise inside the workspace."""
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.workspace / candidate


class ScheduledJobError(RuntimeError):
    """A scheduled job failed in a way its runner can describe safely.

    The message is recorded, logged and notified in full, so it must be fixed
    text and identifiers, never data values (use ``exception_type`` for a
    wrapped error). ``retryable=False`` means a retry cannot help (an SLA that
    is not met, writes the outbox itself retries): the occurrence ends with
    state ``alert`` and a final notice instead of backing off.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        """Keep ``message`` and whether a retry could help."""
        super().__init__(message)
        self.retryable = retryable


class ScheduledJobRunner(Protocol):
    """Runs one kind of scheduled job and returns its JSON summary."""

    def __call__(
        self, job: SlaCheckJob | OutboxDrainJob, context: ScheduledJobContext
    ) -> dict[str, JsonValue]:
        """Run ``job`` once; raise :class:`ScheduledJobError` (or any error) on failure."""
        ...
