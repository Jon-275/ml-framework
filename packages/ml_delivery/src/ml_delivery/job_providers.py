"""Resolve unambiguous scheduled job providers without executing jobs."""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from importlib.metadata import EntryPoint

from ml_contracts.scheduled_jobs import ScheduledJobRunner


def inventory(
    entries: Iterable[EntryPoint],
    load: Callable[[EntryPoint], ScheduledJobRunner | None],
    logger: logging.Logger,
) -> tuple[dict[str, ScheduledJobRunner], set[str]]:
    """Count registrations before importing providers, even for a one-shot inventory."""
    points = tuple(entries)
    counts = Counter(point.name for point in points)
    conflicts = {kind for kind, count in counts.items() if count > 1}
    public_kinds = {"sla-check", "outbox-drain"}
    if conflicts:
        # Only disclose the kinds the job contract accepts, never arbitrary metadata.
        affected = sorted(conflicts.intersection(public_kinds))
        logger.error(
            "Multiple scheduled job providers for %d job kinds. Affected jobs: %s. "
            "Other names withheld: %d.",
            len(conflicts),
            ", ".join(affected) or "none",
            len(conflicts) - len(affected),
        )
    runners: dict[str, ScheduledJobRunner] = {}
    for point in points:
        if point.name in conflicts:
            continue
        runner = load(point)
        if runner is not None:
            runners[point.name] = runner
    return runners, conflicts
