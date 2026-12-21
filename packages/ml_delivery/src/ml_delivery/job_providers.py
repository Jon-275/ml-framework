"""Resolve unambiguous scheduled job providers without executing jobs."""

import csv
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import EntryPoint

from ml_contracts.scheduled_jobs import JOB_RUNNER_GROUP, ScheduledJobRunner
from ml_framework import estimator_providers as estimators
from ml_framework.algorithm_catalog import TABULAR_TASKS
from ml_framework.provider_identity import ProviderIdentity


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


@dataclass(frozen=True, order=True)
class Declaration:
    """Independent approval binds both the declaration and its installed files."""

    group: str
    name: str
    owner: str
    version: str
    target: str
    fingerprint: str

    def estimator(self) -> estimators.Provider:
        """Convert to the existing estimator registration contract."""
        task, _, identifier = self.name.partition(".")
        for supported in TABULAR_TASKS:
            if (
                task == supported
                and len(identifier) <= 128
                and re.fullmatch("[a-z][a-z0-9]*(?:-[a-z0-9]+)*", identifier)
            ):
                return estimators.Provider(
                    identifier, supported, self.owner, self.version, self.target
                )
        raise ValueError("Unsupported estimator declaration.")


def inspect_inventory() -> tuple[Declaration, ...]:
    """Measure all local wheel declarations for offline review without importing targets."""
    declarations: dict[tuple[str, str], Declaration] = {}
    try:
        for dist in estimators.distributions():
            for point in dist.entry_points:
                if point.group not in {JOB_RUNNER_GROUP, estimators.GROUP}:
                    continue
                owner = re.sub(r"[-_.]+", "-", (dist.name or "").lower())
                if not (
                    re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", owner)
                    and re.fullmatch("[A-Za-z0-9][A-Za-z0-9.+!_-]*", dist.version or "")
                    and re.fullmatch(
                        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", point.value, re.ASCII
                    )
                ):
                    raise ValueError("Invalid declaration.")
                identity = ProviderIdentity(dist.folder, point.value.partition(":")[0])
                root = dist.folder.parent.resolve(strict=True)
                files = sorted(
                    (path.relative_to(root).as_posix(), value)
                    for path, value in identity.measure().items()
                )
                item = Declaration(
                    point.group,
                    point.name,
                    owner,
                    dist.version,
                    point.value,
                    sha256(json.dumps(files).encode()).hexdigest(),
                )
                key = (point.group, point.name)
                if key in declarations:
                    raise ValueError("Duplicate declaration.")
                if point.group == estimators.GROUP:
                    item.estimator()
                elif point.name not in {"sla-check", "outbox-drain"}:
                    raise ValueError("Unknown job kind.")
                declarations[key] = item
    except (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        csv.Error,
        ImportError,
        RuntimeError,
    ):
        raise ValueError(
            "Provider inventory incomplete or inconsistent. Restore reviewed wheels."
        ) from None
    return tuple(sorted(declarations.values()))


def reviewed_inventory(approvals: tuple[Declaration, ...]) -> tuple[Declaration, ...]:
    """Compare the complete installed set against the operator's independent allowlist."""
    actual = inspect_inventory()
    if actual != tuple(sorted(approvals)):
        raise ValueError("Provider inventory changed. Restore approved installations and restart.")
    return actual


def load_reviewed(
    approvals: tuple[Declaration, ...], selected: Declaration
) -> Callable[..., object] | None:
    """Load one job or register one estimator at trusted startup in a fixed environment."""
    if selected not in reviewed_inventory(approvals):
        raise ValueError("Provider selection is not approved.")
    if selected.group == estimators.GROUP:
        estimators.register_provider(selected.estimator())
        return None
    point = EntryPoint(name=selected.name, group=selected.group, value=selected.target)
    runner: object = point.load()
    if not callable(runner):
        raise ValueError("Expected a job runner.")
    return runner
