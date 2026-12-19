"""Inspect installed tabular declarations and register one explicitly reviewed class."""

from __future__ import annotations

import os
import re
import stat
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, PathDistribution, version
from pathlib import Path

from . import algorithm_catalog as catalog
from .model_registry import AlgorithmRegistration, _register_algorithm
from .provider_identity import ProviderIdentity

GROUP = "ml_framework.estimators"


@dataclass(frozen=True)
class Provider:
    """The complete selection to review independently before registration."""

    algorithm_id: str
    task: catalog.TabularTask
    owner: str
    version: str
    target: str

    def _registration(self) -> AlgorithmRegistration:
        """Keep the existing class, fingerprint and artifact registration path."""
        return AlgorithmRegistration(
            algorithm_id=self.algorithm_id,
            task=self.task,
            estimator=self.target,
            distributions=(self.owner,),
        )


@dataclass(frozen=True)
class Offer:
    """One installed declaration. A reason blocks registration."""

    provider: Provider | None
    reason: str | None


@dataclass(frozen=True)
class _Claim:
    """Count even malformed declarations before selecting any provider."""

    name: str
    owner: str
    version: str
    target: str
    installation: _LocalDistribution

    def descriptor(self) -> Provider | None:
        """Reject unsupported metadata without echoing it in diagnostics."""
        task, _, identifier = self.name.partition(".")
        if not (
            len(identifier) <= 128
            and re.fullmatch("[a-z][a-z0-9]*(?:-[a-z0-9]+)*", identifier)
            and re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", self.owner)
            and re.fullmatch("[A-Za-z0-9][A-Za-z0-9.+!_-]*", self.version)
            and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", self.target, re.ASCII)
        ):
            return None
        for supported in catalog.TABULAR_TASKS:
            if task == supported:
                return Provider(identifier, supported, self.owner, self.version, self.target)
        return None


def _refusal(provider: Provider) -> str | None:
    """Check reserved names and the reviewed environment without importing the class."""
    try:
        catalog.check_registration(provider._registration().to_algorithm())
    except ValueError:
        return "Catalog conflict. Check the algorithm ID and task."
    try:
        if version(provider.owner) != provider.version:
            return "Provider version changed. Restore the reviewed environment."
        for package in ("scikit-learn", "joblib", "threadpoolctl"):
            installed = version(package)
            if not installed or not installed.strip():
                raise PackageNotFoundError(package)
    except PackageNotFoundError:
        return "Missing provider or tabular dependencies. Restore the reviewed environment."
    return None


class _LocalDistribution(PathDistribution):
    """Do not let Python 3.12 treat permission errors as absent entry points."""

    def __init__(self, folder: Path) -> None:
        """Use standard entry point parsing with strict local reads."""
        super().__init__(folder)
        self.folder = folder

    def read_text(self, filename: str | os.PathLike[str]) -> str | None:
        """Only a missing optional file can stand for an empty declaration list."""
        if not filename:
            return None
        if not self.present(filename):
            return None
        return (self.folder / filename).read_text(encoding="utf-8")

    def present(self, filename: str | os.PathLike[str]) -> bool:
        """Only accept regular files, including for dependency metadata lookups."""
        path = self.folder / filename
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            if path.is_symlink() or not self.folder.is_dir():
                raise
            return False
        if not stat.S_ISREG(mode):
            raise ValueError("Expected a regular metadata file")
        return True


def distributions() -> Iterator[_LocalDistribution]:
    """Scan unpacked installations without hiding directory read errors."""
    for root in sys.path:
        try:
            names = os.listdir(root or ".")
        except FileNotFoundError:
            continue
        # Match both directory layouts recognized by Python 3.12 metadata lookup.
        egg = Path(root).name.lower().endswith(".egg")
        for name in names:
            lower = name.lower()
            if lower.endswith((".dist-info", ".egg-info")) or (egg and lower == "egg-info"):
                folder = Path(root) / name
                if lower.endswith(".egg-info") and folder.is_file():
                    continue
                dist = _LocalDistribution(folder)
                # A dependency need not advertise any providers. The standard
                # version lookup can open either file even in that case.
                dist.present("METADATA")
                dist.present("PKG-INFO")
                yield dist


def _inventory(*, registering: bool = False) -> list[tuple[Offer, _LocalDistribution]]:
    """Read every distribution to preserve duplicate declarations across installations."""
    claims: list[_Claim] = []
    counts: Counter[str] = Counter()
    owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
    totals: Counter[str] = Counter()
    for dist in distributions():
        if registering:
            # Class fingerprinting can read any distribution's package map.
            for filename in ("top_level.txt", "RECORD", "installed-files.txt", "SOURCES.txt"):
                dist.present(filename)
        for point in dist.entry_points:
            if point.group != GROUP:
                continue
            owner = re.sub(r"[-_.]+", "-", dist.name.lower()) if dist.name else ""
            claim = _Claim(point.name, owner, dist.version or "", point.value, dist)
            claims.append(claim)
            identifier = point.name.partition(".")[2]
            counts[point.name] += 1
            owners[identifier].add((owner, claim.version))
            totals[identifier] += 1

    offers: list[tuple[Offer, _LocalDistribution]] = []
    for claim in claims:
        provider = claim.descriptor()
        if provider is None:
            reason: str | None = "Invalid estimator declaration. Review the installed wheel."
            offers.append((Offer(None, reason), claim.installation))
            continue
        count = counts[claim.name]
        if len(owners[provider.algorithm_id]) > 1:
            count = totals[provider.algorithm_id]
        reason = (
            f"{count} providers conflict. Restore one reviewed provider and restart."
            if count > 1
            else _refusal(provider)
        )
        offers.append((Offer(provider, reason), claim.installation))
    return offers


@contextmanager
def _stage(stage: str) -> Iterator[None]:
    """Withhold raw metadata and third-party exception text from operator diagnostics."""
    try:
        yield
    except Exception:  # noqa: BLE001 - arbitrary third-party errors can contain private data
        raise ValueError(
            f"Estimator {stage} failed. Restore the reviewed environment and restart."
        ) from None


def inspect_providers() -> tuple[Offer, ...]:
    """List declarations without loading them. Fail an incomplete metadata read."""
    with _stage("discovery"):
        return tuple(offer for offer, _ in _inventory())


def register_provider(expected: Provider) -> None:
    """Recheck one reviewed selection before importing it at process startup.

    Raises ValueError for changed metadata, a refused selection or a failed import.
    Registration executes installed code. Only use reviewed, isolated environments.
    """
    with _stage("discovery"):
        inventory = _inventory(registering=True)
    for offer, dist in inventory:
        if offer.provider is None or offer.provider != expected:
            continue
        if offer.reason:
            raise ValueError(offer.reason)
        with _stage("registration"):
            identity = ProviderIdentity(dist.folder, expected.target.partition(":")[0])
            _register_algorithm(offer.provider._registration(), identity)
        return
    raise ValueError("Reviewed provider missing or changed. Inspect the environment again.")
