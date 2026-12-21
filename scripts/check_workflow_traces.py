"""Check completeness and byte identity of separately witnessed host observations.

The reviewer supplies a trusted manifest digest independently, after inspecting
redacted traces against the approved prompts and verifying the actual effects.
This checker neither starts a client nor independently attests to client behavior.
"""

from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from ml_contracts.base import ContractBase, Digest
from ml_delivery.skill_distribution import PIN, VERSION, _catalog
from pydantic import Field

from scripts.check_workflow_hosts import HOSTS, SKILLS

LIFECYCLE = frozenset(
    (
        "clean_install",
        "discovery",
        "duplicate_refusal",
        "upgrade",
        "content_drift_refusal",
        "rollback",
        "removal",
        "settings_unchanged",
    )
)
READ_ONLY = {"ml-check-data", "ml-verify", "ml-analyze"}
type Label = Annotated[
    str, Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.+ -]*$")
]


class Observation(ContractBase):
    """Independent redacted artifacts for both routes and reviewer comparison flags."""

    skill: Label
    scenario: Literal["success", "failure", "non_trigger"]
    manual: Digest
    natural: Digest
    effects_match: Literal[True]
    calls_match: Literal[True]
    values_match: Literal[True]
    limitations_match: Literal[True]
    ids_match: Literal[True]
    activated: bool
    writes: bool


class Review(ContractBase):
    """One source revision and bundle, one named client and one actual model."""

    host: Label
    version: Label
    model: Label
    reviewer: Label
    operator: Label
    skill_version: Label
    skill_digest: Digest
    revision: Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
    cases: tuple[Observation, ...]
    checks: dict[str, Digest]


def check(folder: Path, raw: bytes, *, host: str, approved: str, revision: str) -> Review:
    """Reject changed, missing, reused or out-of-scope trace evidence."""
    if sha256(raw).hexdigest() != approved or not folder.is_dir() or folder.is_symlink():
        raise ValueError("unapproved evidence")
    manifest = Review.model_validate_json(raw)
    lifecycle = set(LIFECYCLE)
    if host == "agy":
        lifecycle.add("chat_notebook_job_handoff")
    if (
        manifest.host != host
        or host not in HOSTS
        or revision != manifest.revision
        or manifest.skill_version != VERSION
        or manifest.skill_digest != PIN
        or manifest.checks.keys() != lifecycle
        or manifest.reviewer.casefold().strip() == manifest.operator.casefold().strip()
        or any(
            v.strip().casefold()
            in {"unverified", "unknown", "unavailable", "not located", "none", "latest"}
            for v in (manifest.model, manifest.version, manifest.operator, manifest.reviewer)
        )
        or not all(any(c.isdigit() for c in s) for s in (manifest.model, manifest.version))
        or (host in ("agy", "app") and not manifest.model.lower().startswith("gemini"))
    ):
        raise ValueError("wrong client, version, approval or lifecycle")
    names = {key.split("/")[0] for key in _catalog()[VERSION]}
    pending = {(name, case) for name in names for case in ("success", "failure", "non_trigger")}
    digests = list(manifest.checks.values())
    for row in manifest.cases:
        key = (row.skill, row.scenario)
        if (
            key not in pending
            or row.activated != (row.scenario != "non_trigger")
            or row.writes != (row.scenario == "success" and row.skill not in READ_ONLY)
        ):
            raise ValueError("wrong activation or effect")
        pending.remove(key)
        digests.extend((row.manual, row.natural))
    if names != SKILLS or len(names) != 9 or pending or len(set(digests)) != len(digests):
        raise ValueError("incomplete or reused observations")
    for digest in digests:
        trace = folder / digest
        if (
            trace.is_symlink()
            or not trace.is_file()
            or not 0 < trace.stat().st_size <= 4 * 1024**2
            or sha256(trace.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("missing or changed evidence")
    return manifest
