"""Rehearse offline on new private fixtures. Never upgrade a supplied workspace."""

import json
import shutil
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from unittest.mock import patch

from ml_adapters import workflow_ledger as ledger
from ml_contracts.sqlite import connect_sqlite
from ml_contracts.workflow import RequestBinding
from ml_delivery import assessment
from packaging.utils import canonicalize_name

from scripts.check_enhancement import pinned_bytes
from scripts.check_generation import PROBE as GENERATION
from scripts.check_generation import ProfileBuild, copy_stopped, fingerprint, qualify_profiles
from scripts.qualify_candidate import run, stage, wheel
from scripts.verify_install import HISTORICAL_PACKAGES, WORKFLOW_PACKAGES, profile_probe
from tests.test_consumer_interfaces import exercise_imports
from tests.test_workflow_baseline import FIXTURES, assert_legacy, capture_legacy, inventory


class Recovery(TypedDict):
    """Distinguish the fixture check from a qualified installed upgrade."""

    baseline: str
    installed: str
    backup: str
    restored: str
    interruptions: int
    spent_refusals: int


def _seal(files: dict[str, str]) -> str:
    """Include names and content digests, even for journals and pending work."""
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _inspect(root: Path) -> None:
    """Use read-only readers and check the saved seal against the prior receipt."""
    before = fingerprint(root)
    digest = json.loads((FIXTURES / "workflow/legacy.json").read_bytes())["audit"]["receipt"]
    audit = root / "audit/assessments"
    raw = (audit / "results" / digest).read_bytes()
    result = assessment._checked(raw, digest)
    plan = assessment._read(audit / "plans", result.plan_digest, assessment.Plan)
    if not (audit / "audit.sqlite").is_file():
        raise ValueError("missing audit seal")
    for path in root.rglob("*.sqlite"):
        for suffix in ("-wal", "-journal"):
            journal = path.with_name(path.name + suffix)
            if journal.exists() and journal.stat().st_size:
                raise ValueError("reconcile pending journal on an isolated copy")
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(connect_sqlite(uri, uri=True, wal=False)) as db:
            if path == audit / "audit.sqlite" and assessment._read_seal(
                db, result.plan_digest, plan
            ) != (digest, raw):
                raise ValueError("changed receipt")
            if (
                db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchall()
            ):
                raise ValueError("unreconciled database")
    if fingerprint(root) != before:
        raise ValueError("inspection wrote to the checkpoint")


def restore(backup: Path, dest: Path, saved: dict[str, str]) -> str:
    """Restore the complete snapshot beside any later effects and verify before opening."""
    copy_stopped(backup, dest, saved)
    _inspect(dest)
    return _seal(fingerprint(dest))


def _authorized(binding: RequestBinding) -> bool:
    """Only grant access to the trial workspace."""
    return binding.workspace == "demo"


def _resume(root: Path, binding: RequestBinding) -> None:
    """Reopen twice, rolling back the first attempt to add a command table."""
    first = ledger.bind_request(root, binding, authorize=_authorized)
    for _ in range(2):
        assert ledger.bind_request(root, binding, authorize=_authorized) == first
        assert (
            ledger.request_status(
                root, binding.workspace, request_id=binding.request_id, authorize=_authorized
            )
            == first
        )
    original = ledger._allow

    def stop(item: RequestBinding, authorize: ledger.Authorize) -> None:
        """Interrupt immediately after the command is written inside its transaction."""
        original(item, authorize)
        if stop_calls.call_count == 3:
            raise InterruptedError

    with patch.object(ledger, "_allow", side_effect=stop) as stop_calls:
        try:
            ledger.change_job(root, "demo", "stop", "cancel", first.job_id, authorize=_authorized)
        except InterruptedError:
            pass
        else:
            raise AssertionError("missed command interruption")
    with closing(connect_sqlite(root / "workflow.sqlite", read_only=True)) as db:
        assert not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='workflow_commands'"
        ).fetchone()
    for _ in range(2):
        row = ledger.change_job(root, "demo", "stop", "cancel", first.job_id, authorize=_authorized)
        assert row.state == "cancelled" and row.job_id == first.job_id
    with closing(connect_sqlite(root / "workflow.sqlite", read_only=True)) as db:
        assert db.execute("SELECT count(*) FROM workflow_commands").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM workflow_events").fetchone() == (2,)


def _interrupt(trial: Path, saved: dict[str, str]) -> int:
    """Fail after every DDL step and after publishing a complete, still-empty ledger."""
    binding = RequestBinding.model_validate_json((FIXTURES / "workflow/binding.json").read_bytes())
    schema = ledger._SCHEMA
    initialize = ledger._initialize

    def published(path: Path) -> None:
        """Drop the process reply between publication and the first insert."""
        initialize(path)
        raise InterruptedError

    for step in range(1, len(schema) + 2):
        clone = trial / f"interrupted-{step}"
        copy_stopped(trial / "backup", clone, saved)
        root = clone / "renewal"
        if step <= len(schema):
            with patch.object(ledger, "_SCHEMA", (*schema[:step], "SELECT no_such_column")):
                try:
                    ledger.bind_request(root, binding, authorize=_authorized)
                except sqlite3.OperationalError as exc:
                    if "no_such_column" not in str(exc):
                        raise
                else:
                    raise AssertionError("missed schema interruption")
            assert fingerprint(clone) == saved
        else:
            with patch.object(ledger, "_initialize", published):
                try:
                    ledger.bind_request(root, binding, authorize=_authorized)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("missed publication interruption")
        _resume(root, binding)
        after = fingerprint(clone)
        del after["renewal/workflow.sqlite"]
        if after != saved:
            raise ValueError("changed historical bytes")
        _inspect(clone)
    return len(schema) + 2


def rehearse(trial: Path) -> Recovery:
    """Compare frozen 1.4.0 expectations and test additive storage on stopped clones."""
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("requires assertions")
    trial.mkdir(mode=0o700)
    source = trial / "synthetic"
    source.mkdir(mode=0o700)
    expected = json.loads((FIXTURES / "workflow/legacy.json").read_bytes())
    assert_legacy(expected["inventory"], inventory())
    exercise_imports(True)
    for name in ("audit", "renewal", "electricity", "expenses"):
        assert_legacy(expected[name], capture_legacy(source, name))
    saved = fingerprint(source)
    _inspect(source)
    backup = trial / "backup"
    copy_stopped(source, backup, saved)
    interruptions = _interrupt(trial, saved)
    working = trial / "later"
    copy_stopped(backup, working, saved)
    plan, rows = assessment.example()
    audit = working / "audit"
    refused = 0
    for candidate in (plan, plan.model_copy(update={"seed": plan.seed + 1})):
        try:
            assessment.evaluate(audit, assessment.freeze(audit, candidate), rows)
        except ValueError as exc:
            if "already consumed" not in str(exc):
                raise
            refused += 1
        else:
            raise AssertionError("spent panel accepted")
    _inspect(working)
    later = fingerprint(working)
    restored = restore(backup, trial / "restored", saved)
    if (
        fingerprint(source) != saved
        or fingerprint(backup) != saved
        or fingerprint(working) != later
    ):
        raise ValueError("quiesce writers and reconcile effects before restart")
    return Recovery(
        baseline="1.4.0",
        installed="unavailable",
        backup=_seal(saved),
        restored=restored,
        interruptions=interruptions,
        spent_refusals=refused,
    )


def _software(root: Path, env: str, build: ProfileBuild, kind: str) -> tuple[Path, dict[str, str]]:
    """Sync exactly the retained tabular inventory without resolving new dependencies."""
    manifest = json.loads(pinned_bytes(build.manifest, build.sha256))
    expected: dict[str, str] = manifest["profiles"]["tabular"]
    members = HISTORICAL_PACKAGES if build.version == "1.4.0" else WORKFLOW_PACKAGES
    source = root / f"{env}-{build.version}"
    source.mkdir()
    wheels = []
    for package in members:
        name = wheel(package, build.version)
        stage(build.folder / kind / name, source / name, manifest["artifacts"][kind + "/" + name])
        wheels.append((source / name).as_uri())
    external = [
        f"{name}=={pin}" for name, pin in expected.items() if name.replace("-", "_") not in members
    ]
    requirement = source / "requirements.txt"
    requirement.write_text("\n".join([*wheels, *external]) + "\n")
    uv = (shutil.which("uv") or "uv", "--offline", "--no-config")
    python = root / env / "bin/python"
    if not python.exists():
        run(root, *uv, "venv", "--python", sys.executable, root / env)
    run(root, *uv, "pip", "sync", "--python", python, "--no-build", requirement)
    run(root, *uv, "pip", "check", "--python", python)
    probe = run(root, python, "-BI", "-c", *profile_probe(dict.fromkeys(members, build.version)))
    inventory: dict[str, str] = json.loads(probe.stdout)["inventory"]
    actual: dict[str, str] = {canonicalize_name(k): v for k, v in inventory.items()}
    if len(actual) != len(inventory) or actual != expected:
        raise ValueError("unexpected installed inventory")
    return python, actual


def installed_trial(
    trial: Path,
    previous: ProfileBuild,
    candidate: ProfileBuild,
    *,
    reviewed_changes: Mapping[str, tuple[str | None, str | None]],
) -> dict[str, str]:
    """Recover an interrupted upgrade and independently restore each stopped prior pair.

    Both manifests need external pins. The prior probe uses its own private simulated
    destination, synthetic model, ledger and approval. No user workspace is an input.
    """
    qualify_profiles(previous, candidate, reviewed_changes=reviewed_changes)
    trial = trial.resolve()
    trial.mkdir(mode=0o700)
    result = {}
    for kind in ("direct", "rebuilt"):
        root = trial / kind
        root.mkdir()
        (root / ".generation-trial").touch()
        _, clean = _software(root, "clean", candidate, kind)
        prior, old = _software(root, "upgrade", previous, kind)
        args = (previous.version, candidate.version)
        run(root, prior, "-BI", GENERATION, "create", *args)
        backup = root / "backup"
        saved = fingerprint(backup)
        copy_stopped(backup, root / "current", saved)
        upgraded, after = _software(root, "upgrade", candidate, kind)
        if clean != after:
            raise ValueError("clean and upgraded inventories disagree")
        for mode in ("interrupt", "upgrade"):
            run(root, upgraded, "-BI", GENERATION, mode, *args, json.dumps([old, after]))
        current = fingerprint(root / "current")
        copy_stopped(backup, root / "restored", saved)
        restored, again = _software(root, "restore", previous, kind)
        if again != old or fingerprint(root / "restored") != saved:
            raise ValueError("prior pair changed before restore")
        run(root, restored, "-BI", GENERATION, "restore", *args)
        if fingerprint(backup) != saved or fingerprint(root / "current") != current:
            raise ValueError("quiesce and reconcile effects")
        # The restored writer must retry the pending operation first. All three
        # delivery attempts share one receipt, including across both generations.
        for _ in range(2):
            run(root, upgraded, "-BI", GENERATION, "reopen", *args, json.dumps([old, after]))
        result[kind] = _seal(saved)
    return result


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(json.dumps(rehearse(Path(temp) / "trial")))
