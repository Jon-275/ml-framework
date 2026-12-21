"""Report local client candidates and potential skill directory conflicts.

Run `.venv/bin/python -m scripts.check_workflow_hosts` from the checkout. The
read-only scan covers absolute PATH entries, Antigravity.app directly under
system and personal Applications, and the listed project and home scopes.
Supply an independently observed build with e.g. --agy-version 1.5.16.
Leave the flag out if you cannot identify the build. Resolve ambiguity and
retry before any live rehearsal. Exit zero means a receipt was produced.
"""

import argparse
import json
import os
import re
import stat
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SKILLS = {
    "ml-design",
    "ml-check-data",
    "ml-run",
    "ml-score",
    "ml-analyze",
    "ml-compare",
    "ml-report",
    "ml-monitor",
    "ml-verify",
}
SCOPES = {
    "project.agents": ".agents/skills",
    "project.claude": ".claude/skills",
    "project.legacy": ".agent/skills",
    "home.agents": ".agents/skills",
    "home.codex": ".codex/skills",
    "home.claude": ".claude/skills",
    "home.gemini": ".gemini/skills",
    "home.config": ".gemini/config/skills",
    "home.antigravity": ".gemini/antigravity/skills",
    "home.agy": ".gemini/antigravity-cli/skills",
}
SHARED = ("project.agents", "project.legacy", "home.gemini", "home.config", "home.antigravity")
HOSTS = {
    "codex": ("Codex CLI", ("project.agents", "home.agents", "home.codex")),
    "claude": ("Claude Code", ("project.claude", "home.claude")),
    "app": ("Antigravity App", SHARED),
    "agy": ("Antigravity CLI", (*SHARED, "home.agy")),
}


def _scope(root: Path, relative: str) -> tuple[str, list[str]]:
    """Collect matching entry names without inspecting skill files or following links."""
    path = root
    try:
        for part in Path(relative).parts:
            path /= part
            if stat.S_ISLNK(path.lstat().st_mode):
                return "linked", []
        names = [p.name.casefold() for p in path.iterdir() if p.name.casefold() in SKILLS]
    except FileNotFoundError:
        return "missing", []
    except OSError:
        return "unreadable", []
    return "checked", sorted(names)


def _candidates(host: str, roots: tuple[Path, ...]) -> dict[str, Any]:
    """Count distinct file identities and preserve incomplete or ambiguous checks."""
    seen: set[tuple[int, int]] = set()
    rejected = errors = 0
    for root in roots:
        target = root / ("Antigravity.app" if host == "app" else host)
        try:
            info = target.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            errors += 1
            continue
        if host == "app":
            candidate = stat.S_ISDIR(info.st_mode)
        else:
            candidate = stat.S_ISREG(info.st_mode) and os.access(target, os.X_OK)
        if candidate:
            seen.add((info.st_dev, info.st_ino))
        else:
            rejected += 1
    if errors:
        status = "incomplete"
    elif len(seen) > 1:
        status = "ambiguous"
    else:
        status = "discovered" if seen else "missing"
    return {"status": status, "candidates": len(seen), "rejected": rejected, "errors": errors}


def codex(folder: Path, raw: bytes, *, approved: str, revision: str) -> None:
    """Check signed-off codex evidence without launching or altering the client."""
    from scripts.check_workflow_traces import check

    check(folder, raw, host="codex", approved=approved, revision=revision)


def claude(folder: Path, raw: bytes, *, approved: str, revision: str) -> None:
    """Check signed-off claude evidence without launching or altering the client."""
    from scripts.check_workflow_traces import check

    check(folder, raw, host="claude", approved=approved, revision=revision)


def app(folder: Path, raw: bytes, *, approved: str, revision: str) -> None:
    """Check signed-off app evidence without launching or altering the client."""
    from scripts.check_workflow_traces import check

    check(folder, raw, host="app", approved=approved, revision=revision)


def agy(folder: Path, raw: bytes, *, approved: str, revision: str) -> None:
    """Check signed-off agy evidence without launching or altering the client."""
    from scripts.check_workflow_traces import check

    check(folder, raw, host="agy", approved=approved, revision=revision)


def inventory(
    project: Path,
    home: Path,
    search_path: str,
    applications: tuple[Path, ...],
    versions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize candidates under trusted local roots without invoking any client.

    Versions are operator observations. Reject malformed evidence and withhold
    a version if a unique candidate cannot be identified. Only directory names
    are compared. A conflict signals a need for inspection before installation.
    """
    evidence = versions or {}
    for host, value in evidence.items():
        if (
            host not in HOSTS
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}(?:-[a-z]+(?:\.[0-9]+)*)?", value)
            or len(value) > 64
        ):
            raise ValueError("Invalid version evidence")
    entries = search_path.split(os.pathsep)
    absolute = [Path(p) for p in entries if os.path.isabs(p)]
    dirs = tuple(dict.fromkeys(absolute))
    scopes = {
        label: _scope(project if label.startswith("project.") else home, relative)
        for label, relative in SCOPES.items()
    }
    hosts: dict[str, Any] = {}
    for host, (title, labels) in HOSTS.items():
        row = _candidates(host, applications if host == "app" else dirs)
        occupied: dict[str, list[str]] = {}
        blockers = ["model_unverified", "live_tests_pending"]
        for label in labels:
            state, names = scopes[label]
            if state in {"linked", "unreadable"} and "scope_incomplete" not in blockers:
                blockers.append("scope_incomplete")
            for name in names:
                occupied.setdefault(name, []).append(label)
        duplicates = {name: places for name, places in occupied.items() if len(places) > 1}
        if occupied:
            blockers.append("occupied_name")
        if duplicates:
            blockers.append("duplicate_name")
        if row["status"] != "discovered":
            blockers.append("client_" + row["status"])
        version = evidence.get(host) if row["status"] == "discovered" else None
        if version is None:
            blockers.append("version_unverified")
        hosts[host] = {
            "surface": title,
            **row,
            "version": version,
            "version_source": "operator_reported" if version else "unknown",
            "model_id": None,
            "model_version": None,
            "requires_gemini": host in {"app", "agy"},
            "scopes": list(labels),
            "occupied": occupied,
            "duplicates": duplicates,
            "qualification": "unqualified",
            "blockers": blockers,
        }
    return {
        "observed_at": datetime.now(UTC).isoformat(),
        "os": sys.platform,
        "ignored_path_entries": len(entries) - len(absolute),
        "path_directories": len(dirs),
        "application_roots": len(applications),
        "scopes": {label: state for label, (state, _) in scopes.items()},
        "limitations": (
            "Candidate names only. Skill contents, parent and managed scopes, plugins, "
            "remote scopes, account access, model selection and activation were not tested."
        ),
        "hosts": hosts,
    }


def main() -> None:
    """Write a local inventory receipt to stdout with no machine paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    for host in HOSTS:
        parser.add_argument(f"--{host}-version", dest=host, help="independently observed build")
    versions = {host: value for host, value in vars(parser.parse_args()).items() if value}
    home = Path.home()
    try:
        report = inventory(
            Path.cwd(),
            home,
            os.environ.get("PATH", ""),
            (Path("/Applications"), home / "Applications"),
            versions,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
