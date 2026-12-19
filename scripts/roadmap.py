"""Check and display the local engine roadmap. No network, commands or file writes."""

import argparse
import csv
import re
import sys
from datetime import date
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/roadmap"
VERSIONS = ["0.1.2", *(f"0.{i}.0" for i in range(2, 10)), "1.0.0"]
Row = dict[str, str]


def require(valid: object, context: str) -> None:
    """Report only trusted locations and field names."""
    if not valid:
        raise ValueError(context)


def read(name: str, required: str, optional: str = "", *, root: Path = ROOT) -> list[Row]:
    """Require a complete rectangular table in the declared order."""
    fields = (required + " " + optional).split()
    with (root / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        records = csv.reader(stream, strict=True)
        header = next(records, [])
        if name == "releases" and header == fields[:-1]:
            # Historical registers predate the owner's consolidation decision.
            fields = header
        require(header == fields, name + " header")
        result = []
        for number, values in enumerate(records, 2):
            where = f"{name} row {number}"
            require(len(values) == len(fields), where + " width")
            row = dict(zip(fields, values, strict=True))
            for key, value in row.items():
                require(value == value.strip() and value.isprintable(), where + " " + key)
                require(value or key in optional.split() or key == "depends", where + " " + key)
            result.append(row)
        return result


def validate_task(task: Row, where: str) -> None:
    """Check planning commitments, estimates and the declared kind of proof."""
    status = task["status"]
    require(status in ("Planned", "Active", "Held", "Review", "Done"), where + " status")
    require(status not in ("Active", "Review") or task["assignee"], where + " assignee")
    require(bool(task["hold"]) == (status == "Held"), where + " hold")
    require(task["priority"] in ("P0", "P1", "P2"), where + " priority")
    if "version" in task:
        require(task["version"] in VERSIONS, where + " version")
    for key in ("low", "high"):
        require(re.fullmatch("[0-9]{1,4}", task[key]), where + " " + key)
    require(
        (0 if status == "Done" else 1) <= int(task["low"]) <= int(task["high"]),
        where + " estimates",
    )
    if task["target"]:
        try:
            require(
                date.fromisoformat(task["target"]).isoformat() == task["target"], where + " target"
            )
        except ValueError:
            raise ValueError(where + " target") from None
    proof = task["proof"]
    require(proof in ("local", "pilot", "review", "drill"), where + " proof")
    require(bool(task["evidence"]) == (status == "Done"), where + " evidence")
    if status == "Done":
        ref = "[0-9a-f]{7,40}" if proof == "local" else "[A-Za-z0-9][A-Za-z0-9._/-]*"
        require(re.fullmatch(proof + "@" + ref, task["evidence"]), where + " evidence")


def summarize(rows: list[Row]) -> Row:
    """Count open packages once regardless of the number of dependencies."""
    remaining = [r for r in rows if r["status"] != "Done"]
    return {
        "progress": f"{len(rows) - len(remaining)}/{len(rows)}",
        "effort": "–".join(str(sum(int(r[key]) for r in remaining)) for key in ("low", "high")),
    }


def load() -> tuple[list[Row], list[Row]]:
    """Verify scope and derive task readiness and release sequencing independently."""
    milestones = read("milestones", "id phase title baseline outcome risk recovery count")
    releases = read(
        "releases", "version title owner gate rollback", "receipt ci_seconds rounds included_in"
    )
    tasks = read(
        "tasks",
        "id version priority owner status depends low high title scope acceptance proof",
        "evidence hold assignee target",
    )
    require([m["id"] for m in milestones] == [f"M{i:02}" for i in range(1, 29)], "milestones IDs")
    require([r["version"] for r in releases] == VERSIONS, "releases order")
    validate_scope(milestones, tasks)
    resolve_dependencies(tasks)
    resolve_releases(releases, tasks)
    return tasks, releases


def validate_scope(milestones: list[Row], tasks: list[Row]) -> None:
    """Match task IDs to the declared number of items in each milestone."""
    expected: list[str] = []
    for m in milestones:
        require(re.fullmatch("[1-9]|1[0-9]|2[0-6]", m["count"]), "milestones count")
        expected.extend(m["id"] + chr(97 + n) for n in range(int(m["count"])))
    require([t["id"] for t in tasks] == expected, "tasks IDs or scope")


def resolve_dependencies(tasks: list[Row]) -> None:
    """Mark prerequisites and readiness only for valid, acyclic plans."""
    index = {t["id"]: t for t in tasks}
    for task in tasks:
        validate_task(task, "tasks " + task["id"])
    graph = {}
    for t in tasks:
        where = "tasks " + t["id"]
        deps = t["depends"].split()
        require(len(set(deps)) == len(deps), where + " duplicate dependency")
        graph[t["id"]] = deps
        for dep in deps:
            require(dep in index, where + " unknown dependency")
            if "version" in t:
                require(
                    VERSIONS.index(index[dep]["version"]) <= VERSIONS.index(t["version"]),
                    where + " later dependency",
                )
        t["waiting"] = " ".join(d for d in deps if index[d]["status"] != "Done")
        require(
            not t["waiting"] or t["status"] in ("Planned", "Held"),
            where + " incomplete prerequisites",
        )
        t["state"] = (
            ("Waiting" if t["waiting"] else "Ready") if t["status"] == "Planned" else t["status"]
        )
    try:
        TopologicalSorter(graph).prepare()
    except CycleError:
        raise ValueError("tasks cycle") from None


def resolve_releases(releases: list[Row], tasks: list[Row]) -> None:
    """Preserve sequential releases and allow the single approved 1.0 consolidation."""
    included = [r.get("included_in", "") for r in releases]
    if any(included):
        require(
            included == ["1.0.0"] * 9 + [""]
            and releases[-1]["receipt"] == "v1.0.0@ef80989fa6c68e02eb1071ba31c87224e9641c9a"
            and all(t["status"] == "Done" for t in tasks),
            "releases consolidation",
        )
    previous = True
    for r in releases:
        version = r["version"]
        group = [t for t in tasks if t["version"] == version]
        require(group, "releases empty " + version)
        r.update(summarize(group))
        complete = previous and all(t["status"] == "Done" for t in group)
        r["state"] = "Review" if complete else "Waiting"
        if any(t["state"] == "Held" for t in group):
            r["state"] = "Held"
        if r.get("included_in"):
            require(
                not any(r[field] for field in ("receipt", "ci_seconds", "rounds")),
                "releases included stage " + version,
            )
            r["state"] = "Included in 1.0.0"
            continue
        if r["receipt"]:
            require(
                complete
                and re.fullmatch("v" + re.escape(version) + "@[0-9a-f]{7,40}", r["receipt"]),
                "releases receipt " + version,
            )
            r["state"] = "Recorded"
        for key in ("ci_seconds", "rounds"):
            require(not r[key] or re.fullmatch("[0-9]+", r[key]), "releases " + key)
        previous = bool(r["receipt"])


def enhancements() -> tuple[list[Row], list[Row]]:
    """Load local work separately from the closed publication history."""
    root = ROOT / "enhancements"
    milestones = read(
        "milestones", "id owner title baseline outcome risk recovery count", root=root
    )
    tasks = read(
        "tasks",
        "id priority status depends low high title scope acceptance proof",
        "evidence hold assignee target",
        root=root,
    )
    require([m["id"] for m in milestones] == [f"N{i:02}" for i in range(1, 15)], "milestones IDs")
    validate_scope(milestones, tasks)
    resolve_dependencies(tasks)
    for t in tasks:
        require(t["proof"] != "pilot", "tasks " + t["id"] + " local proof")
    # In an acyclic graph every task reaches the final review iff it is the only sink.
    prerequisites = {key for task in tasks for key in task["depends"].split()}
    require({task["id"] for task in tasks} - prerequisites == {"N14c"}, "final review scope")
    for milestone in milestones:
        group = [t for t in tasks if t["id"].startswith(milestone["id"])]
        for t in group:
            t.update(owner=milestone["owner"], recovery=milestone["recovery"])
        milestone.update(summarize(group))
    occupied: set[str] = set()
    for t in tasks:
        if t["status"] in ("Active", "Review"):
            require(reserve(t, occupied), "conflicting assignments")
    return tasks, milestones


def reserve(task: Row, occupied: set[str]) -> bool:
    """Reserve an owner's lane and any named assignee for a single local task."""
    keys = {"lane/" + task["owner"].casefold()}
    if task["assignee"]:
        keys.add("person/" + task["assignee"].casefold())
    if occupied & keys:
        return False
    occupied.update(keys)
    return True


def show_queue(tasks: list[Row], batch: bool) -> None:
    """List all dependency-ready tasks or suggest one per available lane."""
    occupied: set[str] = set()
    if batch:
        for t in tasks:
            if t["status"] in ("Active", "Review"):
                reserve(t, occupied)
    shown = False
    for t in sorted(tasks, key=lambda t: t["priority"]):
        if t["state"] == "Ready" and (not batch or reserve(t, occupied)):
            print(t["id"], t["priority"], t["owner"], "·", t["title"])
            shown = True
    if not shown:
        if all(t["status"] == "Done" for t in tasks):
            print("All local tasks recorded complete.")
        else:
            print("No available tasks. Check unfinished work and holds in the summary.")


def show_enhancements(tasks: list[Row], milestones: list[Row]) -> None:
    """Summarize local effort and identify work in progress or on hold."""
    total = summarize(tasks)
    print(f"{total['progress']} done · {total['effort']} person-days open · local enhancements")
    for m in milestones:
        print(f"{m['id']} {m['progress']:6} {m['effort']:8} {m['owner']:14} {m['title']}")
    for t in tasks:
        if t["state"] in ("Active", "Review", "Held"):
            print(t["id"], t["state"], t["assignee"], t["hold"])


def main() -> None:
    """Render a validated snapshot without interpreting user-supplied values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enhancements", action="store_true", help="use the local post-1.0 plan")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check", "ready", "batch"):
        modes.add_argument("--" + mode, action="store_true")
    modes.add_argument("--task", metavar="ID")
    args = parser.parse_args()
    if args.batch and not args.enhancements:
        parser.error("--batch requires --enhancements")
    tasks, groups = enhancements() if args.enhancements else load()
    if args.task is not None:
        selected = [t for t in tasks if t["id"] == args.task]
        require(selected, "unknown task")
        for key, value in selected[0].items():
            print(f"{key:12} {value or '—'}")
    elif args.enhancements and (args.ready or args.batch):
        show_queue(tasks, args.batch)
    elif args.ready:
        for t in sorted(tasks, key=lambda t: (VERSIONS.index(t["version"]), t["priority"])):
            if t["state"] == "Ready":
                print(t["version"], t["priority"], t["id"], t["owner"], "·", t["title"])
    elif args.check:
        print("Roadmap records consistent.")
    elif args.enhancements:
        show_enhancements(tasks, groups)
    else:
        total = summarize(tasks)
        print(f"{total['progress']} done · {total['effort']} person-days open")
        for r in groups:
            print(f"{r['version']:7} {r['state']:9} {r['progress']:6} {r['effort']:8} {r['title']}")
        for task in tasks:
            if task["hold"]:
                print(task["id"], task["hold"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, csv.Error, UnicodeError):
        sys.exit("Cannot read roadmap files. Check CSV syntax, paths and UTF-8.")
    except ValueError as error:
        sys.exit(f"Invalid roadmap: {error}")
