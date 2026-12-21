"""Check and display the local engine roadmap. No network, commands or file writes."""

import argparse
import csv
import re
import sys
from datetime import date
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "engineering/roadmap"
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


def next_generation() -> tuple[list[Row], list[Row], list[Row]]:
    """Validate every table before rendering any part of a local plan."""
    root = ROOT / "next-generation"
    milestones = read("milestones", "id title count", root=root)
    prs = read("prs", "id release branch weight tier title purpose rollback", root=root)
    tasks = read(
        "tasks",
        "id pr priority owner low high depends files commit current approach first acceptance proof status",
        "evidence hold assignee target",
        root=root,
    )
    scope = "X01 R01 X02 X03 X04 R02 X05 X06 X07 R03 GTM-01 GTM-02 GTM-03 GTM-04 GTM-05 R04"
    require([m["id"] for m in milestones] == scope.split(), "milestone scope")
    validate_scope(milestones, tasks)
    scenarios = read(
        "scenarios", "id task baseline constraints objective exceptions owners rollback", root=root
    )
    index = {t["id"]: t for t in tasks}
    require([s["id"] for s in scenarios] == [f"S{i:02}" for i in range(1, 17)], "scenarios scope")
    for s in scenarios:
        require(s["task"] in index and s["task"].startswith("GTM-"), s["id"] + " task")
    require([m["count"] for m in milestones[-6:-1]] == list("45545"), "GTM scope")
    resolve_dependencies(tasks)
    require(
        {"X01a", "X01b", "X01c"} <= set(index["GTM-01a"]["depends"].split()), "planning controls"
    )
    # Refuse a detached downstream branch even if all release sinks still join.
    ancestors: dict[str, set[str]] = {}
    graph = {i: t["depends"].split() for i, t in index.items()}
    for i in TopologicalSorter(graph).static_order():
        parents = set(graph[i])
        ancestors[i] = parents.union(*(ancestors[d] for d in parents))
        if i.startswith("GTM-") and i != "GTM-01a":
            require("GTM-01a" in ancestors[i], i + " planning intake")
            if not i.startswith("GTM-01"):
                gate = "GTM-01d" if i in ("GTM-05a", "GTM-05b") else "GTM-05a"
                require(gate in ancestors[i], i + " planning gate")
    by_pr = {p["id"]: p for p in prs}
    require(len(by_pr) == len(prs) == len({p["branch"] for p in prs}), "duplicate PR")
    require(set(by_pr) == {t["pr"] for t in tasks}, "PR scope")
    versions = ["1.1.1", "1.2.0", "1.3.0", "1.4.0"]
    order = [p["release"] for p in prs]
    require(sorted(set(order)) == versions and order == sorted(order), "release scope")
    earlier: set[str] = set()
    for n, p in enumerate(prs, 2):
        where = f"prs row {n}"
        require(re.fullmatch("[A-Z][A-Z0-9-]*", p["id"]), where + " id")
        require(re.fullmatch("[a-z]+/[a-z][a-z0-9-]*", p["branch"]), where + " branch")
        require(
            re.fullmatch("[1-9][0-9]{0,2}", p["weight"]) and int(p["weight"]) <= 800,
            where + " size",
        )
        require(p["tier"] in ("1", "2", "3"), where + " tier")
        members = [t for t in tasks if t["pr"] == p["id"]]
        deps = {index[d]["pr"] for t in members for d in t["depends"].split()} - {p["id"]}
        require(deps <= earlier, where + " PR order or cycle")
        require(
            all(versions.index(by_pr[d]["release"]) <= versions.index(p["release"]) for d in deps),
            where + " later release",
        )
        earlier.add(p["id"])
        p.update(requires=" ".join(sorted(deps)), members=" ".join(t["id"] for t in members))
        for t in members:
            where = "tasks " + t["id"]
            require(t["proof"] != "pilot" and int(t["low"]) > 0, where + " local estimate")
            for field in ("owner", "assignee"):
                require(
                    not t[field] or re.fullmatch("[A-Za-z][A-Za-z0-9_-]*", t[field]),
                    where + " " + field,
                )
            paths = t["files"].split()
            require(
                paths
                and all(
                    re.fullmatch(r"[a-zA-Z0-9_][-a-zA-Z0-9_.]*(/[a-zA-Z0-9_][-a-zA-Z0-9_.]*)*", f)
                    for f in paths
                ),
                where + " files",
            )
            require(
                re.fullmatch("(fix|test|feat|docs|build|refactor): .+", t["commit"]),
                where + " commit",
            )
            require(
                t["first"] != t["acceptance"]
                and all(len(t[k].split()) >= 2 for k in ("first", "acceptance")),
                where + " test",
            )
            require(".." not in t["evidence"], where + " evidence")
            t.update(
                title=t["commit"],
                branch=p["branch"],
                release=p["release"],
                tier=p["tier"],
                rollback=p["rollback"],
                record=f"work/next/{t['id']}/",
                requires=p["requires"],
            )
    for m in milestones:
        m.update(summarize([t for t in tasks if t["id"][:-1] == m["id"]]))
    used = {d for t in tasks for d in t["depends"].split()}
    for n, v in enumerate(versions, 1):
        group = [t for t in tasks if t["release"] == v]
        internal = {d for t in group for d in t["depends"].split()}
        last = f"R0{n}b"
        require(
            last in index and index[last]["depends"].split() == [f"R0{n}a"], v + " qualification"
        )
        require({t["id"] for t in group} - internal == {last}, v + " unqualified tasks")
        require(n == 4 or last in graph.get(f"R0{n + 1}a", []), v + " release order")
    require(set(index) - used == {"R04b"}, "final gate")
    busy: list[Row] = []
    for t in tasks:
        if t["status"] in ("Active", "Review"):
            require(available(t, busy), "conflicting writers")
            busy.append(t)
    return tasks, milestones, prs


def available(task: Row, busy: list[Row]) -> bool:
    """Protect the branch, role, operator and overlapping Mac paths."""
    for other in busy:
        if any(
            task[k] and task[k].casefold() == other[k].casefold()
            for k in ("pr", "owner", "assignee")
        ):
            return False
        for left in task["files"].casefold().split():
            for right in other["files"].casefold().split():
                if (left + "/").startswith(right + "/") or (right + "/").startswith(left + "/"):
                    return False
    return True


def dispatch(tasks: list[Row], slots: int, key: str) -> tuple[int, list[str]]:
    """List schedule in register order within priority, keeping live claims first."""
    running: dict[str, int] = {}
    pending = sorted(
        (t for t in tasks if t["status"] != "Done"),
        key=lambda t: (t["status"] not in ("Active", "Review"), t["priority"]),
    )
    batch: list[str] = []
    now = 0
    while pending:
        waiting = {t["id"] for t in pending}
        busy = [t for t in pending if t["id"] in running]
        for t in pending:
            if len(busy) >= slots:
                break
            if (
                t["status"] != "Held"
                and not waiting.intersection(t["depends"].split())
                and available(t, busy)
            ):
                running[t["id"]] = now + int(t[key])
                busy.append(t)
                if not now and t["status"] == "Planned":
                    batch.append(t["id"])
        if not running:
            return -1, batch
        now = min(running.values())
        finished = {i for i, end in running.items() if end == now}
        pending = [t for t in pending if t["id"] not in finished]
        for i in finished:
            del running[i]
    return now, batch


def show_next(tasks: list[Row], milestones: list[Row], prs: list[Row]) -> None:
    """Separate engineering work, readiness for local review and dependency floors."""
    total = summarize(tasks)
    print(f"{total['progress']} done · {total['effort']} person-days open")
    for m in milestones:
        print(m["id"], m["progress"], m["effort"], m["title"])
    for t in tasks:
        if t["state"] not in ("Done", "Ready"):
            print(t["id"], t["state"], t["owner"], t["assignee"], t["waiting"], t["hold"])
    incomplete = {t["pr"] for t in tasks if t["status"] != "Done"}
    for p in prs:
        if incomplete.intersection(p["requires"].split()):
            incomplete.add(p["id"])
    for group in ("pr", "release"):
        for code in dict.fromkeys(p["id" if group == "pr" else group] for p in prs):
            rows = [t for t in tasks if t[group] == code]
            left = [t["id"] for t in rows if t["status"] != "Done"]
            if group == "pr":
                p = next(p for p in prs if p["id"] == code)
                left.extend(sorted(incomplete.intersection(p["requires"].split())))
            state = "waiting " + " ".join(left) if left else "ready for local review"
            print(group, code, state)
            if group == "pr":
                print(" ", p["branch"], p["members"], "after", p["requires"] or "base")
    remaining = {t["id"]: t for t in tasks if t["status"] != "Done"}
    for key in ("low", "high"):
        paths: dict[str, tuple[int, list[str]]] = {}
        graph = {i: set(t["waiting"].split()) for i, t in remaining.items()}
        for i in TopologicalSorter(graph).static_order():
            days, path = max((paths[d] for d in graph[i]), default=(0, []))
            paths[i] = (days + int(remaining[i][key]), path + [i])
        days, path = max(paths.values(), default=(0, []))
        print(key, "critical", days, *path)
        for slots in (1, 2, 4):
            elapsed, _ = dispatch(tasks, slots, key)
            print(key, slots, "lanes", elapsed if elapsed >= 0 else "held")


def main() -> None:
    """Render a validated snapshot without interpreting user-supplied values."""
    parser = argparse.ArgumentParser(description=__doc__)
    register = parser.add_mutually_exclusive_group()
    register.add_argument("--next", action="store_true", help="use the post-1.1 plan")
    register.add_argument("--enhancements", action="store_true", help="use the local post-1.0 plan")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check", "ready", "batch"):
        modes.add_argument("--" + mode, action="store_true")
    modes.add_argument("--task", metavar="ID")
    args = parser.parse_args()
    if args.next:
        tasks, groups, prs = next_generation()
        if args.batch:
            _, batch = dispatch(
                tasks, max(4, len([t for t in tasks if t["status"] in ("Active", "Review")])), "low"
            )
            print(" ".join(batch) or "No available tasks.")
            return
        if not (args.task is not None or args.check or args.ready):
            show_next(tasks, groups, prs)
            return
    elif args.batch and not args.enhancements:
        parser.error("--batch requires --enhancements")
    else:
        tasks, groups = enhancements() if args.enhancements else load()
    if args.task is not None:
        selected = [t for t in tasks if t["id"] == args.task]
        require(selected, "unknown task")
        for key, value in selected[0].items():
            print(f"{key:12} {value or '—'}")
    elif (args.enhancements or args.next) and (args.ready or args.batch):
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
