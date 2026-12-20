"""Offline, single-worker allocation trials. Use --matrix only on an admitted host."""

import gc
import json
import resource
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from statistics import median
from time import perf_counter, process_time
from typing import Any

from examples.capacity_profiles import MAX_PEAK_MIB, MAX_SECONDS, Host, observe

from .assign import Rows, assign
from .edges import build_edges
from .inputs import Slice
from .market import synthetic
from .status import judge

type Record = dict[str, Any]
type Case = tuple[int, int, int, str]
SEED = 42


def schedule() -> tuple[Case, ...]:
    """Reverse the order of eligibility regimes on alternate repetitions."""
    return tuple(
        (i, n, k, m)
        for i in range(1, 4)
        for n in (1000, 10000)
        for k in (10, 100)
        for m in (("dense", "sparse") if i % 2 else ("sparse", "dense"))
    )


def _dense(part: Slice, regional: bool) -> dict[str, tuple[str, ...]]:
    """Independently inspect all pairs on this generated, ungrouped direct-owner fixture."""
    supply = {
        s.key: (s.regions, (s.minutes - s.absence) * s.ramp_bp // 10000 - s.committed)
        for s in part.sellers
        if s.eligible and s.minutes is not None
    }
    return {
        a.key: tuple(
            x
            for x, (regions, capacity) in supply.items()
            if (not regional or a.geography in regions)
            and a.minutes is not None
            and a.minutes <= capacity
        )
        for a in part.accounts
    }


def _check(part: Slice, pairs: dict[str, tuple[str, ...]], rows: Rows) -> tuple[int, int, int, int]:
    """Recompute owner validity, minutes, queue and disrupted accounts from the raw fixture."""
    owners = dict(rows)
    if set(owners) != set(part.control.accounts) or len(owners) != len(rows):
        raise ValueError("assignment keys changed")
    load: Counter[str] = Counter()
    queued = lost = moves = 0
    for a in part.accounts:
        x = owners[a.key]
        if a.minutes is None or a.potential is None:
            raise ValueError("unexpected synthetic gap")
        if x is None:
            queued += 1
            lost += a.potential
        elif x not in pairs[a.key]:
            raise ValueError("invalid synthetic owner")
        else:
            moves += x != a.prior_owner
            load[x] += a.minutes
    for s in part.sellers:
        if (
            s.minutes is None
            or load[s.key] > (s.minutes - s.absence) * s.ramp_bp // 10000 - s.committed
        ):
            raise ValueError("supply exceeded")
    return queued, lost, moves, max(load.values(), default=0)


def benchmark(n: int, k: int, market: str, *, reverse: bool = False, budget: int = 1) -> Record:
    """Time an indexed screen against a dense oracle, holding all service facts fixed."""
    if (
        market not in ("dense", "sparse")
        or not 1 <= n <= 10000
        or not 1 <= k <= 100
        or type(budget) is not int
        or budget not in (0, 1)
    ):
        raise ValueError("outside trial envelope")
    if n > 100 and observe().holds():
        raise ValueError("host admission withheld")
    start, cpu = perf_counter(), process_time()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    source = synthetic(tuple((str(i), str(i)) for i in range(n)), seed=SEED, sellers=k)
    part = source.part
    inputs = part.digest()
    prepared = perf_counter()
    regional = market == "sparse"
    if reverse:
        graph = build_edges(part, require=("geography",) if regional else ())
        mid = perf_counter()
        dense = _dense(part, regional)
    else:
        dense = _dense(part, regional)
        mid = perf_counter()
        graph = build_edges(part, require=("geography",) if regional else ())
    screened = perf_counter()
    generated = sum(map(len, dense.values()))
    rejected = sum(sum(x.values()) for x in graph.rejected.values())
    if dense != graph.allowed or generated + rejected != n * k:
        raise ValueError("edge census mismatch")
    trial = assign(graph, budget=budget)
    retained = assign(graph, method="retain")
    repaired = assign(graph, method="repair")
    searched = perf_counter()
    status = judge(graph, trial)
    if retained.rows is None or repaired.rows is None:
        raise ValueError("missing heuristic output")
    queue, lost, moves, peak = _check(part, dense, repaired.rows)
    baseline = _check(part, dense, retained.rows)
    unresolved = _check(part, dense, trial.rows)[0] if trial.rows is not None else n
    if queue < status.queue_bound or unresolved < status.queue_bound:
        raise ValueError("invalid coverage bound")
    signature = sha256(
        json.dumps(
            (inputs, dense, retained.rows, repaired.rows, trial.rows), sort_keys=True
        ).encode()
    ).hexdigest()
    end = resource.getrusage(resource.RUSAGE_SELF)
    peak_mib = end.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return dict(
        accounts=n,
        sellers=k,
        market=market,
        seed=SEED,
        inputs=inputs,
        signature=signature,
        possible=n * k,
        generated=generated,
        rejected=rejected,
        scarce=sum(len(v) <= 1 for v in dense.values()),
        group_size=1,
        locks=0,
        capacity=part.control.capacity,
        demand=part.control.demand,
        budget=budget,
        examined=trial.examined,
        termination=status.termination,
        validation=status.validation,
        unresolved=unresolved,
        queue_bound=status.queue_bound,
        shortfall=status.shortfall,
        retained_queue=baseline[0],
        retained_lost=baseline[1],
        queue=queue,
        repaired=n - queue,
        lost=lost,
        moves=moves,
        worst_minutes=peak,
        indexed_first=reverse,
        prepare_ms=(prepared - start) * 1000,
        indexed_ms=((mid - prepared) if reverse else (screened - mid)) * 1000,
        dense_ms=((screened - mid) if reverse else (mid - prepared)) * 1000,
        search_ms=(searched - screened) * 1000,
        check_ms=(perf_counter() - searched) * 1000,
        wall_ms=(perf_counter() - start) * 1000,
        cpu_ms=(process_time() - cpu) * 1000,
        peak_mib=peak_mib,
        blocks_in=end.ru_inblock - usage.ru_inblock,
        blocks_out=end.ru_oublock - usage.ru_oublock,
    )


def summary(records: list[Record]) -> list[Record]:
    """Require complete ordered evidence and identical pair identities before summarizing."""
    groups: dict[tuple[int, int, str, str], list[Record]] = {}
    inputs: dict[tuple[int, int], str] = {}
    decisions: dict[tuple[int, int, str], Record] = {}
    counts = (
        "generated",
        "rejected",
        "scarce",
        "locks",
        "capacity",
        "demand",
        "examined",
        "unresolved",
        "queue_bound",
        "shortfall",
        "retained_queue",
        "retained_lost",
        "queue",
        "repaired",
        "lost",
        "moves",
        "worst_minutes",
        "blocks_in",
        "blocks_out",
    )
    measures = (
        "prepare_ms",
        "indexed_ms",
        "dense_ms",
        "search_ms",
        "check_ms",
        "wall_ms",
        "cpu_ms",
        "peak_mib",
    )
    varying = {
        *measures,
        "blocks_in",
        "blocks_out",
        "host",
        "after",
        "repeat",
        "run",
        "indexed_first",
    }
    if len(records) != 2 * len(schedule()):
        raise ValueError("incomplete evidence")
    for index, (i, n, k, m) in enumerate(schedule()):
        for j, run in enumerate(("cold", "warm")):
            r = records[index * 2 + j]
            decision = {key: value for key, value in r.items() if key not in varying}
            if (
                (r["repeat"], r["accounts"], r["sellers"], r["market"], r["run"])
                != (i, n, k, m, run)
                or any(type(r[f]) is not int or r[f] < 0 for f in counts)
                or any(not isfinite(r[f]) or r[f] <= 0 for f in measures)
                or r["possible"] != n * k
                or r["scarce"] > n
                or r["locks"] > n
                or r["moves"] > r["repaired"]
                or r["examined"] > r["budget"]
                or not r["queue_bound"] <= r["unresolved"] <= n
                or not r["queue_bound"] <= r["retained_queue"] <= n
                or r["queue_bound"] > r["queue"]
                or r["generated"] + r["rejected"] != n * k
                or r["queue"] + r["repaired"] != n
                or r["seed"] != SEED
                or r["budget"] != 1
                or r["indexed_first"] != (i % 2 == 0)
                or Host(**r["host"]).holds()
                or Host(**r["after"]).holds()
                or not 0 < r["wall_ms"] <= MAX_SECONDS * 1000
                or not 0 < r["peak_mib"] <= MAX_PEAK_MIB
                or inputs.setdefault((n, k), r["inputs"]) != r["inputs"]
                or decisions.setdefault((n, k, m), decision) != decision
            ):
                raise ValueError("mismatched trial")
            groups.setdefault((n, k, m, run), []).append(r)
    result = []
    for key, items in groups.items():
        metrics = {}
        for metric in ("indexed_ms", "dense_ms", "search_ms", "wall_ms", "cpu_ms", "peak_mib"):
            values = [r[metric] for r in items]
            metrics[metric] = (min(values), median(values), max(values))
        result.append(
            dict(
                case=key,
                range_median=metrics,
                worst_queue=max(r["queue"] for r in items),
                worst_lost=max(r["lost"] for r in items),
                worst_moves=max(r["moves"] for r in items),
            )
        )
    return result


def _case(index: int) -> None:
    """Pair cold and warm passes without claiming separate process peaks."""
    if not 0 <= index < len(schedule()):
        raise ValueError("unknown case")
    i, n, k, m = schedule()[index]
    for run in ("cold", "warm"):
        gc.collect()
        host = observe()
        if host.holds():
            print(json.dumps(dict(case=index, held=host.holds(), host=asdict(host))), flush=True)
            raise ValueError("trial held")
        r = benchmark(n, k, m, reverse=i % 2 == 0)
        after = observe()
        r.update(repeat=i, run=run, host=asdict(host), after=asdict(after))
        print(json.dumps(r, allow_nan=False), flush=True)
        if after.holds() or r["peak_mib"] > MAX_PEAK_MIB or r["wall_ms"] > MAX_SECONDS * 1000:
            raise ValueError("resource limit")


def main(args: list[str]) -> int:
    """Print ordered evidence as JSON lines and stop on the first failed control."""
    try:
        if len(args) == 2 and args[0] == "--case":
            _case(int(args[1]))
        elif args == ["--matrix"]:
            records: list[Record] = []
            for idx in range(len(schedule())):
                try:
                    child = subprocess.run(
                        [sys.executable, "-m", "examples.allocation.trials", "--case", str(idx)],
                        text=True,
                        stdout=subprocess.PIPE,
                        timeout=2 * MAX_SECONDS + 15,
                        check=False,
                    )
                except subprocess.TimeoutExpired as error:
                    # A timeout may cut a line in the middle of a UTF-8 sequence.
                    output = error.stdout or b""
                    if isinstance(output, str):
                        output = output.encode()
                    for line in output.split(b"\n")[:-1]:
                        print(line.decode(), flush=True)
                    print(json.dumps(dict(case=idx, failed=True, timeout=error.timeout)))
                    return 2
                print(child.stdout, end="", flush=True)
                if child.returncode:
                    print(json.dumps(dict(case=idx, failed=True)))
                    return 2
                records.extend(json.loads(line) for line in child.stdout.splitlines())
            print(json.dumps(dict(summary=summary(records))))
        else:
            raise ValueError("expected --matrix or --case INDEX")
    except (ValueError, KeyError, OSError, subprocess.SubprocessError):
        print("Trial withheld. Check admission and paired controls.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
