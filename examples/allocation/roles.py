"""Reconcile primary ownership, service demand and integer credit separately."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from .assign import Rows
from .edges import Market

type Credits = tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class Role:
    """One time-limited service assignment, never a primary owner."""

    site: str
    seller: str
    kind: Literal["specialist", "temporary"]
    minutes: int
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Coverage:
    """Per-interval counts, including empty primary seats and excluded accounts."""

    covered: int
    queue: tuple[str, ...]
    excluded: tuple[str, ...]
    loads: tuple[tuple[str, int], ...]
    credits: Credits


def account_for(
    graph: Market, rows: Rows, roles: tuple[Role, ...] = (), credits: Credits = ()
) -> Coverage:
    """Rebuild totals from one exported ownership row per input key."""
    owners = dict(rows)
    part = graph.part
    if len(owners) != len(rows) or set(owners) != set(part.control.accounts):
        raise ValueError("missing or repeated account")
    if graph.membership is None and part.scope.mode != "direct":
        raise ValueError("missing territory layout")
    groups: dict[str, str | None] = {}
    loads = {s.key: 0 for s in part.sellers}
    queue = []
    service = set()
    for a in part.accounts:
        primary = owners[a.key]
        if a.key in graph.excluded:
            if primary is not None:
                raise ValueError("excluded account assigned")
            continue
        if a.group and groups.setdefault(a.group, primary) != primary:
            raise ValueError("split group")
        if primary is None:
            queue.append(a.key)
            continue
        if primary not in graph.allowed[a.key] or a.minutes is None:
            raise ValueError("ineligible primary")
        loads[primary] += a.minutes
        service.add((a.key, primary))
    covered = len(service)
    for r in roles:
        pair = (r.site, r.seller)
        if (
            r.site not in owners
            or r.site in graph.excluded
            or r.seller not in loads
            or pair in service
            or type(r.minutes) is not int
            or r.minutes <= 0
            or r.kind not in ("temporary", "specialist")
            or r.start.tzinfo is None
            or r.end.tzinfo is None
            or r.start > part.control.start
            or r.end < part.control.end
        ):
            raise ValueError("invalid, expired or duplicate service role")
        loads[r.seller] += r.minutes
        service.add(pair)
    for seller in part.sellers:
        if loads[seller.key] > (seller.capacity or 0):
            raise ValueError("combined demand exceeds capacity")
    totals: Counter[str] = Counter()
    paid = set()
    for site, recipient, points in credits:
        pair = (site, recipient)
        if type(points) is not int or points <= 0 or pair in paid or pair not in service:
            raise ValueError("invalid credit or missing service")
        totals[site] += points
        paid.add(pair)
    if any(v != 10000 for v in totals.values()):
        raise ValueError("credit must total 10000 basis points per allocated site")
    return Coverage(
        covered,
        tuple(sorted(queue)),
        graph.excluded,
        tuple(sorted(loads.items())),
        tuple(sorted(credits)),
    )
