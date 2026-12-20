"""Canonical private draft bytes for one interval. No approval or delivery."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256

from ml_contracts.base import Contract

from .joint import Result, Scenario, search
from .reasons import explain


def _default(value: object) -> object:
    """Serialize only the types used by this fixture."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Fraction):
        return (value.numerator, value.denominator)
    if isinstance(value, Contract):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError("unsupported draft value")


def _serialize(value: object) -> bytes:
    """Use exact integers and deterministic ordering for local comparison."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_default
    ).encode()


def _closure(s: Scenario, units: dict[str, str]) -> None:
    """Traverse raw group and parent links, including out-of-scope ancestors."""
    links: dict[str, set[str]] = defaultdict(set)
    groups: dict[str, str] = {}
    for a in s.part.accounts:
        peers = []
        if a.parent:
            peers.append(a.parent)
        if a.group:
            peers.append(groups.setdefault(a.group, a.key))
        for field in peers:
            links[field].add(a.key)
            links[a.key].add(field)
    seen = set()
    for key in units:
        if key in seen:
            continue
        stack = [key]
        while stack:
            site = stack.pop()
            if site not in seen:
                if site in units and units[site] != units[key]:
                    raise ValueError("split parent or group")
                seen.add(site)
                stack.extend(links[site])


def _connected(s: Scenario, sites: set[str]) -> None:
    """Check induced connectivity without planner graph traversal."""
    if not s.graph.adjacency:
        return
    remaining = sites - {w.account for w in s.graph.waivers}
    if not remaining:
        return
    reached = {remaining.pop()}
    while remaining:
        found = {
            k
            for e in s.graph.adjacency.edges
            if reached.intersection(e)
            for k in e
            if k in remaining
        }
        if not found:
            raise ValueError("disconnected sites")
        remaining -= found
        reached |= found


def _audit(s: Scenario, r: Result) -> None:
    """Check draft membership and service against the original source rows."""
    part, layout = s.part, r.layout
    owners = dict(r.rows)
    skipped = {a.key for a in part.accounts if a.key in part.scope.excluded or a.status == "house"}
    active = set(part.control.accounts) - skipped
    sites = {k: u.key for u in s.graph.units for k in u.accounts}
    unit_ids = {u.key for u in s.graph.units}
    books = dict(layout.membership)
    staff = dict(layout.staff)
    if (
        set(owners) != set(part.control.accounts)
        or len(owners) != len(r.rows)
        or set(sites) != active
        or len(sites) != sum(len(u.accounts) for u in s.graph.units)
        or len(unit_ids) != len(s.graph.units)
        or set(books) != unit_ids
        or len(books) != len(layout.membership)
        or set(books.values()) != set(staff) | set(layout.gaps)
        or set(staff) & set(layout.gaps)
        or len(set(staff.values())) != len(layout.staff)
        or len(staff) != len(layout.staff)
        or len(set(books.values())) not in s.counts
        or any(books[k] != b for k, b in s.locked)
        or any(owners[k] is not None for k in skipped)
    ):
        raise ValueError("membership or staffing mismatch")
    _closure(s, sites)
    if any(len({owners[k] for k in u.accounts}) > 1 for u in s.graph.units):
        raise ValueError("split primary")
    for t in set(books.values()):
        members = {k for k, u in sites.items() if books[u] == t}
        _connected(s, members - set(layout.unplaceable))
        _connected(s, {k for k in members if owners[k]})
    sellers = {x.key: x for x in part.sellers}
    loads: Counter[str] = Counter()
    serviced = set()
    moves = 0
    waived = {(g.rule, g.account) for g in s.grants}
    for a in part.accounts:
        k = a.key
        x = owners[k]
        if x is None:
            continue
        if (
            x not in sellers
            or not sellers[x].eligible
            or a.minutes is None
            or staff.get(books[sites[k]]) != x
            or (a.protected and a.prior_owner != x)
            or a.status in ("unknown", "pending")
            or any(
                rule.hard
                and k in rule.accounts
                and (rule.key, k) not in waived
                and x not in rule.allowed
                for rule in s.rules
            )
        ):
            raise ValueError("invalid primary or lock")
        for name in s.require:
            criteria = sellers[x].regions if name == "geography" else sellers[x].skills
            if getattr(a, name) not in criteria:
                raise ValueError("skill or region mismatch")
        serviced.add((k, x))
        loads[x] += a.minutes
        moves += int(a.prior_owner not in (None, x))
    if moves != r.moves or (s.max_moves is not None and moves > s.max_moves):
        raise ValueError("movement limit")
    for role in s.roles:
        pair = (role.site, role.seller)
        if (
            role.site not in active
            or role.seller not in sellers
            or pair in serviced
            or role.start > part.control.start
            or role.end < part.control.end
            or role.minutes <= 0
        ):
            raise ValueError("invalid service detail")
        serviced.add(pair)
        loads[role.seller] += role.minutes
    paid = set()
    shares: Counter[str] = Counter()
    for k, x, bp in s.credits:
        if (k, x) not in serviced or (k, x) in paid or type(bp) is not int or bp <= 0:
            raise ValueError("invalid credit detail")
        paid.add((k, x))
        shares[k] += bp
    if any(n != 10000 for n in shares.values()):
        raise ValueError("credit sum")
    for x, seller in sellers.items():
        cap = (
            None
            if seller.minutes is None or not seller.eligible
            else ((seller.minutes - seller.absence) * seller.ramp_bp // 10000 - seller.committed)
        )
        if loads[x] > (cap or 0) or dict(r.coverage.loads)[x] != loads[x]:
            raise ValueError("capacity mismatch")
    queue = {k for k in active if owners[k] is None}
    if (
        set(r.coverage.queue) != queue
        or set(r.coverage.excluded) != skipped
        or r.coverage.covered != len(active) - len(queue)
        or set(layout.unplaceable) - queue
    ):
        raise ValueError("unreconciled queue")


def _encode(s: Scenario, r: Result) -> bytes:
    """Bind the private evidence and the complete trial policy, including exceptions."""
    layout = r.layout
    return _serialize(
        {
            "schema": "staffed-draft-v1",
            "version": s.part.scope.decision,
            "binding": sha256(_serialize(s)).hexdigest(),
            "inputs": s.part.digest(),
            "scope": s.part.scope,
            "control": s.part.control,
            "units": s.graph.units,
            "membership": layout.membership,
            "staff": layout.staff,
            "gaps": layout.gaps,
            "changes": layout.changes,
            "unplaceable": layout.unplaceable,
            "rows": r.rows,
            "roles": s.roles,
            "credits": s.credits,
            "coverage": r.coverage,
            "exceptions": (*s.grants, *s.graph.waivers),
            "rules": s.rules,
            "reasons": explain(s, r),
            "moves": r.moves,
            "exposed": r.exposed,
            "peak": r.peak,
            "deviation": r.deviation,
            "travel": r.travel,
            "lost": r.lost,
            "status": "complete" if r.complete else "partial",
        }
    )


def export(s: Scenario, result: Result) -> bytes:
    """Return a restricted draft only after checking it belongs to the frozen trial."""
    s = s.normalized()
    if result not in search(s).alternatives:
        raise ValueError("unrecognized draft")
    _audit(s, result)
    return _encode(s, result)


def readback(s: Scenario, data: bytes) -> Result:
    """Accept only canonical bytes of a reproduced, independently audited draft."""
    s = s.normalized()
    body = json.loads(data)
    if not isinstance(body, dict) or body.get("schema") != "staffed-draft-v1":
        raise ValueError("unsupported draft")
    for result in search(s).alternatives:
        if (
            body.get("rows") == [list(row) for row in result.rows]
            and body.get("membership") == [list(pair) for pair in result.layout.membership]
            and _encode(s, result) == data
        ):
            _audit(s, result)
            return result
    raise ValueError("stale or inconsistent draft")
