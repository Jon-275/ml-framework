"""Freeze complete per-slice facts. Amounts and minutes are integer slice totals."""

from typing import Annotated, Literal, Self

from ml_contracts.base import Contract, distinct
from pydantic import ConfigDict, Field, model_validator
from pydantic import NonNegativeInt as Count

from .scope import Interval, Key, Scope, Time


class Source(Interval):
    """A single immutable observation, split upstream when effort changes."""

    source: Key
    source_key: Key
    revision: Key
    key: Key
    observed: Time
    available: Time
    scheduled: bool = False


type Variant = Literal["none", "low", "central", "high"]


class Account(Source):
    """One unit of service, including its point-in-time relationship and measure."""

    site: Key | None = None
    parent: Key | None = None
    group: Key | None = None
    industry: Key | None = None
    segment: Key | None = None
    geography: Key | None = None
    precision: Key | None = None
    product: Key | None = None
    channel: Key | None = None
    language: Key | None = None
    prior_owner: Key | None = None
    prior_territory: Key | None = None
    baseline: Key | None = None
    overlays: tuple[Key, ...] = ()
    protected: bool = False
    status: Literal["new", "continuing", "house", "pending", "unknown"] = "new"
    stage: Key | None = None
    opened: Time | None = None
    renewal: Time | None = None
    minutes: Count | None
    installed: Count
    quota: Count | None = None
    transition: Count = 0
    potential: Count | None
    low: Count | None = None
    high: Count | None = None
    method: Key = "synthetic"
    fit_cutoff: Time | None = None

    def estimate(self, variant: Variant) -> int | None:
        """Distinguish absent estimates from a known zero."""
        return {"none": None, "low": self.low, "central": self.potential, "high": self.high}[
            variant
        ]


class Seller(Source):
    """One service interval including other obligations."""

    team: Key | None = None
    manager: Key | None = None
    regions: tuple[Key, ...] = ()
    skills: tuple[Key, ...] = ()
    eligible: bool | None
    minutes: Count | None
    absence: Count = 0
    ramp_bp: Annotated[int, Field(ge=0, le=10000)] = 10000
    committed: Count = 0

    @property
    def capacity(self) -> int | None:
        """Floor ramped present minutes, then subtract committed work once."""
        if self.minutes is None or self.eligible is None:
            return None
        net = (self.minutes - self.absence) * self.ramp_bp // 10000 - self.committed
        if net < 0 or self.absence > self.minutes:
            raise ValueError("overcommitted supply")
        return net if self.eligible else 0


class Territory(Source):
    """One boundary version with explicit staff and lineage."""

    bucket: Key
    staff: tuple[Key, ...] = ()
    predecessors: tuple[Key, ...] = ()
    neighbors: tuple[Key, ...] = ()


type Fact = Account | Seller | Territory


class Control(Interval):
    """Independent rosters and known sums, in declared currency units and minutes."""

    accounts: tuple[Key, ...]
    sellers: tuple[Key, ...]
    territories: tuple[Key, ...]
    currency: Key = "USD"
    scale: Annotated[int, Field(gt=0)] = 1
    scenario: Key = "central"
    installed: Count
    potential: Count
    demand: Count
    capacity: Count


class Slice(Contract):
    """Read-only input for both controls and alternatives."""

    model_config = ConfigDict(hide_input_in_errors=True)
    scope: Scope
    control: Control
    accounts: tuple[Account, ...]
    sellers: tuple[Seller, ...]
    territories: tuple[Territory, ...]

    @model_validator(mode="after")
    def validate_snapshot(self) -> Self:
        """Enforce the same checks on deserialized and newly frozen slices."""
        c = self.control
        if c.start < self.scope.start or c.end > self.scope.end:
            raise ValueError("slice outside decision")
        facts = (*self.accounts, *self.sellers, *self.territories)
        _sources(self.scope, facts)
        if any(f.start > c.start or f.end < c.end for f in facts):
            raise ValueError("inactive or unsliced fact")
        _check(self)
        return self

    @property
    def unknowns(self) -> tuple[tuple[str, str], ...]:
        """Expose missing assignment and valuation inputs."""
        return tuple(
            (row.key, name)
            for rows, names in (
                (self.accounts, ("geography", "minutes", "potential")),
                (self.sellers, ("eligible", "capacity")),
            )
            for row in rows
            for name in names
            if getattr(row, name) is None
        )


def _check(part: Slice) -> None:
    """Reject invalid references and reconcile independent slice totals."""
    s, c = part.scope, part.control
    for rows, keys in (
        (part.accounts, c.accounts),
        (part.sellers, c.sellers),
        (part.territories, c.territories),
    ):
        distinct(keys, "control identities")
        if tuple(r.key for r in rows) != tuple(sorted(keys)):
            raise ValueError("roster mismatch")
    owners = set(c.sellers)
    books = set(c.territories)
    parents = {r.key: r.parent for r in part.accounts}
    if set(s.excluded) - parents.keys() or set(s.pool) - owners:
        raise ValueError("unknown scope key")
    for t in part.territories:
        distinct(t.staff, "staff")
        if set(t.staff) - owners or set(t.neighbors) - books:
            raise ValueError("unknown territory reference")
    for a in part.accounts:
        path: set[str] = set()
        node: str | None = a.key
        while node is not None:
            if node in path or node not in parents:
                raise ValueError("broken parent chain")
            path.add(node)
            node = parents[node]
        if (
            a.prior_owner
            and a.prior_owner not in owners
            or set(a.overlays) - owners
            or a.prior_territory
            and a.prior_territory not in books
        ):
            raise ValueError("unknown relationship")
        prior = bool(a.prior_owner or a.prior_territory or a.overlays)
        if (
            prior
            and not a.baseline
            or a.baseline
            and a.baseline != s.baseline
            or a.status == "continuing"
            and not a.baseline
            or a.protected
            and not a.prior_owner
            or s.mode == "fixed"
            and not a.prior_territory
        ):
            raise ValueError("invalid prior ledger")
        if (
            a.opened
            and a.opened > a.observed
            or a.fit_cutoff
            and a.fit_cutoff > a.observed
            or a.method != "synthetic"
            and a.fit_cutoff is None
        ):
            raise ValueError("future or undated measure")
        if (a.low, a.high) != (None, None) and not (
            a.low is not None
            and a.high is not None
            and a.potential is not None
            and a.low <= a.potential <= a.high
        ):
            raise ValueError("invalid estimate range")
    if (
        sum(a.installed for a in part.accounts) != c.installed
        or sum(a.potential for a in part.accounts if a.potential is not None) != c.potential
        or sum(a.minutes for a in part.accounts if a.minutes is not None) != c.demand
        or sum(x.capacity for x in part.sellers if x.capacity is not None) != c.capacity
    ):
        raise ValueError("amount or minute control mismatch")


def _sources(scope: Scope, checked: tuple[Source, ...]) -> None:
    """Reject collisions and facts not available when the decision was made."""
    sources: dict[tuple[str, str, str], str] = {}
    for f in checked:
        identity = (type(f).__name__, f.source, f.source_key)
        if sources.setdefault(identity, f.key) != f.key:
            raise ValueError("source identity collision")
        if (
            not f.observed <= f.available <= scope.cutoff
            or f.start > scope.cutoff
            and not f.scheduled
        ):
            raise ValueError("unknown or unscheduled revision")


def freeze(
    scope: Scope, facts: tuple[Fact, ...], controls: tuple[Control, ...]
) -> tuple[Slice, ...]:
    """Require a complete set of contiguous controls, split at every fact boundary."""
    scope = Scope.model_validate(scope)
    periods = sorted((Control.model_validate(c) for c in controls), key=lambda c: c.start)
    edges = [scope.start, *(c.end for c in periods)]
    if edges[-1] != scope.end or edges[:-1] != [c.start for c in periods]:
        raise ValueError("incomplete controls")
    checked = sorted((type(f).model_validate(f) for f in facts), key=lambda f: f.key)
    _sources(scope, tuple(checked))
    for f in checked:
        if (
            max(scope.start, f.start) not in edges
            or min(scope.end, f.end) not in edges
            or f.end <= scope.start
            or f.start >= scope.end
        ):
            raise ValueError("missing slice boundary")
    result = []
    for c in periods:
        active = [r for r in checked if r.start <= c.start < r.end]
        part = Slice(
            scope=scope,
            control=c,
            accounts=tuple(a for a in active if isinstance(a, Account)),
            sellers=tuple(x for x in active if isinstance(x, Seller)),
            territories=tuple(t for t in active if isinstance(t, Territory)),
        )
        result.append(part)
    return tuple(result)
