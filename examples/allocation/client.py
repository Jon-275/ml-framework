"""An offline, versioned allocation exchange for a disposable simulation."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import TypeAdapter

from .balance import Balance, summarize
from .disruption import Disruption, compare, incumbent, proposed
from .inputs import Account, Control, Seller, Territory, freeze
from .joint import Result, Scenario, search
from .plan import _serialize, export, readback
from .proposal import Receiver
from .reasons import Reason, explain, summary
from .scope import Key, Scope
from .units import build_units

SCHEMA = "allocation-reference-v1"


@dataclass(frozen=True)
class Checked:
    """Private, reconstructed tables. No action follows from checking alone."""

    proposal: str
    expected: int
    draft: bytes
    result: Result
    balances: Balance
    diff: Disruption
    reasons: tuple[Reason, ...]


@dataclass(frozen=True)
class Rehearsal:
    """Aggregate receipt evidence after a disposable forward and inverse operation."""

    generations: tuple[int, int]
    restored: bool
    counts: dict[str, int]


def _hash(value: object) -> str:
    """Bind a table or the manifest in the fixture's canonical byte format."""
    return sha256(_serialize(value)).hexdigest()


def _review(s: Scenario, result: Result, draft: bytes, proposal: str, expected: int) -> Checked:
    """Derive comparison totals from complete checked assignments."""
    TypeAdapter(Key).validate_python(proposal, strict=True)
    if type(expected) is not int or expected < 0 or not result.complete:
        raise ValueError("incomplete draft or invalid expected generation")
    accounts = result.layout.accounts
    capacities = {x.key: x.capacity for x in s.part.sellers if x.capacity is not None}
    allocations = tuple((t, x, capacities[x]) for t, x in result.layout.staff)
    balances = summarize(
        s.part, tuple((k, accounts.get(k), x) for k, x in result.rows), allocations, travel=s.travel
    )
    diff = compare(incumbent(s.part), proposed(result))
    reasons = explain(s, result)
    if (
        len(diff.moves) != result.moves
        or len(diff.exposed) != result.exposed
        or len(reasons) != len(s.part.accounts)
        or balances.unresolved
    ):
        raise ValueError("inconsistent owner comparison")
    return Checked(proposal, expected, draft, result, balances, diff, reasons)


def _envelope(s: Scenario, item: Checked) -> bytes:
    """Cover every required table and its context, including empty exception sets."""
    s = s.normalized()
    part = s.part
    draft = json.loads(item.draft)
    tables = dict(
        draft,
        balances=item.balances,
        transfers=item.diff,
        incumbent=incumbent(part).rows,
        inputs_frozen=part,
        adjacency=s.graph.adjacency,
        travel_source=s.travel,
        lineage=tuple((t.key, t.revision, t.predecessors) for t in part.territories),
        ownership=tuple(
            (item.proposal, r.account, "primary", r.start, r.end, r.book, r.owner)
            for r in item.reasons
        ),
        policy=dict(
            require=s.require,
            counts=s.counts,
            locked=s.locked,
            grouping=s.graph.by,
            continuity_first=s.continuity_first,
            labels=s.territories,
            max_moves=s.max_moves,
        ),
    )
    manifest = dict(
        schema=SCHEMA,
        proposal=item.proposal,
        baseline=part.scope.baseline,
        expected_generation=item.expected,
        decision=part.scope.decision,
        cutoff=part.scope.cutoff,
        start=part.control.start,
        end=part.control.end,
        scope=part.scope.digest(),
        source_controls=part.control.digest(),
        scenario=draft["binding"],
        method="joint-enumeration-v1",
        seed=None,
        termination="enumerated",
        validation="complete",
        draft_digest=sha256(item.draft).hexdigest(),
        tables={key: _hash(value) for key, value in tables.items()},
    )
    return _serialize(dict(manifest=dict(manifest, digest=_hash(manifest)), tables=tables))


def pack(s: Scenario, proposal: str, expected: int) -> bytes:
    """Build the canonical v1 copy of the winning complete joint plan."""
    result = search(s).joint
    draft = export(s, result)
    return _envelope(s, _review(s, result, draft, proposal, expected))


def read(s: Scenario, data: bytes, proposal: str, expected: int) -> Checked:
    """Rebuild from separately retained inputs and compare every byte before use."""
    obj = json.loads(data)
    if not isinstance(obj, dict) or not isinstance(obj.get("manifest"), dict):
        raise ValueError("missing manifest")
    manifest = obj["manifest"]
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported allocation exchange")
    if manifest.get("proposal") != proposal or manifest.get("expected_generation") != expected:
        raise ValueError("unexpected proposal or generation")
    result = search(s).joint
    draft = export(s, result)
    item = _review(s, readback(s, draft), draft, proposal, expected)
    if data != _envelope(s, item):
        raise ValueError("changed exchange, table or source controls")
    return item


def rehearse(root: Path, s: Scenario, data: bytes, proposal: str) -> Rehearsal:
    """Create a fresh private receiver, apply once, replay and restore by a new generation."""
    if root.exists() or root.is_symlink():
        raise ValueError("use a fresh private receiver directory")
    checked = read(s, data, proposal, 0)
    prior = incumbent(s.part)
    if not any(r.complete and proposed(r).index() == prior.index() for r in search(s).alternatives):
        raise ValueError("no verified prior for rehearsal")
    receiver = Receiver(root)
    authority = "fixture-reviewer"
    receiver.initialize(s, authority)
    initial = receiver.current()
    receiver.approve(s, checked.draft, proposal, authority)
    published = receiver.publish(proposal).read_bytes()
    if readback(s, published) != checked.result:
        raise ValueError("publication differs")
    first = receiver.apply(proposal, "forward", published)
    reopened = Receiver(root)
    if (
        reopened.by_proposal(proposal) != first
        or reopened.current().owners != proposed(checked.result).rows
    ):
        raise ValueError("receiver differs")
    inverse = "inverse-" + _hash(proposal)
    prior_data = reopened.prepare_inverse(s, first.operation, inverse, authority)
    reopened.publish(inverse)
    second = reopened.apply(inverse, "reverse", prior_data)
    if (
        receiver.apply(proposal, "forward", published) != first
        or receiver.history() != (first, second)
        or second.inverse_of != first.operation
        or receiver.current().owners != initial.owners
        or receiver.current().version != second.version
    ):
        raise ValueError("receipt or inverse mismatch")
    return Rehearsal((first.version, second.version), True, summary(checked.reasons))


def sample() -> Scenario:
    """Reproduce S04 using four synthetic sites and two two-hour books."""
    start = datetime(2027, 1, 1, tzinfo=UTC)
    end = start + timedelta(days=7)
    scope = Scope(
        decision="review",
        market="demo",
        planner="ops",
        mode="review",
        baseline="v1",
        cutoff=start,
        start=start,
        end=end,
    )

    def source(k: str) -> dict[str, Any]:
        """Use profile-local synthetic keys and a fixed, known revision."""
        return dict(
            key=k,
            source_key=k,
            source="synthetic",
            revision="1",
            observed=start,
            available=start,
            start=start,
            end=end,
        )

    accounts = tuple(
        Account(
            **source(k),
            prior_owner=x,
            prior_territory="book-" + x,
            baseline="v1",
            status="continuing",
            protected=k == "A",
            minutes=60,
            installed=2,
            potential=v,
        )
        for k, x, v in zip("ABCD", "XXYY", (9, 7, 3, 1), strict=True)
    )
    sellers = tuple(Seller(**source(k), eligible=True, minutes=120) for k in "XY")
    books = tuple(Territory(**source("book-" + k), bucket="region", staff=(k,)) for k in "XY")
    c = Control(
        start=start,
        end=end,
        accounts=tuple("ABCD"),
        sellers=tuple("XY"),
        territories=("book-X", "book-Y"),
        installed=8,
        potential=20,
        demand=240,
        capacity=240,
    )
    (part,) = freeze(scope, (*accounts, *sellers, *books), (c,))
    return Scenario(part, build_units(part), (2,), max_moves=2)


def main() -> None:
    """Emit only aggregate results of a simulation in an automatically removed workspace."""
    s = sample()
    data = pack(s, "swap", 0)
    with TemporaryDirectory() as folder:
        result = rehearse(Path(folder) / "receiver", s, data, "swap")
    print(_serialize(result).decode())


if __name__ == "__main__":
    main()
