"""Compare private ownership ledgers for one market and service interval."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from .baseline import Row
from .inputs import Slice
from .joint import Result


@dataclass(frozen=True)
class Book:
    """Absent sites are outside this ledger. Queued sites have an explicit null owner."""

    part: Slice
    rows: tuple[Row, ...]
    absent: tuple[str, ...] = ()

    def index(self) -> dict[str, tuple[str | None, str | None]]:
        """Validate the complete partition before differencing."""
        part = Slice.model_validate(self.part)
        indexed = {k: (book, x) for k, book, x in self.rows}
        if (
            len(indexed) != len(self.rows)
            or len(self.absent) != len(set(self.absent))
            or set(indexed) & set(self.absent)
            or set(indexed) | set(self.absent) != set(part.control.accounts)
            or any(
                t is not None and (not isinstance(t, str) or not t.strip()) for _, t, _ in self.rows
            )
            or any(x is not None and x not in part.control.sellers for _, _, x in self.rows)
        ):
            raise ValueError("inconsistent book or roster")
        return indexed


def incumbent(part: Slice) -> Book:
    """Keep prior owners even if a new rule would reject them."""
    absent = tuple(
        a.key
        for a in part.accounts
        if a.baseline is None or (a.status == "new" and not a.prior_owner and not a.prior_territory)
    )
    return Book(
        part,
        tuple(
            (a.key, a.prior_territory, a.prior_owner) for a in part.accounts if a.key not in absent
        ),
        absent,
    )


def proposed(result: Result) -> Book:
    """Include unassigned sites, excluding only declared scope exceptions."""
    books = result.layout.accounts
    return Book(
        result.market.part,
        tuple((k, books[k], x) for k, x in result.rows if k not in result.coverage.excluded),
        result.coverage.excluded,
    )


@dataclass(frozen=True)
class Disruption:
    """Movement amounts use the current slice's units, demand and known potential."""

    entries: tuple[str, ...]
    exits: tuple[str, ...]
    moves: tuple[str, ...]
    retained: Fraction | None
    exposed: tuple[str, ...]
    renamed: tuple[tuple[str, str], ...]
    boundary_changes: tuple[str, ...]
    queued: tuple[str, ...]
    restored: tuple[str, ...]
    installed: int
    moved_potential: int
    missing: tuple[str, ...]
    hours: Fraction | None
    transfers: tuple[tuple[str, str, int | None], ...]
    cost: int
    split_groups: tuple[str, ...]


def _members(index: dict[str, tuple[str | None, str | None]]) -> dict[frozenset[str], str]:
    """Only an exact membership match can establish a pure label change."""
    by_book: dict[str, set[str]] = defaultdict(set)
    for site, (book, _) in index.items():
        if book is not None:
            by_book[book].add(site)
    return {frozenset(sites): book for book, sites in by_book.items()}


def compare(before: Book, after: Book) -> Disruption:
    """Charge only actual transfers. Include lost coverage in the retention denominator."""
    old, new = before.index(), after.index()
    left, right = before.part.control, after.part.control
    if before.part.scope.market != after.part.scope.market or (
        left.start,
        left.end,
        left.currency,
        left.scale,
    ) != (right.start, right.end, right.currency, right.scale):
        raise ValueError("mismatched scope, period or amount units")
    membership = _members(new)
    labels = {
        book: membership[sites]
        for sites, book in _members(old).items()
        if sites in membership and membership[sites] != book
    }
    current = {a.key: a for a in after.part.accounts}
    shifts: dict[tuple[str, str], list[int | None]] = defaultdict(list)
    moves = []
    changes = []
    restored = []
    eligible = kept = 0
    for k in sorted(old.keys() & new.keys()):
        previous, x = old[k]
        book, y = new[k]
        if previous != book and (
            previous is None or previous not in labels or labels[previous] != book
        ):
            changes.append(k)
        if x is None:
            if y is not None:
                restored.append(k)
            continue
        eligible += 1
        if x == y:
            kept += 1
        elif y is not None:
            moves.append(k)
            shifts[x, y].append(current[k].minutes)
    groups: dict[str, set[str | None]] = defaultdict(set)
    for key, (_, owner) in new.items():
        group = current[key].group
        if group:
            groups[group].add(owner)
    transferred = [current[k] for k in moves]
    known = [a.minutes for a in transferred if a.minutes is not None]
    return Disruption(
        tuple(sorted(new.keys() - old.keys())),
        tuple(sorted(old.keys() - new.keys())),
        tuple(moves),
        Fraction(kept, eligible) if eligible else None,
        tuple(a.key for a in transferred if a.opened is not None),
        tuple(sorted(labels.items())),
        tuple(changes),
        tuple(sorted(k for k, (_, x) in new.items() if x is None)),
        tuple(restored),
        sum(a.installed for a in transferred),
        sum(a.potential for a in transferred if a.potential is not None),
        tuple(a.key for a in transferred if a.potential is None),
        Fraction(sum(known), 60) if len(known) == len(moves) else None,
        tuple(
            (x, y, None if None in values else sum(v for v in values if v is not None))
            for (x, y), values in sorted(shifts.items())
        ),
        sum(a.transition for a in transferred),
        tuple(sorted(k for k, v in groups.items() if len(v) > 1)),
    )
