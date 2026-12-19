"""Replay two simulated rules on a pinned public extract. Never contact a CRM."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile

from ml_delivery.business_baseline import Outcome, Ranking, Selection, freeze_selection
from ml_delivery.capacity import Assignment, AuditPlan, Roster, Snapshot, audit
from ml_framework.resampling import ClusterPlan, Member, PairedLoss, cluster_interval

from examples import public_inputs

DAYS = tuple(date(2017, 11, 6) + timedelta(weeks=i) for i in range(5))
THROUGH = datetime(2017, 12, 31, 23, 59, 59, tzinfo=UTC)


@dataclass(frozen=True)
class Deal:
    """One final record. Only dated events can affect a historical risk set."""

    key: str
    account: str | None
    engaged: date | None
    closed: date | None
    won: bool

    @property
    def entity(self) -> str:
        """Encode the original ID in a private, order-preserving form."""
        return "o" + self.key.encode().hex()


def freeze(
    rows: list[Deal], day: date, capacity: int
) -> tuple[Selection, tuple[Assignment, ...], int]:
    """Fix both lists using engagement age alone. Preserve ID order for ties."""
    cutoff = datetime.combine(day, time(23, 59, 59), tzinfo=UTC)
    ranks = []
    members = []
    unscored = 0
    for row in sorted(rows, key=lambda r: r.key):
        if not row.engaged or row.engaged > day or (row.closed and row.closed <= day):
            continue
        if not row.account:
            unscored += 1
            continue
        old = (day - row.engaged).days >= 30
        unit = "a" + hashlib.sha256(row.account.encode()).hexdigest()
        key = row.entity
        ranks.append(
            Ranking(
                entity=key,
                available_at=cutoff,
                reference=0.25 if old else 0.15,
                candidate=0.15 if old else 0.35,
            )
        )
        members.append(Assignment(entity=key, unit=unit, segment="all"))
    selection = Selection(
        cutoff=cutoff,
        window_end=cutoff + timedelta(days=30),
        capacity=capacity,
        rankings=tuple(ranks),
        rule_version="old-first-v1",
        candidate_version="recent-first-v1",
    )
    return selection, tuple(members), unscored


def _snapshot(plan: Selection, lookup: dict[str, Deal], digest: str) -> Snapshot:
    """A hit means a dated win recorded in this file. Never infer live completeness."""
    mature = plan.window_end <= THROUGH
    outcomes = []
    if mature:
        for rank in plan.rankings:
            deal = lookup[rank.entity]
            recorded = (
                deal.closed is not None
                and plan.cutoff.date() < deal.closed <= plan.window_end.date()
                and deal.won
            )
            outcomes.append(
                Outcome(
                    entity=rank.entity,
                    cutoff=plan.cutoff,
                    window_end=plan.window_end,
                    mature_at=plan.window_end,
                    lost=recorded,
                )
            )
    return Snapshot(
        selection_digest=plan.digest(),
        source_digest=digest,
        source_complete=mature,
        outcomes=tuple(outcomes),
    )


def _sensitivity(plan: ClusterPlan, losses: list[PairedLoss]) -> dict[str, Any]:
    """Delete whole accounts across all weeks. Shared shocks preclude an independence claim."""
    check = cluster_interval(plan, tuple(losses))
    if check.matched != len(plan.roster) or set(check.blockers) - {
        "unsupported dependence",
        "insufficient clusters",
    }:
        raise ValueError("check account pairing")
    groups: dict[str, list[float]] = defaultdict(list)
    for pair in losses:
        groups[pair.member.cluster].append(pair.reference - pair.candidate)
    values = [fmean(group) for group in groups.values()]
    total = sum(values)
    deletion = [(total - v) / (len(values) - 1) for v in values] if len(values) > 1 else []
    return {
        "pairs": check.matched,
        "accounts": len(values),
        "blockers": list(check.blockers),
        "lower_95": check.lower_95,
        "mean": fmean(values),
        "leave_one_out": [min(deletion), max(deletion)] if deletion else None,
    }


def replay(rows: list[Deal], capacity: int = 100) -> dict[str, Any]:
    """Freeze five weekly selections before deriving events. Return only aggregates."""
    lookup = {r.entity: r for r in rows}
    if len(lookup) != len(rows) or any(
        not r.key
        or (r.won and not r.closed)
        or (r.closed and (not r.engaged or r.closed < r.engaged))
        for r in rows
    ):
        raise ValueError("invalid identity or dates")
    frozen = [freeze(rows, day, capacity) for day in DAYS]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        windows = tuple(
            Roster(selection_digest=freeze_selection(root, s), members=m) for s, m, _ in frozen
        )
        plan = AuditPlan(
            windows=windows,
            outcome_definition="recorded-win-30d",
            segments=("all",),
            minimum_units=30,
        )
        pin = plan.digest()
        pairs = tuple(
            Member(s.cutoff.date().isoformat() + "/" + member.entity, member.unit)
            for s, members, _ in frozen
            if s.window_end <= THROUGH
            for member in members
        )
        account_plan = ClusterPlan(pairs, "account", "unknown", "brier", (42,))
        digest = hashlib.sha256(
            json.dumps(
                sorted((r.key, r.account, str(r.engaged), str(r.closed), r.won) for r in rows)
            ).encode()
        ).hexdigest()
        sources = tuple(_snapshot(s, lookup, digest) for s, _, _ in frozen)
        report = audit(root, plan, pin, sources, observed_through=THROUGH)
    weeks = []
    losses = []
    for (s, members, unscored), source, w in zip(frozen, sources, report.windows, strict=True):
        scored = w.population.total
        week: dict[str, Any] = {
            "day": s.cutoff.date().isoformat(),
            "eligible": scored + unscored,
            "excluded": len(rows) - scored - unscored,
            "unscored": unscored,
            "scored": scored,
            "accounts": w.units,
            "immature": w.population.open_window,
            "capacity": capacity,
            "reference": None,
            "candidate": None,
            "events": None,
        }
        if s.window_end <= THROUGH:
            if w.blockers:
                raise ValueError("incomplete observations")
            week["events"] = w.population.hits
            labels = {r.entity: r.lost for r in source.outcomes}
            for method, side in (("reference", w.reference), ("candidate", w.candidate)):
                if side.metrics is None:
                    raise ValueError("withheld metrics")
                bins: dict[float, list[bool]] = defaultdict(list)
                for rank in s.rankings:
                    bins[getattr(rank, method)].append(labels[rank.entity])
                week[method] = {
                    "hits": side.metrics.hits,
                    "recall": side.metrics.loss_share_found,
                    "calibration": [
                        [p, len(flags), fmean(flags)] for p, flags in sorted(bins.items())
                    ],
                }
            for rank, member in zip(s.rankings, members, strict=True):
                y = labels[rank.entity]
                losses.append(
                    PairedLoss(
                        Member(week["day"] + "/" + rank.entity, member.unit),
                        (rank.reference - y) ** 2,
                        (rank.candidate - y) ** 2,
                    )
                )
        weeks.append(week)
    return {
        "plan": pin,
        "source": digest,
        "authorized": report.authorized,
        "weeks": weeks,
        "paired_brier": _sensitivity(account_plan, losses),
    }


def main() -> int:
    """Withhold all output on a failed source check or incomplete replay."""
    try:
        table, county, bike = public_inputs.read()
        rows = [
            Deal(
                key,
                account or None,
                date.fromisoformat(start) if start else None,
                date.fromisoformat(end) if end else None,
                stage == "Won",
            )
            for key, _, _, account, stage, start, end, _ in table
        ]
        result = json.dumps(
            {"county": county, "bike": bike, "crm": replay(rows)}, sort_keys=True, allow_nan=False
        )
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, csv.Error, BadZipFile):
        print("Public replay stopped. Check the pinned files and controls.", file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
