"""Replay two simulated rules on a pinned public extract. Never contact a CRM."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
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
                    "precision": side.metrics.hits / min(capacity, scored),
                    "brier": fmean(
                        (getattr(r, method) - labels[r.entity]) ** 2 for r in s.rankings
                    ),
                    "recall": side.metrics.loss_share_found,
                    "calibration": [
                        [p, len(flags), fmean(flags)] for p, flags in sorted(bins.items())
                    ],
                }
            lists = [
                {
                    r.entity
                    for r in sorted(s.rankings, key=lambda r: (-getattr(r, method), r.entity))[
                        :capacity
                    ]
                }
                for method in ("reference", "candidate")
            ]
            week["overlap"] = len(lists[0] & lists[1])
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


@dataclass(frozen=True)
class Observation:
    """Synthetic decision with a separately dated label. Times are integer days."""

    key: str
    segment: str
    available: int
    reported: int
    active: bool
    reference: float
    candidate: float | None
    event: bool
    cents: int
    stage_bp: int
    previous: int


def synthetic_panel(endpoint: str, week: int) -> tuple[int, tuple[Observation, ...]]:
    """Freeze earlier segment priors and vary membership over overlapping 30-day windows."""
    if endpoint not in ("conversion", "renewal", "churn") or week not in (0, 1, 2):
        raise ValueError("unknown synthetic window")
    day = 100 + week * 7
    keys = (("A", "B", "C", "D"), ("A", "B", "E", "F"), ("E", "F", "G", "H"))[week]
    rows = []
    for key, cents, prob in zip(
        keys, (10000, 10000, 20000, 10000), (0.04, 0.01, 0.03, 0.005), strict=True
    ):
        segment = "small" if key in "ABEF" else "large"
        event = key in "ACEG"
        rows.append(
            Observation(
                key,
                segment,
                day - 1,
                day + 30,
                True,
                0.55 if segment == "small" else 0.45,
                prob,
                event,
                cents,
                5000,
                6500,
            )
        )
    rows.append(
        Observation(
            "U" + str(week), "unmapped", day - 2, day + 30, True, 0.1, None, False, 3000, 0, 0
        )
    )
    if week:
        rows.append(
            Observation("Z", "small", day - 2, day + 30, False, 0.55, 0.9, False, 4000, 0, 0)
        )
    if endpoint == "churn":
        rows = [
            replace(
                r,
                event=not r.event,
                reference=1 - r.reference,
                candidate=None if r.candidate is None else 1 - r.candidate,
                previous=r.cents - r.previous,
                stage_bp=10000 - r.stage_bp,
            )
            for r in rows
        ]
    return day, tuple(rows)


def score_window(
    rows: tuple[Observation, ...],
    cutoff: int,
    through: int,
    slots: int,
    *,
    expected: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate one comparable risk set. Hold all values until every scored label matures."""
    ids = {r.key for r in rows}
    if (
        len(ids) != len(rows)
        or expected is not None
        and (ids != set(expected) or len(expected) != len(ids))
    ):
        raise ValueError("changed roster")
    if (
        type(slots) is not int
        or slots < 1
        or any(
            r.available > cutoff
            or r.reported < cutoff + 30
            or not 0 <= r.stage_bp <= 10000
            or any(not 0 <= p <= 1 for p in (r.reference, r.candidate) if p is not None)
            for r in rows
        )
    ):
        raise ValueError("invalid or unavailable scoring inputs")
    eligible = sorted((r for r in rows if r.active), key=lambda r: r.key)
    scored = [r for r in eligible if r.candidate is not None]
    withheld = sum(r.reported > through for r in scored)
    result: dict[str, Any] = dict(
        scored=len(scored),
        unscored=len(eligible) - len(scored),
        inactive=len(rows) - len(eligible),
        withheld=withheld,
        selection=None,
        unscored_cents=sum(r.cents for r in eligible if r.candidate is None),
    )
    if withheld or not scored:
        return result

    sides = ("reference", "candidate")
    lists = {
        side: sorted(scored, key=lambda r: (-getattr(r, side), r.key))[:slots] for side in sides
    }

    def metrics(group: list[Observation], side: str) -> dict[str, Any]:
        """Restrict the global list to the segment. Calibrate over all scored members."""
        members = {r.key for r in group}
        selected = [r for r in lists[side] if r.key in members]
        hits = sum(r.event for r in selected)
        events = sum(r.event for r in group)
        bins: dict[float, list[bool]] = defaultdict(list)
        for r in group:
            bins[getattr(r, side)].append(r.event)
        return dict(
            keys=tuple(r.key for r in selected),
            hits=hits,
            precision=hits / len(selected) if selected else None,
            recall=hits / events if events else None,
            brier=fmean((getattr(r, side) - r.event) ** 2 for r in group) if group else None,
            calibration=[(p, len(labels), fmean(labels)) for p, labels in sorted(bins.items())],
        )

    report = {side: metrics(scored, side) for side in sides}
    segments = {}
    for name in sorted({r.segment for r in eligible}):
        subset = [r for r in scored if r.segment == name]
        segments[name] = dict(
            unscored=sum(r.segment == name and r.candidate is None for r in eligible),
            scored=len(subset),
            methods={s: metrics(subset, s) for s in sides},
        )
    if any(r.stage_bp * r.cents % 10000 for r in scored):
        raise ValueError("fractional cents need an explicit rounding policy")
    result.update(
        selection=dict(
            **report,
            segments=segments,
            overlap=len(set(report["reference"]["keys"]) & set(report["candidate"]["keys"])),
        ),
        signed_close=sum(r.cents for r in scored if r.event),
        last_close=sum(r.previous for r in scored),
        stage_weighted=sum(r.stage_bp * r.cents // 10000 for r in scored),
    )
    return result


def synthetic_windows() -> dict[str, Any]:
    """Expose repeated entities. Do not pool overlapping outcomes or infer intervention lift."""
    result: dict[str, Any] = {"authorized": False, "source": "synthetic"}
    for endpoint in ("conversion", "renewal", "churn"):
        seen: dict[str, str] = {}
        windows = []
        for i in range(3):
            cutoff, rows = synthetic_panel(endpoint, i)
            window = score_window(rows, cutoff, 137, 2)
            window["cutoff"] = cutoff
            window["repeated"] = sum(r.key in seen for r in rows if r.active)
            for r in rows:
                if r.active and seen.setdefault(r.key, r.segment) != r.segment:
                    raise ValueError("changed membership in frozen segment")
            windows.append(window)
        result[endpoint] = windows
    return result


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
            {"county": county, "bike": bike, "crm": replay(rows), "synthetic": synthetic_windows()},
            sort_keys=True,
            allow_nan=False,
        )
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, csv.Error, BadZipFile):
        print("Public replay stopped. Check the pinned files and controls.", file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
