"""Retrospective, synthetic account windows. Recorded events describe prior selection only."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Any

from ml_contracts.base import Contract
from pydantic import Field, NonNegativeInt, TypeAdapter

from examples.replay_opportunities import Observation, score_window

from .assign import Rows
from .joint import Scenario, search
from .rebalance import perturb
from .scope import Key, Time

Probability = Annotated[int, Field(ge=0, le=10000)]


class Forecast(Contract):
    """Forecast available to the planner. Values are integer units and basis points."""

    key: Key
    available: Time
    reference_bp: Probability
    candidate_bp: Probability | None
    potential: NonNegativeInt | None
    segment: Key = "all"
    active: bool = True


class Outcome(Contract):
    """A label report, not part of a decision input."""

    key: Key
    event: bool
    reported: Time


@dataclass(frozen=True)
class Window:
    """The comparison is fixed before opening later reports."""

    inputs: str
    cutoff: datetime
    slots: int
    scores: tuple[Forecast, ...]
    reference: tuple[str, ...]
    candidate: tuple[str, ...]
    prior: Rows
    owners: Rows
    changed: tuple[str, ...]
    moves: int
    unresolved: tuple[str, ...]
    inactive_sellers: tuple[str, ...]


def _latest[T: (Forecast, Outcome)](rows: tuple[T, ...], through: datetime) -> dict[str, T]:
    """Only revisions delivered by the specified instant participate in the replay."""
    latest: dict[str, T] = {}
    times: dict[str, datetime] = {}
    seen = set()
    for raw in rows:
        row = type(raw).model_validate(raw)
        instant = row.available if isinstance(row, Forecast) else row.reported
        if instant > through:
            continue
        if (row.key, instant) in seen:
            raise ValueError("ambiguous revision")
        seen.add((row.key, instant))
        if row.key not in times or times[row.key] < instant:
            latest[row.key] = row
            times[row.key] = instant
    return latest


def freeze(s: Scenario, rows: tuple[Forecast, ...], *, slots: int) -> Window:
    """Perturb potential separately from probability and rank at constant staffing."""
    part = s.part
    cutoff = part.scope.cutoff
    indexed = _latest(rows, cutoff)
    if indexed.keys() != set(part.control.accounts) or type(slots) is not int or slots < 1:
        raise ValueError("unmatched risk set or capacity")
    scores = tuple(indexed[k] for k in sorted(indexed))
    if {r.key for r in scores if not r.active} != set(s.graph.excluded):
        raise ValueError("active population differs from the declared scope")
    scored = [r for r in scores if r.active and r.candidate_bp is not None]
    reference = tuple(r.key for r in sorted(scored, key=lambda r: (-r.reference_bp, r.key))[:slots])
    candidate = tuple(
        r.key for r in sorted(scored, key=lambda r: (-(r.candidate_bp or 0), r.key))[:slots]
    )
    control = part.control.model_copy(
        update={
            "scenario": "historical-perturbation",
            "potential": sum(r.potential for r in scores if r.potential is not None),
        }
    )
    alternate = perturb(
        s, control.scenario, control=control, potential={r.key: r.potential for r in scores}
    )
    baseline = search(s).joint
    result = search(alternate).joint
    owners = dict(result.rows)
    return Window(
        part.digest(),
        cutoff,
        slots,
        scores,
        reference,
        candidate,
        baseline.rows,
        result.rows,
        tuple(k for k, x in baseline.rows if owners[k] != x),
        result.moves,
        result.coverage.queue,
        tuple(x.key for x in part.sellers if not x.eligible),
    )


def review(window: Window, events: tuple[Outcome, ...], through: datetime) -> dict[str, Any]:
    """Withhold incomplete matched panels. Do not estimate the effect of changing owners."""
    through = TypeAdapter(Time).validate_python(through, strict=True)
    outcomes = _latest(events, through)
    close = window.cutoff + timedelta(days=30)
    scores = window.scores
    if (
        through < window.cutoff
        or outcomes.keys() - {r.key for r in scores}
        or any(row.reported < close for row in outcomes.values())
    ):
        raise ValueError("mismatched or premature outcome report")
    eligible = [r for r in scores if r.active]
    scored = [r for r in eligible if r.candidate_bp is not None]
    withheld = sum(r.key not in outcomes for r in scored)
    selection = None
    if scored and not withheld:
        # Keep unscored accounts in the denominator. Their labels are never evaluated.
        rows = tuple(
            Observation(
                r.key,
                r.segment,
                0,
                30,
                True,
                r.reference_bp / 10000,
                r.candidate_bp / 10000 if r.candidate_bp is not None else None,
                outcomes[r.key].event if r.candidate_bp is not None else False,
                0,
                0,
                0,
            )
            for r in eligible
        )
        result = score_window(rows, 0, 30, window.slots, expected=tuple(r.key for r in eligible))
        selection = result["selection"]
        if (
            selection["reference"]["keys"] != window.reference
            or selection["candidate"]["keys"] != window.candidate
        ):
            raise ValueError("selection drift")
    return dict(
        source="synthetic",
        authorized=False,
        eligible=len(eligible),
        scored=len(scored),
        withheld=withheld,
        inactive=sum(not r.active for r in scores),
        unscored=sum(r.active and r.candidate_bp is None for r in scores),
        segments={
            name: sum(r.segment == name and r.active for r in scores)
            for name in sorted({r.segment for r in scores})
        },
        selection=selection,
        moves=window.moves,
        queue=len(window.unresolved),
        changed=len(window.changed),
        limitation="Recorded outcomes reflect prior selection and treatment.",
        prospective="Randomize noninterfering markets with power, adherence and full follow-up.",
    )
