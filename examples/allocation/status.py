"""Confirm an exported primary trial against the dated eligibility graph."""

from dataclasses import dataclass

from .assign import Trial, assign
from .edges import Market
from .roles import Coverage, account_for


@dataclass(frozen=True)
class Status:
    """A proof concerns only the fixed graph, capacity and declared move limit."""

    termination: str
    validation: str
    coverage: Coverage | None
    shortfall: int | None
    queue_bound: int
    conflicts: tuple[str, ...]


def judge(graph: Market, trial: Trial) -> Status:
    """Validate every row and replay the search before accepting a termination claim."""
    if type(trial.examined) is not int or not 0 <= trial.examined <= 100000:
        raise ValueError("unsupported verification budget")
    by_key = {a.key: a for a in graph.part.accounts if a.key not in graph.excluded}
    known = sorted((a.minutes for a in by_key.values() if a.minutes is not None), reverse=True)
    capacity = sum(s.capacity or 0 for s in graph.part.sellers)
    incomplete = len(known) != len(by_key) or any(s.capacity is None for s in graph.part.sellers)
    shortfall = None if incomplete else max(0, sum(known) - capacity)
    residual = shortfall or 0
    lower = 0
    for size in known:
        if residual <= 0:
            break
        lower += 1
        residual -= size
    impossible = tuple(k for k in by_key if not graph.allowed[k])
    lower = max(lower, len(impossible))
    checked = None
    validation = "unverified"
    if trial.rows is not None:
        checked = account_for(graph, trial.rows)
        validation = "partial" if checked.queue else "complete"
        changes = sum(
            k in by_key and x is not None and by_key[k].prior_owner not in (None, x)
            for k, x in trial.rows
        )
        if trial.max_moves is not None and changes > trial.max_moves:
            raise ValueError("movement limit")
    reproduced = assign(
        graph,
        method=trial.method,
        budget=trial.examined,
        max_moves=trial.max_moves,
        continuity_first=trial.continuity_first,
    )
    if trial != reproduced:
        raise ValueError("unverified search result")
    end = "stopped"
    conflicts = impossible
    if trial.method != "exact" and trial.examined:
        end = "heuristic"
    elif trial.examined == trial.space:
        if checked is None:
            raise ValueError("missing search witness")
        end = "infeasible" if checked.queue else "optimal"
        if checked.queue:
            # Full active constraints form a verified conflict, not necessarily a minimal one.
            conflicts = impossible or tuple(by_key)
            lower = len(checked.queue)
    return Status(end, validation, checked, shortfall, lower, conflicts)
