"""Private records for a prespecified development-only search."""

from statistics import fmean
from typing import Annotated, Literal

from pydantic import Field

from .base import ContractBase, Digest, PositiveInt
from .workflow import Search


class FoldAttempt(ContractBase):
    """One ordered attempt, including failures with no score."""

    C: Annotated[float, Field(gt=0)]
    fold: PositiveInt
    membership: Digest
    train: PositiveInt
    validation: PositiveInt
    status: Literal["completed", "failed", "timed_out"]
    auc: Annotated[float, Field(ge=0, le=1)] | None
    elapsed_ns: Annotated[int, Field(ge=0)]
    warnings: tuple[str, ...]


def best_parameter(plan: Search, attempts: tuple[FoldAttempt, ...]) -> float:
    """Require complete comparable folds, then maximize equal-fold mean in declared order."""
    grid = plan.space.C
    expected = [(c, i + 1) for c in grid for i in range(plan.folds)]
    if [(a.C, a.fold) for a in attempts] != expected:
        raise ValueError("INCOMPLETE_SEARCH")
    scores: dict[float, list[float]] = {c: [] for c in grid}
    for a in attempts:
        first = attempts[a.fold - 1]
        if (
            a.status != "completed"
            or a.auc is None
            or (a.membership, a.train, a.validation)
            != (first.membership, first.train, first.validation)
        ):
            raise ValueError("INCOMPLETE_SEARCH")
        scores[a.C].append(a.auc)
    return max(grid, key=lambda c: fmean(scores[c]))


class Selection(ContractBase):
    """The complete grid and result remain bound to the declared search."""

    plan: Search
    attempts: tuple[FoldAttempt, ...]
    winner: float
    elapsed_ns: Annotated[int, Field(ge=0)]

    def verify(self) -> None:
        """Reject a late, incomplete or substituted winner before reuse."""
        if self.elapsed_ns >= self.plan.timeout_seconds * 10**9 or self.winner != best_parameter(
            self.plan, self.attempts
        ):
            raise ValueError("INCOMPLETE_SEARCH")
