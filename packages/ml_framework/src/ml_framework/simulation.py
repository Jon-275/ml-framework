"""Compare one terminal outcome per simulated path without running either policy."""

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Annotated, Literal, Self

from ml_contracts import SimulationInputs, canonical_digest, match_simulation_inputs
from ml_contracts.base import Contract, Digest, Identifier, PositiveInt, distinct
from pydantic import ConfigDict, Field, TypeAdapter, model_validator

_Ticks = Annotated[int, Field(ge=-(2**63), lt=2**63)]


class Endpoint(Contract):
    """Define the terminal measure, its horizon and its own exact scale."""

    name: Identifier
    periods: PositiveInt
    period_unit: Identifier
    unit: Identifier
    ticks_per_unit: PositiveInt


class ComparisonPlan(Contract):
    """Freeze the policy roles and inclusive lower-tail cutoff before seeing results."""

    scenario_digest: Digest
    reference_policy: Identifier
    candidate_policy: Identifier
    endpoint: Endpoint
    lower_tail_ticks: _Ticks

    @model_validator(mode="after")
    def distinct_roles(self) -> Self:
        """Disallow self-comparisons."""
        distinct((self.reference_policy, self.candidate_policy), "policy identifiers")
        return self


class PathOutcome(Contract):
    """One terminal value on a whole simulated path."""

    model_config = ConfigDict(hide_input_in_errors=True)
    path_id: Identifier = Field(repr=False)
    ticks: _Ticks = Field(repr=False)


class Submission(Contract):
    """Supply the policy's input scenario and separately declared outcome metadata."""

    model_config = ConfigDict(hide_input_in_errors=True)
    source: Literal["simulated"]
    policy: Identifier
    inputs: SimulationInputs = Field(repr=False)
    scenario_digest: Digest
    endpoint: Endpoint
    outcomes: tuple[PathOutcome, ...] = Field(repr=False)


class Summary(Contract):
    """Exact totals and lower-tail counts over all paths, without individual outcomes."""

    plan: ComparisonPlan
    plan_digest: Digest
    assumptions_revision: str
    assumptions_digest: Digest
    reference_digest: Digest
    candidate_digest: Digest
    direction: Literal["candidate_minus_reference"] = "candidate_minus_reference"
    tail_rule: Literal["at_or_below"] = "at_or_below"
    paths: PositiveInt
    path_periods: PositiveInt
    excluded: Literal[0] = 0
    reference_tail: int
    candidate_tail: int
    total_delta_ticks: int

    @property
    def mean_delta_ticks(self) -> Fraction:
        """Give each path one vote and retain fractional ticks exactly."""
        return Fraction(self.total_delta_ticks, self.paths)


@dataclass(frozen=True, repr=False)
class PathDelta:
    """Private difference in outcome ticks, which can exceed signed 64-bit range."""

    path_id: str
    ticks: int


@dataclass(frozen=True)
class Comparison:
    """Keep the aggregate report separate from private, path-level differences."""

    report: Summary
    deltas: tuple[PathDelta, ...] = field(repr=False)


def _index(
    side: Literal["reference", "candidate"],
    submission: Submission,
    plan: ComparisonPlan,
    expected: set[str],
) -> dict[str, int]:
    """Check identity and coverage before indexing to avoid overwriting duplicates."""
    policy = plan.reference_policy if side == "reference" else plan.candidate_policy
    if (
        submission.policy != policy
        or submission.endpoint != plan.endpoint
        or submission.scenario_digest != plan.scenario_digest
    ):
        raise ValueError(f"{side} policy, endpoint or scenario differs from the plan")
    counts = Counter(row.path_id for row in submission.outcomes)
    missing = len(expected - counts.keys())
    extra = len(counts.keys() - expected)
    repeated = len(submission.outcomes) - len(counts)
    if missing or repeated or extra:
        raise ValueError(
            f"{side} outcomes have {missing} missing, {repeated} repeated, {extra} extra paths"
        )
    return {row.path_id: row.ticks for row in submission.outcomes}


def compare_policies(
    plan: ComparisonPlan, reference: Submission, candidate: Submission, *, expected_digest: str
) -> Comparison:
    """Compare paired terminal outcomes in memory against a separately pinned plan.

    Pass the plan digest retained before opening outcomes. Validation failures
    withhold the entire result. Every path counts once, including unchanged paths.
    A tail counts outcomes at or below the cutoff separately for each policy.
    This checks declared pairings, not generator execution or independence.
    """
    try:
        plan = ComparisonPlan.model_validate(plan)
        pin = TypeAdapter(Digest).validate_python(expected_digest, strict=True)
        reference = Submission.model_validate(reference)
        candidate = Submission.model_validate(candidate)
    except ValueError:
        raise ValueError("check the plan, simulated provenance and integer outcomes") from None
    if plan.digest() != pin:
        raise ValueError("comparison plan differs from the frozen digest")
    shared = match_simulation_inputs(
        reference.inputs,
        candidate.inputs,
        reference_policy=plan.reference_policy,
        candidate_policy=plan.candidate_policy,
        expected_digest=plan.scenario_digest,
    )
    if plan.endpoint.periods != len(shared.grid) or plan.endpoint.period_unit != shared.period_unit:
        raise ValueError("endpoint horizon differs from the frozen scenario")
    expected = {path.path_id for path in shared.paths}
    left = _index("reference", reference, plan, expected)
    right = _index("candidate", candidate, plan, expected)
    deltas = tuple(
        PathDelta(path.path_id, right[path.path_id] - left[path.path_id]) for path in shared.paths
    )
    cutoff = plan.lower_tail_ticks
    report = Summary(
        plan=plan,
        plan_digest=pin,
        assumptions_revision=shared.assumptions_revision,
        assumptions_digest=shared.assumptions_digest,
        reference_digest=canonical_digest({**left}),
        candidate_digest=canonical_digest({**right}),
        paths=len(deltas),
        path_periods=len(deltas) * len(shared.grid),
        reference_tail=sum(value <= cutoff for value in left.values()),
        candidate_tail=sum(value <= cutoff for value in right.values()),
        total_delta_ticks=sum(delta.ticks for delta in deltas),
    )
    return Comparison(report, deltas)
