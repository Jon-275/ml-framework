"""Freeze simulated inputs before comparing two policies on the same paths."""

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, TypeAdapter, field_validator, model_validator

from .base import Contract, Digest, Identifier, SafeValueError, distinct

_Index = Annotated[int, Field(gt=0, lt=2**63)]
_Version = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,127}$")]


class PeriodInput(Contract):
    """An exact number of ticks for one period in a simulated path."""

    model_config = ConfigDict(hide_input_in_errors=True)
    period: _Index
    value: Annotated[int, Field(ge=-(2**63), lt=2**63, repr=False)]


class SimulationPath(Contract):
    """One sampling unit with its original chronological sequence."""

    model_config = ConfigDict(hide_input_in_errors=True)
    path_id: Identifier = Field(repr=False)
    inputs: tuple[PeriodInput, ...] = Field(min_length=1, repr=False)


class SimulationInputs(Contract):
    """A single simulated series per path on a shared grid numbered from one.

    The supplied realizations, generator metadata, assumptions and scale all
    contribute to the digest. Only path order is immaterial. Consumers verify
    provenance and actual generator execution independently.

    Pass the original bytes to load_contract("simulation", payload). Direct
    JSON decoding can discard conflicting duplicate fields before validation.
    """

    model_config = ConfigDict(hide_input_in_errors=True)
    kind: Literal["simulation"]
    source: Literal["simulated"]
    generator_id: Identifier
    generator_version: _Version
    seed: Annotated[int, Field(ge=0, lt=2**64)]
    assumptions_revision: _Version
    assumptions_digest: Digest
    unit: Identifier
    ticks_per_unit: _Index
    sampling_unit: Literal["path"]
    period_unit: Identifier
    grid: tuple[_Index, ...] = Field(min_length=1)
    paths: tuple[SimulationPath, ...] = Field(min_length=1, repr=False)

    @field_validator("paths")
    @classmethod
    def ordered_paths(cls, paths: tuple[SimulationPath, ...]) -> tuple[SimulationPath, ...]:
        """Give each path exactly one position independent of submission order."""
        distinct(tuple(row.path_id for row in paths), "path identifiers")
        return tuple(sorted(paths, key=lambda row: row.path_id))

    @model_validator(mode="after")
    def complete_grid(self) -> Self:
        """Require each period once and refuse gaps even if all paths share them."""
        if self.grid != tuple(range(1, len(self.grid) + 1)):
            raise SafeValueError("simulation periods must be consecutive from one")
        if any(tuple(cell.period for cell in path.inputs) != self.grid for path in self.paths):
            raise SafeValueError("each simulated path must follow the complete grid")
        return self


def match_simulation_inputs(
    reference: SimulationInputs,
    candidate: SimulationInputs,
    *,
    reference_policy: str,
    candidate_policy: str,
    expected_digest: str,
) -> SimulationInputs:
    """Check both declared policy inputs against an independently frozen digest.

    Return the common inputs on success. Reject invalid or repeated policy IDs,
    incomplete records and changes on either side. This checks input identity
    only. It does not run policies or establish that paths are independent.
    """
    try:
        policies = TypeAdapter(tuple[Identifier, Identifier]).validate_python(
            (reference_policy, candidate_policy), strict=True
        )
        pin = TypeAdapter(Digest).validate_python(expected_digest, strict=True)
        left = SimulationInputs.model_validate(reference)
        right = SimulationInputs.model_validate(candidate)
    except ValueError:
        raise ValueError(
            "check both policy identifiers, simulation inputs and frozen digest"
        ) from None
    distinct(policies, "policy identifiers")
    if left.digest() != pin or right.digest() != pin:
        raise ValueError("simulation inputs differ from the frozen scenario")
    return left
