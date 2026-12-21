"""The reusable isotonic transformation. No fitting or outcome access."""

from typing import Annotated, Self

import numpy as np
from ml_contracts.base import ContractBase, Digest, PositiveInt
from ml_contracts.workflow import Calibration
from pydantic import Field, model_validator

type Probability = Annotated[float, Field(ge=0, le=1)]


class CalibrationMap(ContractBase):
    """Ordered interpolation knots and the exact support used for fitting them."""

    plan: Calibration
    keys_digest: Digest
    support: PositiveInt
    positives: PositiveInt
    x: tuple[Probability, ...]
    y: tuple[Probability, ...]

    @model_validator(mode="after")
    def check(self) -> Self:
        """Refuse degenerate maps or insufficient calibration support."""
        if (
            len(self.x) < 2
            or len(self.x) != len(self.y)
            or len(self.x) > self.support
            or tuple(sorted(set(self.x))) != self.x
            or tuple(sorted(self.y)) != self.y
            or self.support > self.plan.rows
            or min(self.positives, self.support - self.positives) < self.plan.minimum_per_class
        ):
            raise ValueError("CALIBRATION_INVALID")
        return self

    def apply(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Clip at the observed endpoints and interpolate on the original positive scale."""
        if any(not 0 <= p <= 1 for p in values):
            raise ValueError("CALIBRATION_INVALID")
        return tuple(float(v) for v in np.interp(values, self.x, self.y))

    def clipped(self, values: tuple[float, ...]) -> int:
        """Count endpoint extrapolations separately from scores exactly on a knot."""
        return sum(p < self.x[0] or p > self.x[-1] for p in values)
