"""The scores and the paired-bootstrap gain behind a promotion decision (decision D3).

The one implementation lives in :mod:`ml_framework.promotion_evidence`, so the
scheduler (here), the GTM closed loop and the model registry's shadow gate
apply the same rule. This module keeps the names it always exported.
"""

from __future__ import annotations

from ml_framework.promotion_evidence import (
    _estimate,
    _lower_bound,
    forecast_gain,
    row_losses,
    score,
    tabular_gain,
)

__all__ = ["_estimate", "_lower_bound", "forecast_gain", "row_losses", "score", "tabular_gain"]
