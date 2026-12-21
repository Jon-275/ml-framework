"""Fitted features depend on permitted observations alone and survive reload."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest
from ml_contracts import DatasetSpec
from ml_contracts.data import ColumnSpec, SplitSpec


def test_c04() -> None:
    """Withhold a novel category and extreme numeric value from every learned step."""
    from ml_framework.preprocessing import fit_fold

    spec = DatasetSpec(
        dataset_id="profiles",
        columns=(
            ColumnSpec(name="id", dtype="integer"),
            ColumnSpec(name="usage", dtype="float", nullable=True),
            ColumnSpec(name="tier", dtype="string"),
            ColumnSpec(name="target", dtype="integer", availability="after_outcome"),
        ),
        features=("usage", "tier"),
        target="target",
        primary_key=("id",),
        split=SplitSpec(strategy="ordered"),
    )
    train = pd.DataFrame({"usage": [0.0, 2.0, np.nan], "tier": ["A", "B", "A"]})
    held = pd.DataFrame({"tier": ["C", "A"], "usage": [1e12, 1.0]})
    fit = fit_fold(train, spec)
    assert fit.features == spec.features
    assert fit.unknown_counts(held) == {"tier": 1}
    actual = fit.transform(held).toarray()
    np.testing.assert_allclose(actual[:, 1:], [[0, 0], [1, 0]])
    assert actual[1, 0] == 0 and actual[0, 0] > 1e11
    assert fit.digest == fit_fold(train, spec).digest
    assert fit.digest != fit_fold(pd.concat([train, held]), spec).digest
    stream = io.BytesIO()
    joblib.dump(fit, stream)
    stream.seek(0)
    restored = joblib.load(stream)
    assert restored.digest == fit.digest
    np.testing.assert_allclose(restored.transform(held).toarray(), actual)
    for invalid in (
        held.drop(columns="tier"),
        held.assign(target=1),
        held[["tier", "tier", "usage"]],
    ):
        with pytest.raises(ValueError, match="FEATURE_MISMATCH"):
            fit.transform(invalid)
        with pytest.raises(ValueError, match="FEATURE_MISMATCH"):
            fit_fold(invalid, spec)
    restored.pipeline.named_transformers_["numeric"]["scale"].mean_[0] += 1
    with pytest.raises(ValueError, match="changed"):
        restored.transform(held)
