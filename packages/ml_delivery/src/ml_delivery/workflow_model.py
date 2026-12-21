"""Fit or score the frozen renewal source under the coordinator's verified binding."""

import io
import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

import pandas as pd
from ml_contracts import DatasetSpec
from ml_contracts.csv_format import parse_cell, parse_csv
from ml_contracts.features import FeatureSpec
from ml_contracts.workflow import FitModel, Partition, WorkflowSpec
from ml_framework import Model
from ml_framework.algorithm_catalog import resolve_plan
from ml_framework.data import Membership
from ml_framework.model import FittedBundle, Prediction

from .intake import _inspect_payload
from .workflow_expansion import expand


@dataclass(frozen=True)
class _Inputs:
    """Target-free rows with the only outcomes this stage is allowed to consume."""

    model: Model
    dataset: DatasetSpec
    membership: Membership
    frame: pd.DataFrame
    labels: dict[str, int]
    binding: bytes

    def predict(self, fitted: FittedBundle) -> tuple[Prediction, ...]:
        """Produce both methods on the retained roster in canonical time and key order."""
        rows = self.membership.select(self.frame, self.dataset, "train", "validation", "audit")
        return self.model.predict(fitted, rows, self.dataset)


def _inputs(spec: WorkflowSpec, source: bytes, stage: Literal["train", "validation"]) -> _Inputs:
    """Reconstruct the inspected split and decode only one permitted outcome partition."""
    if not (
        isinstance(spec.model, FitModel)
        and spec.model.task == "classification"
        and isinstance(spec.split, Partition)
        and spec.tuning.mode == "fixed"
        and spec.calibration.mode == "none"
        and spec.data.positive == 1
        and spec.data.target
    ):
        raise ValueError("unsupported classifier design")
    model = Model(resolve_plan(spec.model))
    mapping = expand(spec).mapping
    checked = _inspect_payload(source, mapping, workflow=spec.split, features_only=True)
    roster = checked.split
    if checked.report["issues"] or roster is None:
        raise ValueError("DATA_INVALID")
    table = parse_csv(source)
    column = table.header.index(
        next(f.source for f in mapping.fields if f.column == spec.data.target)
    )
    indexes = {number: i for i, number in enumerate(table.row_numbers)}
    target = FeatureSpec(name=spec.data.target, dtype="integer")
    labels = {}
    for m in roster.members:
        if m.stage == stage:
            observed = parse_cell(target, table.rows[indexes[m.source_row]][column])
            if type(observed) is not int or observed not in (0, 1):
                raise ValueError("expected a complete binary outcome")
            labels[m.key] = observed
    binding = sha256(
        b"binary-bundle/1\n"
        + spec.digest().encode()
        + sha256(source).digest()
        + roster.digest.encode()
        + model.descriptor.fingerprint.encode()
    ).digest()
    return _Inputs(model, mapping.dataset, roster, checked.frame, labels, binding)


def _scores(predictions: tuple[Prediction, ...]) -> bytes:
    """Commit to exact ordered keys and both scores before persistence."""
    payload = [(p.key, p.candidate, p.baseline) for p in predictions]
    return sha256(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()).digest()


def fit_bundle(spec: WorkflowSpec, source: bytes) -> bytes:
    """Fit only after the coordinator has inspected and frozen the complete source."""
    import joblib

    data = _inputs(spec, source, "train")
    train = data.membership.select(data.frame, data.dataset, "train")
    fitted = data.model.fit(train, data.labels, data.dataset)
    scores = _scores(data.predict(fitted))
    stream = io.BytesIO()
    joblib.dump(fitted, stream, compress=3)
    body = scores + stream.getvalue()
    return sha256(data.binding + body).digest() + body


def predict_panel(spec: WorkflowSpec, source: bytes, bundle: bytes) -> bytes:
    """Score only a trusted local bundle read back through the coordinator's ModelIO.

    The embedded digests detect stale inputs and corruption. Authorization and
    trusted producer verification must precede this call because joblib loads code.
    """
    import joblib

    data = _inputs(spec, source, "validation")
    if len(bundle) <= 64 or bundle[:32] != sha256(data.binding + bundle[32:]).digest():
        raise ValueError("damaged or stale bundle")
    fitted = joblib.load(io.BytesIO(bundle[64:]))
    if not isinstance(fitted, FittedBundle):
        raise ValueError("invalid bundle")
    predictions = data.predict(fitted)
    if _scores(predictions) != bundle[32:64]:
        raise ValueError("bundle predictions changed after reload")
    members = (m for m in data.membership.members if m.stage != "purged")
    rows = []
    for member, p in zip(members, predictions, strict=True):
        if p.key != member.key:
            raise ValueError("unmatched prediction key")
        rows.append(
            dict(
                key=p.key,
                unit=member.unit,
                partition=member.stage,
                label=data.labels.get(p.key),
                candidate=p.candidate,
                baseline=p.baseline,
            )
        )
    return json.dumps(
        {"counts": data.membership.counts, "rows": rows},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
