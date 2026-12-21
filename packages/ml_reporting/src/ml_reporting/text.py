"""An optional plain-text view of the already approved aggregate report."""

from __future__ import annotations

import json
from collections.abc import Iterator

from ml_contracts.analysis import AnalysisRecord

from .io import ReportPorts
from .report import _text


def _lines(label: str, value: object) -> Iterator[str]:
    """Print each approved field once, preserving meaningful zero and full precision."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _lines(f"{label} / {key}" if label else key, item)
    elif isinstance(value, list):
        for index, item in enumerate(value, 1):
            yield from _lines(f"{label} {index}", item)
        if not value:
            yield f"{label} · none"
    else:
        yield f"{label} · {_text(value)}"


def render_text(ports: ReportPorts, digest: str, *, run_id: str) -> str:
    """Read through the shared verifier and return text without writing a new artifact."""
    approved = ports.projection(digest, run_id=run_id)
    record = AnalysisRecord.model_validate_json(json.dumps(approved))
    if record.run_id != run_id:
        raise ValueError("INTEGRITY_ERROR")
    values = record.model_dump(mode="json")
    decision = values.pop("decision")
    lines = [
        _text(decision.pop("question")),
        "",
        _text(decision.pop("summary")),
        "",
        *_lines("", decision),
    ]
    for title, key in (
        ("Data and design", "data"),
        ("Performance", "metrics"),
        ("Diagnostics and risk", "diagnostics"),
        ("Modules", "modules"),
        ("Reproducibility", "reproduction"),
    ):
        lines.extend(["", title, *_lines(key, values.pop(key))])
    return "\n".join([*lines, "", *_lines("", values), ""])
