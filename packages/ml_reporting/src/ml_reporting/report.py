"""Project approved aggregate evidence into a private, text-only decision report."""

from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from ml_contracts.analysis import AnalysisRecord

from .receipts import Presentation, report_id

_WITHHELD = "Group details withheld to protect privacy."


def _small(values: list[int | None], floor: int) -> bool:
    """Zero observations are distinct from a positive, disclosive count."""
    return any(n is not None and 0 < n < floor for n in values)


def _private_blocker(index: int, text: str) -> str:
    """Retain safe policy reasons but withhold narrative disclosing a protected value."""
    if text in {
        "Support falls below the disclosure minimum.",
        "A complete one-sided paired bound is required.",
        "Ranking requires both classes.",
        "Evidence and the frozen comparison rule do not match.",
    } or re.fullmatch(
        r"(?:At least [0-9]+ (?:matched rows|independent units|"
        r"distinct units per class) are required"
        r"|The full group requires [0-9]+ independent units)\.",
        text,
    ):
        return text
    return f"Review private blocker {index + 1}. {_WITHHELD}"


def _protect(record: AnalysisRecord, floor: int) -> AnalysisRecord:
    """Withhold the full related breakdown, including complements and narrative."""
    d = record.data
    if _small(
        [
            d.source,
            d.rejected,
            d.excluded,
            d.train,
            d.calibration,
            d.validation,
            d.audit,
            d.purged,
            d.score,
            d.delivered,
        ],
        floor,
    ):
        raise ValueError("Split counts withheld. Review the authorized disclosure policy.")
    unsafe = any(
        m.status == "suppressed"
        or _small([m.support.rows, m.support.units, m.support.events, m.support.series], floor)
        for m in record.metrics
    )
    fields = record.model_dump(mode="json")
    if not unsafe and not any(m["status"] == "suppressed" for m in fields["modules"].values()):
        return record
    if record.decision.verdict not in ("blocked", "unavailable"):
        raise ValueError("Review disclosure and the decision before publication.")
    fields["decision"].update(
        question="Is there enough evidence for review?",
        summary=_WITHHELD,
        limitations=_WITHHELD,
        criteria="Private review required.",
        action="Review all withheld evidence with the authorized reviewer.",
        owner="Analysis reviewer",
        blockers=[
            _private_blocker(index, reason) for index, reason in enumerate(record.decision.blockers)
        ],
    )
    fields["data"]["design"] = _WITHHELD
    fields["diagnostics"] = [_WITHHELD]
    for i, metric in enumerate(fields["metrics"]):
        metric.update(
            scope=f"Withheld comparison {i + 1}",
            source=_WITHHELD,
            status="suppressed",
            reason="Privacy",
            unit="withheld",
            candidate=None,
            baseline=None,
            gain=None,
            minimum_gain=None,
        )
        metric["support"] = dict.fromkeys(metric["support"])
        metric["uncertainty"] = dict.fromkeys(metric["uncertainty"])
        metric["uncertainty"].update(method=_WITHHELD, resample=_WITHHELD)
    for module in fields["modules"].values():
        module["detail"] = _WITHHELD
    fields["reproduction"].update(
        model=_WITHHELD,
        runtime=_WITHHELD,
        inventory=["analysis.json"],
        usage="Private review only.",
    )
    return AnalysisRecord.model_validate_json(json.dumps(fields))


def _text(value: object) -> str:
    """Render data as plain text, never markup, formulas or remote resources."""
    if value is None:
        return "—"
    text = str(value)
    if isinstance(value, (int, float)):
        return text
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in text):
        raise ValueError("Unsafe display text.")
    safe = html.escape(text, quote=False)
    safe = re.sub(
        r"[\\\[\]|\x60*!~#]|(?<!\w)_|_(?!\w)|:(?=//)|(?<!\w)@",
        lambda match: f"&#{ord(match[0])};",
        safe,
    )
    return re.sub(r"^(\s*)([=+@-])", lambda match: match[1] + f"&#{ord(match[2])};", safe)


def _markdown(record: AnalysisRecord, identity: str) -> bytes:
    """Format the same approved numbers at full precision, including failed criteria."""
    question = record.decision
    primary = record.metrics[0] if record.metrics else None
    result = ""
    if primary is not None:
        result = f"{primary.id} · {_text(primary.scope)} · {_text(primary.unit)}. "
        if primary.status == "available":
            result += (
                f"Candidate {_text(primary.candidate)} · baseline {_text(primary.baseline)} · "
                f"gain {_text(primary.gain)} · lower bound {_text(primary.uncertainty.lower)}."
            )
        else:
            result += f"{primary.status} · {_text(primary.reason)}."
    lines = [
        f"# {_text(question.question)}",
        "",
        "## 1 · Decision summary",
        "",
        f"**{_text(question.summary)}** {_text(question.criteria)}",
        "",
        result,
        "",
        _text(question.limitations),
        "",
        *[f"- {_text(reason)}" for reason in question.blockers],
        "",
        f"**Next step** · {_text(question.action)}",
        "",
        f"{_text(question.owner)} · {record.run_status} run · {question.verdict}",
        "",
        "---",
        "",
        "## 2 · Data and design",
        "",
        _text(record.data.design),
        "",
        " · ".join(
            f"{key} {value}" for key, value in record.data.model_dump().items() if key != "design"
        ),
        "",
        "## 3 · Performance",
        "",
    ]
    for m in record.metrics:
        support = m.support
        uncertainty = m.uncertainty
        lines.extend(
            [
                f"### {m.id} · {_text(m.scope)}",
                "",
                "| Unit | Direction | Candidate | Baseline | Gain | Minimum gain | Lower | Upper |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                "| "
                + " | ".join(
                    _text(value)
                    for value in (
                        m.unit,
                        m.direction,
                        m.candidate,
                        m.baseline,
                        m.gain,
                        m.minimum_gain,
                        uncertainty.lower,
                        uncertainty.upper,
                    )
                )
                + " |",
                "",
                f"{m.status} · {_text(m.reason)} · Source {_text(m.source)}",
                "",
                " · ".join(f"{k} {_text(v)}" for k, v in support.model_dump().items()),
                "",
                f"{_text(uncertainty.method)} · {_text(uncertainty.resample)}",
                "",
                " · ".join(
                    f"{k} {_text(v)}"
                    for k, v in uncertainty.model_dump().items()
                    if k not in {"method", "resample", "lower", "upper"}
                ),
                "",
            ]
        )
    lines.extend(
        [
            "A dash indicates an unavailable or inapplicable value.",
            "",
            "## 4 · Diagnostics and risk",
            "",
            *[f"- {_text(text)}" for text in record.diagnostics],
            "",
            *[
                f"- {key} · {module['status']} · {_text(module['detail'])}"
                for key, module in record.modules.model_dump().items()
            ],
            "",
            "## 5 · Action and reproducibility",
            "",
            _text(question.action),
            "",
            _text(record.reproduction.usage),
            "",
            f"- Run {record.run_id} · analysis {record.analysis_id} · presentation {identity}",
            f"- Task {record.task} · mode {record.mode} · {record.schema_version}",
            f"- Configuration {record.reproduction.config}",
            f"- Input {record.reproduction.input}",
            f"- Model {_text(record.reproduction.model)}",
            f"- Runtime {_text(record.reproduction.runtime)}",
            "- Inventory " + ", ".join(_text(item) for item in record.reproduction.inventory),
            "",
            "To regenerate, use the authorized workspace and a fresh request ID.",
            "",
            "```sh",
            "ml-delivery --workspace WORKSPACE workflow report "
            f"--run-id {record.run_id} --request-id NEW_ID",
            "```",
            "",
        ]
    )
    return "\n".join(lines).encode()


@dataclass(frozen=True)
class ModelReport:
    """Pure formatting for service-approved private aggregate records."""

    min_cell: int = 5

    def project(self, record: AnalysisRecord) -> dict[str, Any]:
        """Apply the same disclosure policy across all clients."""
        if type(self.min_cell) is not int or self.min_cell < 1:
            raise ValueError("invalid minimum cell size")
        return _protect(AnalysisRecord.model_validate(record), self.min_cell).model_dump(
            mode="json"
        )

    def render(self, record: AnalysisRecord) -> Presentation:
        """Produce candidate bytes. Only independent ledger verification permits display."""
        digest = sha256(record.canonical()).hexdigest()
        identity = report_id(digest, self.min_cell)
        fields = self.project(record)
        approved = AnalysisRecord.model_validate_json(json.dumps(fields))
        markdown = _markdown(approved, identity)
        payload = json.dumps(
            dict(report_id=identity, output_status="verified", analysis=fields),
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        return Presentation(
            record.run_id, record.analysis_id, digest, payload.encode(), markdown, self.min_cell
        )
