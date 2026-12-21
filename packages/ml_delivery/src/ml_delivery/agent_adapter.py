"""A narrow operator-side boundary for the local workflow namespace.

Keep the broker outside the conversational host. It must authenticate the
reader, restrict files and tools independently, enforce deadlines and approve
disclosures across calls. A Python protocol cannot sandbox a client. There
is intentionally no ambient subprocess or permissive fallback here.
"""

import json
import re
import stat
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from subprocess import SubprocessError
from typing import Any, Protocol

from ml_contracts.analysis import Decision
from ml_contracts.errors import ErrorEnvelope

from .model_io import draft_ports
from .workflow import Receipt, _changes
from .workflow_spec import MAX_BYTES, RunSpec, resolve

type Record = dict[str, Any]
MAX_REPLY = 1024 * 1024
MAX_PROJECTION = 16 * 1024
OPERATIONS = {
    "ml-design": {"validate", "preview", "draft"},
    "ml-check-data": {"check-data"},
    "ml-run": {"preview", "run", "submit", "status", "wait", "retry", "cancel"},
    "ml-report": {"inspect", "report", "status"},
    "ml-verify": {"verify"},
    "ml-score": {"run", "status"},
    "ml-monitor": {"run", "status", "inspect"},
    "ml-analyze": {"inspect"},
    "ml-compare": {"run", "compare", "status"},
}
_WRITES = {"compare", "run", "submit", "cancel", "retry", "report"}
_CONTROL = {"compare", "status", "wait", "retry", "cancel", "inspect", "report", "verify"}
_DIGEST = "[0-9a-f]{64}"
ISSUES = frozenset(
    """
repeated_entity invalid_calibration
duplicate_key late_feature invalid_time immature_label count_mismatch invalid_value
future_row total_mismatch invalid_split CSV_BLANK_COLUMN CSV_DUPLICATE_COLUMN CSV_ENCODING
CSV_FIELD_COUNT CSV_FIELD_TOO_LONG CSV_MALFORMED CSV_MISSING_COLUMN CSV_NO_HEADER
CSV_UNEXPECTED_COLUMN
""".split()
)


@dataclass(frozen=True, kw_only=True)
class Grant:
    """Operator approval for one exact request, audience, project and design."""

    project: Path
    workspace: Path
    executable: Path
    reader: str
    purpose: str
    request_digest: str
    config_id: str
    expires: datetime
    restricted: bool
    source: str | None = None
    source_digest: str | None = None


@dataclass(frozen=True)
class Call:
    """Only these fixed arguments and optional JSON bytes may cross into the worker."""

    grant: Grant
    argv: tuple[str, ...]
    stdin: bytes
    timeout: float


@dataclass(frozen=True)
class Reply:
    """One bounded process response, never forwarded verbatim."""

    code: int
    stdout: bytes
    stderr: bytes


class Broker(Protocol):
    """A separately restricted service. Never accept a broker from a host request."""

    def current(self) -> Grant | None:
        """Resolve an authenticated, unrevoked grant or deny the request.

        For inspection and execution independently confirm the approved SHA-256 of the
        current source bytes on every check. Never infer it from a reply.
        """
        ...

    def invoke(self, call: Call) -> Reply:
        """Recheck grants and identities at use and commit in a closed private project.

        Use the approved cwd, minimal environment, fixed argv and stdin, no
        shell or additional tools. Enforce the deadline and MAX_REPLY while
        reading. Only the config, approved prior or source and destination
        named by this exact request may be accessible.
        """
        ...

    def disclose(self, call: Call, payload: bytes) -> bool:
        """Approve the exact aggregate disclosure including complementary cells and history."""
        ...


def _require(ok: bool) -> None:
    """Reject a malformed envelope without echoing its content."""
    if not ok:
        raise ValueError("Invalid envelope")


def _object(pairs: list[tuple[str, Any]]) -> Record:
    """Detect repeated keys even deep in a supplied draft."""
    data = dict(pairs)
    _require(len(data) == len(pairs))
    return data


def _encode(value: object) -> bytes:
    """Use one finite serialization for size checks and disclosure approval."""
    return json.dumps(value, allow_nan=False, sort_keys=True).encode()


def _load(payload: bytes, limit: int) -> Record:
    """Require one bounded JSON object and reject nonfinite numeric tokens."""
    _require(type(payload) is bytes and len(payload) <= limit)
    value = json.loads(payload.decode(), object_pairs_hook=_object)
    _require(type(value) is dict)
    _encode(value)
    return dict(value)


def _live(broker: Broker, grant: Grant) -> float:
    """Check revocation and the exact UTC deadline at each boundary."""
    if (
        broker.current() != grant
        or grant.expires.utcoffset() != timedelta()
        or grant.restricted is not True
        or not grant.reader.strip()
        or not grant.purpose.strip()
    ):
        raise PermissionError
    seconds = (grant.expires - datetime.now(UTC)).total_seconds()
    if seconds <= 0:
        raise PermissionError
    return min(60.0, seconds)


def approval_reference(grant: Grant) -> str:
    """Identify the exact approved action without persisting a capability or a person."""
    return sha256(
        _encode(
            [
                str(grant.project),
                str(grant.workspace),
                str(grant.executable),
                grant.reader,
                grant.purpose,
                grant.request_digest,
                grant.config_id,
                grant.source,
                grant.source_digest,
            ]
        )
    ).hexdigest()


def _alias(value: object) -> str:
    """Allow only one simple local configuration filename."""
    if isinstance(value, str) and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}\.(json|yaml)", value
    ):
        return value
    raise ValueError("Invalid alias")


def _read(broker: Broker, grant: Grant, name: str) -> RunSpec:
    """Use the existing descriptor reader and parser for authorized metadata."""
    _live(broker, grant)
    raw = draft_ports(grant.project, config=name).read(name, "config")
    return resolve(raw, kind="json" if name.endswith(".json") else "yaml")


def _id(value: object) -> str:
    """Permit a single opaque identifier and no option strings."""
    if isinstance(value, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        return value
    raise ValueError("Invalid identifier")


def _selector(data: Record) -> list[str]:
    """Bind exactly one stored target. No call can start or schedule a worker."""
    op = data["operation"]
    keys = set(data) - {"operation", "skill"}
    if op == "status":
        _require(len(keys) == 1 and keys <= {"run_id", "job_id", "request_id"})
        selector = next(iter(keys))
    else:
        selector = "job_id" if op in ("wait", "cancel") else "run_id"
    args = ["--" + selector.replace("_", "-"), _id(data[selector])]
    keys.remove(selector)
    if op == "compare":
        keys.remove("against")
        _require(data["run_id"] != data["against"])
        args.extend(("--against", _id(data["against"])))
    if op in _WRITES:
        keys.remove("request_id")
        args.extend(("--request-id", _id(data["request_id"])))
    if op == "wait":
        keys.remove("timeout")
        limit = data["timeout"]
        _require(type(limit) is int and 0 <= limit < 60)
        args.extend(("--timeout", str(limit)))
    _require(not keys)
    return args


def _bind(
    broker: Broker, grant: Grant, data: Record
) -> tuple[Call, RunSpec | None, RunSpec | None]:
    """Map one closed request to the existing CLI, never executing host-provided text."""
    op = data["operation"]
    if op not in OPERATIONS.get(data["skill"], set()):
        raise NotImplementedError
    if not (
        grant.project.is_absolute()
        and grant.workspace.is_absolute()
        and grant.executable.is_absolute()
        and grant.executable.name == "ml-delivery"
    ):
        raise PermissionError
    argv = [str(grant.executable), "--workspace", str(grant.workspace), "workflow", "--json", op]
    if op == "submit":
        argv[-1:] = ["--grant-ref", approval_reference(grant), op]
    if op in _CONTROL:
        if grant.source is not None or grant.source_digest is not None:
            raise PermissionError
        _require(bool(re.fullmatch(_DIGEST, grant.config_id)))
        argv.extend(_selector(data))
        return Call(grant, tuple(argv), b"", _live(broker, grant)), None, None
    keys = {"operation", "skill"}
    previous = None
    stdin = b""
    if op == "draft":
        request_id = _id(data["request_id"])
        output = _alias(data["output"])
        keys.update(("request_id", "output"))
        if data.keys() == keys | {"template"} and data["template"] == "renewal":
            spec = resolve(files("ml_delivery").joinpath("renewal.json").read_bytes(), kind="json")
            argv.extend(("--template", "renewal"))
        else:
            _require(data.keys() == keys | {"draft"} and type(data["draft"]) is dict)
            spec = resolve(data["draft"])
            stdin = spec.canonical
            argv.append("--stdin-json")
        draft_ports(grant.project, output=output)
        if (grant.project / output).is_symlink():
            raise PermissionError
        argv.extend(("--output", output, "--request-id", request_id))
    else:
        keys.add("path")
        if op in ("run", "submit"):
            keys.add("request_id")
        compare = op == "preview" and "against" in data
        _require(data.keys() == (keys | {"against"} if compare else keys))
        name = _alias(data["path"])
        spec = _read(broker, grant, name)
        argv.append(name)
        if op in ("run", "submit"):
            from .workflow_execution import _check

            design = _check(spec)
            allowed = {
                "ml-run": "fit_and_evaluate",
                "ml-score": "score",
                "ml-monitor": "monitor",
                "ml-compare": "compare",
            }
            if design.mode != allowed.get(data["skill"]):
                raise NotImplementedError
            argv.extend(("--request-id", _id(data["request_id"])))
        if compare:
            prior = _alias(data["against"])
            previous = _read(broker, grant, prior)
            argv.extend(("--against", prior))
    if spec.config_id != grant.config_id:
        raise PermissionError
    if op in ("check-data", "run", "submit"):
        if (
            spec.spec().data.source != grant.source
            or not isinstance(grant.source_digest, str)
            or not re.fullmatch("[a-f0-9]{64}", grant.source_digest)
        ):
            raise PermissionError
        _live(broker, grant)
        info = (grant.project / spec.spec().data.source).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise PermissionError
    elif grant.source is not None or grant.source_digest is not None:
        raise PermissionError
    return Call(grant, tuple(argv), stdin, _live(broker, grant)), spec, previous


def _counts(values: list[Any]) -> None:
    """Counts cannot be booleans, missing, negative or arbitrary text."""
    _require(all(type(v) is int and 0 <= v < 2**63 for v in values))


def _inspection(details: Record, valid: bool, spec: RunSpec) -> Record:
    """Project a reconciled disposition table and typed mapping, omitting private profiles."""
    _require(
        details.keys()
        == {
            "total",
            "accepted",
            "rejected",
            "excluded",
            "field_mappings",
            "exclusions",
            "reconciliation",
            "training_profile",
            "split_counts",
            "issues",
            "omitted_issues",
        }
    )
    reasons = details["exclusions"]
    _require(type(reasons) is dict and reasons.keys() <= ISSUES and len(reasons) <= 20)
    _counts([*reasons.values(), details["omitted_issues"]])
    _require(valid == (not reasons) and all(reasons.values()))
    issues = details["issues"]
    _require(type(issues) is list)
    tallies: dict[str, int] = {}
    for item in issues:
        _require(type(item) is dict and item.keys() == {"code", "count", "action"})
        _counts([item["count"]])
        code = item["code"]
        _require(code in reasons and item["count"] > 0 and type(item["action"]) is str)
        tallies[code] = tallies.get(code, 0) + item["count"]
    _require(tallies == reasons)
    mapping = spec.spec().data
    expected = [
        {"field": f"data.fields[{i}]", "role": f.role, "type": f.dtype}
        for i, f in enumerate(mapping.fields)
    ]
    _require(details["field_mappings"] == expected)
    totals = {name: details[name] for name in ("total", "accepted", "rejected", "excluded")}
    check = details["reconciliation"]
    _require(
        check.keys() - {"purges"}
        == {"ordinal_coverage", "expected_rows", "count_matches", "controls", "totals_match"}
    )
    _require(
        check["expected_rows"] == mapping.expected_rows and check["controls"] == len(mapping.totals)
    )
    _counts([check["expected_rows"], check["controls"]])
    _require(type(check["totals_match"]) in (bool, type(None)))
    if totals["total"] is not None:
        _counts(list(totals.values()))
        _require(totals["accepted"] + totals["rejected"] + totals["excluded"] == totals["total"])
        _require(
            check["ordinal_coverage"] is True
            and check["count_matches"] is (totals["total"] == mapping.expected_rows)
        )
    else:
        _require(not valid and all(v is None for v in totals.values()))
        _require(check["ordinal_coverage"] is False and check["count_matches"] is None)
    split = details["split_counts"]
    if valid:
        _require(
            totals["rejected"] == 0
            and check["count_matches"]
            and (not mapping.totals or check["totals_match"] is True)
        )
        expected_parts = {"train", "validation", "audit", "purged"}
        calibration = spec.document()["calibration"]
        if calibration["mode"] != "none":
            expected_parts.add("calibration")
        _require(split.keys() == expected_parts)
        _counts(list(split.values()))
        _require(split["train"] >= 2 and split["validation"] > 0 and split["audit"] > 0)
        purges = check.get("purges", {})
        _require(
            type(purges) is dict
            and purges.keys()
            <= {"train_label_too_late", "validation_label_too_late", "calibration_label_too_late"}
        )
        _counts(list(purges.values()))
        if calibration["mode"] != "none":
            _require(
                split["calibration"] >= 2 * calibration["minimum_per_class"]
                and split["calibration"] + purges.get("calibration_label_too_late", 0)
                == calibration["rows"]
            )
        else:
            _require("calibration_label_too_late" not in purges)
        _require(all(purges.values()) and sum(purges.values()) == split["purged"])
        _require(sum(split.values()) == totals["accepted"] and details["omitted_issues"] == 0)
    else:
        _require(split is None and "purges" not in check)
    return {
        **totals,
        "reconciliation": check,
        "split_counts": split,
        "field_mappings": expected,
        "exclusions": reasons,
        "omitted_issues": details["omitted_issues"],
    }


def _settings(details: Record, spec: RunSpec, previous: RunSpec | None) -> Record:
    """Keep numeric design choices, validated provider status and a safe diff."""
    _require(
        details.keys()
        == {
            "effective",
            "provider",
            "changes",
            "algorithm",
            "parameters",
            "budget",
            "outputs",
            "issues",
            "source_digest",
            "provenance",
        }
    )
    doc = spec.document()
    _require(
        _encode(details["effective"]) == _encode(doc)
        and details["source_digest"] == spec.source_digest
    )
    _require(details["provider"] == spec.readiness and details["algorithm"] == spec.algorithm)
    _require(
        details["parameters"] == dict(spec.parameters)
        and details["budget"] == doc["execution"]
        and details["outputs"] == doc["output"]
    )
    invalid = spec.readiness in ("missing", "version_mismatch")
    issues = details["issues"]
    _require(type(issues) is list and len(issues) == int(invalid))
    if invalid:
        _require(
            issues[0]["code"] == spec.readiness and issues[0]["field"] == "model.implementation"
        )
    approved = {
        "execution.threads",
        "execution.memory_mib",
        "execution.max_seconds",
        "purpose.horizon_hours",
        "model.parameters.max_iter",
        "evaluation.minimum_improvement",
        "split.validation_fraction",
        "split.audit_fraction",
    }
    values = {leaf.path: leaf.value for leaf in spec.provenance if leaf.path in approved}
    changes = details["changes"]
    expected = _changes(previous.document(), doc) if previous else []
    _require(_encode(changes) == _encode(expected))
    safe = []
    for change in changes:
        _require(
            change.keys() == {"path", "old", "new", "impact"}
            and change["impact"] in {"training", "evaluation", "execution", "presentation"}
        )
        if change["path"] in values and type(change["old"]) in (int, float):
            _require(_encode(change["new"]) == _encode(values[change["path"]]))
            safe.append(change)
    return {
        "algorithm": spec.algorithm,
        "provider": spec.readiness,
        "settings": values,
        "changes": safe,
        "omitted_changes": len(changes) - len(safe),
    }


def _coverage_limits(details: Record, valid: bool) -> list[str]:
    """Reconcile limitations with the already checked ordinal and training evidence."""
    limits = []
    check = details["reconciliation"]
    if not check["ordinal_coverage"]:
        limits.append("UNAVAILABLE_ROW_COVERAGE")
    if not check["controls"]:
        limits.append("ROW_COUNT_ONLY")
    if limits:
        _require(check["totals_match"] is None)
    profile = details["training_profile"]
    if not valid:
        _require(profile is None)
        return limits
    _require(
        type(profile) is dict
        and profile["partition"] == "train"
        and profile["rows"] == details["split_counts"]["train"]
    )
    if "withheld" in profile:
        _require(profile["withheld"] == "low_training_support" and profile["coverage"] is None)
        limits.append("TRAINING_COVERAGE_WITHHELD")
    else:
        status = profile["coverage"]["status"]
        _require(status in ("shown", "withheld", "unavailable"))
        if status == "withheld":
            limits.append("TRAINING_COVERAGE_WITHHELD")
    return limits


def _project(
    result: Record, data: Record, spec: RunSpec, previous: RunSpec | None, grant: Grant
) -> Record:
    """Check the bound response and derive safe actions instead of returning free text."""
    keys = {f.name for f in fields(Receipt)} - {"_details"} | {"details"}
    _require(result.keys() == keys and result["schema"] == "workflow/response-1")
    op = data["operation"]
    _require(
        result["operation"] == op
        and result["state"] == "succeeded"
        and result["timed_out"] is False
        and result["config_id"] == spec.config_id
        and result["request_id"] == data.get("request_id")
        and type(result["next_action"]) is str
    )
    _require(
        all(
            result[key] is None
            for key in (
                "decision",
                "job_id",
                "attempt_id",
                "run_id",
                "artifact_id",
                "schedule_id",
                "report_id",
                "analysis_id",
            )
        )
    )
    details = result["details"]
    restrictions = result["limitations"]
    valid = result["data_valid"]
    _require(type(details) is dict and type(restrictions) is list)
    _require(type(valid) is bool if op == "check-data" else valid is None)
    if op == "draft":
        _require(
            details == {"locator": data["output"], "digest": sha256(spec.canonical).hexdigest()}
        )
        _require(not restrictions)
        evidence = "verified"
        public = {"locator": data["output"]}
        action = "Review the saved design."
    elif op == "check-data":
        _require(details.get("source_digest") == grant.source_digest)
        if spec.spec().mode == "compare" or spec.spec().model.task != "classification":
            counts = details["split_counts"]
            _require(
                restrictions == ["COUNTS_ONLY"]
                and details.keys() == {"source_digest", "split_counts"}
            )
            _require(type(counts) is dict and bool(counts) == valid)
            if valid:
                parts = {"train", "validation", "audit", "purged"}
                if (
                    spec.spec().model.task == "forecasting"
                    and spec.spec().mode == "fit_and_evaluate"
                    and counts.get("excluded")
                ):
                    parts.add("excluded")
                _require(counts.keys() == parts)
                _counts(list(counts.values()))
                _require(sum(counts.values()) == spec.spec().data.expected_rows)
            public = {
                "split_counts": {}
                if any(0 < n < spec.spec().output.min_cell for n in counts.values())
                else counts
            }
        else:
            public = _inspection(
                {k: v for k, v in details.items() if k != "source_digest"}, valid, spec
            )
            _require(restrictions == _coverage_limits(details, valid))
        evidence = "verified" if valid else "invalid"
        action = "Review provisional splits." if valid else "Correct the issues before fitting."
    else:
        expected_limits: list[str] = [] if spec.readiness == "ready" else [spec.readiness]
        if spec.spec().mode in ("score", "monitor"):
            expected_limits.append("INSPECTION_UNAVAILABLE")
        _require(restrictions == expected_limits)
        public = _settings(details, spec, previous)
        evidence = "invalid" if spec.readiness in ("missing", "version_mismatch") else "unavailable"
        action = "Check provider availability." if evidence == "invalid" else "Review the design."
    _require(result["evidence_status"] == evidence)
    return {**result, "details": public, "next_action": action}


def _published(result: Record, op: str) -> Record:
    """Validate a complete publication, discarding all unapproved free text."""
    from ml_reporting.report import _private_blocker

    details = result["details"]
    _require(result["evidence_status"] == "verified" and result["timed_out"] is False)
    shifts = {}
    if "shifts" in details:
        values = details["shifts"]
        _require(
            details["mode"] == "monitor"
            and values.keys() == {"input", "score"}
            and all(type(x) is float and 0 <= x <= 1 for x in values.values())
        )
        shifts["shifts"] = values
    _require(
        details.keys()
        == {
            *shifts,
            "checks",
            "manifest_digest",
            "metrics",
            "mode",
            "snapshot",
            "checkpoint",
            "progress",
            "created_at",
            "locators",
            "split_counts",
        }
    )
    _require(details["checkpoint"] == "published" and details["progress"] == 100)
    report = result["report_id"]
    _require(bool(re.fullmatch("report-" + _DIGEST, report)))
    mode = details["mode"]
    _require(mode in {"fit_and_evaluate", "compare", "score", "monitor"})
    if mode == "compare":
        _require(result["artifact_id"] is None)
    else:
        _require(bool(re.fullmatch(_DIGEST, result["artifact_id"])))
    _require(bool(re.fullmatch("(?:a-)?" + _DIGEST, result["analysis_id"])))
    for digest in (
        details["manifest_digest"],
        details["snapshot"],
    ):
        _require(bool(re.fullmatch(_DIGEST, digest)))
    checks = ["analysis", "presentation"]
    if op == "verify":
        checks.extend(
            (
                "private inputs",
                *(["model"] if mode not in ("monitor", "compare") else []),
                "predictions",
            )
        )
    _require(details["checks"] == checks)
    locators = [f"workflow-data/presentations/{report}/report.{ext}" for ext in ("json", "md")]
    _require(details["locators"] == locators)
    counts = details["split_counts"]
    expected = {"train", "validation", "audit", "purged"}
    if mode in ("score", "monitor"):
        expected.add("score")
    if mode == "fit_and_evaluate" and "calibration" in counts:
        expected.add("calibration")
    if mode == "fit_and_evaluate" and counts.get("excluded"):
        expected.add("excluded")
    _require(counts.keys() == expected)
    _counts(list(counts.values()))
    from ml_contracts.analysis import MetricRecord

    metrics = details["metrics"]
    _require(type(metrics) is list)
    projected = []
    for value in metrics[:20]:
        m = MetricRecord.model_validate_json(_encode(value))
        row = m.model_dump(mode="json")
        # Never send free-form scope, source, resampling text or user-provided units.
        projected.append(
            {
                k: row[k]
                for k in (
                    "id",
                    "status",
                    "reason",
                    "direction",
                    "candidate",
                    "baseline",
                    "gain",
                    "minimum_gain",
                    "support",
                )
            }
            | {
                "unit": m.unit
                if m.unit in {"USD", "unitless", "probability", "kW", "ratio"}
                else "See local report",
                "interval": {
                    k: row["uncertainty"][k]
                    for k in ("level", "lower", "upper", "attempted", "usable", "omitted")
                },
            }
        )
    decision = Decision.model_validate_json(_encode(result["decision"]))
    blockers = [_private_blocker(i, x) for i, x in enumerate(decision.blockers)]
    _require(len(blockers) <= 20)
    withheld = sum(a != b for a, b in zip(blockers, decision.blockers, strict=True))
    allowed = {
        "Ranking alone cannot establish calibrated probabilities or the effect of outreach.",
        "A lower Brier score alone cannot establish calibrated probabilities.",
        "Repeated months from one business do not add independent units.",
        "Repeated dates from the same site do not add independent units.",
        "Internal geometry only. No business impact or statistical confidence claim.",
        "Additional hours do not supply additional independent series.",
        "This batch contains no observed outcomes.",
        "Distribution shifts cannot establish outcome performance.",
        "Each series and origin requires a positive frozen training scale.",
        "Check group support and common features before comparing separation.",
    }
    caveat = (
        decision.limitations
        if decision.limitations in allowed
        else "Review the withheld limitations in the verified local report."
    )
    return {
        **result,
        "decision": {"verdict": decision.verdict, "blockers": blockers, "limitations": caveat},
        "details": dict(
            checks=checks,
            locators=locators,
            split_counts=counts,
            withheld_blockers=withheld,
            mode=mode,
            metrics=projected,
            **shifts,
            omitted_metrics=len(metrics) - len(projected),
        ),
        "next_action": "Review the verified report and all limitations locally.",
    }


def _execution(result: Record, data: Record, grant: Grant) -> Record:
    """Project only an identity-matched receipt under a separate broker disclosure check."""
    keys = {f.name for f in fields(Receipt)} - {"_details"} | {"details"}
    op = data["operation"]
    state = result["state"]
    _require(
        result.keys() == keys
        and result["schema"] == "workflow/response-1"
        and result["operation"] == op
        and result["config_id"] == grant.config_id
        and result["data_valid"] is None
        and result["schedule_id"] is None
        and result["limitations"] == []
        and type(result["timed_out"]) is bool
        and type(result["next_action"]) is str
    )
    for key in ("request_id", "job_id", "run_id", "attempt_id"):
        if key in data:
            _require(result[key] == data[key])
        if key in ("request_id", "job_id") or result[key] is not None:
            _id(result[key])
    if state not in ("queued", "cancelled"):
        _require(result["attempt_id"] is not None and result["run_id"] is not None)
    _require(op != "submit" or state == "queued")
    if state == "succeeded":
        if op in ("run", "compare"):
            expected_mode = {
                "ml-score": "score",
                "ml-monitor": "monitor",
                "ml-compare": "compare",
                "ml-run": "fit_and_evaluate",
            }
            _require(result["details"]["mode"] == expected_mode.get(data["skill"]))
        if data["skill"] == "ml-monitor":
            _require(result["details"]["mode"] == "monitor")
        return _published(result, op)
    _require(op in ("submit", "status", "wait", "cancel", "retry"))
    _require(
        all(result[k] is None for k in ("analysis_id", "artifact_id", "report_id", "decision"))
    )
    _require(
        state
        in (
            "queued",
            "running",
            "cancelling",
            "cancelled",
            "failed",
            "interrupted",
            "output_failed",
        )
    )
    details = result["details"]
    _require(details.keys() == {"accepted", "created_at", "checkpoint", "progress", "error"})
    _require(details["accepted"] is True and type(details["progress"]) is int)
    if state == "queued":
        _require(result["attempt_id"] is None)
    if result["timed_out"]:
        _require(op == "wait" and state in ("queued", "running", "cancelling"))
    failed = state == "output_failed"
    _require(details["checkpoint"] == ("analysis_committed" if failed else state))
    _require(details["progress"] == (90 if failed else 0))
    _require(
        details["error"] == {"failed": "EXECUTION_FAILED", "interrupted": "INTERRUPTED"}.get(state)
    )
    evidence = (
        "pending" if state in ("queued", "running") else "incomplete" if failed else "unavailable"
    )
    _require(result["evidence_status"] == evidence)
    return {
        **result,
        "details": {k: details[k] for k in ("accepted", "progress", "checkpoint", "error")},
        "next_action": "Check the saved analysis before requesting a report."
        if failed
        else "Check job status before taking further action.",
    }


def _refuse(code: str, write_id: str | None = None, *, control: bool = False) -> Record:
    """Use fixed reason codes with no host, process or exception text."""
    result = {"kind": "error", "code": code, "next_action": "Review the request locally."}
    if control:
        result["next_action"] = "Status unknown. Check the original request before retrying."
        if code == "CONFLICT":
            result["next_action"] = "Keep the original request and review the changed inputs."
        if write_id is not None:
            result["request_id"] = write_id
    elif write_id is not None:
        result.update(
            request_id=write_id, next_action="Check the local draft receipt before retrying."
        )
    return result


def dispatch(raw_json: bytes, *, broker: Broker) -> Record:
    """Execute one approved operation or return a bounded refusal without retrying.

    Supply exact UTF-8 JSON bytes and an independent operator broker. The
    authenticated grant binds the original bytes, including destination and
    request identity. A failed or ambiguous write requires local reconciliation.
    """
    write_id = None
    control = False
    phase = "ACCESS_DENIED"
    try:
        grant = broker.current()
        if (
            type(grant) is not Grant
            or type(raw_json) is not bytes
            or len(raw_json) > MAX_BYTES
            or sha256(raw_json).hexdigest() != grant.request_digest
        ):
            raise PermissionError
        _live(broker, grant)
        phase = "INVALID_REQUEST"
        data = _load(raw_json, MAX_BYTES)
        call, spec, previous = _bind(broker, grant, data)
        op = data["operation"]
        control = op in _CONTROL | _WRITES
        if op == "draft" or op in _WRITES:
            write_id = data["request_id"]
        phase = "OPERATION_UNCONFIRMED"
        try:
            reply = broker.invoke(call)
        except (OSError, SubprocessError, RuntimeError):
            _live(broker, grant)
            return _refuse(phase, write_id, control=control)
        _live(broker, grant)
        phase = "INVALID_RESPONSE"
        _require(
            type(reply) is Reply
            and type(reply.code) is int
            and type(reply.stdout) is bytes
            and type(reply.stderr) is bytes
            and len(reply.stdout) + len(reply.stderr) <= MAX_REPLY
        )
        if reply.code == 2 and not reply.stdout:
            if control:
                error = ErrorEnvelope.model_validate_json(_encode(_load(reply.stderr, MAX_REPLY)))
                conflict = (
                    error.code == "CONFLICT"
                    and write_id is not None
                    and error.request_id == write_id
                )
                return _refuse(
                    "CONFLICT" if conflict else "EVIDENCE_UNAVAILABLE", write_id, control=True
                )
            return _refuse("WORKFLOW_INVALID", write_id)
        _require(reply.code == 0 and not reply.stderr)
        raw = _load(reply.stdout, MAX_REPLY)
        if control:
            result = _execution(raw, data, grant)
        elif spec is not None:
            result = _project(raw, data, spec, previous, grant)
        else:
            raise ValueError("Missing design")
        if data["operation"] == "draft" and spec is not None:
            saved = _read(broker, grant, data["output"])
            _require(
                saved.config_id == spec.config_id
                and saved.source_digest == sha256(spec.canonical).hexdigest()
            )
        payload = _encode(result)
        if len(payload) > MAX_PROJECTION:
            return _refuse("LOCAL_REVIEW_REQUIRED", write_id, control=control)
        if broker.disclose(call, payload) is not True:
            raise PermissionError
        _live(broker, grant)
        return result
    except PermissionError:
        return _refuse("ACCESS_DENIED")
    except NotImplementedError:
        return _refuse("UNSUPPORTED_OPERATION")
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        RuntimeError,
        SubprocessError,
        OverflowError,
    ):
        return _refuse(phase, write_id, control=control)
