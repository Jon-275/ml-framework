"""Design, inspect and execute an explicit local workflow."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, final

from ml_contracts.workflow import FitModel

from .model_io import DraftPorts, draft_ports
from .workflow_spec import RunSpec, resolve

if TYPE_CHECKING:
    from ml_adapters.workflow_ledger import RequestReceipt

    from .agent_adapter import Broker


class ProviderUnavailable(ValueError):
    """No matching installed provider for the requested design."""


class InspectionUnavailable(ValueError):
    """The requested design has no authorized data inspection path."""


@dataclass(frozen=True)
class AggregateTable:
    """A small, static table drawn only from the authorized inspection."""

    caption: str
    rows: tuple[tuple[str, str], ...]

    def _repr_html_(self) -> str:
        """Offer screen readers row headers and a descriptive caption."""
        body = "".join(
            f'<tr><th scope="row">{escape(key)}</th><td>{escape(value)}</td></tr>'
            for key, value in self.rows
        )
        return f"<table><caption>{escape(self.caption)}</caption><tbody>{body}</tbody></table>"


@dataclass(frozen=True)
class AccessibleFigure:
    """Provisional membership counts with the underlying numbers in reading order."""

    counts: tuple[tuple[str, int], ...]

    def _repr_html_(self) -> str:
        """Pair a noninteractive proportional strip with an equivalent table."""
        colors = {
            "train": "#115e59",
            "calibration": "#7b4789",
            "validation": "#245b91",
            "audit": "#945319",
            "purged": "#686868",
            "excluded": "#8c4c29",
        }
        spans = "".join(
            f'<span style="flex:{count};background:{colors[name]};height:1rem"></span>'
            for name, count in self.counts
        )
        table = AggregateTable(
            "Provisional partition counts", tuple((name, str(n)) for name, n in self.counts)
        )
        return f'<div aria-hidden="true" style="display:flex">{spans}</div>' + table._repr_html_()


@dataclass(frozen=True)
class Receipt:
    """A local operation result. Successful inspection can still find invalid data."""

    operation: str
    config_id: str
    next_action: str
    _details: bytes
    data_valid: bool | None = None
    request_id: str | None = None
    limitations: tuple[str, ...] = ()
    evidence_status: Literal["unavailable", "invalid", "verified", "pending", "incomplete"] = (
        "unavailable"
    )
    schema: Literal["workflow/response-1"] = "workflow/response-1"
    state: str = "succeeded"
    timed_out: bool = False
    decision: dict[str, Any] | None = None
    job_id: str | None = None
    attempt_id: str | None = None
    run_id: str | None = None
    schedule_id: str | None = None
    artifact_id: str | None = None
    analysis_id: str | None = None
    report_id: str | None = None

    @property
    def details(self) -> dict[str, Any]:
        """Copy the private payload so an edit cannot alter the committed result."""
        result: dict[str, Any] = json.loads(self._details)
        return result

    def to_dict(self) -> dict[str, Any]:
        """Provide the same response to the CLI and notebook."""
        result = asdict(self)
        result.pop("_workspace", None)
        result["details"] = json.loads(result.pop("_details"))
        return result

    def require_config_id(self) -> str:
        """Return the checked identifier for this design."""
        return self.require_valid().config_id

    def require_job_id(self) -> str:
        """Return the durable job handle, even while execution is pending."""
        if not self.job_id:
            raise ValueError("no accepted job")
        return self.job_id

    def require_run_id(self) -> str:
        """Require a reserved run before a run-scoped lookup."""
        if not self.run_id:
            raise ValueError("no reserved run")
        return self.run_id

    def require_success(self) -> Self:
        """Reopen durable evidence, including the presentation, before use."""
        if (
            not isinstance(self, ExecutionReceipt)
            or self.state != "succeeded"
            or self.timed_out
            or self.evidence_status != "verified"
        ):
            raise ValueError("execution has no verified result")
        session = Session(self._workspace)
        check = session.inspect if self.operation in ("inspect", "report") else session.verify
        current = check(run_id=self.require_run_id())
        for name in (
            "run_id",
            "config_id",
            "analysis_id",
            "artifact_id",
            "report_id",
            "attempt_id",
            "decision",
        ):
            if (name != "artifact_id" and not getattr(current, name)) or getattr(
                self, name
            ) != getattr(current, name):
                raise ValueError("execution receipt changed")
        return self

    def report(self) -> ReportView:
        """Read verified Markdown anew. Display never triggers fitting or repair."""
        from .workflow_execution import display_report

        self.require_success()
        if not isinstance(self, ExecutionReceipt):
            raise ValueError("no presentation")
        return ReportView(display_report(self))

    def training_profile(self) -> AggregateTable:
        """Summarize only the training partition of a valid check."""
        if not self.data_valid:
            raise ValueError("check the data before requesting a training summary")
        if "training_profile" not in self.details:
            raise ValueError("no training profile for this inspection")
        profile = self.details["training_profile"]
        rows = [("Training rows", str(profile["rows"]))]
        if profile.get("withheld"):
            rows.append(("Feature summary", "Withheld for low support"))
        else:
            for feature in profile["features"]:
                rows.append((feature["field"], "Constant" if feature["constant"] else "Varies"))
            rows.append(("Monthly coverage", profile["coverage"]["status"]))
        return AggregateTable("Training coverage", tuple(rows))

    def split_view(self) -> AccessibleFigure:
        """Return provisional membership, never outcomes or row identities."""
        if not self.data_valid:
            raise ValueError("check the data before requesting split counts")
        counts = self.details["split_counts"]
        stages = ["train"]
        if "calibration" in counts:
            stages.append("calibration")
        stages.extend(("validation", "audit", "purged"))
        if "excluded" in counts:
            stages.append("excluded")
        return AccessibleFigure(tuple((key, counts[key]) for key in stages))

    def require_valid(self) -> Self:
        """Fail on a completed but invalid check, including an unavailable provider."""
        if (
            self.data_valid is False
            or self.evidence_status in ("invalid", "incomplete")
            or self.state in ("failed", "interrupted", "output_failed", "cancelled")
        ):
            raise ValueError("resolve workflow issues before proceeding")
        return self

    def __repr__(self) -> str:
        """Keep private design and inspection details out of automatic notebook output."""
        return f"{self.operation} {self.state}, data_valid={self.data_valid}. {self.next_action}"


@dataclass(frozen=True)
class ReportView:
    """A freshly verified internal report."""

    markdown: str

    def _repr_markdown_(self) -> str:
        """Display the already escaped presentation in a notebook."""
        return self.markdown


@dataclass(frozen=True, kw_only=True, repr=False)
class ExecutionReceipt(Receipt):
    """Local verification handle, excluded from outward receipts."""

    _workspace: Path


@dataclass(frozen=True)
class Session:
    """Bind a workspace name without creating or inspecting a store."""

    workspace: Path

    def status(
        self,
        *,
        request_id: str | None = None,
        job_id: str | None = None,
        run_id: str | None = None,
        schedule_id: str | None = None,
    ) -> Receipt:
        """Read one request identity, without accepting or repairing work."""
        from .workflow_execution import _key, _ports, current, lookup
        from .workflow_schedule import status

        if sum(value is not None for value in (request_id, job_id, run_id, schedule_id)) != 1:
            raise ValueError("Choose exactly one workflow selector.")
        if schedule_id is not None:
            result = status(self, schedule_id=schedule_id)
            if result is None:
                raise LookupError("Schedule unavailable.")
            return result
        if request_id is not None and (series := status(self, request_id=request_id)):
            io = _ports(self.workspace, _key(self.workspace))
            if io.report_lookup(request_id) is not None:
                raise ValueError("ambiguous request ID, choose a schedule or run")
            try:
                current(self.workspace, request_id=request_id)
            except LookupError:
                return series
            raise ValueError("ambiguous request ID, choose a schedule or job")
        return lookup(self.workspace, "status", request_id=request_id, job_id=job_id, run_id=run_id)

    def stop_schedule(self, *, schedule_id: str, request_id: str) -> Receipt:
        """Stop future daily submissions while keeping accepted job links."""
        from .workflow_schedule import stop

        return stop(self, schedule_id=schedule_id, request_id=request_id)

    def compare(self, *, run_id: str, against: str, request_id: str) -> Receipt:
        """Compare two matching saved validation panels without fitting."""
        from .workflow_execution import compare_saved

        return compare_saved(self.workspace, run_id, against, request_id)

    def wait(self, *, job_id: str, timeout: int = 600) -> Receipt:
        """Wait without consuming any work or extending its deadline."""
        from .workflow_jobs import wait

        return wait(self.workspace, job_id, timeout)

    def cancel(self, *, job_id: str, request_id: str) -> Receipt:
        """Acknowledge queued cancellation or request a safe precommit stop."""
        from .workflow_jobs import change

        return change(self.workspace, request_id, "cancel", job_id)

    def retry(self, *, run_id: str, request_id: str) -> Receipt:
        """Authorize another attempt within the original frozen execution budget."""
        from .workflow_jobs import change

        return change(self.workspace, request_id, "retry", run_id)

    def worker(self, *, once: bool = False, broker: Broker | None = None) -> Receipt:
        """Run in an independent operator process. Once processes at most one request."""
        from .workflow_jobs import worker

        return worker(self.workspace, once=once, broker=broker)

    def verify(self, *, run_id: str) -> Receipt:
        """Reconcile persisted objects and presentation before exposing results."""
        from .workflow_execution import lookup

        return lookup(self.workspace, "verify", run_id=run_id)

    def inspect(self, *, run_id: str) -> Receipt:
        """Read the committed decision and verified report locations."""
        from .workflow_execution import lookup

        return lookup(self.workspace, "inspect", run_id=run_id)

    def report(self, *, run_id: str, request_id: str) -> Receipt:
        """Explicitly publish an authorized view from an existing analysis."""
        from .workflow_execution import lookup

        return lookup(self.workspace, "report", run_id=run_id, publish=request_id)


def _payload(**values: object) -> bytes:
    """Capture one finite response tree before exposing it to a caller."""
    return json.dumps(values, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _changes(old: Any, new: Any, path: str = "") -> list[dict[str, object]]:
    """Compare normalized values and classify the earliest affected computation."""
    if isinstance(old, dict) and isinstance(new, dict):
        rows = []
        for key in sorted(old.keys() | new.keys()):
            child = f"{path}.{key}" if path else key
            rows.extend(_changes(old.get(key), new.get(key), child))
        return rows
    if type(old) is type(new) and old == new:
        return []
    section = path.split(".")[0]
    impact = {"output": "presentation", "evaluation": "evaluation", "execution": "execution"}.get(
        section, "training"
    )
    return [{"path": path, "old": old, "new": new, "impact": impact}]


@dataclass(frozen=True)
class Workflow:
    """One private design with pinned inputs. Only explicit writes create files."""

    _session: Session
    _design: RunSpec
    _inputs: DraftPorts

    @classmethod
    def open(cls, *, workspace: str) -> Session:
        """Return a read-only workspace selection. No initialization."""
        return Session(Path(workspace).absolute())

    @classmethod
    def _bind(
        cls, design: RunSpec, workspace: str, root: Path, prior: DraftPorts | None = None
    ) -> Self:
        """Bind data to the design directory without looking up a source file."""
        spec = design.spec()
        if isinstance(spec.model, FitModel) and spec.model.task == "classification":
            from .workflow_expansion import expand

            expand(spec)
        ports = draft_ports(
            root, data=spec.data.source, data_limit=spec.execution.memory_mib * 1024 * 1024
        )
        if prior and ports.identity != prior.identity:
            raise ValueError("approved directory changed")
        return cls(cls.open(workspace=workspace), design, ports)

    @classmethod
    def load(cls, path: str, *, workspace: str) -> Self:
        """Select a local file and authorize only its directory for sibling data."""
        src = Path(path)
        reader = draft_ports(src.parent, config=src.name)
        raw = reader.read(src.name, "config")
        design = resolve(raw, kind="json" if src.suffix == ".json" else "yaml")
        return cls._bind(design, workspace, src.parent, reader)

    @classmethod
    def from_draft(cls, spec: dict[str, object], *, workspace: str) -> Self:
        """Copy and validate the complete Python mapping relative to this project."""
        return cls._bind(resolve(spec), workspace, Path.cwd())

    @classmethod
    def draft(cls, *, template: Literal["renewal"], workspace: str) -> Self:
        """Read a packaged synthetic example without generating data."""
        if template != "renewal":
            raise ValueError("choose the renewal example")
        source = files("ml_delivery").joinpath("renewal.json").read_bytes()
        return cls._bind(resolve(source, kind="json"), workspace, Path.cwd())

    def edit(self, *, field: str, value: int | float | str | bool) -> Self:
        """Replace one existing scalar, then revalidate the entire resulting design."""
        document = self._design.document()
        target = document
        *parents, key = field.split(".")
        for part in parents:
            if not isinstance(target, dict) or part not in target:
                raise ValueError("select an existing scalar field")
            target = target[part]
        if (
            not isinstance(target, dict)
            or key not in target
            or isinstance(target[key], (dict, list))
        ):
            raise ValueError("select an existing scalar field")
        target[key] = value
        return type(self)._bind(
            resolve(document), str(self._session.workspace), self._inputs.root, self._inputs
        )

    def export(self, path: str, *, request_id: str) -> Receipt:
        """Save portable, canonical JSON, also a YAML document, at an unused name."""
        dst = Path(path)
        writer = draft_ports(dst.parent, output=dst.name)
        saved = writer.create(dst.name, self._design.canonical, request_id)
        return Receipt(
            "export",
            self._design.config_id,
            "Review the saved design.",
            _payload(locator=saved.alias, digest=saved.content),
            request_id=request_id,
            evidence_status="verified",
        )

    def validate(self) -> Receipt:
        """Validate metadata only. No data or workspace access."""
        return replace(self.preview(), operation="validate")

    def preview(self, *, against: str | None = None) -> Receipt:
        """Summarize effective settings, provider status and optional approved differences."""
        spec = self._design
        doc = spec.document()
        changes = []
        if against is not None:
            prior = draft_ports(self._inputs.root, config=against)
            if prior.identity != self._inputs.identity:
                raise ValueError("approved directory changed")
            raw = prior.read(against, "config")
            previous = resolve(raw, kind="json" if against.endswith(".json") else "yaml")
            changes = _changes(previous.document(), doc)
        if spec.readiness in ("missing", "version_mismatch"):
            raise ProviderUnavailable("Install the declared provider version.")
        limitations: list[str] = [] if spec.readiness == "ready" else [spec.readiness]
        if doc["mode"] in ("score", "monitor") or (
            doc["mode"] == "compare" and doc["execution"].get("schedule") is not None
        ):
            limitations.append("INSPECTION_UNAVAILABLE")
        action = (
            "Review settings only. Data inspection is unavailable for this design."
            if "INSPECTION_UNAVAILABLE" in limitations
            else "Review settings before authorizing a data check."
        )
        return Receipt(
            "preview",
            spec.config_id,
            action,
            _payload(
                effective=doc,
                algorithm=spec.algorithm,
                parameters=dict(spec.parameters),
                provider=spec.readiness,
                budget=doc["execution"],
                outputs=doc["output"],
                issues=[],
                changes=changes,
                source_digest=spec.source_digest,
                provenance=[asdict(leaf) for leaf in spec.provenance],
            ),
            limitations=tuple(limitations),
            evidence_status="unavailable",
        )

    def check_data(self) -> Receipt:
        """Inspect authorized bytes only, without freezing inputs or learning a model."""
        from .intake import inspect_rows

        spec = self._design.spec()
        if spec.mode in ("score", "monitor"):
            raise InspectionUnavailable("Batch inspection requires pinned model evidence.")
        if spec.execution.schedule is not None and not isinstance(spec.model, FitModel):
            raise InspectionUnavailable("Only fit and evaluation workflows can be scheduled.")
        if self._design.readiness in ("missing", "version_mismatch"):
            raise ProviderUnavailable("Install the declared provider version.")
        source = self._inputs.read(spec.data.source, "data")
        if not isinstance(spec.model, FitModel) or spec.model.task != "classification":
            from .workflow_execution import _inspect

            design = self._design
            if spec.execution.schedule is not None:
                # Inspect the same fit task that registration would stage, without registering.
                document = design.document()
                del document["execution"]["schedule"]
                design = resolve(document)
            try:
                counts = _inspect(design, source).counts
            except (ValueError, ArithmeticError):
                counts = {}
            return Receipt(
                "check-data",
                self._design.config_id,
                "Review provisional counts."
                if counts
                else "Check the source against the declared schema and population.",
                _payload(split_counts=counts, source_digest=sha256(source).hexdigest()),
                data_valid=bool(counts),
                limitations=("COUNTS_ONLY",),
                evidence_status="verified" if counts else "invalid",
            )
        result = inspect_rows(source, spec)
        return Receipt(
            "check-data",
            self._design.config_id,
            "Review provisional splits."
            if result.data_valid
            else "Correct rejected inputs and repeat the check.",
            _payload(**result.details, source_digest=sha256(source).hexdigest()),
            data_valid=result.data_valid,
            limitations=result.limitations,
            evidence_status="verified" if result.data_valid else "invalid",
        )

    def schedule(self, *, request_id: str) -> Receipt:
        """Explicitly register a granted daily workflow in this private workspace."""
        from .workflow_schedule import register

        return register(self, request_id=request_id)

    def submit(self, *, request_id: str) -> Receipt:
        """Freeze and queue a request without implicitly launching a worker."""
        from .workflow_execution import start

        return start(self, request_id, "submit")

    def run(self, *, request_id: str) -> Receipt:
        """Run an approved local design once, replaying an identical request."""
        from .workflow_execution import start

        return start(self, request_id, "run")


@final
class BaseRun:
    """Closed execution order shared by the caller and the local worker."""

    def execute(
        self, workspace: Path, claim: RequestReceipt, *, guard: Callable[[], None] | None = None
    ) -> Receipt:
        """Reopen frozen data, commit analysis once, then publish a separate report."""
        from .workflow_execution import complete, publish_result, stop
        from .workflow_jobs import SearchStopped, supervise

        try:
            inventory = supervise(workspace, claim, guard=guard)
            if guard:
                guard()
            finished = complete(workspace, claim, inventory)
        except Exception as exc:
            stopped = stop(workspace, claim, exc.digest if isinstance(exc, SearchStopped) else None)
            if stopped is not None:
                return stopped
            raise
        if guard:
            guard()
        return publish_result(workspace, finished)
