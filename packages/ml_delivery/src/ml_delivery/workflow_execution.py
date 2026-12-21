"""Link approved renewal inputs to one durable analysis and a replaceable presentation."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from ml_adapters import control
from ml_adapters.workflow_ledger import ExecutionInventory, RequestReceipt, StaleClaim
from ml_contracts.base import ContractBase, Digest
from ml_contracts.workflow import FitModel, Pair, RequestBinding, SavedModel, WorkflowSpec
from pydantic import Field

from .model_io import _directory, bind_ports
from .workflow import BaseRun, ExecutionReceipt, Receipt, Workflow, _payload
from .workflow_restore import prepare_origin, workspace_key
from .workflow_spec import RunSpec, resolve

if TYPE_CHECKING:
    from ml_contracts.analysis import AnalysisRecord
    from ml_reporting.io import ModelIO


class FrozenInputs(ContractBase):
    """A snapshot binds the physical file and logical partition before acceptance."""

    config_bytes: Digest
    source: Digest
    watermark: Digest
    counts: dict[str, int]
    approval: Digest | None = Field(default=None, exclude_if=lambda x: x is None)


class Outputs(ContractBase):
    """A single trusted authority for all private evidence of this attempt."""

    binding: Digest
    run_id: str
    attempt_id: str
    model: Digest | None
    predictions: Digest
    analysis: Digest
    min_cell: int


@dataclass(frozen=True)
class Prepared:
    """Reopened, independently checked input and narrowly scoped storage."""

    spec: WorkflowSpec
    source: bytes
    snapshot: FrozenInputs
    io: ModelIO
    workspace: Path


def _key(workspace: Path) -> str:
    """Resolve only a specific, private workspace and the current user's directory."""
    with _directory(workspace) as fd:
        return workspace_key(workspace, fd)


def _prepare(workspace: Path) -> None:
    """Create missing directories without following a substituted parent."""
    if ".." in workspace.parts:
        raise ValueError("choose an absolute workspace without parent traversal")
    missing = []
    current = workspace
    while not current.exists():
        missing.append(current)
        current = current.parent
    for path in reversed(missing):
        with _directory(path.parent) as fd:
            try:
                os.mkdir(path.name, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
    with _directory(workspace) as fd:
        prepare_origin(workspace, fd)
        try:
            os.mkdir("workflow-data", mode=0o700, dir_fd=fd)
        except FileExistsError:
            pass


def _ports(workspace: Path, key: str, *, trusted: str | None = None, min_cell: int = 5) -> ModelIO:
    """Bind a fresh grant to this workspace and a known producer, if needed."""
    return bind_ports(
        workspace / "workflow-data",
        authorize=lambda: _key(workspace) == key,
        trusted_bundle=trusted,
        min_cell=min_cell,
    )


def _runtime(*, forecast: bool = False) -> str:
    """Refuse a changed local environment before using any staged estimator."""
    versions = {
        name: version(name)
        for name in (
            "ml-delivery",
            "ml-framework",
            "ml-contracts",
            "ml-reporting",
            "scikit-learn",
            "numpy",
            "pandas",
            "scipy",
        )
    }
    if forecast:
        versions["statsforecast"] = version("statsforecast")
    return sha256(
        _payload(python=platform.python_version(), packages=versions, recipe="renewal/1")
    ).hexdigest()


def _check(design: RunSpec) -> WorkflowSpec:
    """Reject unsupported operations before creating execution records."""
    spec = design.spec()
    if spec.execution.schedule is not None:
        raise ValueError("UNSUPPORTED_OPERATION")
    if isinstance(spec.model, SavedModel) and spec.mode in ("score", "monitor"):
        return spec
    if (
        isinstance(spec.model, FitModel)
        and spec.model.task in ("forecasting", "regression", "clustering")
        and design.readiness == "ready"
    ):
        return spec
    if isinstance(spec.model, Pair) and spec.mode == "compare" and spec.execution.schedule is None:
        return spec
    if not (
        design.readiness == "ready"
        and isinstance(spec.model, FitModel)
        and spec.model.task == "classification"
        and spec.tuning.mode in ("fixed", "grid")
        and spec.calibration.mode in ("none", "isotonic-clip-v1")
        and spec.explanation.method == "none"
        and spec.execution.schedule is None
        and spec.monitoring.mode == "none"
    ):
        raise ValueError("UNSUPPORTED_OPERATION")
    return spec


def _inspect(design: RunSpec, payload: bytes) -> FrozenInputs:
    """Bind the exact bytes inspected and require the complete reconciled roster."""
    from .intake import inspect_rows

    spec = _check(design)
    if isinstance(spec.model, SavedModel) or (
        isinstance(spec.model, FitModel) and spec.model.task != "classification"
    ):
        if isinstance(spec.model, SavedModel):
            from .workflow_monitor import inspect_window
            from .workflow_score import inspect_batch

            if spec.mode != "monitor":
                counts = inspect_batch(spec, payload)
            elif spec.model.task == "forecasting":
                from ml_contracts.workflow import Disabled

                from .workflow_forecast import inspect_batch as inspect_grid

                counts = inspect_grid(
                    spec.model_copy(update={"mode": "score", "monitoring": Disabled(mode="none")}),
                    payload,
                )
            else:
                counts = inspect_window(spec, payload)
        else:
            counts = _family(spec).inspect_design(spec, payload)
        return FrozenInputs(
            config_bytes=sha256(design.canonical).hexdigest(),
            source=sha256(payload).hexdigest(),
            watermark=sha256(
                _payload(config=design.config_id, source=sha256(payload).hexdigest(), counts=counts)
            ).hexdigest(),
            counts=counts,
        )
    if isinstance(spec.model, Pair):
        from .workflow_compare import inspect_supplied as supplied

        plan, _ = supplied(spec, payload)
        return FrozenInputs(
            config_bytes=sha256(design.canonical).hexdigest(),
            source=sha256(payload).hexdigest(),
            watermark=plan.digest(),
            counts=dict(train=0, validation=len(plan.population), audit=0, purged=0),
        )
    result = inspect_rows(payload, spec)
    if not result.data_valid or not result.watermark:
        raise ValueError("DATA_INVALID")
    return FrozenInputs.model_validate(
        dict(
            config_bytes=sha256(design.canonical).hexdigest(),
            source=sha256(payload).hexdigest(),
            watermark=result.watermark,
            counts=result.details["split_counts"],
        )
    )


def _binding(
    key: str,
    design: RunSpec,
    snapshot: FrozenInputs,
    request_id: str,
    operation: Literal["run", "submit", "compare"],
) -> RequestBinding:
    """Commit all inputs affecting either the fit or intended disclosure."""
    spec = _check(design)
    return RequestBinding(
        workspace=key,
        request_id=request_id,
        operation=operation,
        config=design.config_id,
        source=snapshot.source,
        snapshot=sha256(snapshot.model_dump_json().encode()).hexdigest(),
        cutoff=spec.data.cutoff,
        runtime=_runtime(
            forecast=spec.model.task == "forecasting" and not isinstance(spec.model, Pair)
        ),
        provider=spec.model.digest(),
        execution=spec.execution.digest(),
        output_scope=spec.output.digest(),
    )


def start(
    workflow: Workflow,
    request_id: str,
    operation: Literal["run", "submit"],
    *,
    approval: str | None = None,
) -> Receipt:
    """Inspect before writing. Frozen objects have no authority until ledger acceptance."""
    path = workflow._session.workspace
    design = workflow._design
    spec = _check(design)
    if isinstance(spec.model, SavedModel):
        _, producer, _ = _pinned(path, spec.model.artifact_run)
        if producer.model.task != spec.model.task:
            raise ValueError("incompatible model task")
    source = workflow._inputs.read(spec.data.source, "data")
    snapshot = _inspect(design, source)
    if approval is not None:
        if operation != "submit":
            raise ValueError("unexpected approval reference")
        snapshot = FrozenInputs.model_validate(snapshot.model_copy(update={"approval": approval}))
    return _accept(path, design, source, snapshot, request_id, operation)


def _stage_inputs(
    path: Path,
    design: RunSpec,
    source: bytes,
    snapshot: FrozenInputs,
    request_id: str,
    operation: Literal["run", "submit", "compare"],
) -> RequestBinding:
    """Bind the exact frozen input under the same claim path for every operation."""
    _binding("pending", design, snapshot, request_id, operation)
    _prepare(path)
    key = _key(path)
    binding = _binding(key, design, snapshot, request_id, operation)
    io = _ports(path, key)
    for name, content, wanted in (
        ("source.csv", source, binding.source),
        ("config.json", design.canonical, snapshot.config_bytes),
        ("inventory.json", snapshot.model_dump_json().encode(), binding.snapshot),
    ):
        if io.write(name, content) != wanted or io.read(name, wanted) != content:
            raise ValueError("incomplete input snapshot")
    return binding


def stage_submission(path: Path, design: RunSpec, source: bytes, request_id: str) -> RequestBinding:
    """Stage verified inputs for atomic occurrence acceptance without claiming work."""
    return _stage_inputs(path, design, source, _inspect(design, source), request_id, "submit")


def _accept(
    path: Path,
    design: RunSpec,
    source: bytes,
    snapshot: FrozenInputs,
    request_id: str,
    operation: Literal["run", "submit", "compare"],
) -> Receipt:
    """Bind the exact frozen input under the same claim path for every operation."""
    spec = _check(design)
    binding = _stage_inputs(path, design, source, snapshot, request_id, operation)
    key = binding.workspace
    if operation == "submit":
        queued = control.bind_request(path, binding, authorize=lambda b: b.workspace == key)
        if spec.mode == "monitor":
            queued = control.request_status(
                path, key, job_id=queued.job_id, authorize=lambda b: b == binding
            )
        if queued.state == "analysis_committed":
            from dataclasses import replace

            return replace(publish_result(path, queued), operation="submit")
        return progress(queued, "submit", path)
    with control.model_job_lock(path):
        owner = "o-" + uuid4().hex
        current = control.bind_request(
            path,
            binding,
            authorize=lambda b: b.workspace == key,
            owner=owner,
            lease_until=datetime.now(UTC) + timedelta(seconds=spec.execution.max_seconds),
        )
        if current.owner != owner:
            if spec.mode == "monitor":
                latest = control.request_status(
                    path, key, job_id=current.job_id, authorize=lambda b: b == binding
                )
                if latest.state == "analysis_committed":
                    return publish_result(path, latest)
            return lookup(path, "run", request_id=request_id)
        return BaseRun().execute(path, current)


def frozen(workspace: Path, claim: RequestReceipt) -> Prepared:
    """Recheck persisted input identity and policy. Never reread the mutable project."""
    if current(workspace, job_id=claim.job_id) != claim:
        raise StaleClaim("claim changed")
    binding = claim.binding
    if binding.operation not in ("run", "submit", "compare") or claim.state != "running":
        raise ValueError("not a renewal claim")
    io = _ports(workspace, binding.workspace)
    saved = FrozenInputs.model_validate_json(io.read("inventory.json", binding.snapshot))
    source = io.read("source.csv", binding.source)
    design = resolve(io.read("config.json", saved.config_bytes), kind="json")
    if (
        _binding(_key(workspace), design, saved, binding.request_id, binding.operation) != binding
        or (
            _paired_snapshot(design, source)
            if binding.operation == "compare"
            else _inspect(design, source).model_copy(update={"approval": saved.approval})
        )
        != saved
    ):
        raise ValueError("changed workflow inputs")
    return Prepared(design.spec(), source, saved, io, workspace)


def analyze(data: Prepared, claim: RequestReceipt) -> ExecutionInventory:
    """Persist both methods, reload, score, reopen paired predictions, then decide once."""
    if not claim.run_id or not claim.attempt_id:
        raise ValueError("claim required")
    io = data.io
    b = claim.binding
    began = monotonic()
    model: str | None = None
    if b.operation == "compare":
        from .workflow_compare import rankings

        predictions = io.write("predictions.json", data.source)
        panel = io.read("predictions.json", predictions)
        record = rankings(claim.run_id, data.spec, panel, b.runtime)
    elif isinstance(data.spec.model, FitModel) and data.spec.model.task != "classification":
        tasks = _family(data.spec)

        fitted, scores, record = tasks.execute(
            data.spec,
            data.source,
            run_id=claim.run_id,
            config_id=b.config,
            runtime_digest=b.runtime,
        )
        if fitted is None:
            raise ValueError("missing fitted artifact")
        model = io.write("bundle.bin", fitted)
        if io.read("bundle.bin", model) != fitted:
            raise ValueError("changed fitted model")
        predictions = io.write("predictions.json", scores)
        tasks.verify_panel(
            data.spec, data.source, io.read("predictions.json", predictions), data.snapshot.counts
        )
    elif isinstance(data.spec.model, Pair):
        from .workflow_compare import PANELS as PAIRS
        from .workflow_compare import analysis as compare_analysis
        from .workflow_compare import inspect_supplied as supplied

        _, rows = supplied(data.spec, data.source)
        predictions = io.write("predictions.json", PAIRS.dump_json(rows))
        panel = io.read("predictions.json", predictions)
        record = compare_analysis(claim.run_id, data.spec, data.source, panel, b.runtime)
    else:
        from ml_framework.promotion_evidence import assemble_analysis

        if isinstance(data.spec.model, SavedModel):
            from .workflow_score import score

            prior, old, model = _pinned(data.workspace, data.spec.model.artifact_run)
            if data.spec.mode == "monitor":
                scores = _observe(data.workspace, data.spec, data.source, old, model)
            else:
                scores = score(
                    data.spec,
                    data.source,
                    fit_spec=old,
                    bundle=prior.read("bundle.bin", model),
                    model_digest=model,
                )
        else:
            from .workflow_model import fit_bundle, predict_panel

            model = io.write("bundle.bin", fit_bundle(data.spec, data.source))
            scores = predict_panel(data.spec, data.source, io.read("bundle.bin", model))
        predictions = io.write("predictions.json", scores)
        panel = io.read("predictions.json", predictions)
        io.check_panel(panel, data.snapshot.counts)
        record = assemble_analysis(
            run_id=claim.run_id,
            spec=data.spec,
            config_id=b.config,
            source_digest=b.source,
            runtime_digest=b.runtime,
            model_digest=model,
            panel=panel,
            elapsed_seconds=monotonic() - began,
        )
    analysis = io.write("analysis.json", record.canonical())
    if io.verified(analysis, run_id=claim.run_id) != record:
        raise ValueError("analysis readback failed")
    inventory = Outputs(
        binding=b.digest(),
        run_id=claim.run_id,
        attempt_id=claim.attempt_id,
        model=model,
        min_cell=data.spec.output.min_cell,
        predictions=predictions,
        analysis=analysis,
    )
    raw = inventory.model_dump_json().encode()
    digest = io.write("inventory.json", raw)
    if io.read("inventory.json", digest) != raw:
        raise ValueError("inventory changed")
    return ExecutionInventory(
        binding=b.digest(), run_id=claim.run_id, attempt_id=claim.attempt_id, digest_sha256=digest
    )


def complete(path: Path, claim: RequestReceipt, inventory: ExecutionInventory) -> RequestReceipt:
    """Make only a verified inventory definitive under the durable claim fence."""
    if _key(path) != claim.binding.workspace:
        raise ValueError("workspace changed")
    return control.finish_request(
        path, claim, authorize=lambda b: b == claim.binding, inventory=inventory
    )


def stop(path: Path, claim: RequestReceipt, failure_digest: str | None = None) -> Receipt | None:
    """Record failure without superseding a concurrent or ambiguously committed outcome."""
    if _key(path) != claim.binding.workspace:
        raise ValueError("workspace changed")
    try:
        control.finish_request(
            path,
            claim,
            authorize=lambda b: b == claim.binding,
            failure="EXECUTION_FAILED",
            failure_digest=failure_digest,
        )
    except StaleClaim:
        from ml_adapters.workflow_ledger import reconcile

        row = current(path, job_id=claim.job_id)
        if row.attempt_id == claim.attempt_id and row.state in ("cancelling", "running"):
            finished = reconcile(path, row, authorize=lambda b: b == claim.binding)
            if finished.state == "cancelled":
                return progress(finished, "run", path)
    return None


def current(
    path: Path,
    *,
    request_id: str | None = None,
    job_id: str | None = None,
    run_id: str | None = None,
) -> RequestReceipt:
    """Read one full identity, checking the workspace authority again."""
    key = _key(path)
    return control.request_status(
        path,
        key,
        request_id=request_id,
        job_id=job_id,
        run_id=run_id,
        authorize=lambda b: b.workspace == key,
    )


def progress(row: RequestReceipt, op: str, path: Path, *, output_failed: bool = False) -> Receipt:
    """Return no decision or filenames until the output is complete and verified."""
    state = "output_failed" if output_failed else row.state
    return ExecutionReceipt(
        op,
        row.binding.config,
        "Inspect the saved analysis and request a report."
        if output_failed
        else "Check job status before taking further action.",
        _payload(
            accepted=True,
            created_at=row.created_at.isoformat(),
            checkpoint=row.state,
            progress=90 if output_failed else 0,
            error=row.error,
        ),
        request_id=row.binding.request_id,
        state=state,
        job_id=row.job_id,
        run_id=row.run_id,
        attempt_id=row.attempt_id,
        evidence_status="incomplete"
        if output_failed
        else "pending"
        if state in ("queued", "running")
        else "unavailable",
        _workspace=path,
    )


def _inventory(path: Path, row: RequestReceipt) -> tuple[ModelIO, Outputs]:
    """Use only the pointer approved by the control transaction."""
    inv = row.inventory
    if (
        row.state != "analysis_committed"
        or not inv
        or inv.binding != row.binding.digest()
        or (inv.run_id, inv.attempt_id) != (row.run_id, row.attempt_id)
    ):
        raise ValueError("no committed analysis")
    io = _ports(path, row.binding.workspace)
    out = Outputs.model_validate_json(io.read("inventory.json", inv.digest_sha256))
    if (out.binding, out.run_id, out.attempt_id) != (inv.binding, inv.run_id, inv.attempt_id):
        raise ValueError("wrong execution inventory")
    return _ports(path, row.binding.workspace, min_cell=out.min_cell), out


def _verify_inputs(path: Path, row: RequestReceipt, out: Outputs) -> None:
    """Reconcile full private evidence without deserializing the stored estimator."""
    b = row.binding
    io = _ports(path, b.workspace, trusted=out.model)
    saved = FrozenInputs.model_validate_json(io.read("inventory.json", b.snapshot))
    source = io.read("source.csv", b.source)
    config = io.read("config.json", saved.config_bytes)
    panel = io.read("predictions.json", out.predictions)
    if b.operation == "compare":
        if panel != source or _paired_snapshot(resolve(config, kind="json"), source) != saved:
            raise ValueError("inconsistent saved pair")
    elif (
        isinstance((selected := WorkflowSpec.model_validate_json(config)).model, FitModel)
        and selected.model.task != "classification"
    ):
        tasks = _family(selected)

        if not out.model:
            raise ValueError("missing model")
        io.read("bundle.bin", out.model)
        tasks.verify_panel(selected, source, panel, saved.counts)
    elif out.model is None:
        from .workflow_compare import PANELS as PAIRS
        from .workflow_compare import inspect_supplied as supplied

        plan, rows = supplied(WorkflowSpec.model_validate_json(config), source)
        if plan.digest() != saved.watermark or PAIRS.dump_json(rows) != panel:
            raise ValueError("inconsistent panel")
    else:
        if selected.mode == "monitor":
            if not isinstance(selected.model, SavedModel):
                raise ValueError("missing reference")
            _, fit, model = _pinned(path, selected.model.artifact_run)
            if out.model != model or panel != _observe(path, selected, source, fit, model):
                raise ValueError("changed window")
            return
        io.read("bundle.bin", out.model)
        io.check_panel(panel, saved.counts)
        spec = WorkflowSpec.model_validate_json(config)
        if isinstance(spec.model, SavedModel):
            from ml_contracts.scoring import read_batch

            batch = read_batch(panel)
            if (batch.model_digest, batch.artifact_run, batch.source_digest, batch.config_id) != (
                out.model,
                spec.model.artifact_run,
                b.source,
                b.config,
            ):
                raise ValueError("score provenance mismatch")


def lookup(
    path: Path,
    op: str,
    *,
    request_id: str | None = None,
    job_id: str | None = None,
    run_id: str | None = None,
    publish: str | None = None,
) -> Receipt:
    """Keep presentation failure distinct from a damaged or missing analysis."""
    pointer = None
    if op == "status" and request_id is not None and job_id is None and run_id is None:
        pointer = _ports(path, _key(path)).report_lookup(request_id)
    try:
        row = current(path, request_id=request_id, job_id=job_id, run_id=run_id)
    except LookupError:
        if not pointer:
            raise
        row = current(path, run_id=pointer[0])
    else:
        if pointer is not None:
            raise ValueError("ambiguous request ID, choose a run or job")

    if row.state != "analysis_committed":
        if op not in ("status", "run", "wait", "worker"):
            raise ValueError("analysis not committed")
        return progress(row, op, path)
    io, out = _inventory(path, row)
    if op == "verify":
        _verify_inputs(path, row, out)
    record = io.verified(out.analysis, run_id=out.run_id)
    if (
        record.reproduction.config != row.binding.config
        or record.reproduction.input != row.binding.source
    ):
        raise ValueError("inconsistent analysis identity")
    shifts: dict[str, object] = {}
    delivery_pending = record.mode == "monitor"
    try:
        if record.mode == "monitor":
            from ml_framework.monitoring import Signals

            from .workflow_monitor import commit_window

            raw = io.read("predictions.json", out.predictions)
            window = Signals.model_validate_json(raw)
            if (window.model_digest, window.source_digest, window.config_id) != (
                out.model,
                row.binding.source,
                row.binding.config,
            ):
                raise ValueError("changed monitor identity")
            from ml_adapters.monitor_ledger import verified_window

            if op == "run" and publish is not None:
                commit_window(path / "workflow-data", raw)
            verified_window(path / "workflow-data", window)
            delivery_pending = False
            if window.units >= max(out.min_cell, window.plan.min_units):
                shifts["shifts"] = {"input": window.input_shift, "score": window.score_shift}
        if publish is not None:
            io.publish(out.analysis, run_id=out.run_id, request_id=publish)
        presentation = io.verify(out.analysis, run_id=out.run_id)
        if pointer and pointer[1] != presentation.report_id:
            raise ValueError("presentation linkage changed")
        if presentation.analysis_id != record.analysis_id or presentation.run_id != out.run_id:
            raise ValueError("wrong presentation identity")
    except (ValueError, OSError, LookupError):
        if op not in ("status", "run", "worker", "wait"):
            raise ValueError("verified presentation unavailable") from None
        failed = progress(row, op, path, output_failed=True)
        if delivery_pending:
            from dataclasses import replace

            return replace(
                failed,
                next_action="Check alerts and replay the original monitoring request.",
            )
        return failed
    projection = io.projection(out.analysis, run_id=out.run_id)
    counts = {k: projection["data"][k] for k in ("train", "validation", "audit", "purged")}
    if projection["data"].get("excluded"):
        counts["excluded"] = projection["data"]["excluded"]
    if "calibration" in projection["data"]:
        counts["calibration"] = projection["data"]["calibration"]
    if record.mode in ("score", "monitor"):
        counts["score"] = projection["data"]["score"]
    return ExecutionReceipt(
        op,
        row.binding.config,
        projection["decision"]["action"],
        _payload(
            split_counts=counts,
            mode=record.mode,
            metrics=projection["metrics"],
            **shifts,
            locators=["workflow-data/" + loc for loc in presentation.locators],
            manifest_digest=presentation.manifest_digest,
            snapshot=row.binding.snapshot,
            checkpoint="published",
            progress=100,
            created_at=row.created_at.isoformat(),
            checks=["analysis", "presentation"]
            + (
                [
                    "private inputs",
                    *(["model"] if out.model and record.mode != "monitor" else []),
                    "predictions",
                ]
                if op == "verify"
                else []
            ),
        ),
        state="succeeded",
        request_id=publish if op == "report" else request_id or row.binding.request_id,
        job_id=row.job_id,
        run_id=row.run_id,
        attempt_id=row.attempt_id,
        analysis_id=record.analysis_id,
        report_id=presentation.report_id,
        artifact_id=out.model,
        evidence_status="verified",
        decision=projection["decision"],
        _workspace=path,
    )


def publish_result(path: Path, row: RequestReceipt) -> Receipt:
    """After execution commit, allow only the presentation to fail independently."""
    if not row.run_id:
        raise ValueError("missing run")
    return lookup(path, "run", run_id=row.run_id, publish=row.run_id)


def display_report(receipt: ExecutionReceipt) -> str:
    """Verify the detached presentation with the authoritative analysis identity."""
    root = receipt._workspace
    row = current(root, run_id=receipt.require_run_id())
    io, out = _inventory(root, row)
    return io.markdown(out.analysis, run_id=out.run_id)


def _paired_snapshot(design: RunSpec, payload: bytes) -> FrozenInputs:
    """Use both pinned model references and the shared population for request identity."""
    from .workflow_compare import SavedPair

    pair = SavedPair.model_validate_json(payload)
    return FrozenInputs(
        config_bytes=sha256(design.canonical).hexdigest(),
        source=sha256(payload).hexdigest(),
        watermark=pair.digest(),
        counts=pair.counts,
    )


def compare_saved(path: Path, run_id: str, against: str, request_id: str) -> Receipt:
    """Accept only comparable fixed-model runs. Use their original authorized panels."""
    from dataclasses import replace

    from .workflow_compare import SavedPair

    if run_id == against:
        raise ValueError("choose distinct runs")
    sources = []
    for handle in (run_id, against):
        row = current(path, run_id=handle)
        io, out = _inventory(path, row)
        b = row.binding
        if not out.model:
            raise ValueError("expected a fitted model")
        io.verified(out.analysis, run_id=handle)
        snapshot = FrozenInputs.model_validate_json(io.read("inventory.json", b.snapshot))
        design = resolve(io.read("config.json", snapshot.config_bytes), kind="json")
        spec = design.spec()
        if not (
            isinstance(spec.model, FitModel)
            and spec.model.task == "classification"
            and spec.tuning.mode == "fixed"
            and spec.calibration.mode == "none"
            and spec.digest() == b.config
            and snapshot.source == b.source
        ):
            raise ValueError("incompatible saved model")
        panel = io.read("predictions.json", out.predictions)
        io.check_panel(panel, snapshot.counts)
        sources.append((design, snapshot, out.model, panel))
    (left, x, candidate, a), (right, y, reference, batch) = sources
    if (
        x.source != y.source
        or x.counts != y.counts
        or candidate == reference
        or left.spec().model_dump(exclude={"model"}) != right.spec().model_dump(exclude={"model"})
    ):
        raise ValueError("saved runs do not share an evaluation design")
    pair = SavedPair(
        run=run_id,
        against=against,
        candidate=candidate,
        reference=reference,
        left=a.decode(),
        right=batch.decode(),
        original=x.source,
        counts=x.counts,
    )
    raw = pair.model_dump_json().encode()
    return replace(
        _accept(path, left, raw, _paired_snapshot(left, raw), request_id, "compare"),
        operation="compare",
    )


def _pinned(path: Path, run_id: str) -> tuple[ModelIO, WorkflowSpec, str]:
    """Grant reload only to a matching fit committed in this operator workspace."""
    row = current(path, run_id=run_id)
    io, out = _inventory(path, row)
    b = row.binding
    if not out.model:
        raise ValueError("incompatible producer")
    saved = FrozenInputs.model_validate_json(io.read("inventory.json", b.snapshot))
    spec = WorkflowSpec.model_validate_json(io.read("config.json", saved.config_bytes))
    record = io.verified(out.analysis, run_id=run_id)
    io.verify(out.analysis, run_id=run_id)
    if not (
        isinstance(spec.model, FitModel)
        and b.runtime == _runtime(forecast=spec.model.task == "forecasting")
        and spec.digest() == b.config == record.reproduction.config
        and record.mode == "fit_and_evaluate"
        and record.reproduction.model == out.model
        and record.reproduction.input == b.source
    ):
        raise ValueError("untrusted model binding")
    return _ports(path, b.workspace, trusted=out.model), spec, out.model


class TaskPlan(Protocol):
    """The fitted families share this closed read, compute and verify interface."""

    def inspect_design(self, spec: WorkflowSpec, source: bytes) -> dict[str, int]:
        """Return counts from a supported typed design and immutable input."""
        ...

    def execute(
        self, spec: WorkflowSpec, source: bytes, *, run_id: str, config_id: str, runtime_digest: str
    ) -> tuple[bytes | None, bytes, AnalysisRecord]:
        """Return only a fitted artifact, private paired panel and analysis."""
        ...

    def verify_panel(
        self, spec: WorkflowSpec, source: bytes, panel: bytes, counts: dict[str, int]
    ) -> None:
        """Reconcile the saved keys and counts without refitting."""
        ...


def _family(spec: WorkflowSpec) -> TaskPlan:
    """Resolve approved built-ins without exposing arbitrary entry points."""
    if spec.model.task == "forecasting":
        from . import workflow_forecast

        return workflow_forecast
    if spec.model.task in ("regression", "clustering"):
        from . import workflow_tabular

        return workflow_tabular
    raise ValueError("unsupported fitted family")


def _observe(path: Path, spec: WorkflowSpec, source: bytes, fit: WorkflowSpec, model: str) -> bytes:
    """Check both committed ancestors without reopening executable model content."""
    from ml_contracts.workflow import Monitor

    from .workflow_monitor import monitor

    plan = spec.monitoring
    if not isinstance(plan, Monitor):
        raise ValueError("missing window")
    reference = current(path, run_id=plan.reference_run)
    batch = current(path, run_id=plan.score_run)
    prior, fitted = _inventory(path, reference)
    saved, scored = _inventory(path, batch)
    binding = batch.binding
    frozen_batch = FrozenInputs.model_validate_json(saved.read("inventory.json", binding.snapshot))
    config = WorkflowSpec.model_validate_json(saved.read("config.json", frozen_batch.config_bytes))
    analysis = saved.verified(scored.analysis, run_id=plan.score_run)
    if not (
        binding.runtime == _runtime(forecast=spec.model.task == "forecasting")
        and binding.source == sha256(source).hexdigest()
        and binding.config == config.digest() == analysis.reproduction.config
        and analysis.mode == "score"
        and analysis.reproduction.input == binding.source
        and fitted.model == scored.model == model == analysis.reproduction.model
    ):
        raise ValueError("changed window ancestry")
    if spec.model.task == "forecasting":
        from .workflow_forecast_monitor import observe

        return observe(
            spec,
            source,
            prior.read("predictions.json", fitted.predictions),
            config,
            saved.read("predictions.json", scored.predictions),
            model,
        )
    return monitor(
        spec,
        source,
        fit_spec=fit,
        fit_source=prior.read("source.csv", reference.binding.source),
        fit_panel=prior.read("predictions.json", fitted.predictions),
        score_spec=config,
        score_panel=saved.read("predictions.json", scored.predictions),
        model_digest=model,
    )
