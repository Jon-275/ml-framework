"""One approved presentation in both formats, without model or label reads."""

import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_contracts.analysis import AnalysisRecord

FIXTURES = Path(__file__).parent / "fixtures/workflow"


def sample(name: str) -> AnalysisRecord:
    """Private synthetic record with original unrounded comparisons."""
    return AnalysisRecord.model_validate_json((FIXTURES / f"{name}-analysis.json").read_bytes())


@pytest.mark.parametrize("name", ["expenses", "renewal"])
def test_modelreport(tmp_path: Path, name: str) -> None:
    """Reconcile every number and blocker between fresh display, JSON and saved Markdown."""
    from ml_delivery.model_io import bind_ports
    from ml_reporting import ModelReport

    io = bind_ports(tmp_path, authorize=lambda: True, min_cell=5)
    record = sample(name)
    raw = record.canonical()
    digest = io.write("analysis.json", raw)
    run = record.run_id
    read = io.read

    def refuse_private(name: str, digest: str) -> bytes:
        assert name == "analysis.json"
        return read(name, digest)

    with patch.object(io, "read", refuse_private):
        with pytest.raises(ValueError, match="INTEGRITY_ERROR"):
            io.publish(digest, run_id="other", request_id="wrong")
        receipt = io.publish(digest, run_id=run, request_id="first")
        assert receipt == io.publish(digest, run_id=run, request_id="second")
        assert io.verify(digest, run_id=run) == receipt
        doc = ModelReport().render(io.verified(digest, run_id=run))
        j, m = [tmp_path / name for name in receipt.locators]
        assert j.read_bytes() == doc.json and m.read_bytes() == doc.markdown
        projection = io.projection(digest, run_id=run)
        assert projection == json.loads(raw)
        assert json.loads(doc.json) == dict(
            report_id=receipt.report_id, output_status="verified", analysis=projection
        )
        text = io.markdown(digest, run_id=run)
        assert text == m.read_text()
        for key in ["summary", "limitations", "owner", "action", "criteria"]:
            assert projection["decision"][key] in text
        assert all(reason in text for reason in record.decision.blockers)
        metric = record.metrics[0]
        for value in (
            metric.scope,
            metric.unit,
            metric.candidate,
            metric.baseline,
            metric.gain,
            metric.uncertainty.lower,
            metric.support.units,
            metric.uncertainty.usable,
            metric.uncertainty.omitted,
            record.analysis_id,
            run,
        ):
            assert str(value) in text
        assert all(f"C{i:02}" in text for i in range(1, 13))
        (m.parent / "manifest.json").unlink()
        with pytest.raises(ValueError):
            io.markdown(digest, run_id=run)
        assert io.verified(digest, run_id=run) == record


def test_group_privacy(tmp_path: Path) -> None:
    """Deny subtraction via a total, another method, private scope or free text."""
    from ml_delivery.model_io import bind_ports

    io = bind_ports(tmp_path, authorize=lambda: True, min_cell=5)
    data = sample("expenses").model_dump(mode="json")
    data["data"].update(source=20, validation=20, design="PRIVATE groups")
    data["decision"]["summary"] = "PRIVATE groups include 2 and 18"
    data["diagnostics"] = ["PRIVATE 90 percent"]
    metric = data["metrics"][0]
    data["metrics"] = [
        {**metric, "scope": f"PRIVATE {n}", "support": dict(metric["support"], rows=n, units=n)}
        for n in (2, 18)
    ]
    record = AnalysisRecord.model_validate_json(json.dumps(data))
    pin = io.write("analysis.json", record.canonical())
    run = record.run_id
    receipt = io.publish(pin, run_id=run, request_id="first")
    for locator in receipt.locators:
        payload = (tmp_path / locator).read_text()
        assert "PRIVATE" not in payload and "withheld" in payload
    view = io.projection(pin, run_id=run)
    assert view["decision"]["verdict"] == "blocked"
    assert all(
        m["status"] == "suppressed" and m["support"]["rows"] is None for m in view["metrics"]
    )
    assert io.verified(pin, run_id=run) == record
    assert io.publish(pin, run_id=run, request_id="retry") == receipt


def test_hostile_text() -> None:
    """Treat markup as inert text, refuse hidden controls, preserve the authorized projection."""
    from ml_reporting import ModelReport

    raw = sample("renewal").model_dump(mode="json")
    raw["decision"]["question"] = "=1+2 ![link](https://invalid) <script> | **bold**"
    report = ModelReport()
    doc = report.render(AnalysisRecord.model_validate_json(json.dumps(raw)))
    assert json.loads(doc.json)["analysis"] == raw
    for fragment in [b"<script>", b"![link]", b"https://", b"=1+2", b"**bold**"]:
        assert fragment not in doc.markdown
    raw["decision"]["question"] = "title\u202ePRIVATE"
    with pytest.raises(ValueError, match="display"):
        report.render(AnalysisRecord.model_validate_json(json.dumps(raw)))


def test_denied_projection(tmp_path: Path) -> None:
    """A wrong pin, changed bytes or revoked grant cannot regenerate a presentation."""
    from ml_reporting.io import ReportPorts
    from ml_reporting.receipts import PresentationLedger

    live = True
    record = sample("renewal")
    raw = record.canonical()
    pin = sha256(raw).hexdigest()
    ledger = PresentationLedger(tmp_path, lambda: live)
    ports = ReportPorts(lambda _: raw, ledger)
    with pytest.raises(ValueError):
        ports.publish("a" * 64, run_id=record.run_id, request_id="wrong")
    raw = raw.replace(b'"analysis.v1"', b'"analysis.v0"')
    with pytest.raises(ValueError):
        ports.publish(pin, run_id=record.run_id, request_id="wrong")
    assert not list(tmp_path.iterdir())
    raw = record.canonical()
    live = False
    with pytest.raises(PermissionError):
        ports.publish(pin, run_id=record.run_id, request_id="wrong")
    assert not list(tmp_path.iterdir())


def test_shared_policy(tmp_path: Path) -> None:
    """Prevent regenerating a previously withheld breakdown with a weaker disclosure floor."""
    from ml_delivery.model_io import bind_ports

    data = sample("expenses").model_dump(mode="json")
    data["metrics"][0]["support"]["units"] = 4
    data["decision"]["blockers"] = ["Support falls below the disclosure minimum."]
    record = AnalysisRecord.model_validate_json(json.dumps(data))
    io = bind_ports(tmp_path, authorize=lambda: True, min_cell=5)
    digest = io.write("analysis.json", record.canonical())
    io.publish(digest, run_id=record.run_id, request_id="original")
    assert "Support falls below the disclosure minimum." in io.markdown(
        digest, run_id=record.run_id
    )
    other = bind_ports(tmp_path, authorize=lambda: True, min_cell=2)
    with pytest.raises(ValueError):
        other.publish(digest, run_id=record.run_id, request_id="changed")


def test_display_requires_intact_completion(tmp_path: Path) -> None:
    """Do not show an earlier successful projection after losing its seal."""
    from ml_delivery.model_io import bind_ports

    record = sample("renewal")
    io = bind_ports(tmp_path, authorize=lambda: True)
    digest = io.write("analysis.json", record.canonical())
    io.publish(digest, run_id=record.run_id, request_id="report")
    (seal,) = tmp_path.rglob("*.complete")
    seal.unlink()
    with pytest.raises(ValueError):
        io.projection(digest, run_id=record.run_id)
