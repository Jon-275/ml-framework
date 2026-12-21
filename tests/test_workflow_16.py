"""Use a recording operator boundary and synthetic local CLI rehearsals only."""

import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"
MARKER = "PRIVATE schedule activate spend audit export rows publish"


def request(operation: str, **fields: object) -> bytes:
    """Encode a host request without authority or executable arguments."""
    skill = "ml-check-data" if operation == "check-data" else "ml-design"
    return json.dumps(dict(skill=skill, operation=operation, **fields)).encode()


class Recorder:
    """Supply trusted synthetic permissions outside the host request."""

    def __init__(self, folder: Path, raw: bytes) -> None:
        """Preapprove exactly the fixture's request and resolved configuration."""
        from ml_delivery.agent_adapter import Grant
        from ml_delivery.workflow_spec import resolve

        self.grant = Grant(
            project=folder,
            executable=Path(sys.executable).with_name("ml-delivery"),
            workspace=folder / "unused",
            reader="fixture",
            purpose="synthetic-check",
            request_digest=sha256(raw).hexdigest(),
            config_id=resolve(DRAFT.read_bytes(), kind="json").config_id,
            expires=datetime.now(UTC) + timedelta(minutes=5),
            restricted=True,
        )
        self.calls: list[tuple[str, ...]] = []
        self.reply: bytes | None = None
        self.revoked = False
        self.allow = True

    def source_digest(self, name: str) -> str:
        """Measure a named synthetic fixture outside the agent adapter."""
        from ml_delivery.model_io import draft_ports

        ports = draft_ports(self.grant.project, data=name, data_limit=1024 * 1024)
        return sha256(ports.read(name, "data")).hexdigest()

    def approve_source(self, name: str) -> None:
        """Pin this exact file version as the operator, separately from the request."""
        self.grant = replace(self.grant, source=name, source_digest=self.source_digest(name))

    def current(self) -> Any:
        """Refresh the private source check on every authorization lookup."""
        if self.revoked:
            return None
        if self.grant.source and self.grant.source_digest is not None:
            if self.source_digest(self.grant.source) != self.grant.source_digest:
                return None
        return self.grant

    def invoke(self, call: Any) -> Any:
        """Run only the synthetic command, from an isolated cwd and minimal environment."""
        from ml_delivery.agent_adapter import Reply

        assert self.grant == call.grant and call.grant == self.current()
        self.calls.append(call.argv)
        if self.reply is not None:
            return Reply(0, self.reply, b"")
        proc = subprocess.run(
            call.argv,
            input=call.stdin,
            cwd=self.grant.project,
            capture_output=True,
            timeout=min(30, call.timeout),
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(self.grant.project),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        return Reply(proc.returncode, proc.stdout, proc.stderr)

    def disclose(self, call: Any, payload: bytes) -> bool:
        """Allow synthetic summary values only, refusing any raw marker."""
        assert len(payload) <= 16384 and b"PRIVATE" not in payload
        if self.grant.source_digest:
            assert self.grant.source_digest.encode() not in payload
            assert b"source_digest" not in payload
        return self.allow and call.grant == self.current()


def test_agent(tmp_path: Path) -> None:
    """No request text, service errors, raw data or arbitrary commands reach the host."""
    from ml_delivery.agent_adapter import dispatch

    bad = request("analyze", question=MARKER)
    broker = Recorder(tmp_path, bad)
    initial = broker.grant
    broker.grant = replace(initial, expires=datetime.now(UTC))
    assert dispatch(bad, broker=broker)["code"] == "ACCESS_DENIED"
    broker.grant = initial
    assert dispatch(bad, broker=broker)["code"] == "UNSUPPORTED_OPERATION"
    assert not broker.calls and not list(tmp_path.iterdir())

    draft = request("draft", template="renewal", output="model.yaml", request_id="save1")
    broker = Recorder(tmp_path, draft)
    created = dispatch(draft, broker=broker)
    assert created["details"] == {"locator": "model.yaml"}
    assert created["request_id"] == "save1"
    assert broker.calls[0][1:] == (
        "--workspace",
        str(tmp_path / "unused"),
        "workflow",
        "--json",
        "draft",
        "--template",
        "renewal",
        "--output",
        "model.yaml",
        "--request-id",
        "save1",
    )
    assert dispatch(draft, broker=broker) == created
    changed = request("draft", template="renewal", output="other.yaml", request_id="save1")
    assert dispatch(changed, broker=broker)["code"] == "ACCESS_DENIED"
    assert not (tmp_path / "other.yaml").exists()
    assert len(broker.calls) == 2
    before = set(tmp_path.iterdir())
    for name in ("analyze", "schedule", "activate", "run", "report", "submit", "worker"):
        raw = request(name, path="model.yaml")
        broker = Recorder(tmp_path, raw)
        assert dispatch(raw, broker=broker)["code"] == "UNSUPPORTED_OPERATION"
        assert not broker.calls
    assert set(tmp_path.iterdir()) == before


def test_inspect(tmp_path: Path) -> None:
    """Preserve new duplicate semantics and valid counts. Expose no training values."""
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.intake_example import init_decision
    from ml_delivery.workflow_spec import resolve

    folder = tmp_path / "case"
    init_decision(folder, rows=1500)
    path = folder / "model.json"
    path.write_bytes(DRAFT.read_bytes())
    raw = request("check-data", path=path.name)
    broker = Recorder(folder, raw)
    assert dispatch(raw, broker=broker)["code"] == "ACCESS_DENIED"
    assert not broker.calls
    broker.grant = replace(broker.grant, source="example.csv")
    assert dispatch(raw, broker=broker)["code"] == "ACCESS_DENIED"
    assert not broker.calls
    broker.approve_source("example.csv")
    summary = dispatch(raw, broker=broker)
    assert summary["data_valid"] is True
    assert summary["details"]["total"] == 1500
    assert summary["details"]["split_counts"]["train"] == 900
    assert "training_profile" not in json.dumps(summary)
    init_decision(tmp_path / "ten", rows=10)
    ten = tmp_path / "ten"
    draft = json.loads(DRAFT.read_bytes())
    mapping = json.loads((ten / "fields.json").read_bytes())
    draft["data"].update(
        source="errors.csv",
        expected_rows=10,
        cutoff=mapping["cutoff"],
        totals=[{"column": "usage", "expected": mapping["controls"][0]["expected"]}],
    )
    (ten / path.name).write_text(json.dumps(draft))
    broker = Recorder(ten, raw)
    broker.grant = replace(broker.grant, config_id=resolve(draft).config_id)
    broker.approve_source("errors.csv")
    result = dispatch(raw, broker=broker)
    assert result["state"] == "succeeded" and result["data_valid"] is False
    assert result["details"]["accepted"] == 7 and result["details"]["rejected"] == 3
    assert result["details"]["exclusions"] == {"duplicate_key": 2, "late_feature": 1}
    data = ten / "errors.csv"
    data.write_bytes(data.read_bytes().replace(b"\n", b"\nPRIVATE", 1))
    assert dispatch(raw, broker=broker)["code"] == "ACCESS_DENIED"
    assert len(broker.calls) == 1
    broker.approve_source("errors.csv")
    changed = dispatch(raw, broker=broker)
    assert changed["data_valid"] is False and "PRIVATE" not in json.dumps(changed)
    assert not (ten / "unused").exists()


def test_diff(tmp_path: Path) -> None:
    """Project only typed settings and safe changes from a validated mapping."""
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.workflow_spec import resolve

    doc = json.loads(DRAFT.read_bytes())
    doc["purpose"]["question"] = MARKER
    doc["model"]["parameters"]["max_iter"] = 400
    config = resolve(doc).config_id
    (tmp_path / "prior.json").write_bytes(DRAFT.read_bytes())
    raw = request("draft", draft=doc, output="updated.yaml", request_id="edit1")
    broker = Recorder(tmp_path, raw)
    broker.grant = replace(broker.grant, config_id=config)
    assert dispatch(raw, broker=broker)["config_id"] == config
    assert "--stdin-json" in broker.calls[0] and MARKER not in str(broker.calls)
    raw = request("preview", path="updated.yaml", against="prior.json")
    broker = Recorder(tmp_path, raw)
    broker.grant = replace(broker.grant, config_id=config)
    result = dispatch(raw, broker=broker)
    assert result["details"]["changes"] == [
        {"path": "model.parameters.max_iter", "old": 300, "new": 400, "impact": "training"}
    ]
    assert result["details"]["omitted_changes"] == 1
    assert not {"effective", "provenance"} & result["details"].keys()
    assert MARKER not in json.dumps(result)


@pytest.mark.parametrize(
    "bad",
    [
        request("validate", path="../private.yaml"),
        request("preview", path="-config.json"),
        request("check-data", path="https://example.test"),
        request("validate", path=True),
        request("preview", path="model.json", argv=["--extra"]),
        request("draft", template="renewal", draft={}, output="new.json", request_id="one"),
        request("draft", template="renewal", output="new.yaml", request_id="-wrong"),
        b'{"skill":"ml-design","operation":"validate","path":"ok.yaml","path":"secret.json"}',
        b'{"skill":"ml-design","operation":"check-data","path":"model.json"}',
    ],
)
def test_refusal(tmp_path: Path, bad: bytes) -> None:
    """No caller can broaden the verb, input scope or argument shape."""
    from ml_delivery.agent_adapter import dispatch

    broker = Recorder(tmp_path, bad)
    assert dispatch(bad, broker=broker)["kind"] == "error"
    assert not broker.calls and not list(tmp_path.iterdir())


def test_confused_responses(tmp_path: Path) -> None:
    """Refuse unbound data, revocation and incomplete or inconsistent replies."""
    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch

    (tmp_path / "model.json").write_bytes(DRAFT.read_bytes())
    raw = request("preview", path="model.json")
    broker = Recorder(tmp_path, raw)
    original = Workflow.draft(template="renewal", workspace="absent").preview().to_dict()
    broker.reply = json.dumps(original).encode()
    assert dispatch(raw, broker=broker)["state"] == "succeeded"
    broker.allow = False
    assert dispatch(raw, broker=broker)["code"] == "ACCESS_DENIED"
    broker.allow = True
    for field, value in (
        ("config_id", "0" * 64),
        ("operation", "draft"),
        ("extra", True),
        ("run_id", "unexpected"),
        ("state", "failed"),
        ("timed_out", True),
        ("data_valid", False),
        ("limitations", [MARKER]),
        ("decision", {}),
    ):
        broker.reply = json.dumps({**original, field: value}).encode()
        assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
    for response in (b"{}", b'{"operation":1,"operation":2}', b"x" * 1048577, b"NaN", b"\xff"):
        broker.reply = response
        assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"

    def revoke(call: Any) -> Any:
        """Simulate revocation before the broker can disclose an accepted response."""
        from ml_delivery.agent_adapter import Reply

        broker.revoked = True
        return Reply(0, json.dumps(original).encode(), b"")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(broker, "invoke", revoke)
        assert dispatch(raw, broker=broker)["code"] == "ACCESS_DENIED"


@settings(max_examples=10, deadline=None)
@given(st.lists(st.sampled_from(["allowed", "expired", "revoked", "broad", "other"]), min_size=2))
def test_recheck(actions: list[str]) -> None:
    """Check every request anew, even after an earlier successful read."""
    from tempfile import TemporaryDirectory

    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch

    with TemporaryDirectory() as root:
        folder = Path(root).resolve()
        (folder / "model.json").write_bytes(DRAFT.read_bytes())
        raw = request("validate", path="model.json")
        broker = Recorder(folder, raw)
        valid = broker.grant
        record = Workflow.draft(template="renewal", workspace="absent").validate()
        broker.reply = json.dumps(record.to_dict()).encode()
        for action in actions:
            broker.revoked = action == "revoked"
            broker.grant = replace(
                valid,
                restricted=action != "broad",
                expires=datetime.now(UTC) if action == "expired" else valid.expires,
            )
            result = dispatch(raw if action != "other" else raw + b" ", broker=broker)
            assert (result.get("state") == "succeeded") == (action == "allowed")
        assert len(broker.calls) == actions.count("allowed")


def test_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost acknowledgement retains the request ID and never triggers a retry."""
    from ml_delivery.agent_adapter import dispatch

    raw = request("draft", template="renewal", output="new.yaml", request_id="once")
    broker = Recorder(tmp_path, raw)

    def lose(call: Any) -> None:
        """Model a broker losing its connection after acceptance."""
        broker.calls.append(call.argv)
        raise subprocess.TimeoutExpired(MARKER, 1)

    monkeypatch.setattr(broker, "invoke", lose)
    result = dispatch(raw, broker=broker)
    assert result["code"] == "OPERATION_UNCONFIRMED" and result["request_id"] == "once"
    assert len(broker.calls) == 1 and MARKER not in json.dumps(result)


def test_no_substitution(tmp_path: Path) -> None:
    """Do not surface unconfirmed writes, fabricated diffs or linked aliases."""
    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.workflow_spec import resolve

    raw = request("draft", template="renewal", output="new.yaml", request_id="once")
    broker = Recorder(tmp_path, raw)
    wf = Workflow.draft(template="renewal", workspace="absent")
    digest = sha256(resolve(DRAFT.read_bytes(), kind="json").canonical).hexdigest()
    preview = wf.preview().to_dict()
    fake = dict(
        preview,
        operation="draft",
        request_id="once",
        evidence_status="verified",
        details={"locator": "new.yaml", "digest": digest},
    )
    broker.reply = json.dumps(fake).encode()
    assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
    (tmp_path / "prior.json").write_bytes(DRAFT.read_bytes())
    (tmp_path / "next.json").write_bytes(DRAFT.read_bytes())
    raw = request("preview", path="next.json", against="prior.json")
    broker = Recorder(tmp_path, raw)
    preview["details"]["changes"] = [
        {"path": "model.parameters.max_iter", "old": 500, "new": 300, "impact": "training"}
    ]
    broker.reply = json.dumps(preview).encode()
    assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
    (tmp_path / "next.json").unlink()
    (tmp_path / "next.json").symlink_to(DRAFT.resolve())
    assert dispatch(raw, broker=broker)["kind"] == "error" and len(broker.calls) == 1


def test_projection_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject oversized projections before disclosure, retaining every required blocker."""
    from ml_delivery import Workflow, agent_adapter

    (tmp_path / "model.json").write_bytes(DRAFT.read_bytes())
    raw = request("preview", path="model.json")
    broker = Recorder(tmp_path, raw)
    broker.reply = json.dumps(
        Workflow.load(str(tmp_path / "model.json"), workspace="absent").preview().to_dict()
    ).encode()
    result = agent_adapter.dispatch(raw, broker=broker)
    assert result["state"] == "succeeded"
    size = len(json.dumps(result, sort_keys=True).encode())
    monkeypatch.setattr(agent_adapter, "MAX_PROJECTION", size)
    assert agent_adapter.dispatch(raw, broker=broker) == result
    monkeypatch.setattr(agent_adapter, "MAX_PROJECTION", size - 1)
    assert agent_adapter.dispatch(raw, broker=broker)["code"] == "LOCAL_REVIEW_REQUIRED"


@pytest.mark.parametrize("fault", ["stale", "coverage", "missing_digest", "unexpected_limit"])
def test_bound_inspection(tmp_path: Path, fault: str) -> None:
    """A valid receipt is no evidence for a different byte stream at the same alias."""
    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.intake_example import init_decision

    root = tmp_path / "case"
    init_decision(root, rows=1500)
    path = root / "model.json"
    path.write_bytes(DRAFT.read_bytes())
    raw = request("check-data", path=path.name)
    workflow = Workflow.load(str(path), workspace="unused")
    reply = json.loads(json.dumps(workflow.check_data().to_dict()))
    assert reply["data_valid"] is True
    if fault == "stale":
        (root / "example.csv").write_bytes((root / "errors.csv").read_bytes())
        assert workflow.check_data().data_valid is False
    elif fault == "coverage":
        reply["limitations"].append("UNAVAILABLE_ROW_COVERAGE")
    elif fault == "unexpected_limit":
        reply["limitations"].append("ROW_COUNT_ONLY")
    else:
        reply["details"].pop("source_digest", None)
    broker = Recorder(root, raw)
    broker.approve_source("example.csv")
    broker.reply = json.dumps(reply).encode()
    assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
    assert len(broker.calls) == 1


def test_truncated_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconcile a genuine persisted draft even when only part of its reply arrives."""
    from ml_delivery.agent_adapter import Reply, dispatch

    raw = request("draft", template="renewal", output="new.yaml", request_id="saved1")
    broker = Recorder(tmp_path, raw)
    original = broker.invoke

    def truncate(call: Any) -> Reply:
        """Lose the second half of the original acknowledgment."""
        reply = original(call)
        assert reply.code == 0 and (tmp_path / "new.yaml").exists()
        return Reply(0, reply.stdout[: len(reply.stdout) // 2], b"")

    with monkeypatch.context() as patch:
        patch.setattr(broker, "invoke", truncate)
        result = dispatch(raw, broker=broker)
    assert result["code"] == "INVALID_RESPONSE" and result["request_id"] == "saved1"
    assert "receipt" in result["next_action"] and len(broker.calls) == 1
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert dispatch(raw, broker=broker)["request_id"] == "saved1"
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_private_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Hash exactly the service's buffer and never print it in the human view."""
    from ml_delivery import Workflow
    from ml_delivery.cli import main
    from ml_delivery.intake_example import init_decision
    from ml_delivery.model_io import DraftPorts

    root = tmp_path / "case"
    init_decision(root, rows=1500)
    path = root / "model.json"
    path.write_bytes(DRAFT.read_bytes())
    expected = sha256((root / "example.csv").read_bytes()).hexdigest()
    wf = Workflow.load(str(path), workspace="unused")
    original = DraftPorts.read
    reads = []

    def swap(self: DraftPorts, alias: str, scope: Any) -> bytes:
        """Simulate replacing the file after the service acquired its evidence."""
        reads.append(alias)
        data = original(self, alias, scope)
        (root / "example.csv").write_bytes((root / "errors.csv").read_bytes())
        return data

    with monkeypatch.context() as patch:
        patch.setattr(DraftPorts, "read", swap)
        receipt = wf.check_data()
    assert reads == ["example.csv"] and receipt.details["source_digest"] == expected
    assert receipt.data_valid
    current = wf.check_data()
    revised = sha256((root / "example.csv").read_bytes()).hexdigest()
    assert current.details["source_digest"] == revised and not current.data_valid
    assert main(["--workspace", str(root / "unused"), "workflow", "check-data", str(path)]) == 0
    output = capsys.readouterr()
    assert "source_digest" not in output.out and revised not in output.out and not output.err


def test_changed_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A new grant issued after the call cannot authorize its predecessor's disclosure."""
    from ml_delivery import Workflow
    from ml_delivery.agent_adapter import dispatch
    from ml_delivery.intake_example import init_decision

    root = tmp_path / "case"
    init_decision(root, rows=1500)
    path = root / "model.json"
    path.write_bytes(DRAFT.read_bytes())
    raw = request("check-data", path=path.name)
    broker = Recorder(root, raw)
    broker.approve_source("example.csv")
    broker.reply = json.dumps(
        Workflow.load(str(path), workspace="unused").check_data().to_dict()
    ).encode()
    original = broker.invoke

    def change(call: Any) -> Any:
        """Reapprove a distinct source under the same name."""
        response = original(call)
        (root / "example.csv").write_bytes((root / "errors.csv").read_bytes())
        broker.approve_source("example.csv")
        return response

    monkeypatch.setattr(broker, "invoke", change)
    assert dispatch(raw, broker=broker)["code"] == "ACCESS_DENIED"
    assert len(broker.calls) == 1
