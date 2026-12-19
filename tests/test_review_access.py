"""Private review and isolated command delivery with inert markers."""

import json
import os
import shutil
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import joblib
import pytest
from ml_adapters import SnapshotStore, control
from ml_adapters.artifacts import ArtifactStore
from ml_contracts import RetrainingNotice
from ml_delivery import demo, notifiers
from ml_delivery.run_evidence import Receipt
from ml_delivery.runner import run_experiment
from ml_delivery.scheduling import Scheduler
from ml_http import HTTPClient

NOW = datetime(2026, 1, 1, tzinfo=UTC)
NOTICE = RetrainingNotice(event="completed", job_id="sample", message="ready", notice_id="one")
MARKER = "PRIVATE-MARKER"


def test_child_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "result"
    monkeypatch.setenv(notifiers.NOTIFY_WEBHOOK_TOKEN_ENV, MARKER)
    monkeypatch.setenv("OTHER_PRIVATE", MARKER)
    child = """import json,os,sys
assert not {'ML_DELIVERY_NOTIFY_WEBHOOK_TOKEN','OTHER_PRIVATE','HOME'} & os.environ.keys()
assert os.environ['PATH']=='/usr/bin:/bin'
with open(sys.argv[1],'w') as f: json.dump(json.load(sys.stdin),f)
"""
    config = notifiers.NotifierConfig(
        webhooks=(notifiers.WebhookSettings(url="https://example.invalid"),),
        commands=(
            notifiers.CommandSettings(argv=(sys.executable, "-I", "-c", child, str(output))),
        ),
    )
    with patch.object(HTTPClient, "send") as send:
        notifiers.build_notifier(config).notify(NOTICE)
    kwargs = send.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer " + MARKER
    assert kwargs["headers"]["Idempotency-Key"] == "one" and not kwargs["follow_redirects"]
    assert (
        json.loads(output.read_text())
        == json.loads(kwargs["body"])
        == NOTICE.model_dump(mode="json")
    )
    assert os.environ[notifiers.NOTIFY_WEBHOOK_TOKEN_ENV] == os.environ["OTHER_PRIVATE"] == MARKER


@pytest.mark.parametrize("fault", ["missing", "timeout", "exit", "webhook"])
def test_failed_delivery(tmp_path: Path, fault: str, caplog: pytest.LogCaptureFixture) -> None:
    argv = {
        "missing": [str(tmp_path / MARKER)],
        "timeout": [sys.executable, "-I", "-c", "import time; time.sleep(10)", MARKER],
        "exit": [sys.executable, "-I", "-c", "import sys;sys.exit(sys.argv[1])", MARKER],
    }
    delivered: list[RetrainingNotice] = []

    class Recorder:
        def notify(self, notice: RetrainingNotice) -> None:
            delivered.append(notice)

    with patch.object(HTTPClient, "send", side_effect=RuntimeError(MARKER)):
        bad = (
            notifiers.WebhookNotifier("https://example.invalid")
            if fault == "webhook"
            else notifiers.CommandNotifier(
                argv[fault], timeout_seconds=0.05 if fault == "timeout" else 5
            )
        )
        if fault != "webhook":
            with pytest.raises(RuntimeError) as caught:
                bad.notify(NOTICE)
            assert MARKER not in str(caught.value)
        worker = Scheduler(
            tmp_path, clock=lambda: NOW, notifier=notifiers.FanoutNotifier([bad, Recorder()])
        )
        error = worker.notify(NOTICE, "one")
    assert error and "receiver 1" in error and worker.status()["notices"]["pending"] == 1
    with worker.journal._connect() as db:
        row = db.execute("SELECT last_error FROM notices").fetchone()
        assert row and row[0] and MARKER not in row[0] + error + caplog.text + repr(worker.status())
    retry = Scheduler(tmp_path, clock=lambda: NOW + timedelta(seconds=30), notifier=Recorder())
    assert retry.deliver_notices() == {} and retry.status()["notices"]["sent"] == 1
    assert delivered == [NOTICE, NOTICE]


@pytest.mark.parametrize("kind", ["symlink", "second_name", "fifo", "directory"])
def test_linked_artifacts(tmp_path: Path, kind: str) -> None:
    directory = tmp_path / "artifacts"
    store = ArtifactStore(directory)
    digest = store.save_object(1)
    assert store.save_object(1) == digest
    file = directory / f"{digest}.joblib"
    original = tmp_path / "source"
    file.rename(original)
    if kind == "symlink":
        file.symlink_to(original)
    elif kind == "second_name":
        file.hardlink_to(original)
    elif kind == "fifo":
        os.mkfifo(file)
    else:
        directory.rename(tmp_path / "elsewhere")
        directory.symlink_to(tmp_path / "elsewhere")
        file.write_bytes(original.read_bytes())
    with patch.object(joblib, "load", side_effect=AssertionError):
        for read in (store.verify, store.load_trusted, store.load_object_trusted):
            with pytest.raises(ValueError):
                read(digest)
        with pytest.raises(ValueError):
            store.save_object(1)
    assert not list(directory.glob(".artifact-*"))
    if kind == "second_name":
        original.unlink()
        assert store.save_object(1) == digest and store.load_object_trusted(digest) == 1


def test_review_copy(
    demo_workspace: tuple[Path, dict[str, str]], tmp_path_factory: pytest.TempPathFactory
) -> None:
    from ml_delivery.review_access import Grant, Request, review

    root, prepared = demo_workspace
    root = root.resolve()
    snapshot = prepared["database_snapshot"]
    manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
    args = (
        root,
        demo.demo_model(manifest.spec),
        demo.demo_policy(min_events=10),
        snapshot,
        "saved",
    )
    with (
        patch.object(control.RunJournal, "finish", side_effect=RuntimeError(MARKER)),
        pytest.raises(RuntimeError),
    ):
        run_experiment(*args)
    result = run_experiment(*args)
    pin = Receipt(
        "saved", 2, control.saved_run(root / "control.sqlite", "saved").binding, result.digest()
    )
    request = Request(root, "reader", "study", "inspect", pin)
    grant = Grant(
        replace(request, pin=replace(pin)), NOW + timedelta(hours=1), NOW + timedelta(days=1)
    )

    def inventory(path: Path) -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}

    before = inventory(root)
    with patch.object(joblib, "load", side_effect=AssertionError):
        with patch("ml_delivery.run_evidence.saved_run", side_effect=AssertionError):
            for changed in (
                replace(request, reader="other"),
                replace(request, purpose="other"),
                replace(request, action="export"),
                replace(request, root=root.parent),
                replace(request, pin=replace(pin, attempt=1)),
                replace(request, pin=replace(pin, digest="0" * 64)),
            ):
                with pytest.raises(PermissionError):
                    review(grant, changed, NOW)
            for denied in (
                replace(grant, expires=NOW),
                replace(grant, retain_until=NOW),
                replace(grant, allowed=replace(request, action="raw")),
                replace(
                    grant, allowed=replace(request, pin=replace(pin, attempt=json.loads("2.0")))
                ),
                replace(grant, allowed=replace(request, reader=" ")),
            ):
                with pytest.raises(PermissionError):
                    review(denied, denied.allowed, NOW)
        expected = dict(training=108, validation=36, reserved=36)
        assert review(grant, request, NOW) == expected
        export = replace(request, action="export")
        assert review(replace(grant, allowed=export), export, NOW) == expected
        for fault in ("linked", "wal", "baseline", "damaged", "stale"):
            copy = tmp_path_factory.mktemp(fault).resolve() / "copy"
            shutil.copytree(root, copy)
            query = replace(request, root=copy)
            if fault == "linked":
                (copy / "alias").hardlink_to(copy / "control.sqlite")
            elif fault == "wal":
                (copy / "control.sqlite-wal").touch()
            elif fault == "stale":
                query = replace(query, pin=replace(pin, attempt=1))
            else:
                artifact = copy / "artifacts" / f"{result.baseline_sha256}.joblib"
                if fault == "baseline":
                    (copy / "alias").hardlink_to(artifact)
                else:
                    artifact.write_bytes(MARKER.encode())
            damaged = inventory(copy)
            with pytest.raises(ValueError, match="withheld"):
                review(replace(grant, allowed=query), query, NOW)
            assert inventory(copy) == damaged
        assert review(grant, request, NOW) == expected and inventory(root) == before


@pytest.mark.parametrize("program", ["tee", "./tee"])
def test_ambiguous_program_stays_queued(tmp_path: Path, program: str) -> None:
    config = notifiers.load_notifier_config(
        environ={notifiers.NOTIFY_COMMAND_ENV: json.dumps([program])}
    )
    worker = Scheduler(
        tmp_path, clock=lambda: NOW, notifier=notifiers.build_notifier(config, environ={})
    )
    with patch("subprocess.run") as launch:
        error = worker.notify(NOTICE, "one")
        launch.assert_not_called()
    assert error and "absolute" in error and worker.status()["notices"]["pending"] == 1
    output = tmp_path / "receipt"
    receiver = notifiers.CommandNotifier(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys;open(sys.argv[1],'wb').write(sys.stdin.buffer.read())",
            str(output),
        ]
    )
    retry = Scheduler(tmp_path, clock=lambda: NOW + timedelta(seconds=30), notifier=receiver)
    assert retry.deliver_notices() == {} and retry.status()["notices"]["sent"] == 1
    assert json.loads(output.read_text()) == NOTICE.model_dump(mode="json")


def test_long_failure_list_is_counted(tmp_path: Path) -> None:
    config = notifiers.NotifierConfig(
        commands=(notifiers.CommandSettings(argv=("/missing",)),) * 100
    )
    worker = Scheduler(
        tmp_path, clock=lambda: NOW, notifier=notifiers.build_notifier(config, environ={})
    )
    with patch.object(
        notifiers.CommandNotifier, "notify", side_effect=RuntimeError(MARKER)
    ) as send:
        error = worker.notify(NOTICE, "one")
    assert send.call_count == 100 and error and MARKER not in error
    assert "Command receiver 21 failed" in error and error.endswith("80 more failures omitted")
    with worker.journal._connect() as db:
        assert db.execute("SELECT last_error FROM notices").fetchone() == (error,)
