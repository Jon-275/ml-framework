"""Exercise private storage, scoped reload, revoked grants and durable presentation identity."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

COUNTS = dict(train=1, validation=1, audit=1, purged=0)
ROWS = [
    dict(
        key=str(i), unit="A", partition=p, label=1 if i == 1 else None, candidate=0.7, baseline=0.3
    )
    for i, p in enumerate(("train", "validation", "audit"))
]
PANEL = json.dumps(dict(rows=ROWS, counts=COUNTS)).encode()


def test_modelio(tmp_path: Path) -> None:
    """A matching count or inode cannot prove that either saved method is intact."""
    from ml_delivery.model_io import bind_ports

    live = True
    io = bind_ports(tmp_path, authorize=lambda: live)
    io.check_panel(PANEL, COUNTS)
    digest = io.write("predictions.json", PANEL)
    assert digest == sha256(PANEL).hexdigest()
    (file,) = tmp_path.rglob("*predictions.json")
    assert file.stat().st_mode & 0o077 == 0
    for old, new in [(b"0.7", b"0.9"), (b"0.3", b"0.5"), (b'"1"', b'"2"')]:
        wrong = PANEL.replace(old, new, 1)
        assert wrong != PANEL
        file.write_bytes(wrong)
        with pytest.raises(ValueError, match="INTEGRITY_ERROR"):
            io.read("predictions.json", digest)
        with pytest.raises(ValueError):
            io.write("predictions.json", PANEL)
        assert file.read_bytes() == wrong
        file.write_bytes(PANEL)
    assert io.read("predictions.json", digest) == PANEL
    bundle = io.write("bundle.bin", b"safe")
    assert io.read("bundle.bin", bundle) == b"safe"
    with pytest.raises(PermissionError):
        bind_ports(tmp_path, authorize=lambda: True).read("bundle.bin", bundle)
    assert not hasattr(io.reports, "read")
    assert not hasattr(io.reports, "write")
    with pytest.raises(ValueError):
        io.write("../source.csv", b"bad")
    live = False
    with pytest.raises(PermissionError):
        io.read("predictions.json", digest)
    with pytest.raises(PermissionError):
        io.write("config.json", b"bad")


@pytest.mark.parametrize(
    "change",
    [
        {"key": "1"},
        {"candidate": float("nan")},
        {"baseline": 1.1},
        {"candidate": False},
        {"label": 1},
        {"unit": ""},
        {"partition": "purged"},
        {"key": None},
    ],
)
def test_invalid_panel(change: dict[str, object], tmp_path: Path) -> None:
    """Ensure duplicate, missing or unauthorized observations fail before scoring."""
    from ml_delivery.model_io import bind_ports

    io = bind_ports(tmp_path, authorize=lambda: True)
    rows = [{**ROWS[0], **change}, *ROWS[1:]]
    with pytest.raises(ValueError):
        io.check_panel(json.dumps(dict(rows=rows, counts=COUNTS)).encode(), COUNTS)
    with pytest.raises(ValueError):
        io.check_panel(PANEL, {**COUNTS, "audit": 2})


def test_links_and_replaced_root(tmp_path: Path) -> None:
    """Check descriptor identities on each reopen, including a symlink with the same bytes."""
    from ml_delivery.model_io import bind_ports

    root = tmp_path / "data"
    root.mkdir(mode=0o700)
    io = bind_ports(root, authorize=lambda: True)
    digest = io.write("source.csv", b"data")
    (file,) = root.rglob("*source.csv")
    target = file.rename(tmp_path / "external")
    file.symlink_to(target)
    with pytest.raises(ValueError):
        io.read("source.csv", digest)
    file.unlink()
    os.link(target, file)
    with pytest.raises(ValueError):
        io.read("source.csv", digest)
    root.rename(tmp_path / "old")
    root.mkdir(mode=0o700)
    with pytest.raises(ValueError):
        io.write("config.json", b"hi")
    assert not list(root.iterdir())


@settings(max_examples=12, deadline=None)
@example(["crash", "publish", "revoke", "publish"])
@given(st.lists(st.sampled_from(["crash", "publish", "revoke", "lookup"]), min_size=1, max_size=8))
def test_reconciliation(actions: list[str]) -> None:
    """Interrupt after atomic rename and require the independent seal before display."""
    from ml_reporting.receipts import Presentation, PresentationLedger

    with TemporaryDirectory() as folder:
        root = Path(folder)
        doc = Presentation("run", "analysis", "b" * 64, b"json", b"markdown")
        saved = False
        for action in actions:
            grant = Event()
            grant.set()
            ledger = PresentationLedger(root, grant.is_set)
            if action == "crash" and not saved:
                with (
                    patch.object(PresentationLedger, "_complete", side_effect=TimeoutError),
                    pytest.raises(TimeoutError),
                ):
                    ledger.publish(doc, "request")
            elif action == "publish":
                receipt = ledger.publish(doc, "request")
                saved = True
            elif action == "revoke":
                grant.clear()
                with pytest.raises(PermissionError):
                    ledger.publish(doc, "request")
            reader = PresentationLedger(root, lambda: True)
            if saved:
                assert reader.verify(doc) == receipt
                assert [(root / path).read_bytes() for path in receipt.locators] == [
                    b"json",
                    b"markdown",
                ]
            else:
                with pytest.raises(ValueError):
                    reader.verify(doc)
        reader.publish(doc, "request")
        with pytest.raises(ValueError, match="CONFLICT"):
            reader.publish(Presentation("other", "analysis", "a" * 64, b"x", b"y"), "request")
        path = root / reader.verify(doc).locators[0]
        path.write_bytes(b"wrong")
        with pytest.raises(ValueError):
            reader.publish(doc, "request")
        assert path.read_bytes() == b"wrong"


def test_concurrent_publish(tmp_path: Path) -> None:
    """Pause one publisher at completion and block the competitor from writing."""
    from ml_reporting.receipts import Presentation, PresentationLedger

    parked = Event()
    resume = Event()
    original = PresentationLedger._complete
    doc = Presentation("run", "analysis", "a" * 64, b"json", b"md")
    ledger = PresentationLedger(tmp_path, lambda: True)

    def pause(self: PresentationLedger, fd: int, document: Presentation) -> None:
        parked.set()
        assert resume.wait(timeout=5)
        original(self, fd, document)

    with ThreadPoolExecutor() as pool, patch.object(PresentationLedger, "_complete", pause):
        first = pool.submit(ledger.publish, doc, "one")
        assert parked.wait(timeout=5)
        try:
            with pytest.raises(BlockingIOError):
                ledger.publish(doc, "two")
        finally:
            resume.set()
    assert first.result() == ledger.publish(doc, "two")


def test_workflow_matrix() -> None:
    """Demand exact installed membership and extras for each development build."""
    from scripts import check_enhancement as check
    from scripts import verify_install as install

    profiles = check.expected_profiles("1.5.0.dev1", workflow=True)
    assert profiles.keys() == install.CHECKOUT_PROFILES.keys() == install.WORKFLOW_PROFILES.keys()
    assert profiles["reporting"] == {**profiles["contracts"], "ml-reporting": "1.5.0.dev1"}
    for name, members in profiles.items():
        assert ("notebook" in members) == ("notebook" in name)
        assert ("mlforecast" in members) == ("forecast" in name)
        if name.startswith("tabular"):
            assert ("requests" in members) == ("requests" in name)


def test_report_lookup(tmp_path: Path) -> None:
    """A receipt lookup is passive. A broken mapping cannot look like an unused request."""
    from ml_delivery.model_io import bind_ports
    from ml_reporting.receipts import Presentation

    io = bind_ports(tmp_path, authorize=lambda: True)
    assert io.report_lookup("req") is None and not list(tmp_path.iterdir())
    doc = Presentation("review", "analysis", "a" * 64, b"json", b"md")
    receipt = io.reports.ledger.publish(doc, "req")
    assert io.report_lookup("req") == ("review", receipt.report_id)
    (path,) = tmp_path.rglob(".presentation-*")
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        io.report_lookup("req")
