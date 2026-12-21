"""Immutable private objects and read-only projections for one authorized workspace."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from ml_contracts import load_contract
from ml_contracts.analysis import AnalysisRecord

from . import _local
from .receipts import Presentation, PresentationLedger, PresentationReceipt
from .report import ModelReport


@dataclass(frozen=True)
class ReportPorts:
    """No model loader, private writer, label reader or training dependency."""

    analysis: Callable[[str], bytes]
    ledger: PresentationLedger
    renderer: ModelReport = ModelReport()

    def verified(self, digest: str, *, run_id: str) -> AnalysisRecord:
        """Reconcile a separately approved pin against the exact canonical evidence."""
        raw = self.analysis(digest)
        try:
            record = load_contract("analysis", raw)
            if (
                isinstance(record, AnalysisRecord)
                and record.run_id == run_id
                and sha256(raw).hexdigest() == digest
                and record.canonical() == raw
            ):
                return record
        except (ValueError, RecursionError, OverflowError):
            raise ValueError("INTEGRITY_ERROR") from None
        raise ValueError("INTEGRITY_ERROR")

    def _render(self, digest: str, run_id: str) -> Presentation:
        """Resolve the supplied analysis pin before reading any report files."""
        return self.renderer.render(self.verified(digest, run_id=run_id))

    def projection(self, digest: str, *, run_id: str) -> dict[str, Any]:
        """Expose the same approved aggregate data for CLI, chat and notebook views."""
        doc = self._render(digest, run_id)
        self.ledger.verify(doc)
        approved: dict[str, Any] = json.loads(doc.json)["analysis"]
        return approved

    def publish(self, digest: str, *, run_id: str, request_id: str) -> PresentationReceipt:
        """Publish only evidence retrieved through the authorized analysis reader."""
        return self.ledger.publish(self._render(digest, run_id), request_id)

    def verify(self, digest: str, *, run_id: str) -> PresentationReceipt:
        """Reconcile both files and completion against the independently pinned analysis."""
        return self.ledger.verify(self._render(digest, run_id))

    def markdown(self, digest: str, *, run_id: str) -> str:
        """Display only freshly verified text."""
        doc = self._render(digest, run_id)
        self.ledger.verify(doc)
        return doc.markdown.decode()


class ModelIO:
    """Full-service view bound by delivery. Hand presentation clients only report ports."""

    def __init__(
        self,
        root: Path,
        authorize: Callable[[], bool],
        check_panel: Callable[[bytes, dict[str, int]], None],
        trusted_bundle: str | None = None,
        min_cell: int = 5,
    ) -> None:
        self._storage = _local.Root(root, authorize)
        ledger = PresentationLedger(root, authorize, nested=True)
        self._bundle = trusted_bundle
        self.check_panel = check_panel
        self.reports = ReportPorts(
            lambda digest: self.read("analysis.json", digest), ledger, ModelReport(min_cell)
        )
        self.projection = self.reports.projection
        self.publish = self.reports.publish
        self.verify = self.reports.verify
        self.markdown = self.reports.markdown

    @staticmethod
    def _key(name: str, digest: str) -> str:
        """Resolve immutable names without accepting caller paths."""
        if name not in {
            "source.csv",
            "config.json",
            "bundle.bin",
            "predictions.json",
            "inventory.json",
            "analysis.json",
        } or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid object identity")
        return digest + "-" + name

    def write(self, name: str, data: bytes) -> str:
        """Stage content before claim commitment. Only this producer may reload its bundle."""
        if not isinstance(data, bytes):
            raise ValueError("expected immutable bytes")
        digest = sha256(data).hexdigest()
        key = self._key(name, digest)
        with self._storage.open() as fd:
            _local.save(fd, key, data, self._storage.check)
        if name == "bundle.bin":
            self._bundle = digest
        return digest

    def read(self, name: str, digest: str) -> bytes:
        """Require matching bytes. A valid digest alone never authorizes model loading."""
        key = self._key(name, digest)
        if name == "bundle.bin" and digest != self._bundle:
            raise PermissionError("untrusted model")
        with self._storage.open() as fd:
            data = _local.read(fd, key)
            if sha256(data).hexdigest() != digest:
                raise ValueError("INTEGRITY_ERROR")
            self._storage.check()
            return data

    def verified(self, digest: str, *, run_id: str) -> AnalysisRecord:
        """Look up an analysis by the digest in its trusted run inventory."""
        return self.reports.verified(digest, run_id=run_id)

    def report_lookup(self, request_id: str) -> tuple[str, str] | None:
        """Resolve a presentation request without inspecting the execution namespace."""
        return self.reports.ledger.lookup(request_id)
