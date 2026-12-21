"""Local monitor revisions and durable alert delivery in one transaction."""

from contextlib import closing
from datetime import datetime
from pathlib import Path
from sqlite3 import Connection, Error
from typing import Literal

from ml_contracts.base import ContractBase, Digest, canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_framework.history import Time
from ml_framework.monitoring import Signals


class Alert(ContractBase):
    """An operator-local receipt identified by stream, signal, episode start and kind."""

    signal: Literal["input", "score"]
    opened: Time
    at: Time
    kind: Literal["opened", "recovered"]


class Receipt(ContractBase):
    """Durable effective head. Historical revisions never replace issued alerts."""

    stream: str
    history_digest: Digest
    generation: int
    changed: bool
    active: tuple[str, ...]
    recomputed: tuple[str, ...]
    alerts: tuple[Alert, ...]


def _advance(opened: dict[str, datetime], panel: Signals) -> list[Alert]:
    """Require strict thresholds and stable support before changing episode state."""
    result: list[Alert] = []
    if panel.units < panel.plan.min_units:
        return result
    at = panel.plan.observe_start
    shifts: dict[Literal["input", "score"], float] = {
        "input": panel.input_shift,
        "score": panel.score_shift,
    }
    for signal, value in shifts.items():
        if value > panel.plan.alert_above and signal not in opened:
            opened[signal] = at
            result.append(Alert(signal=signal, opened=at, at=at, kind="opened"))
        elif (
            signal in opened
            and value < panel.plan.recover_below
            and panel.eligible()
            and at > opened[signal]
        ):
            result.append(Alert(signal=signal, opened=opened.pop(signal), at=at, kind="recovered"))
    return result


def _project(stream: str, history: list[Signals]) -> Receipt:
    """Recompute effective history while retaining all previously delivered conclusions."""
    current: dict[datetime, Signals] = {}
    opened: dict[str, datetime] = {}
    alerts = []
    last = None
    for panel in history:
        start, end = panel.plan.observe_start, panel.plan.observe_end
        if panel.stream() != stream:
            raise ValueError("changed reference or policy")
        if start in current:
            prior = current[start].plan
            if prior.observe_end != end or panel.plan.as_of < prior.as_of:
                raise ValueError("stale or overlapping revision")
        else:
            if last is not None and start != last:
                raise ValueError("noncontiguous monitor history")
            last = end
            alerts.extend(_advance(opened, panel))
        current[start] = panel
    revised: dict[str, datetime] = {}
    for start in sorted(current):
        _advance(revised, current[start])
    return Receipt(
        stream=stream,
        history_digest=canonical_digest([p.digest() for p in history]),
        generation=len(history),
        changed=len(current) != len(history),
        active=tuple(sorted(opened)),
        recomputed=tuple(sorted(revised)),
        alerts=tuple(alerts),
    )


def _readback(db: Connection, stream: str) -> tuple[list[Signals], Receipt]:
    """Verify the complete ordered ledger, immutable alerts and independent head."""
    history: list[Signals] = []
    for n, identity, payload in db.execute(
        "SELECT generation,identity,payload FROM windows WHERE stream=? ORDER BY generation",
        (stream,),
    ):
        panel = Signals.model_validate_json(payload)
        if panel.stream() != stream or n != len(history) + 1 or identity != panel.digest():
            raise ValueError("damaged window receipt")
        history.append(panel)
    receipt = _project(stream, history)
    head = db.execute("SELECT generation,digest FROM heads WHERE stream=?", (stream,)).fetchone()
    alerts = tuple(
        Alert.model_validate_json(row[0])
        for row in db.execute("SELECT payload FROM alerts WHERE stream=? ORDER BY rowid", (stream,))
    )
    if head != ((len(history), receipt.digest()) if history else None) or alerts != receipt.alerts:
        raise ValueError("damaged monitor history")
    return history, receipt


def _path(root: Path) -> Path:
    """Disallow replaced paths before a read or commit."""
    path = root / "monitor.sqlite"
    if (
        not root.is_dir()
        or root.is_symlink()
        or any(Path(str(path) + suffix).is_symlink() for suffix in ("", "-wal", "-shm", "-journal"))
    ):
        raise ValueError("invalid monitor root")
    return path


def verified_window(root: Path, panel: Signals) -> Receipt:
    """Require the precise authorized window and intact history without repairing it."""
    path = _path(root)
    if not path.is_file():
        raise ValueError("missing monitor ledger")
    try:
        with closing(connect_sqlite(path, read_only=True)) as db:
            db.execute("BEGIN")
            pin = (panel.plan.reference_run, panel.model_digest, panel.reference)
            if db.execute("SELECT * FROM anchors WHERE run=?", pin[:1]).fetchone() != pin:
                raise ValueError("changed monitor anchor")
            history, receipt = _readback(db, panel.stream())
            if panel not in history:
                raise ValueError("missing monitor observation")
            return receipt
    except Error as exc:
        raise ValueError("unavailable monitor ledger") from exc


def record_window(root: Path, panel: Signals, *, expected_generation: int | None = None) -> Receipt:
    """Append one authorized revision. Duplicate acknowledgments reopen the current head."""
    path = _path(root)
    stream = panel.stream()
    with (
        closing(connect_sqlite(path, isolation_level=None, synchronous="FULL", wal=False)) as db,
        db,
    ):
        # Keep passive verification free of WAL sidecars in the stopped backup.
        # An earlier local WAL file must transition under SQLite's exclusive lock.
        if db.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise ValueError("monitor journal transition unavailable")
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS heads(stream TEXT PRIMARY KEY,"
            "generation INTEGER,digest TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS windows(stream TEXT,"
            "generation INTEGER,identity TEXT,"
            "payload TEXT,PRIMARY KEY(stream,generation),UNIQUE(stream,identity))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS alerts(stream TEXT,signal TEXT,"
            "opened TEXT,kind TEXT,payload TEXT,"
            "PRIMARY KEY(stream,signal,opened,kind))"
        )
        db.execute("CREATE TABLE IF NOT EXISTS anchors(run TEXT PRIMARY KEY,model TEXT,panel TEXT)")
        pin = (panel.plan.reference_run, panel.model_digest, panel.reference)
        db.execute("INSERT OR IGNORE INTO anchors VALUES(?,?,?)", pin)
        if db.execute("SELECT * FROM anchors WHERE run=?", pin[:1]).fetchone() != pin:
            raise ValueError("changed monitor reference")
        history, prior = _readback(db, stream)
        if panel in history:
            return prior
        correction = any(p.plan.observe_start == panel.plan.observe_start for p in history)
        if correction != (expected_generation is not None) or (
            correction and expected_generation != prior.generation
        ):
            raise ValueError("explicit reconciliation at the current generation required")
        next_head = _project(stream, [*history, panel])
        db.execute(
            "INSERT INTO windows VALUES(?,?,?,?)",
            (stream, next_head.generation, panel.digest(), panel.model_dump_json()),
        )
        for alert in next_head.alerts[len(prior.alerts) :]:
            db.execute(
                "INSERT INTO alerts VALUES(?,?,?,?,?)",
                (
                    stream,
                    alert.signal,
                    alert.opened.isoformat(),
                    alert.kind,
                    alert.model_dump_json(),
                ),
            )
        if not history:
            db.execute("INSERT INTO heads VALUES(?,?,?)", (stream, 1, next_head.digest()))
        elif (
            db.execute(
                "UPDATE heads SET generation=?,digest=? WHERE stream=? AND generation=?",
                (next_head.generation, next_head.digest(), stream, prior.generation),
            ).rowcount
            != 1
        ):
            raise ValueError("stale monitor generation")
        _, stored = _readback(db, stream)
        if stored != next_head:
            raise ValueError("monitor commit mismatch")
        return stored
