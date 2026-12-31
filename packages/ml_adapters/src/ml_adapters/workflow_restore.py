"""Read-only identity checks shared by workflow staging and stopped recovery."""

from contextlib import closing
from pathlib import Path

from ml_contracts.sqlite import connect_sqlite

from . import workflow_ledger as ledger
from . import workflow_schedules as schedules


def check_scope(root: Path, key: str, *, stopped: bool = False) -> None:
    """Reject a second namespace, including a workspace containing only schedules."""
    path = root / "workflow.sqlite"
    with ledger._local():
        if not stopped and not ledger._regular(path):
            return
        ledger._check(path, create=False)
        with closing(connect_sqlite(path, read_only=True, timeout=3)) as db, db:
            db.execute("BEGIN")
            ledger._version(db)
            checks = {
                "workflow_requests": "SELECT 1 FROM workflow_requests WHERE workspace<>? LIMIT 1",
                "workflow_events": "SELECT 1 FROM workflow_events WHERE workspace<>? LIMIT 1",
                "workflow_commands": "SELECT 1 FROM workflow_commands WHERE workspace<>? LIMIT 1",
                "workflow_series": "SELECT 1 FROM workflow_series WHERE workspace<>? LIMIT 1",
            }
            present = {
                r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")
            }
            for table, query in checks.items():
                if table in present and db.execute(query, (key,)).fetchone():
                    raise PermissionError("Reconcile the stopped workspace before submitting work.")
            if not stopped:
                return
            if (
                db.execute("PRAGMA quick_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise ValueError("Damaged workflow ledger.")
            series = schedules._read(db, key)
            jobs = db.execute(
                "SELECT request_id FROM workflow_requests WHERE workspace=?", (key,)
            ).fetchall()
            if not series and not jobs:
                raise ValueError("Missing workflow history.")
            for (name,) in jobs:
                row = ledger._history(db, key, request_id=name)[-1]
                if row.state in {"running", "cancelling"}:
                    raise ValueError("Reconcile active jobs before checkpointing.")
