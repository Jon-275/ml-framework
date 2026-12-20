"""Trusted, disposable simulation. Authority labels are not external authentication."""

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from ml_contracts.sqlite import connect_sqlite
from pydantic import TypeAdapter

from .baseline import Row
from .disruption import incumbent, proposed
from .joint import Scenario, search
from .plan import _serialize, export, readback
from .scope import Key


@dataclass(frozen=True)
class State:
    """The latest generation, including exact owner and territory assignments."""

    version: int
    revision: str | None
    owners: tuple[Row, ...]


@dataclass(frozen=True)
class Receipt:
    """One immutable audit link. A replay identifies this generation, not necessarily current."""

    operation: str
    proposal: str
    digest: str
    version: int
    inverse_of: str | None


def _key(value: str) -> str:
    """Reject empty, non-text or ambiguous identifiers."""
    return TypeAdapter(Key).validate_python(value, strict=True)


def _digest(data: bytes) -> str:
    """Bind exact bytes, without normalizing a changed payload."""
    return sha256(data).hexdigest()


def _boundary(s: Scenario) -> bytes:
    """A receiver serves just one market, effective interval and amount unit."""
    c = s.part.control
    return _serialize((s.part.scope.market, c.start, c.end, c.currency, c.scale))


def _target(draft: bytes) -> bytes:
    """Rebuild account, territory and owner from the independently checked draft bytes."""
    try:
        doc = json.loads(draft)
        if (
            doc["schema"] != "staffed-draft-v1"
            or doc["status"] != "complete"
            or _serialize(doc) != draft
            or doc["gaps"]
            or doc["coverage"]["queue"]
        ):
            raise ValueError("invalid draft")
        membership = dict(doc["membership"])
        staff = dict(doc["staff"])
        excluded = set(doc["coverage"]["excluded"])
        roster = set(doc["control"]["accounts"])
        owners = dict(doc["rows"])
        sites = {k: membership[u["key"]] for u in doc["units"] for k in u["accounts"]}
        if (
            len(owners) != len(doc["rows"])
            or set(owners) != roster
            or set(sites) != roster - excluded
            or sum(len(u["accounts"]) for u in doc["units"]) != len(sites)
            or len(membership) != len(doc["membership"])
            or len(staff) != len(doc["staff"])
            or any(owners[k] is not None for k in excluded)
            or any(owners[k] != staff[t] for k, t in sites.items())
        ):
            raise ValueError("draft ownership mismatch")
        return _serialize(tuple((k, _key(sites[k]), _key(owners[k])) for k in sorted(sites)))
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid ownership draft") from None


def _binding(
    db: sqlite3.Connection, key: str, fields: tuple[object, ...], *, create: bool = False
) -> None:
    """Retain the exact reviewed identity separately from the operational copies.

    The empty key is reserved for initialization. Explicit null records the
    absence of a draft and cannot match a later backfill, even for equal owners.
    """
    fingerprint = _digest(
        _serialize(
            tuple(
                {"bytes": _digest(value)} if isinstance(value, bytes) else value for value in fields
            )
        )
    )
    if create:
        db.execute("INSERT INTO bindings VALUES (?,?)", (key, fingerprint))
    if db.execute("SELECT fingerprint FROM bindings WHERE proposal=?", (key,)).fetchone() != (
        fingerprint,
    ):
        raise ValueError("inconsistent history or stale approval")


def _origin(db: sqlite3.Connection) -> None:
    """Verify the initial ledger and the policy it was created under."""
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bindings'"
    ).fetchone():
        raise ValueError("unverified receiver schema; create a fresh simulation")
    rows = db.execute("""SELECT l.revision,l.owners,l.draft,p.authority,p.boundary
                       FROM ledger l CROSS JOIN policy p WHERE l.generation=0""").fetchall()
    if len(rows) != 1:
        raise ValueError("inconsistent history")
    _binding(db, "", rows[0])
    _, owners, draft, _, _ = rows[0]
    if draft is not None and _target(draft) != owners:
        raise ValueError("inconsistent history: initial assignments")


def _approved(db: sqlite3.Connection, proposal: str) -> tuple[Any, ...]:
    """Recheck the approved diff and restore only its exact operation predecessor."""
    row = db.execute("SELECT * FROM approvals WHERE proposal=?", (_key(proposal),)).fetchone()
    if not row:
        raise ValueError("missing approval")
    _binding(db, proposal, row)
    _, version, _, target, data, _, inverse, _, _ = row
    if _target(data) != target:
        raise ValueError("stale approval target")
    if inverse is not None:
        predecessor = db.execute(
            """SELECT r.operation,b.owners,b.draft FROM receipts r
                   JOIN ledger b ON b.generation=r.generation-1 WHERE r.generation=?""",
            (version,),
        ).fetchone()
        if predecessor != (inverse, target, data):
            raise ValueError("inconsistent history: inverse differs from predecessor")
    return tuple(row)


def _state(db: sqlite3.Connection) -> State:
    """Resolve ownership under the same lock as the next append."""
    row = db.execute(
        "SELECT generation,revision,owners FROM ledger ORDER BY generation DESC LIMIT 1"
    ).fetchone()
    if not row:
        raise ValueError("missing current generation")
    return State(row[0], row[1], TypeAdapter(tuple[Row, ...]).validate_json(row[2], strict=True))


def _receipt(db: sqlite3.Connection, operation: str) -> Receipt | None:
    """Do not count a missing or inconsistent audit link as a successful retry."""
    row = db.execute(
        """SELECT r.operation,r.proposal,r.digest,r.generation,r.inverse_of,
        a.digest,l.draft,p.draft,l.owners,p.target, a.authority,p.authority,
        a.prior_generation,p.expected,l.revision,p.inverse_of,p.before,b.owners,p.prior_revision,b.revision
        FROM receipts r
        LEFT JOIN audit a ON a.operation=r.operation
        LEFT JOIN ledger l ON l.generation=r.generation
        LEFT JOIN approvals p ON p.proposal=r.proposal
        LEFT JOIN ledger b ON b.generation=r.generation-1 WHERE r.operation=?""",
        (operation,),
    ).fetchone()
    if row is None:
        if db.execute("SELECT 1 FROM audit WHERE operation=?", (operation,)).fetchone():
            raise ValueError("missing receipt")
        return None
    if (
        row[2] != row[5]
        or row[6] != row[7]
        or row[6] is None
        or _digest(row[6]) != row[2]
        or row[8] != row[9]
        or _target(row[6]) != row[8]
        or row[10] != row[11]
        or row[12] != row[13]
        or row[12] != row[3] - 1
        or row[14] != row[1]
        or row[15] != row[4]
        or row[16] != row[17]
        or row[18] != row[19]
    ):
        raise ValueError("inconsistent history")
    _approved(db, row[1])
    return Receipt(*row[:5])


def _history(db: sqlite3.Connection) -> tuple[Receipt, ...]:
    """Require the complete chain, including the original ledger and no orphan audit rows."""
    _origin(db)
    generations = [
        row[0] for row in db.execute("SELECT generation FROM ledger ORDER BY generation")
    ]
    audit = db.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
    if (
        not generations
        or generations != list(range(len(generations)))
        or audit != len(generations) - 1
    ):
        raise ValueError("inconsistent history")
    result: list[Receipt] = []
    for (op,) in db.execute("SELECT operation FROM receipts ORDER BY generation"):
        receipt = _receipt(db, op)
        if (
            not receipt
            or receipt.version != len(result) + 1
            or receipt.inverse_of is not None
            and (not result or receipt.inverse_of != result[-1].operation)
        ):
            raise ValueError("inconsistent history")
        result.append(receipt)
    if len(result) != audit:
        raise ValueError("inconsistent history")
    return tuple(result)


class Receiver:
    """Open by private directory. Each call obtains a new local SQLite connection."""

    def __init__(self, root: Path, fault: Callable[[str], None] = lambda _: None) -> None:
        """Use a new private root on initialization, or an existing receiver on recovery."""
        self.root = root
        self.file = root / "simulation.sqlite"
        self.fault = fault

    @contextmanager
    def _transaction(self, *, creating: bool = False) -> Iterator[sqlite3.Connection]:
        """Serialize compare-and-append with replay in a single transaction."""
        if self.root.is_symlink() or self.file.is_symlink() or not self.file.is_file():
            raise ValueError("missing or unsafe receiver")
        with closing(connect_sqlite(self.file, synchronous="FULL", isolation_level=None)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not creating:
                    _history(db)
                yield db
                if db.total_changes:
                    _history(db)

    def initialize(
        self, s: Scenario, authority: str, *, prior: tuple[Scenario, bytes] | None = None
    ) -> None:
        """Freeze the incumbent even when it is no longer eligible for reversal."""
        _key(authority)
        old = incumbent(s.part)
        initial = None
        if prior:
            previous, initial = prior
            historic = readback(previous, initial)
            if (
                not historic.complete
                or _boundary(previous) != _boundary(s)
                or proposed(historic).index() != old.index()
            ):
                raise ValueError("wrong prior draft")
        else:
            for r in search(s).alternatives:
                if r.complete and proposed(r).index() == old.index():
                    initial = export(s, r)
                    break
        self.root.mkdir(mode=0o700)
        self.file.touch(mode=0o600, exist_ok=False)
        with self._transaction(creating=True) as db:
            db.execute("CREATE TABLE superseded (prior TEXT PRIMARY KEY, replacement TEXT UNIQUE)")
            db.execute(
                "CREATE TABLE bindings (proposal TEXT PRIMARY KEY, fingerprint TEXT NOT NULL)"
            )
            db.execute("CREATE TABLE policy (authority TEXT, boundary BLOB)")
            db.execute("""CREATE TABLE ledger (generation INTEGER PRIMARY KEY,
                       revision TEXT UNIQUE, owners BLOB, draft BLOB)""")
            db.execute("""CREATE TABLE approvals(proposal TEXT PRIMARY KEY, expected INTEGER,
                       before BLOB,target BLOB,draft BLOB,authority TEXT,inverse_of TEXT,
                       prior_revision TEXT,boundary BLOB)""")
            db.execute("""CREATE TABLE receipts(operation TEXT PRIMARY KEY,proposal TEXT UNIQUE,
                       digest TEXT,generation INTEGER UNIQUE,inverse_of TEXT)""")
            db.execute("""CREATE TABLE audit(operation TEXT PRIMARY KEY, digest TEXT,authority TEXT,
                       prior_generation INTEGER)""")
            _binding(
                db,
                "",
                (s.part.scope.baseline, _serialize(old.rows), initial, authority, _boundary(s)),
                create=True,
            )
            db.execute("INSERT INTO policy VALUES (?,?)", (authority, _boundary(s)))
            db.execute(
                "INSERT INTO ledger VALUES (0,?,?,?)",
                (s.part.scope.baseline, _serialize(old.rows), initial),
            )

    def current(self) -> State:
        """Inspect the latest committed owners independently of an operation replay."""
        with self._transaction() as db:
            return _state(db)

    def history(self) -> tuple[Receipt, ...]:
        """Read every operation, refusing gaps in the audit."""
        with self._transaction() as db:
            return _history(db)

    def receipt(self, operation: str) -> Receipt | None:
        """Reopen a committed operation after a lost acknowledgement."""
        with self._transaction() as db:
            return _receipt(db, _key(operation))

    def _approve(
        self,
        db: sqlite3.Connection,
        s: Scenario,
        data: bytes,
        proposal: str,
        authority: str,
        inverse: str | None,
    ) -> None:
        """Bind immutable reviewed bytes, authority and observed ownership together."""
        current = _state(db)
        self._active(db, proposal)
        if db.execute("SELECT * FROM policy").fetchone() != (authority, _boundary(s)):
            raise ValueError("unauthorized decision or mismatched market")
        checked = readback(s, data)
        if not checked.complete:
            raise ValueError("cannot approve a partial draft")
        if _target(data) != _serialize(proposed(checked).rows):
            raise ValueError("draft differs from checked assignments")
        if not inverse and (
            s.part.scope.baseline != current.revision or incumbent(s.part).rows != current.owners
        ):
            raise ValueError("stale revision or owners")
        if db.execute("SELECT 1 FROM ledger WHERE revision=?", (_key(proposal),)).fetchone():
            raise ValueError("revision already used")
        expected = (
            proposal,
            current.version,
            _serialize(current.owners),
            _serialize(proposed(checked).rows),
            data,
            authority,
            inverse,
            current.revision,
            _boundary(s),
        )
        existing = db.execute("SELECT * FROM approvals WHERE proposal=?", (proposal,)).fetchone()
        if existing and existing != expected:
            raise ValueError("changed proposal requires new approval")
        if not existing:
            self.fault("before-approval")
            db.execute("INSERT INTO approvals VALUES (?,?,?,?,?,?,?,?,?)", expected)
            _binding(db, proposal, expected, create=True)
            self.fault("after-approval")
        if _approved(db, proposal) != expected:
            raise ValueError("approval readback failed")

    def approve(self, s: Scenario, data: bytes, proposal: str, authority: str) -> None:
        """Approve a complete, verified draft against this exact incumbent."""
        with self._transaction() as db:
            self._approve(db, s, data, proposal, authority, None)

    @staticmethod
    def _active(db: sqlite3.Connection, proposal: str) -> None:
        """An overridden proposal cannot be republished or newly applied."""
        if db.execute("SELECT 1 FROM superseded WHERE prior=?", (_key(proposal),)).fetchone():
            raise ValueError("approval superseded")

    def override(
        self, s: Scenario, data: bytes, prior: str, replacement: str, authority: str
    ) -> None:
        """Approve a fresh checked fork and withdraw the prior approval in one transaction."""
        with self._transaction() as db:
            existing = db.execute(
                "SELECT replacement FROM superseded WHERE prior=?", (_key(prior),)
            ).fetchone()
            original = db.execute(
                "SELECT expected,authority FROM approvals WHERE proposal=?", (prior,)
            ).fetchone()
            if (
                original != (_state(db).version, authority)
                or prior == replacement
                or (existing and existing != (replacement,))
            ):
                raise ValueError("stale or unauthorized override")
            if (
                not existing
                and db.execute(
                    "SELECT 1 FROM approvals WHERE proposal=?", (_key(replacement),)
                ).fetchone()
            ):
                raise ValueError("override requires a new proposal")
            self._approve(db, s, data, replacement, authority, None)
            if not existing:
                self.fault("before-withdrawal")
                db.execute("INSERT INTO superseded VALUES (?,?)", (prior, replacement))
                self.fault("after-withdrawal")
                if db.execute(
                    "SELECT replacement FROM superseded WHERE prior=?", (prior,)
                ).fetchone() != (replacement,):
                    raise ValueError("withdrawal readback failed")

    def _path(self, proposal: str) -> Path:
        """Derive an opaque export filename inside the receiver."""
        return self.root / (_digest(_key(proposal).encode()) + ".json")

    def publish(self, proposal: str) -> Path:
        """Stage privately and link a complete file without replacing earlier exports."""
        with self._transaction() as db:
            self._active(db, proposal)
            data = _approved(db, proposal)[4]
            final = self._path(proposal)
            with NamedTemporaryFile(dir=self.root) as staged:
                self.fault("before-stage")
                staged.write(data)
                staged.flush()
                os.fsync(staged.fileno())
                self.fault("after-stage")
                if Path(staged.name).read_bytes() != data:
                    raise ValueError("staging mismatch")
                self.fault("before-publish")
                try:
                    os.link(staged.name, final)
                except FileExistsError:
                    if final.is_symlink() or not final.is_file() or final.read_bytes() != data:
                        raise ValueError("mismatched export") from None
                self.fault("after-publish")
            return final

    def apply(self, proposal: str, operation: str, data: bytes) -> Receipt:
        """Replay first, otherwise compare and append the change, receipt and audit together."""
        digest = _digest(data)
        with self._transaction() as db:
            old = _receipt(db, _key(operation))
            if old:
                if old.proposal != proposal or old.digest != digest:
                    raise ValueError("operation payload changed")
                return old
            self._active(db, proposal)
            current = _state(db)
            row = _approved(db, proposal)
            _, expected, before, target, draft, authority, inverse, revision, boundary = row
            if (
                expected != current.version
                or revision != current.revision
                or before != _serialize(current.owners)
                or draft != data
                or target != _target(data)
                or db.execute("SELECT * FROM policy").fetchall() != [(authority, boundary)]
            ):
                raise ValueError("stale approval or changed payload")
            path = self._path(proposal)
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise ValueError("missing or changed publication")
            version = current.version + 1
            self.fault("before-generation")
            db.execute("INSERT INTO ledger VALUES (?,?,?,?)", (version, proposal, target, data))
            self.fault("after-generation")
            self.fault("before-receipt")
            db.execute(
                "INSERT INTO receipts VALUES (?,?,?,?,?)",
                (operation, proposal, digest, version, inverse),
            )
            self.fault("after-receipt")
            self.fault("before-audit")
            db.execute(
                "INSERT INTO audit VALUES (?,?,?,?)", (operation, digest, authority, expected)
            )
            self.fault("after-audit")
            receipt = _receipt(db, operation)
            if receipt is None or _serialize(_state(db).owners) != target:
                raise ValueError("failed receipt readback")
        self.fault("after-commit")
        return receipt

    def by_proposal(self, proposal: str) -> Receipt | None:
        """Recover the original operation when only its proposal ID is available."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT operation FROM receipts WHERE proposal=?", (_key(proposal),)
            ).fetchone()
            return None if row is None else _receipt(db, row[0])

    def prepare_inverse(
        self, prior: Scenario, operation: str, proposal: str, authority: str
    ) -> bytes:
        """Approve an inverse to a verified prior policy without rewriting either state."""
        with self._transaction() as db:
            receipt = _receipt(db, _key(operation))
            current = _state(db)
            if (
                receipt is None
                or current.version != receipt.version
                or current.revision != receipt.proposal
            ):
                raise ValueError("intervening revision or missing operation")
            row = db.execute(
                "SELECT draft,owners FROM ledger WHERE generation=?", (receipt.version - 1,)
            ).fetchone()
            if not row or row[0] is None:
                raise ValueError("prior generation not independently verified")
            data: bytes = row[0]
            validated = readback(prior, data)
            if _serialize(proposed(validated).rows) != row[1]:
                raise ValueError("prior assignment mismatch")
            self._approve(db, prior, data, proposal, authority, operation)
            return data
