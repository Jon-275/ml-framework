"""Simulate monitoring incidents without a live registry or training service."""

import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

from ml_contracts import canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_framework.monitoring import Observation

from examples.drift_policy import Review, assess
from examples.drift_policy import Revision as Revision

START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
SHIFT = {"confirmed": 12, "missed": 9, "false": 10, "delayed": 0}
STEPS = {
    "confirmed": ("confirm", "approve", "cancel", "restore"),
    "false": ("dismiss",),
    "missed": ("discover",),
}
INCUMBENT = "synthetic-1"


def initialize(db: sqlite3.Connection) -> None:
    """Create a fresh, isolated rehearsal with only synthetic model names."""
    db.executescript("""
    CREATE TABLE reports(scenario TEXT,day INTEGER,revision TEXT,data TEXT,
        PRIMARY KEY(scenario,day));
    CREATE TABLE alerts(scenario TEXT,kind TEXT,PRIMARY KEY(scenario,kind));
    CREATE TABLE events(scenario TEXT,action TEXT,PRIMARY KEY(scenario,action));
    CREATE TABLE requests(scenario TEXT PRIMARY KEY,state TEXT);
    CREATE TABLE simulation(incumbent TEXT,preview TEXT);
    """)
    db.execute("INSERT INTO simulation VALUES(?,?)", (INCUMBENT, INCUMBENT))
    db.commit()


def point(i: int, score: float, start: datetime) -> Observation:
    """Create a score with a fixed 30-day horizon."""
    return Observation(key=f"PRIVATE-{i}", scored_at=start, score=score, mature_at=start + 30 * DAY)


def revision(i: int, day: int, actual: int | None) -> Revision:
    """Create one outcome revision under the original score identity."""
    return Revision(
        key=f"PRIVATE-{i}", scored_at=START, recorded_at=START + day * DAY, actual=actual
    )


def history() -> tuple[Revision, ...]:
    """Delay one outcome, correct it, withdraw it and replace it."""
    return (
        *(revision(i, 30, 0) for i in range(1, 100)),
        revision(0, 31, 0),
        revision(0, 32, 1),
        revision(0, 33, None),
        revision(0, 34, 0),
    )


def _evidence(scenario: str, day: int) -> tuple[Review, str, str]:
    """Compute aggregate counts and a pin of exactly the visible source revision."""
    if scenario not in SHIFT or type(day) is not int or day not in range(30, 35):
        raise ValueError("unknown fixture")
    before = tuple(point(i, 0.1, START - 31 * DAY) for i in range(100))
    current = tuple(point(i, 0.2 if i < SHIFT[scenario] else 0.1, START) for i in range(100))
    changes = history() if scenario == "delayed" else tuple(revision(i, 30, 0) for i in range(100))
    cutoff = START + day * DAY
    review = assess(before, current, changes, as_of=cutoff)
    if (
        review.authorized
        or review.immature + review.missing + review.unknown + review.zeros + review.ones
        != review.current
    ):
        raise ValueError("unreconciled review")
    visible = sorted(r.digest() for r in changes if r.recorded_at <= cutoff)
    pin = canonical_digest(
        [
            INCUMBENT,
            scenario,
            review.policy,
            [r.digest() for r in before],
            [r.digest() for r in current],
            [v for v in visible],
        ]
    )
    return review, pin, json.dumps(asdict(review), default=str, sort_keys=True, allow_nan=False)


def record(db: sqlite3.Connection, scenario: str, day: int) -> Review:
    """Preserve each cutoff and issue at most one alert of each kind per scenario."""
    review, pin, data = _evidence(scenario, day)
    with db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute(
            "SELECT revision,data FROM reports WHERE scenario=? AND day=?", (scenario, day)
        ).fetchone()
        checks = (("drift", review.drift == "review"), ("gap", review.gap_review))
        if saved is not None:
            if saved != (pin, data):
                raise ValueError("conflicting review")
            for kind, raised in checks:
                if (
                    raised
                    and not db.execute(
                        "SELECT 1 FROM alerts WHERE scenario=? AND kind=?", (scenario, kind)
                    ).fetchone()
                ):
                    raise ValueError("missing alert")
            return review
        db.execute("INSERT INTO reports VALUES(?,?,?,?)", (scenario, day, pin, data))
        for kind, raised in checks:
            if raised:
                db.execute("INSERT OR IGNORE INTO alerts VALUES(?,?)", (scenario, kind))
    return review


def transition(db: sqlite3.Connection, scenario: str, action: str) -> None:
    """Advance a scripted incident once, using independent synthetic ground truth."""
    sequence = STEPS.get(scenario, ())
    if action not in sequence:
        raise ValueError("unavailable simulation step")
    review, pin, data = _evidence(scenario, 30)
    with db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute(
            "SELECT revision,data FROM reports WHERE scenario=? AND day=30", (scenario,)
        ).fetchone()
        alerts = db.execute("SELECT kind FROM alerts WHERE scenario=?", (scenario,)).fetchall()
        if (
            saved != (pin, data)
            or review.gap_review
            or review.drift == "insufficient"
            or (scenario == "missed" and (alerts or review.drift != "below"))
            or (scenario != "missed" and (alerts != [("drift",)] or review.drift != "review"))
        ):
            raise ValueError("unverified incident")
        past = tuple(
            r[0]
            for r in db.execute(
                "SELECT action FROM events WHERE scenario=? ORDER BY rowid", (scenario,)
            )
        )
        if past != sequence[: len(past)]:
            raise ValueError("inconsistent history")
        if scenario == "confirmed":
            expected = []
            if "approve" in past:
                expected.append(("canceled" if "cancel" in past else "queued",))
            saved_queue = db.execute(
                "SELECT state FROM requests WHERE scenario=?", (scenario,)
            ).fetchall()
            preview = "candidate" if "approve" in past and "restore" not in past else INCUMBENT
            if saved_queue != expected or db.execute("SELECT * FROM simulation").fetchall() != [
                (INCUMBENT, preview)
            ]:
                raise ValueError("inconsistent simulation")
        if action in past:
            return
        if action != sequence[len(past)]:
            raise ValueError("invalid order")
        db.execute("INSERT INTO events VALUES(?,?)", (scenario, action))
        if action == "approve":
            db.execute("INSERT INTO requests VALUES(?,'queued')", (scenario,))
            db.execute("UPDATE simulation SET preview='candidate'")
        elif action == "cancel":
            if (
                db.execute(
                    "UPDATE requests SET state='canceled' WHERE scenario=? AND state='queued'",
                    (scenario,),
                ).rowcount
                != 1
            ):
                raise ValueError("invalid request")
        elif action == "restore":
            if (
                db.execute(
                    "UPDATE simulation SET preview=incumbent "
                    "WHERE incumbent=? AND preview='candidate'",
                    (INCUMBENT,),
                ).rowcount
                != 1
            ):
                raise ValueError("incorrect preview")


def rehearse(db: sqlite3.Connection) -> dict[str, int | bool]:
    """Reopen three decisions by ID and count the resulting records."""
    initialize(db)
    for name in SHIFT:
        record(db, name, 30)
    for day in range(31, 35):
        record(db, "delayed", day)
    record(db, "confirmed", 31)
    for _ in range(2):
        for name, actions in STEPS.items():
            for action in actions:
                transition(db, name, action)
        record(db, "confirmed", 30)
    if db.execute("SELECT * FROM simulation").fetchall() != [(INCUMBENT, INCUMBENT)]:
        raise ValueError("incorrect incumbent")
    events = [r[0] for r in db.execute("SELECT action FROM events")]
    alerts = [r[0] for r in db.execute("SELECT kind FROM alerts")]
    requests = [r[0] for r in db.execute("SELECT state FROM requests")]
    return dict(
        reports=db.execute("SELECT count(*) FROM reports").fetchone()[0],
        missed=events.count("discover"),
        dismissed=events.count("dismiss"),
        requests=len(requests),
        canceled=requests.count("canceled"),
        restored=events.count("restore"),
        queued=requests.count("queued"),
        drift=alerts.count("drift"),
        gaps=alerts.count("gap"),
        authorized=False,
    )


def main() -> int:
    """Run in memory and release only aggregate rehearsal counts."""
    try:
        with closing(connect_sqlite(":memory:")) as db:
            report = rehearse(db)
    except (ValueError, TypeError, sqlite3.Error, RuntimeError, OSError):
        print("Shadow rehearsal stopped. Check the synthetic evidence.", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
