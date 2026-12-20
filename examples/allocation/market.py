"""Private account-frequency proxy. All service, owner and monetary facts are synthetic."""

import csv
import io
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random
from typing import Any

from examples.public_inputs import CRM, pinned, pipeline

from .inputs import Account, Control, Seller, Slice, freeze
from .scope import Scope

ARCHIVE = "ae54b46d9100a0c0897af0f5844daa243f882a297166666e55f1678e30775056"
type Pair = tuple[str, str | None]


@dataclass(frozen=True)
class Proxy:
    """Opportunity keys reconcile to exactly one group or the missing-account ledger."""

    source: str
    seed: int
    groups: tuple[tuple[str, tuple[str, ...]], ...]
    missing: tuple[str, ...]
    part: Slice


def _build(pairs: tuple[Pair, ...], source: str, seed: int, sellers: int) -> Proxy:
    """Generate stable tokens and preserve skew before introducing synthetic supply."""
    if type(seed) is not int or type(sellers) is not int or not 1 <= sellers <= 100:
        raise ValueError("invalid seed or seller count")
    if any(
        type(k) is not str
        or not k.strip()
        or (v is not None and (type(v) is not str or not v.strip()))
        for k, v in pairs
    ) or len(set(k for k, _ in pairs)) != len(pairs):
        raise ValueError("invalid opportunity or account key")
    census = Counter(v for _, v in pairs if v is not None)
    if not census:
        raise ValueError("no known groups")
    if source == CRM and (
        len(pairs),
        len(census),
        sum(census.values()),
        sum(n * n for n in census.values()),
    ) != (8800, 85, 7375, 712135):
        raise ValueError("CRM roster control mismatch")
    rng = Random(seed)
    names = sorted(census)
    rng.shuffle(names)
    records = list(sorted(pairs))
    rng.shuffle(records)
    by_name: dict[str, list[str]] = defaultdict(list)
    missing = []
    for i, (_, name) in enumerate(records):
        key = f"o{i:08}"
        if name is None:
            missing.append(key)
        else:
            by_name[name].append(key)
    groups = tuple((f"a{i:08}", tuple(by_name[name])) for i, name in enumerate(names))
    if any(len(keys) != census[name] for (_, keys), name in zip(groups, names, strict=True)):
        raise ValueError("source membership mismatch")
    if sum(len(keys) for _, keys in groups) + len(missing) != len(pairs):
        raise ValueError("unreconciled opportunity")
    start = datetime(2027, 1, 1, tzinfo=UTC)
    end = start + timedelta(days=7)
    staff = tuple(f"s{i:03}" for i in range(sellers))
    scope = Scope(
        market="proxy",
        decision="trial",
        planner="ops",
        mode="direct",
        pool=staff,
        baseline="synthetic",
        cutoff=start,
        start=start,
        end=end,
    )

    def fields(key: str) -> dict[str, Any]:
        """Only generated IDs appear in the planning relations."""
        return dict(
            key=key,
            source=source,
            source_key=key,
            revision=f"seed-{seed}",
            observed=start,
            available=start,
            start=start,
            end=end,
        )

    supply = tuple(
        Seller(
            **fields(x),
            minutes=2400,
            eligible=True,
            regions=(f"r{i % 4}",),
            ramp_bp=10000 if i % 5 else 7500,
        )
        for i, x in enumerate(staff)
    )
    data = []
    potential = demand = installed = 0
    for key, ids in groups:
        estimate = rng.randint(100, 10000)
        amount = rng.randint(0, 2000)
        minutes = 15 * len(ids)
        demand += minutes
        installed += amount
        potential += estimate
        index = rng.randrange(sellers)
        data.append(
            Account(
                **fields(key),
                site=f"site-{key}",
                minutes=minutes,
                installed=amount,
                potential=estimate,
                low=estimate * 3 // 4,
                high=estimate * 5 // 4,
                geography=f"r{index % 4}",
                status="continuing",
                prior_owner=staff[index],
                baseline="synthetic",
            )
        )
    control = Control(
        start=start,
        end=end,
        accounts=tuple(key for key, _ in groups),
        sellers=staff,
        territories=(),
        installed=installed,
        potential=potential,
        demand=demand,
        capacity=sum(1800 if i % 5 == 0 else 2400 for i in range(sellers)),
    )
    (part,) = freeze(scope, (*data, *supply), (control,))
    return Proxy(source, seed, groups, tuple(missing), part)


def synthetic(pairs: tuple[Pair, ...], *, seed: int = 42, sellers: int = 10) -> Proxy:
    """Run the generated control without a public-data claim."""
    return _build(pairs, "synthetic", seed, sellers)


def from_pin(path: Path, *, seed: int = 42, sellers: int = 10) -> Proxy:
    """Check Kaggle v1, innocentmfa CRM sales opportunities, before accessing any rows."""
    if path.parent.is_symlink():
        raise ValueError("unsafe input directory")
    data = pipeline(pinned(path, 145940, ARCHIVE))
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    expected = (
        "opportunity_id,sales_agent,product,account,deal_stage,engage_date,close_date,close_value"
    )
    if next(reader, None) != expected.split(","):
        raise ValueError("unexpected pipeline schema")
    pairs = []
    for row in reader:
        if len(row) != 8:
            raise ValueError("malformed record")
        pairs.append((row[0], row[3] or None))
    return _build(tuple(pairs), CRM, seed, sellers)
