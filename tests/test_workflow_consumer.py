"""Disposable receiver for sealed probability rows, outside every product package."""

import json
import math
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest
from examples.allocation import client
from examples.allocation.joint import search
from examples.allocation.proposal import Receiver
from examples.allocation.units import build_units

CUTOFF = "2027-01-01T00:00:00Z"


@dataclass(frozen=True)
class Handoff:
    """Private fixture manifest with no capacity, assignment or account interval fields."""

    rows: tuple[tuple[str, float], ...]
    run: str
    model: str
    excluded: tuple[tuple[str, str], ...]
    cutoff: str
    horizon_days: int
    unit: str = "renewal_probability"
    uncertainty: str = "population_only"
    generation: int = 0

    def digest(self) -> str:
        """Bind contract, prediction keys, values, exclusions and upstream identities."""
        wire = json.dumps(asdict(self), sort_keys=True, allow_nan=False).encode()
        return sha256(wire).hexdigest()


def score_sites(tmp_path: Path) -> Handoff:
    """Generate synthetic, keyed, label-free scores with the actual application."""
    from ml_contracts.scoring import ScoredBatch
    from ml_contracts.workflow import WorkflowSpec
    from ml_delivery import intake
    from ml_delivery.workflow_model import fit_bundle
    from ml_delivery.workflow_score import score

    raw = json.loads((Path(__file__).parent / "fixtures/workflow/renewal.json").read_bytes())
    training = WorkflowSpec.model_validate_json(json.dumps(raw))
    intake.init_decision(tmp_path / "fit", rows=1500)
    bundle = fit_bundle(training, (tmp_path / "fit/example.csv").read_bytes())
    pin = sha256(bundle).hexdigest()
    data = raw["data"]
    data.update(
        source="sites.csv",
        cutoff=CUTOFF,
        target=None,
        positive=None,
        mature_at=None,
        expected_rows=4,
        totals=[],
        fields=data["fields"][:-1],
    )
    raw.update(
        mode="score",
        split={"strategy": "batch"},
        model={"task": "classification", "artifact_run": "fit"},
        evaluation={"primary": None, "baseline": None},
    )
    spec = WorkflowSpec.model_validate_json(json.dumps(raw))
    sites = (("D", 10), ("B", 70), ("C", 30), ("A", 90))
    csv = "Account,Date,Sessions,Known\n" + "".join(
        f"{site},{CUTOFF},{value},{CUTOFF}\n" for site, value in sites
    )
    panel = score(spec, csv.encode(), fit_spec=training, bundle=bundle, model_digest=pin)
    saved = ScoredBatch.model_validate_json(panel)
    assert saved.model_digest == pin and saved.config_id == spec.digest()
    assert saved.source_digest == sha256(csv.encode()).hexdigest()
    assert all(row.unit == row.key for row in saved.rows)
    assert spec.purpose.horizon_hours == 24
    return Handoff(
        tuple((r.key, r.probability) for r in saved.rows),
        sha256(panel).hexdigest(),
        pin,
        (("E", "missing_features"),),
        data["cutoff"],
        1,
    )


def project(batch: Handoff, expected: str) -> dict[str, int | None]:
    """Apply this receiver's synthetic rank-to-points rule only after full reconciliation."""
    if (
        batch.digest() != expected
        or batch.cutoff != CUTOFF
        or batch.horizon_days != 1
        or batch.generation != 0
        or batch.unit != "renewal_probability"
        or batch.uncertainty != "population_only"
        or batch.excluded != (("E", "missing_features"),)
    ):
        raise ValueError("incompatible transfer")
    keys = {json.dumps([k]): k for k in "ABCD"}
    if (
        len(batch.rows) != len(keys)
        or {k for k, _ in batch.rows} != keys.keys()
        or any(not math.isfinite(v) or not 0 <= v <= 1 for _, v in batch.rows)
    ):
        raise ValueError("incomplete or invalid batch")
    ranked = sorted(batch.rows, key=lambda pair: (-pair[1], pair[0]))
    result: dict[str, int | None] = {k: None for k, _ in batch.excluded}
    result.update({keys[k]: points for (k, _), points in zip(ranked, (9, 7, 3, 1), strict=True)})
    return result


def swap(tmp_path: Path, batch: Handoff, expected: str) -> None:
    """Keep all constraints, review, approval, publication and inverse in the fixture."""
    points = project(batch, expected)
    base = client.sample()
    accounts = tuple(a.model_copy(update={"potential": points[a.key]}) for a in base.part.accounts)
    assert all(a.low is None and a.high is None for a in accounts)
    assert {k for k, v in points.items() if v is None} == {"E"}
    part = base.part.model_copy(update={"accounts": accounts})
    scenario = replace(base, part=part, graph=build_units(part))
    one = search(replace(scenario, max_moves=1)).joint
    assert one.complete and one.moves == 0 and one.deviation == Fraction(3, 10)
    data = client.pack(scenario, "swap", 0)
    checked = client.read(scenario, data, "swap", 0)
    assert checked.diff.moves == ("B", "D") and checked.result.deviation == 0
    assert dict(checked.result.coverage.loads) == {"X": 120, "Y": 120}
    path = tmp_path / "receiver"
    result = client.rehearse(path, scenario, data, "swap")
    assert result.counts == {"suppressed": 4}
    assert result.restored and result.generations == (1, 2)
    receiver = Receiver(path)
    with pytest.raises(ValueError, match="intervening revision"):
        receiver.prepare_inverse(scenario, "forward", "late", "fixture-reviewer")
    assert len(receiver.history()) == 2 and receiver.current().version == 2


def test_handoff(tmp_path: Path) -> None:
    """Exercise the historical import surface before reading the current handoff."""
    from tests.test_consumer_interfaces import exercise_imports

    exercise_imports(True)
    batch = score_sites(tmp_path)
    swap(tmp_path, batch, batch.digest())
