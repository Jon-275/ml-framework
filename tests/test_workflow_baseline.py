"""Read back real synthetic legacy runs. Only freeze reviewed, stable comparison fields."""

import csv
import hashlib
import inspect
import json
import math
import subprocess
import sys
from collections.abc import Iterable
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from operator import attrgetter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ml_adapters.forecast_predictions import ForecastStore
from ml_contracts import canonical_digest
from ml_delivery import assessment
from ml_delivery.cli import main
from ml_framework.algorithm_catalog import resolve
from pydantic import JsonValue

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def membership(keys: Iterable[str]) -> dict[str, JsonValue]:
    """Bind an ordered cohort, without retaining row identifiers in the golden record."""
    values = list(keys)
    assert len(values) == len(set(values))
    return {"rows": len(values), "keys": canonical_digest([*values])}


def inventory() -> dict[str, JsonValue]:
    """Derive signatures from callers rather than trusting the saved list of signatures."""
    signatures: dict[str, JsonValue] = {}
    with (FIXTURES / "calls-1.0.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            fn = attrgetter(row["name"])(import_module(row["module"]))
            params = inspect.signature(fn).parameters.values()
            plain = [v.replace(annotation=inspect.Parameter.empty) for v in params]
            signatures[row["module"] + "." + row["name"]] = str(inspect.Signature(plain))
    assert len(signatures) == 128
    additions: dict[str, JsonValue] = {}
    for module, entries in (
        (
            "ml_delivery.intake",
            "export_scores inspect_data freeze_data load_decision plan_decision",
        ),
        ("ml_delivery.brief", "audit_brief"),
        ("ml_framework.assessment", "compare"),
        ("ml_delivery.runner", "run_experiment"),
    ):
        for entry in entries.split():
            fn = getattr(import_module(module), entry)
            plain = [
                v.replace(annotation=inspect.Parameter.empty)
                for v in inspect.signature(fn).parameters.values()
            ]
            additions[f"{module}.{entry}"] = str(inspect.Signature(plain))
    aliases: dict[str, JsonValue] = {}
    for name in ["logistic_regression", "sklearn.logistic-regression", "logistic-regression"]:
        aliases[name] = resolve(name, "classification")[0].id
    dist = json.loads((ROOT / "engineering/distribution.json").read_bytes())
    return {
        "calls": canonical_digest(signatures),
        "workflow_calls_1_4": additions,
        "aliases": aliases,
        "imports": hashlib.sha256((FIXTURES / "consumer-imports.csv").read_bytes()).hexdigest(),
        "distributions": {
            name: canonical_digest(
                {k: v for k, v in dist["artifacts"].items() if k.startswith(name + "/")}
            )
            for name in ("direct", "rebuilt")
        },
    }


def _cli(workspace: Path, *args: str) -> str:
    """Invoke the existing parser and dispatch. Preserve all ordinary failure behavior."""
    out = StringIO()
    with redirect_stdout(out):
        assert main(["--workspace", str(workspace), *args]) == 0
    return out.getvalue()


def _evidence(run: dict[str, Any], threshold: float) -> dict[str, JsonValue]:
    """Freeze the estimand separately from its artifact-dependent random stream."""
    d = run["decision"]
    gain = d["gain"]
    assert gain["resamples"] == 1000 and gain["alpha"] == 0.05
    assert (gain["lower_bound"] >= threshold) == (d["status"] == "eligible")
    return dict(
        metric=gain["metric"],
        candidate=run["candidate"]["score"],
        baseline=run["baseline"]["score"],
        gain=gain["gain"],
        events=gain["events"],
        units=gain["units"],
        threshold=threshold,
        verdict=d["status"],
        reason=d["reason"],
        interval="one-sided 95% paired linear capped",
        draws=gain["resamples"],
    )


def _renewal(w: Path) -> dict[str, JsonValue]:
    """Check the exported partitions and reconstruct AP and ROC AUC on validation only."""
    _cli(w, "init", "--example", "renewal-review", "--rows", "1500")
    d = w / "decisions/renewal-review"
    source = d / "example.csv"
    inputs = ("--mapping", str(d / "fields.json"), "--input", str(source))
    checks = json.loads(_cli(w, "inspect-data", *inputs))
    assert checks["valid_rows"] == 1500 and not checks["issues"]
    _cli(w, "freeze-data", *inputs, "--snapshot", "train")
    _cli(w, "profile-data", "--snapshot", "train", "--task", "classification")
    args = (
        "run",
        "--model",
        str(d / "models/renewal.json"),
        "--policy",
        str(d / "policies/renewal.json"),
        "--snapshot",
        "train",
        "--run-id",
        "fit",
    )
    run = json.loads(_cli(w, *args))
    assert run == json.loads(_cli(w, *args))
    dest = w / "export"
    exported = _cli(
        w, "export-scores", "--decision", str(d), "--run-id", "fit", "--destination", str(dest)
    )
    manifest = json.loads(exported)
    assert manifest == json.loads((dest / "manifest.json").read_bytes())
    assert manifest["prediction_digest"] == run["prediction_digest"]
    assert "sampling unit was not recorded" in (dest / "comparison.md").read_text()
    with source.open() as f:
        labels = {r["Account"]: int(r["Renewed"]) for r in csv.DictReader(f)}
    with (dest / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    parts: dict[str, JsonValue] = {}
    for name, count in manifest["partitions"].items():
        members = membership(r["row_key"] for r in rows if r["partition"] == name)
        assert members["rows"] == count
        parts[name] = members
    panel = [
        (float(r["score"]), labels[json.loads(r["row_key"])[0]])
        for r in rows
        if r["partition"] == "validation"
    ]
    pos = [s for s, y in panel if y]
    neg = [s for s, y in panel if not y]
    auc = sum((s > n) + 0.5 * (s == n) for s in pos for n in neg) / len(pos) / len(neg)
    ap = sum(sum(y for s, y in panel if s >= v) / sum(s >= v for s, _ in panel) for v in pos) / len(
        pos
    )
    assert math.isclose(auc, run["candidate"]["score"], rel_tol=1e-12)
    assert run["usable_resamples"] == 1000
    # Reference rank implementation uses midranks on each entire paired draw.
    from scipy.stats import rankdata

    material = {
        "panel": run["candidate"]["panel_digest"],
        "candidate": run["artifact_sha256"],
        "reference": run["baseline_sha256"],
    }
    seed = int(canonical_digest({"bootstrap": material})[:16], 16)
    scores, truth = np.array(panel).T
    draws = np.random.default_rng(seed).integers(0, len(panel), (1000, len(panel)))
    observed = truth[draws]
    n = observed.sum(axis=1)
    ranks = rankdata(scores[draws], axis=1)
    gains = ((ranks * observed).sum(axis=1) - n * (n + 1) / 2) / (n * (len(panel) - n)) - 0.5
    assert np.isfinite(gains).all()
    assert float(np.quantile(gains, 0.05)) == pytest.approx(run["decision"]["gain"]["lower_bound"])
    return {
        **_evidence(
            run, json.loads((d / "policies/renewal.json").read_bytes())["minimum_improvement"]
        ),
        "input": run["logical_data_digest"],
        "partitions": parts,
        "split": run["split_digest"],
        "average_precision": ap,
        "positive_rows": len(pos),
    }


def forecast_membership(rows: pd.DataFrame) -> dict[str, JsonValue]:
    """Identify the ordered meter, forecast origin and target time for each row."""
    # DuckDB displays the same instants in the session's time zone.
    origins = rows.cutoff.dt.tz_convert("UTC")
    targets = rows.ds.dt.tz_convert("UTC")
    return membership(
        f"{meter}|{origin.isoformat()}|{target.isoformat()}"
        for meter, origin, target in zip(rows.unique_id, origins, targets, strict=True)
    )


def _electricity(w: Path, hours: int) -> dict[str, JsonValue]:
    """Verify the saved forecast grid and its independent meter-weighted losses."""
    (run,) = json.loads(
        _cli(
            w,
            "forecast-demo",
            "--series",
            "3",
            "--periods",
            "1008",
            "--horizon",
            str(hours),
            "--run-prefix",
            f"h{hours}",
            "--algorithms",
            "autoarima",
        )
    )
    store = ForecastStore(w / "analytics.duckdb")
    rows = store.read(run["model_id"], run["model_version"], run["run_id"])
    assert store.digest(rows) == run["prediction_digest"]
    for column, method in (("prediction", "candidate"), ("baseline", "baseline")):
        errors = (rows[column] - rows.actual).abs() / rows.scale
        assert errors.groupby(rows.unique_id).mean().mean() == pytest.approx(run[method]["score"])
    return {
        **_evidence(
            run,
            json.loads(next((w / "contracts").glob("*.policy.json")).read_bytes())[
                "minimum_improvement"
            ],
        ),
        "validation": forecast_membership(rows),
        "audit": run["audit_rows_reserved"],
        "training": [f["training_rows"] for f in run["candidate"]["folds"]],
        "excluded": run["candidate"]["excluded_zero_scale_series"],
    }


def _audit(w: Path) -> dict[str, JsonValue]:
    """Verify repeated presentations neither change receipts nor release the claim."""
    plan, rows = assessment.example()
    frozen = assessment.freeze(w, plan)
    result = assessment.evaluate(w, frozen, rows)
    digest = result.digest()
    assert assessment.inspect_result(w, digest) == result
    report = _cli(w, "report", "--candidate", digest)
    assert "0.2275" in report and report == _cli(w, "report", "--candidate", digest)
    assert assessment.inspect_result(w, digest) == result
    with pytest.raises(ValueError, match="already consumed"):
        assessment.evaluate(w, frozen, rows)
    return {"receipt": digest, **result.model_dump(mode="json")}


def capture_legacy(root: Path, fixture: str) -> dict[str, JsonValue]:
    """Run a fresh isolated case, retaining the local workspace for diagnosis on failure."""
    w = root / fixture
    w.mkdir(mode=0o700)
    match fixture:
        case "renewal":
            return _renewal(w)
        case "audit":
            return _audit(w)
        case "electricity":
            return {str(h): _electricity(w / str(h), h) for h in (24, 168)}
        case "expenses":
            result = subprocess.run(
                [sys.executable, "-BI", str(ROOT / "examples/compare_predictions.py")],
                check=True,
                capture_output=True,
                cwd=w,
            )
            payload: dict[str, JsonValue] = json.loads(result.stdout)
            assert (
                payload["gain"]
                == sum(abs(105 + i - (100 + i)) - abs(102 + i - (100 + i)) for i in range(6)) / 6
            )
            return payload
        case _:
            raise ValueError("unknown legacy fixture")


def assert_legacy(
    expected: JsonValue, actual: JsonValue, *, forecast: bool = False, field: str = ""
) -> None:
    """Compare continuous scores within family tolerances, all other values exactly."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() == actual.keys()
        for key, value in expected.items():
            assert_legacy(value, actual[key], forecast=forecast or key in ("24", "168"), field=key)
    elif isinstance(expected, float) and field in {
        "candidate",
        "baseline",
        "gain",
        "average_precision",
        "candidate_loss",
        "reference_loss",
        "lower_95",
    }:
        assert isinstance(actual, float)
        assert math.isclose(
            actual,
            expected,
            abs_tol=1e-7 if forecast else 1e-12,
            rel_tol=1e-6 if forecast else 1e-10,
        )
    else:
        assert type(actual) is type(expected) and actual == expected
