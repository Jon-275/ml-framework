"""Historical exports must label every key using the verified training split."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters.control import RunJournal
from ml_delivery.intake import export_scores, freeze_data, init_decision, load_decision
from ml_delivery.runner import RunResult, run_experiment


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, RunResult]:
    """Train once on a timeline whose key order runs backward."""
    w = tmp_path_factory.mktemp("partition")
    d = w / "decision"
    init_decision(d, rows=100)
    for file in (d / "fields.json", d / "models/renewal.json"):
        obj = json.loads(file.read_bytes())
        obj["dataset"]["split"]["label_horizon"] = 3
        file.write_text(json.dumps(obj))
    data = d / "example.csv"
    header, *rows = data.read_text().splitlines()
    rows = [f"private-{100 - i:03d}," + line.split(",", 1)[1] for i, line in enumerate(rows)]
    data.write_text("\n".join([header, *reversed(rows)]))
    freeze_data(w, data, d / "fields.json", "train")
    package = load_decision(d)
    return w, d, run_experiment(w, package.models[0], package.policies[0], "train", "fit")


@example(failures=["scores.csv", "comparison.md", "manifest.json"])
@settings(deadline=None, max_examples=5)
@given(st.lists(st.sampled_from(["comparison.md", "manifest.json", "scores.csv"]), max_size=3))
def test_interrupted_export(trained: tuple[Path, Path, RunResult], failures: list[str]) -> None:
    """An interrupted batch never wins over a complete export to a fresh directory."""
    w, d, run = trained
    original = Path.open
    with TemporaryDirectory() as root:
        for i, fault in enumerate(failures):
            destination = Path(root) / str(i)

            def fail(
                path: Path, mode: str = "r", *, encoding: str | None = None, name: str = fault
            ) -> object:
                if path.name == name and mode.startswith("x"):
                    raise OSError("interrupted")
                return original(path, mode, encoding=encoding)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(Path, "open", fail)
                with pytest.raises(OSError, match="interrupted"):
                    export_scores(w, d, "fit", destination)
            assert not (destination / "manifest.json").exists()
        out = Path(root) / "complete"
        summary = export_scores(w, d, "fit", out)
        assert summary["partitions"] == {"train": 58, "validation": 18, "audit": 20, "purged": 4}
        assert summary["split_digest"] == run.split_digest
        assert summary == json.loads((out / "manifest.json").read_bytes())
        for filename, field in (
            ("scores.csv", "csv_sha256"),
            ("comparison.md", "comparison_sha256"),
        ):
            assert hashlib.sha256((out / filename).read_bytes()).hexdigest() == summary[field]

        records = list(csv.DictReader((out / "scores.csv").read_text().splitlines()))
        assert len(records) == 100 and "renewed" not in records[0]
        labels = (
            ["train"] * 58 + ["purged"] * 2 + ["validation"] * 18 + ["purged"] * 2 + ["audit"] * 20
        )
        assert {json.loads(r["row_key"])[0]: r["partition"] for r in records} == {
            f"private-{100 - i:03d}": label for i, label in enumerate(labels)
        }
        brief = (out / "comparison.md").read_text()
        assert "private-" not in brief and not summary["authorized"]
        assert "higher is better" in brief and "training class frequency" in brief
        assert "No operational use is authorized" in brief
        assert "insufficient_events" in brief and "Collect" in brief
        gain = run.decision.gain
        assert gain and f"{gain.units} units" in brief and f"{gain.events} events" in brief
        assert f"lower bound {gain.lower_bound:.6g}" in brief
        assert "linear" in brief and "capped" in brief and "candidate minus reference" in brief
        assert run.baseline_sha256 in brief and "Horizon" in brief
        assert "attempted" in brief and "omitted" in brief and "usable" in brief


@pytest.mark.parametrize(
    "field", ["split_digest", "validation_rows", "training_rows", "audit_rows_reserved"]
)
def test_stale_split(
    trained: tuple[Path, Path, RunResult],
    field: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Refuse changed membership or counts before creating a destination."""
    w, d, run = trained
    raw = run.model_copy(
        update={field: "0" * 64 if field == "split_digest" else 1}
    ).model_dump_json()
    monkeypatch.setattr(RunJournal, "completed", lambda *_: raw)
    with pytest.raises(ValueError, match="split"):
        export_scores(w, d, "fit", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "field", ["baseline_sha256", "panel_digest", "run_id", "lost_gain", "downgrade"]
)
def test_stale_evaluation(
    trained: tuple[Path, Path, RunResult],
    field: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from ml_contracts import assess_candidate

    w, d, run = trained
    if field == "baseline_sha256":
        run = run.model_copy(update={field: "0" * 64})
    elif field in ("lost_gain", "downgrade"):
        version = "0.1.0" if field == "downgrade" else "0.2.0"
        decision = run.decision.model_copy(
            update=dict(
                schema_version=version, gain=None, status="eligible", reason="better_candidate"
            )
        )
        run = run.model_copy(update={"decision": decision})
    else:
        change = {field: "unrelated" if field == "run_id" else "0" * 64}
        a, b = (record.model_copy(update=change) for record in (run.candidate, run.baseline))
        decision = assess_candidate(
            load_decision(d).policies[0],
            a,
            b,
            decided_at=run.decision.decided_at,
            gain=run.decision.gain,
        )
        run = run.model_copy(update={"candidate": a, "baseline": b, "decision": decision})
    monkeypatch.setattr(RunJournal, "completed", lambda *_: run.model_dump_json())
    with pytest.raises(ValueError):
        export_scores(w, d, "fit", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
