"""Exercise the trusted local readback drill, including failures before deserialization."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from examples import check_inference as drill


def test_fresh_reader(tmp_path: Path) -> None:
    script = Path(drill.__file__).resolve()
    result = subprocess.run(
        [sys.executable, "-BI", script],
        cwd=tmp_path,
        env={"TMPDIR": str(tmp_path), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin:/usr/sbin"},
        capture_output=True,
        timeout=90,
        check=True,
    )
    assert result.stdout.splitlines() == [
        b"logistic-regression: 4 matched",
        b"ridge: 4 matched",
        b"kmeans: 4 matched",
    ]
    assert not result.stderr and not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["logistic-regression", "ridge", "kmeans"])
def test_bound_metadata_and_recovery(tmp_path: Path, name: str) -> None:
    pin, expected = drill.train(tmp_path, name)
    path = tmp_path / "bundle.json"
    original = path.read_bytes()
    assert hashlib.sha256(original).hexdigest() == pin
    saved = json.loads(original)
    other = tmp_path / "other"
    other.mkdir()
    drill.train(other, "kmeans" if name == "ridge" else "ridge")
    other_sha = json.loads((other / path.name).read_bytes())["artifact"]
    swapped = f"{other_sha}.joblib"
    (tmp_path / swapped).write_bytes((other / swapped).read_bytes())
    contract = saved["model"]
    dataset = contract["dataset"]
    versions = [
        {**contract, "schema_version": "9.9.9"},
        {**contract, "model_version": "8.0.0"},
        {k: v for k, v in contract.items() if k != "schema_version"},
        {**contract, "algorithm": {**contract["algorithm"], "implementation_version": "9.9.9"}},
        {**contract, "dataset": {**dataset, "features": dataset["features"][::-1]}},
    ]
    changes = [
        {"artifact": other_sha},
        {"artifact": "../PRIVATE"},
        {"role": "baseline"},
        {"version": 2},
        *({key: "0" * 64} for key in ("runtime", "source", "split")),
        *({"model": version} for version in versions),
    ]
    artifact = tmp_path / (saved["artifact"] + ".joblib")
    payload = artifact.read_bytes()
    with patch.object(joblib, "load", side_effect=AssertionError("loaded unverified bytes")):
        for change in changes:
            path.write_text(json.dumps({**saved, **change}, sort_keys=True))
            with pytest.raises(ValueError, match="metadata"):
                drill.read(tmp_path, pin)
        path.write_bytes(original)
        with patch.object(drill, "runtime_digest", return_value="f" * 64):
            with pytest.raises(ValueError, match="runtime"):
                drill.read(tmp_path, pin)
        artifact.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with pytest.raises(ValueError, match="artifact bytes"):
            drill.read(tmp_path, pin)
    artifact.write_bytes(payload)
    with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("refit")):
        actual = drill.read(tmp_path, pin)
    drill.compare(actual, expected)
    assert actual.row_key.tolist() == ["[100]", "[101]", "[102]", "[103]"]
    assert path.read_bytes() == original and artifact.read_bytes() == payload


def test_comparison_detects_stale_outputs() -> None:
    expected = pd.DataFrame({"row_key": ["[1]", "[2]"], "prediction": [1.0, 2.0]})
    for altered in (expected.iloc[::-1], expected.assign(prediction=[1 + 1e-10, 2])):
        with pytest.raises(AssertionError):
            drill.compare(altered, expected)
    for invalid in (np.inf, np.nan):
        bad = expected.assign(prediction=invalid)
        with pytest.raises(ValueError):
            drill.compare(bad, bad)


def test_unknown_bundle_version_even_with_matching_pin(tmp_path: Path) -> None:
    drill.train(tmp_path, "ridge")
    path = tmp_path / "bundle.json"
    for version in (None, 2, True, 1.0):
        saved = json.loads(path.read_bytes())
        if version is None:
            del saved["version"]
        else:
            saved["version"] = version
        payload = json.dumps(saved).encode()
        path.write_bytes(payload)
        with patch.object(joblib, "load", side_effect=AssertionError("loaded unknown version")):
            with pytest.raises(ValueError, match="unsupported metadata"):
                drill.read(tmp_path, hashlib.sha256(payload).hexdigest())
