"""Run with `uv run --locked python examples/contracts/inspect_model.py`."""

from pathlib import Path

from ml_contracts import ModelContract

model = ModelContract.model_validate_json(
    Path(__file__).with_name("electricity-model.json").read_bytes()
)
print(f"Model: {model.model_id}; task: {model.algorithm.task}")
print(f"Configuration digest: {model.digest()}")
print("Activation gaps:", model.activation_gaps())
