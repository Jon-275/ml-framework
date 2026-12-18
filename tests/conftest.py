from pathlib import Path

import pytest
from ml_delivery.demo import prepare_demo


@pytest.fixture
def demo_workspace(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    return tmp_path, prepare_demo(tmp_path, rows=180, seed=7)
