"""Only a separately approved and published proposal can advance ownership."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from examples.allocation.joint import search
from examples.allocation.plan import export
from examples.allocation.proposal import Receiver
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.test_joint_allocation import scenario


@settings(max_examples=8)
@given(
    st.lists(
        st.sampled_from(
            (
                "before-generation",
                "after-generation",
                "after-receipt",
                "after-audit",
                "after-commit",
                "retry",
            )
        ),
        min_size=1,
        max_size=6,
    )
)
def test_one_effect_under_faults(steps: list[str]) -> None:
    s = scenario("S15")
    data = export(s, search(s).joint)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "sandbox"
        receiver = Receiver(root)
        receiver.initialize(s, "manager")
        receiver.approve(s, data, "change", "manager")
        receiver.publish("change")
        for event in steps:

            def stop(point: str, target: str = event) -> None:
                if point == target:
                    raise InterruptedError

            try:
                Receiver(root, stop).apply("change", "op", data)
            except InterruptedError:
                pass
            assert receiver.current().version == int(receiver.receipt("op") is not None)
        receipt = receiver.apply("change", "op", data)
        assert receipt.version == receiver.current().version == 1
        assert receiver.current().owners == (("A", "T0", "Y"),)
        assert receiver.history() == (receipt,)


def test_approval_binds_diff_and_owner(tmp_path: Path) -> None:
    s = scenario("S04")
    study = search(s)
    data = export(s, study.joint)
    alternative = export(s, study.sequential)
    receiver = Receiver(tmp_path / "receiver")
    receiver.initialize(s, "manager")
    with pytest.raises(ValueError):
        receiver.approve(s, data, "p", "impostor")
    receiver.approve(s, data, "p", "manager")
    with pytest.raises(ValueError):
        receiver.approve(s, alternative, "p", "manager")
    with pytest.raises(ValueError):
        receiver.approve(replace(s, max_moves=0), data, "override", "manager")
    with pytest.raises(ValueError):
        receiver.apply("p", "first", data)
    receiver.publish("p")
    with pytest.raises(ValueError):
        receiver.apply("p", "first", alternative)
    assert receiver.current().version == 0
    saved = receiver.apply("p", "first", data)
    assert receiver.apply("p", "first", data) == saved
    with pytest.raises(ValueError):
        receiver.apply("p", "first", alternative)
    with pytest.raises(ValueError):
        receiver.approve(s, data, "stale", "manager")
    with pytest.raises(ValueError):
        receiver.apply("p", "second", data)
