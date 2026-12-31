"""A schedule keeps its original request, history and stop across registration retries."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from ml_adapters import workflow_schedules as store
from ml_adapters.workflow_ledger import RequestConflict
from ml_contracts.workflow import RequestBinding, Schedule


@settings(max_examples=12, deadline=None)
@example(["stop", "collision", "replay"])
@example(["collision", "stop", "collision"])
@given(st.lists(st.sampled_from(["stop", "collision", "replay"]), min_size=1, max_size=6))
def test_schedule_id_is_bound_to_the_original_request(steps: list[str]) -> None:
    """Reopen after each attempt and verify the full original series under its start key."""
    template = RequestBinding.model_validate_json(
        (Path(__file__).parent / "fixtures/workflow/binding.json").read_bytes()
    )
    calendar = Schedule(
        timezone="UTC",
        local_time="00:00",
        frequency="daily",
        input_cutoff="scheduled_instant",
        missed="skip_recorded",
    )
    day = timedelta(days=1)
    original = store.Series(
        schedule_id="series",
        config=template.config,
        calendar=calendar,
        template=template,
        config_bytes=template.config,
        started=template.cutoff,
        due=template.cutoff + day,
    )
    now = original.due + timedelta(minutes=2)

    def allowed(binding: RequestBinding) -> bool:
        """Permit only this synthetic workspace."""
        return binding.workspace == template.workspace

    with TemporaryDirectory() as folder:
        root = Path(folder)
        store.register(root, original, allowed)
        saved = store.advance(root, original, original.due + day, None, lambda: now, allowed)
        assert saved.history[0].state == "missed"
        for step in steps:
            if step == "stop":
                saved = store.stop(root, template.workspace, "series", "stop", now, allowed)
            elif step == "collision":
                replacement = original.model_copy(
                    update={
                        "config": original.config if saved.stopped else "a" * 64,
                        "template": template.model_copy(update={"request_id": "replacement"}),
                    }
                )
                with pytest.raises(RequestConflict, match="Schedule ID"):
                    store.register(root, replacement, allowed)
            else:
                retry = original.model_copy(update={"schedule_id": "retry"})
                assert store.register(root, retry, allowed) == saved
            assert store.read(root, template.workspace, allowed) == (saved,)

        stopped = store.stop(root, template.workspace, "series", "stop", now, allowed)
        fresh = original.model_copy(
            update={
                "schedule_id": "fresh",
                "template": template.model_copy(update={"request_id": "replacement"}),
            }
        )
        assert store.register(root, fresh, allowed) == fresh
        assert store.register(root, original, allowed) == stopped
        assert store.register(root, fresh, allowed) == fresh
        rows = store.read(root, template.workspace, allowed)
        assert {row.schedule_id: row for row in rows} == {"series": stopped, "fresh": fresh}
