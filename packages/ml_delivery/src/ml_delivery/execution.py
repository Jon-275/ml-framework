"""Shared journal protocol. Each task still verifies its own persisted result."""

from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from ml_adapters.control import RunJournal
from ml_adapters.run_inventory import AttemptInventory, capture_inventory
from ml_contracts import Contract, canonical_digest
from ml_contracts.base import Identifier
from ml_contracts.errors import withheld_error
from pydantic import JsonValue


class RunIdentity(Contract):
    """Workspace run and immutable snapshot identifiers."""

    run_id: Identifier
    snapshot_id: Identifier


class Execution:
    """Bind each attempt once and never replace the result on a cached read."""

    def __init__(
        self,
        workspace: Path,
        identity: RunIdentity,
        inputs: Mapping[str, JsonValue],
        *,
        reusable: bool = True,
    ) -> None:
        self.journal = RunJournal(workspace / "control.sqlite")
        self.run_id = identity.run_id
        self.binding = canonical_digest(dict(inputs))
        self.start = self.journal.begin(self.run_id, self.binding, reusable=reusable)
        self._finished = self.start.cached_json is not None

    def __enter__(self) -> Self:
        return self

    def finish(self, result: str | Contract) -> None:
        """Commit only the current attempt."""
        if self._finished:
            raise RuntimeError("completed attempt is immutable")
        if isinstance(result, str):
            self.journal.finish(self.run_id, self.start.attempt, result)
        else:
            if result.model_dump().get("run_id") != self.run_id:
                raise ValueError("result belongs to another run")
            inventory = AttemptInventory(
                run_id=self.run_id,
                attempt=self.start.attempt,
                binding=self.binding,
                result_digest=result.digest(),
                inventory=capture_inventory(),
            )
            self.journal.finish(
                self.run_id, self.start.attempt, result.model_dump_json(), inventory=inventory
            )
        self._finished = True

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._finished:
            failure = error or RuntimeError("attempt exited without committing its result")
            self.journal.fail(self.run_id, self.start.attempt, withheld_error(failure))
            if error is None:
                raise failure
