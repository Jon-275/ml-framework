"""Local model-delivery services."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflow import BaseRun as BaseRun
    from .workflow import Receipt as Receipt
    from .workflow import Session as Session
    from .workflow import Workflow as Workflow

__version__ = "1.5.0.dev1"


def __getattr__(name: str) -> type:
    """Defer the optional workflow interface for existing lightweight imports."""
    if name in ("Workflow", "Session", "Receipt", "BaseRun"):
        from .workflow import BaseRun, Receipt, Session, Workflow

        return {"BaseRun": BaseRun, "Workflow": Workflow, "Session": Session, "Receipt": Receipt}[
            name
        ]
    raise AttributeError(name)
