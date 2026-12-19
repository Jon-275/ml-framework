"""Evidence timestamps keep their offset on disk and compare as UTC instants."""

import re
from datetime import UTC, datetime, timedelta
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BeforeValidator


def _validate_time(value: datetime) -> datetime:
    """Require a representable UTC instant while retaining the supplied offset."""
    if getattr(value, "nanosecond", 0):
        raise ValueError("evidence requires microsecond precision or coarser")
    # JSON encodes offsets as HH:MM. Dropping offset seconds changes the instant.
    offset = value.utcoffset()
    if offset is None or offset % timedelta(minutes=1):
        raise ValueError("evidence timezone offsets must use whole minutes")
    try:
        value.astimezone(UTC)
    except OverflowError:
        raise ValueError("timestamp outside UTC range") from None
    return value


def _precision(value: object) -> object:
    """Reject fractional seconds the JSON datetime parser would truncate."""
    if isinstance(value, str):
        if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?"
            r"(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
            value,
        ):
            raise ValueError("use ISO timestamps with timezone and at most six fractional digits")
        return datetime.fromisoformat(value)
    return value


EvidenceTime = Annotated[AwareDatetime, BeforeValidator(_precision), AfterValidator(_validate_time)]
