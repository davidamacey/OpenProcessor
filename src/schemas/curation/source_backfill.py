"""Wire models of the source backfill start."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SourceBackfillRequest(BaseModel):
    """Which steps to run; omitted, all of them."""

    steps: list[Literal['capture', 'location_purge']] | None = Field(
        default=None,
        description="`capture`: EXIF time, camera and GPS under the project's location policy, for "
        'every photo that has none; `location_purge`: bring stored coordinates within the policy. '
        'Omitted: both, in that order.',
        min_length=1,
    )


class SourceBackfillStarted(BaseModel):
    job_id: str
    kind: str
