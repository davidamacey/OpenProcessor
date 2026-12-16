"""Build an active project in the calling process, for tests that need a real one.

The product never does this in one step: the create route claims the slug and queues a
``project_create`` job that builds it (a combine claims its target and builds it in its own job).
Tests have no worker, so they run both halves here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.projects import lifecycle
from src.services.projects.create_stages import CreateStages
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord


async def create_project(
    *,
    slug: str,
    display_name: str,
    description: str = '',
    clone_settings_from: str | None = None,
    clone_axes: list[str] | None = None,
) -> tuple[ProjectRecord, list[dict[str, Any]]]:
    """``claim_project`` then ``build_project``; the record as stored and the clone warnings."""
    stages = CreateStages()
    record = await lifecycle.claim_project(
        slug=slug,
        display_name=display_name,
        description=description,
        clone_settings_from=clone_settings_from,
        clone_axes=clone_axes,
        stages=stages,
    )
    warnings = await lifecycle.build_project(
        record,
        clone_settings_from=clone_settings_from,
        clone_axes=clone_axes,
        stages=stages,
    )
    return record_from_row(await get_row(record.slug)), warnings
