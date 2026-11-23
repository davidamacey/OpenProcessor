"""Pause and resume a project's workers: one column, ``projects.paused_at``.

The registry snapshot carries it, so every worker's next discovery cycle sees the change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import projects as repo
from src.services.projects.lifecycle_checks import require_not_reserved
from src.services.projects.records import record_from_row
from src.services.projects.registry import get_project_registry
from src.services.projects.store import get_row, run_repo


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord


async def set_paused(slug: str, *, paused: bool) -> ProjectRecord:
    """Idempotent: pausing a paused project keeps the first pause time. The built-in library is
    refused."""
    require_not_reserved(record_from_row(await get_row(slug)))
    row = await run_repo(
        'pause a project' if paused else 'resume a project',
        repo.set_paused,
        slug,
        paused=paused,
        by='api',
    )
    await get_project_registry().ensure_fresh()
    return record_from_row(row)
