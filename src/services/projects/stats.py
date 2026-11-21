"""``GET {prefix}/stats`` (§4, scoped) and the counts of the project list: per-project totals
from the summaries (exact, deltas included), the embedded count of the primary item space, and
disk usage, cached 5 min per project (disk usage is the expensive part -- a full ``rglob`` walk
-- so it is computed in a thread and reused for that window)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.clients.photo_path import originals_dir
from src.config.project_context import current_project, current_project_id
from src.db.repos import embedding_spaces, vector_state_counts
from src.db.repos.project_counts import project_totals
from src.db.session import deployment_tx, project_tx
from src.domain.embedding_spaces import Target
from src.schemas.curation.projects import ProjectCounts
from src.services.training.model_classes import owned_model_names


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord


_DISK_CACHE_TTL_SECONDS = 300.0
_disk_cache: dict[str, tuple[float, dict[str, Any]]] = {}


async def project_counts(
    session: AsyncSession, records: Sequence[ProjectRecord]
) -> dict[str, ProjectCounts]:
    """The list counts of every record that has a database identity, by slug: three statements
    however many records there are. A project with no rows yet counts zero."""
    by_id = {r.id: r.slug for r in records if r.id is not None}
    if not by_id:
        return {}
    async with deployment_tx(session, 'project list counts'):
        totals = await project_totals(session, list(by_id))
    return {
        by_id[project]: ProjectCounts(images=t.images, items=t.items, validated=t.validated)
        for project, t in totals.items()
    }


async def _items_embedded(session: AsyncSession, project_id: uuid.UUID) -> int | None:
    """Items with a vector in the primary item space (the working set); ``None`` for a project
    with no primary item space (unknown, never zero)."""
    space = await embedding_spaces.get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        return None
    counts = await vector_state_counts.count_by_state(
        session, project_id, table=space.vector_table, space_id=space.id, where=None
    )
    return counts.embedded


def _dir_bytes(path: Any) -> int:
    try:
        if not path.exists():
            return 0
        return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
    except OSError:
        return 0


def _disk_usage(record: ProjectRecord) -> dict[str, Any]:
    """Bytes of the project's exports and uploads; uploads include its kept originals."""
    slug, resources = record.slug, record.resources
    now = time.monotonic()
    cached = _disk_cache.get(slug)
    if cached is not None and now - cached[0] < _DISK_CACHE_TTL_SECONDS:
        return cached[1]
    originals = None if record.lock_key is None else originals_dir(record.lock_key)
    result = {
        'exports_bytes': _dir_bytes(resources.export_root),
        'uploads_bytes': _dir_bytes(resources.upload_root)
        + (0 if originals is None else _dir_bytes(originals)),
        'computed_at': datetime.now(UTC).isoformat(),
    }
    _disk_cache[slug] = (now, result)
    return result


async def project_stats(session: AsyncSession) -> dict[str, Any]:
    """Must run inside a bound project (the route is scoped)."""
    bound = current_project()
    project_id = current_project_id()
    async with project_tx(session, project_id):
        totals = (await project_totals(session, [project_id]))[project_id]
        items_embedded = await _items_embedded(session, project_id)
    from src.services.curation.registry_access import project_registry

    classes_count = len((await project_registry(bound.record)).classes)

    indexes = []
    for role, name in bound.record.resources.indexes.items():
        indexes.append({'role': role.value, 'name': name})

    from src.services.projects.lifecycle_checks import running_jobs as _running_jobs

    jobs = await _running_jobs(bound.record)

    return {
        'counts': {
            'images': totals.images,
            'items': totals.items,
            'validated': totals.validated,
            'items_embedded': items_embedded,
            'pending_detection': totals.pending_detection,
            'holdout_items': totals.holdout,
            'classes': classes_count,
            'promoted_models': len(await owned_model_names(bound.record.slug)),
        },
        'indexes': indexes,
        'disk': _disk_usage(bound.record),
        'jobs': {'running': [j.to_wire() for j in jobs]},
        'last_ingest_at': None,
    }
