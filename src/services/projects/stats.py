"""``GET {prefix}/stats`` (§4, scoped): per-project counts, index sizes
and disk usage, cached 5 min per project (disk usage is the expensive
part -- a full ``rglob`` walk -- so it is computed in a thread and
reused for that window)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from opensearchpy.exceptions import OpenSearchException

from src.clients.photo_path import originals_dir
from src.config.project_context import current_project
from src.core.logging import get_logger
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.embedding_state import embedded_clause
from src.services.embedding_spaces.readers import item_vector_field
from src.services.training.model_classes import owned_model_names


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord


logger = get_logger(__name__)


_DISK_CACHE_TTL_SECONDS = 300.0
_disk_cache: dict[str, tuple[float, dict[str, Any]]] = {}


async def _term_count(client: Any, index: str, field: str, value: Any) -> int | None:
    """Items in ``index`` with ``field == value``, or ``None`` when uncountable."""
    return await _count(client, index, {'query': {'term': {field: value}}}, field)


# "Validated" everywhere a project's counts are served: a human-confirmed
# class (the same filter the pipeline-health rollup counts).
VALIDATED_ITEMS_QUERY: dict[str, Any] = {'term': {'class_validated': True}}


async def _count(client: Any, index: str, body: dict[str, Any] | None, what: str) -> int | None:
    # Any failure is an outage the caller must show as unknown, not as an empty project.
    try:
        resp = (
            await client.count(index=index, body=body) if body else await client.count(index=index)
        )
        return int(resp.get('count') or 0)
    except OpenSearchException as exc:
        logger.warning('project_count_unavailable', what=what, index=index, error=str(exc))
        return None


async def _query_count(
    client: Any, items_index: str, query: dict[str, Any], what: str
) -> int | None:
    return await _count(client, items_index, {'query': query}, what)


async def validated_count(client: Any, items_index: str) -> int | None:
    """Validated items in ``items_index``, or ``None`` when it could not
    be counted -- never a made-up 0. Caller binds the owning project."""
    return await _query_count(client, items_index, VALIDATED_ITEMS_QUERY, 'validated')


async def embedded_count(client: Any, items_index: str) -> int | None:
    """Items with a vector in the primary item space (the working set), or ``None`` when
    uncountable (an outage, or a project the registry has no primary item space for).
    Caller binds the owning project."""
    try:
        vector_field = await item_vector_field()
    except EmbeddingSpaceError as exc:
        logger.warning('project_count_unavailable', what='embedded', error=str(exc))
        return None
    return await _query_count(client, items_index, embedded_clause(vector_field), 'embedded')


async def index_count(client: Any, index: str) -> int | None:
    """Top-level documents in ``index``, or ``None`` when it could not be counted."""
    return await _count(client, index, None, 'index')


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


async def project_stats(client: Any) -> dict[str, Any]:
    """Must run inside a bound project (the route is scoped)."""
    from src.config.curation_accessors import images_index, items_index

    bound = current_project()
    items_idx = items_index()
    images_idx = images_index()

    images_count = await index_count(client, images_idx)
    items_count = await index_count(client, items_idx)
    validated = await validated_count(client, items_idx)
    items_embedded = await embedded_count(client, items_idx)
    from src.config.region_state import RegionStatus
    from src.services.curation.region_scope import active_parent_classes, parent_classes_clause

    pending_filter: list[dict[str, Any]] = [
        {'term': {'region_status': RegionStatus.PENDING_DETECTION.value}}
    ]
    scope = parent_classes_clause(active_parent_classes())
    if scope is not None:
        pending_filter.append(scope)
    pending_detection = await _count(
        client, items_idx, {'query': {'bool': {'filter': pending_filter}}}, 'region_status'
    )
    holdout_items = await _term_count(client, items_idx, 'test_holdout', True)
    from src.services.curation.registry_access import project_registry

    classes_count = len((await project_registry(bound.record)).classes)

    indexes = []
    for role, name in bound.record.resources.indexes.items():
        indexes.append({'role': role.value, 'name': name})

    from src.services.projects.lifecycle_checks import running_jobs as _running_jobs

    jobs = await _running_jobs(bound.record)

    return {
        'counts': {
            'images': images_count,
            'items': items_count,
            'validated': validated,
            'items_embedded': items_embedded,
            'pending_detection': pending_detection,
            'holdout_items': holdout_items,
            'classes': classes_count,
            'promoted_models': len(await owned_model_names(bound.record.slug)),
        },
        'indexes': indexes,
        'disk': _disk_usage(bound.record),
        'jobs': {'running': [j.to_wire() for j in jobs]},
        'last_ingest_at': None,
    }
