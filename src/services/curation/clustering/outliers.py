"""On-the-fly outlier ranking for a cluster, by distance from its centroid.

CLASS clusters (cluster_id == class_id) are populated from classifier/human
labels, not from a FAISS centroid, so they carry no ``cluster_distance``.
To let operators cherry-pick the worst offenders (a car sitting in the
"pickup" cluster, a mislabel, a junk crop), we compute the class centroid as
the mean of the members' vectors and rank each member by cosine
distance from it — farthest first. Same idea a folder-sorting utility
used to float outliers to the top of a review folder.

The members are the items a :class:`~src.db.queries.item_filter.FilterSql` over ``item_state s``
keeps, and their vectors are the primary item space's, read in one statement through the vector
stream (:mod:`src.services.curation.selection.pool_fetch`). Both run inside the caller's
``project_tx``. The ranked order is cached per (project, space, filter) for a TTL. The centroid is
stable under in-cluster edits (validating a label doesn't move it), and a cheap member-count check
invalidates the cache when membership changes (crops moved in/out), so a stale order never
outlives a real change for long.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
from cachetools import TTLCache

from src.config.env import env_float, env_int
from src.core.logging import get_logger
from src.services.curation.selection.pool_fetch import PoolQuery, fetch_pool, item_space, pool_count


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql


logger = get_logger(__name__)

# Above this many members the pairwise read + sort isn't worth it for an
# interactive request — callers fall back to the default sort.
_MAX_MEMBERS = env_int('OP_OUTLIER_MAX_MEMBERS', 20000)
_TTL_S = env_float('OP_OUTLIER_CACHE_TTL_S', 600)

# cache_key -> {'distances': dict, 'count': int}; bounded, expires after _TTL_S
_CACHE: TTLCache[str, dict[str, Any]] = TTLCache(maxsize=256, ttl=_TTL_S)


def max_members() -> int:
    """The largest pool an interactive request ranks."""
    return _MAX_MEMBERS


def make_cache_key(project_id: uuid.UUID, vector_table: str, where: FilterSql) -> str:
    """Stable key for a (project, vector table, filter) triple."""
    values = json.dumps(where.params, sort_keys=True, default=str)
    return f'{project_id}|{vector_table}|{where.where}|{values}'


async def compute_centroid_distances(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    *,
    current_count: int | None = None,
) -> dict[str, float] | None:
    """``{item wire id: cosine distance to the matched members' centroid}``.

    Cached per (project, space, filter). ``current_count`` (the live count for
    the same filter) invalidates a cached result when membership changed.
    Returns ``None`` when the pool exceeds ``_MAX_MEMBERS`` (caller should
    fall back to its default sort). Raises
    :class:`~src.services.curation.selection.pool_fetch.PoolSpaceError` when the project has no
    primary item space.
    """
    space = await item_space(session, project_id)
    key = make_cache_key(project_id, space.vector_table, where)
    cached = _CACHE.get(key)
    if cached is not None and (current_count is None or cached['count'] == current_count):
        typed: dict[str, float] | None = cached['distances']
        return typed

    # Count before reading — a cluster far past _MAX_MEMBERS should never pay for a read just to
    # discover it's too large; the capped count is cheap and decides that up front.
    query = PoolQuery(space, where)
    if current_count is None:
        current_count = await pool_count(session, project_id, query, cap=_MAX_MEMBERS + 1)
    if current_count > _MAX_MEMBERS:
        logger.info('curation_outlier_skip_too_large_precount', n_seen=current_count)
        return None

    read = await fetch_pool(session, project_id, query, cap=_MAX_MEMBERS)
    if read.truncated:
        logger.info('curation_outlier_skip_too_large', cap=_MAX_MEMBERS)
        return None
    ids, x = read.ids, read.matrix
    if not ids:
        return {}

    # Unit-normalize members (the stored vectors are already L2-normed, but be safe),
    # build the centroid, normalize it, then cosine distance = 1 - cos.
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    centroid = xn.mean(axis=0)
    cnorm = float(np.linalg.norm(centroid))
    if cnorm > 0:
        centroid = centroid / cnorm
    dist = 1.0 - (xn @ centroid)
    distances = {crop_id: float(d) for crop_id, d in zip(ids, dist.tolist(), strict=True)}

    _CACHE[key] = {'distances': distances, 'count': len(distances)}
    return distances


async def compute_outlier_order(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    *,
    current_count: int | None = None,
) -> list[str] | None:
    """Member wire ids ordered by descending centroid distance (most atypical first); ``None``
    when too large (see :func:`compute_centroid_distances`)."""
    distances = await compute_centroid_distances(
        session, project_id, where, current_count=current_count
    )
    if distances is None:
        return None
    return sorted(distances, key=lambda crop_id: (-distances[crop_id], crop_id))


__all__ = [
    'compute_centroid_distances',
    'compute_outlier_order',
    'make_cache_key',
    'max_members',
]
