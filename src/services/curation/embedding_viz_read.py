"""Read side of the UMAP viz projection: ``GET /viz/projection`` serves
cached coordinates only and never fits (split out of
:mod:`src.services.curation.embedding_viz` for the file-size ceiling)."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from src.config.project_context import project_api_base
from src.core.logging import get_logger
from src.db.queries.item_filter import item_filter_sql
from src.db.repos import settings as settings_repo
from src.db.repos.item_reads import resolve_scope
from src.db.repos.project_counts import project_totals
from src.db.repos.score_reads import ProjectionPoint, projection_points
from src.db.session import project_tx
from src.services.curation.image_facts import crop_thumbnail_url


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

logger = get_logger(__name__)


class ProjectionNotBuiltError(Exception):
    """No projection has been fit yet (the state document does not exist)."""


class ProjectionUnavailableError(Exception):
    """The projection state could not be read (a database failure); it may exist."""


async def _load_run_metadata(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """The latest fit's view state.

    Raises :class:`ProjectionNotBuiltError` only when the project has no state row, so "never
    built" and "read failed" (the caller's :class:`ProjectionUnavailableError`) stay
    distinguishable.
    """
    row = await settings_repo.get_projection_state(session, project_id)
    if row is None:
        raise ProjectionNotBuiltError
    return {
        'projection_version': f'umap_viz_v{row.projection_version}',
        'scope': row.scope,
        'cluster_uid': None if row.cluster_uid is None else str(row.cluster_uid),
        'n_points': row.n_points,
        'fitted_at': row.fitted_at.isoformat(),
        'n_components': row.n_components,
        'metric': row.metric,
    }


def _wire_point(point: ProjectionPoint, prefix: str) -> dict[str, Any]:
    """A point as the wire carries it: the read's fields and the served thumbnail of its item."""
    wire = asdict(point)
    key, revision = wire.pop('cache_key'), wire.pop('revision')
    wire['thumbnail_url'] = crop_thumbnail_url(prefix, point.crop_id, key, revision)
    return wire


def _legend(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The classes of ``points`` by size, each with the colour slot its points use.

    A point with no class (or an empty one) is the ``class_name: None`` entry. The slot is the
    entry's rank, so the biggest class gets slot 0; the frontend maps a slot to a theme colour.
    """
    counts = Counter(p['class_name'] or None for p in points)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0] is None, kv[0] or ''))
    slots = {name: i for i, (name, _) in enumerate(ranked)}
    for p in points:
        p['colour_index'] = slots[p['class_name'] or None]
    return [{'class_name': n, 'colour_index': slots[n], 'count': c} for n, c in ranked]


async def get_cached_projection(
    session: AsyncSession,
    project_id: uuid.UUID,
    item_filter: ItemFilter,
    *,
    max_points: int = 50_000,
) -> dict[str, Any]:
    """Serve **cached coordinates only** — imports nothing UMAP-related,
    calls no fit function, reads the already-written ``item_projections`` rows. This is the entire
    GET ``/curation/viz/projection`` contract (module docstring point 2).

    Every non-holdout item with coordinates is a point, at most ``max_points`` of them in item-key
    order. ``item_filter`` (the shared item filter) only decides ``matched``: the points the
    filter leaves out are served with ``matched: false`` (drawn dimmed), never dropped.

    Raises :class:`ProjectionNotBuiltError` when no projection has ever been fit,
    :class:`ProjectionUnavailableError` when the read failed, and the filter's own
    ``FilterNotMovedError`` / ``ValueError`` for a filter it cannot answer. Otherwise returns
    ``{points, legend, projection_version, fitted_at, stale}`` where ``stale`` is True iff the
    project holds more items outside the holdout than the last fit wrote points: some items are
    missing coordinates, the same "partial coverage is visible" philosophy
    ``/curation/scores/coverage`` uses.
    """
    try:
        async with project_tx(session, project_id):
            meta = await _load_run_metadata(session, project_id)
            scope = await resolve_scope(session, project_id, item_filter)
            where = item_filter_sql(item_filter, scope)
            read = await projection_points(session, project_id, where, limit=max_points)
            totals = (await project_totals(session, [project_id]))[project_id]
    except SQLAlchemyError as exc:
        logger.warning('curation_viz_projection_read_failed', error=str(exc))
        raise ProjectionUnavailableError(str(exc)) from exc
    prefix = project_api_base()
    points = [_wire_point(p, prefix) for p in read]
    return {
        'points': points,
        'legend': _legend(points),
        'projection_version': meta.get('projection_version'),
        'fitted_at': meta.get('fitted_at'),
        'stale': totals.items - totals.holdout > int(meta['n_points']),
    }


__all__ = ['ProjectionNotBuiltError', 'ProjectionUnavailableError', 'get_cached_projection']
