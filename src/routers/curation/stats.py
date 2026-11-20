"""Dataset stats endpoints for the curation labeler dashboard.

Two endpoints; the aggregations and rollups live in
:mod:`src.services.curation.stats_classes` and :mod:`src.services.curation.stats_dataset`:

* ``GET /curation/stats/classes`` — per-class total/validated breakdown.
* ``GET /curation/stats/dataset`` — overall dataset balance + label-source +
  pipeline breakdown, from the record's summaries, powering the labeler's
  pipeline dashboard.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import HTTPException, Query

from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.db.session import async_session_factory
from src.domain.item_filter import ItemFilter
from src.routers._errors import server_error
from src.routers.curation._common import get_class_registry, router
from src.routers.curation._item_filter_params import ItemFilterQuery
from src.routers.curation._stats_models import ClassStatsResponse, DatasetStatsResponse
from src.services.curation.stats_classes import ClassRegistryUnavailableError, class_stats
from src.services.curation.stats_dataset import build_dataset_stats


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


@router.get('/stats/classes', response_model=ClassStatsResponse, response_model_exclude_unset=True)
async def stats_classes(
    session: DbSessionDep,
    item_filter: ItemFilterQuery,
    sort: Annotated[
        str | None,
        Query(
            description=(
                "`<field>:<asc|desc>`; the accepted values are the response's `sort_options`. "
                'A bare field takes its default direction. Default `class_id:asc`. An unknown field or direction is a 400.'
            )
        ),
    ] = None,
) -> dict[str, Any]:
    """Per-class total/validated breakdown.

    Returns the ``classes`` array (``{class_id, class_name, count, validated_count, trainable,
    trainable_gap, adequacy, aug_target, aug_gap}``, plus the ``thresholds``
    behind them), counted from the summaries and joined against the registry for the names.
    The labeler's ``getStats()`` (Export + Home pages) consumes ``classes``.

    ``trainable`` = validated minus frozen test-holdout minus human-excluded
    crops — the frontend used to compute ``validated - holdout`` itself
    client-side; this serves the real number (also excluding
    ``class_excluded`` crops, which the client-side version didn't
    account for) so every page agrees. ``trainable_gap`` is the shortfall
    against :func:`dataset_thresholds`'s per-class minimum, floored at 0.
    """
    try:
        return await class_stats(session, item_filter, get_class_registry, sort)
    except (FilterNotMovedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ClassRegistryUnavailableError as exc:
        raise server_error(503, 'class registry unavailable', exc) from exc


async def stats_dataset() -> dict[str, Any]:
    """Unfiltered dataset stats (what the live stats stream serves)."""
    async with async_session_factory()() as session:
        return await dataset_stats(ItemFilter(), session)


@router.get('/stats/dataset', response_model=None, responses={200: {'model': DatasetStatsResponse}})
async def stats_dataset_route(
    item_filter: ItemFilterQuery, session: DbSessionDep
) -> dict[str, Any]:
    """``GET /stats/dataset`` over the items the shared item filter selects (every
    item when no filter parameter is set); see :func:`dataset_stats`."""
    return await dataset_stats(item_filter, session)


async def dataset_stats(item_filter: ItemFilter, session: AsyncSession) -> dict[str, Any]:
    """Overall dataset balance + label-source + pipeline breakdown over the items
    ``item_filter`` selects; see :func:`~src.services.curation.stats_dataset.build_dataset_stats`
    for the payload."""
    from src.services.models.triton_control import TritonControlService

    try:
        return await build_dataset_stats(
            item_filter,
            session,
            repository_index=TritonControlService().get_repository_index,
        )
    except (FilterNotMovedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
