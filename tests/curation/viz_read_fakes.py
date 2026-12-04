"""The read seams of ``get_cached_projection`` (points, totals, filter scope, transaction), faked for
the router and service tests; the statements themselves are held by ``tests/db/test_score_pages.py``."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter import FilterScope
from src.db.repos import score_reads
from src.services.curation import embedding_viz_read


if TYPE_CHECKING:
    import pytest

PROJECT = uuid.UUID(int=9)


class Reads:
    """The read seams of ``get_cached_projection``: points, totals and the filter scope."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        points: list[score_reads.ProjectionPoint] | None = None,
        *,
        items: int = 0,
        holdout: int = 0,
    ) -> None:
        self.limits: list[int] = []
        self.wheres: list[Any] = []
        rows = points or []

        async def read(_session: Any, _project: Any, where: Any, *, limit: int) -> Any:
            self.limits.append(limit)
            self.wheres.append(where)
            return rows[:limit]

        async def totals(_session: Any, ids: Any) -> dict[Any, Any]:
            return {ids[0]: SimpleNamespace(items=items, holdout=holdout)}

        async def scope(_session: Any, _project: Any, _filter: Any) -> Any:
            return FilterScope()

        @asynccontextmanager
        async def tx(_session: Any, _project: Any):
            yield

        monkeypatch.setattr(embedding_viz_read, 'projection_points', read)
        monkeypatch.setattr(embedding_viz_read, 'project_totals', totals)
        monkeypatch.setattr(embedding_viz_read, 'resolve_scope', scope)
        monkeypatch.setattr(embedding_viz_read, 'project_tx', tx)


def point(crop_id: str, **over: Any) -> score_reads.ProjectionPoint:
    return score_reads.ProjectionPoint(
        **{
            'crop_id': crop_id,
            'x': 1.0,
            'y': 2.0,
            'cluster_uid': '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11',
            'class_name': None,
            'class_source': 'vlm_unmatched',
            'matched': True,
            'cache_key': 'aaaaaaaaaaaa',
            'revision': 7,
            **over,
        }
    )
