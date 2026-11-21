"""``/stats/dataset``'s region counts roll up the record's box rows, one count per BOX.

Since lane S2b the counts come from the summary tables (``src.db.repos.stats_reads``), not from a
nested aggregation over search documents, and ``regions.total_detected`` is the number of region
boxes (``stats_dataset.build_dataset_stats``: "a region count is of region boxes"). The old guard
of this module held that the search aggregation counted crops, not boxes; that aggregation is gone.

The rows here are those of a crop that carries two accepted boxes of one detector and a crop with
one rejected box of another; the roll-up runs for real. Reading the rows from PostgreSQL is held
by ``tests/db/test_stats_routes.py``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.db.repos.stats_reads import BoxRow, ItemRow, RegionRow
from src.domain.item_filter import ItemFilter
from src.services.curation import stats_dataset


ITEM_ROWS = [ItemRow('camera', 3, 'human', False, False, 2)]
REGION_ROWS = [RegionRow('detected', False, '', 1), RegionRow('verify_rejected', False, '', 1)]
BOX_ROWS = [BoxRow('region_detector_v1', 'accepted', 2), BoxRow('other_detector', 'rejected', 1)]


@pytest.fixture
def stats(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    async def read(*_args: Any) -> Any:
        return ITEM_ROWS, REGION_ROWS, BOX_ROWS, None

    async def no_dependencies(*_args: Any) -> list[Any]:
        return []

    async def no_clustering(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {'cluster_count': 0}

    async def no_repository() -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(stats_dataset, '_read', read)
    monkeypatch.setattr(stats_dataset, 'check_region_dependencies', no_dependencies)
    monkeypatch.setattr(stats_dataset, 'stall_reason', lambda *_a, **_k: None)
    monkeypatch.setattr(stats_dataset, 'read_last_clustering_meta', no_clustering)
    monkeypatch.setattr('src.config.project_context.current_project_id', lambda: None)
    no_session: Any = None  # the patched reads take none
    return asyncio.run(
        stats_dataset.build_dataset_stats(ItemFilter(), no_session, repository_index=no_repository)
    )


def test_every_box_is_counted_once_whatever_its_state(stats: dict[str, Any]) -> None:
    # two accepted boxes on one crop and one rejected box on another: three boxes, not two crops
    assert stats['regions']['total_detected'] == 3


def test_only_accepted_boxes_cover_a_crop(stats: dict[str, Any]) -> None:
    assert stats['regions']['boxed'] == 2
