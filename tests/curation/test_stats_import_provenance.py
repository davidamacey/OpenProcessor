"""``/stats/dataset`` keeps imports out of the human and VLM counts and
counts them on their own (``validated_by_import`` and friends).

The counts roll up the record's summary rows (``src.db.repos.stats_reads``); the rows here are
those of two human-reviewed items, one imported item and one VLM-verified item, and the roll-up
runs for real. Reading the rows from PostgreSQL is held by ``tests/db/test_stats_routes.py``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.db.repos.stats_reads import BoxRow, ItemRow, RegionRow
from src.domain.item_filter import ItemFilter
from src.services.curation import stats_dataset


#: (source, class id, class source, validated, holdout, n): human x2, import x1, VLM x1.
ITEM_ROWS = [
    ItemRow('camera', 3, 'human', True, False, 2),
    ItemRow('camera', 3, 'external_label', True, False, 1),
    ItemRow('camera', 3, 'vlm', False, False, 1),
]
#: (status, validated, verifier, n)
REGION_ROWS = [
    RegionRow('detected', True, 'human', 2),
    RegionRow('detected', True, 'import', 1),
    RegionRow('detected', False, 'vision-model-1', 1),
]
#: (detector, state, n)
BOX_ROWS = [
    BoxRow('human', 'accepted', 2),
    BoxRow('import', 'accepted', 1),
    BoxRow('sam3', 'accepted', 1),
]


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


def test_class_labels_an_import_validated_have_their_own_count(stats: dict[str, Any]) -> None:
    assert stats['validated'] == 3  # the legacy total still counts all validated
    assert stats['validated_by_import'] == 1
    assert stats['labeled']['by_import'] == 1
    assert stats['labeled']['by_human'] == 2
    assert stats['labeled']['other'] == 0  # an import is not "unknown provenance"


def test_human_counts_exclude_imports(stats: dict[str, Any]) -> None:
    regions = stats['regions']
    assert regions['validated_by_human'] == 2
    assert regions['verified_by_human'] == 2
    assert regions['by_human_drew'] == 2


def test_import_region_counts(stats: dict[str, Any]) -> None:
    regions = stats['regions']
    assert regions['validated_by_import'] == 1
    assert regions['verified_by_import'] == 1
    assert regions['by_import'] == 1


def test_an_import_is_not_counted_as_the_vlm(stats: dict[str, Any]) -> None:
    # two human + one import + one VLM verifier: only the last is the VLM's.
    assert stats['regions']['verified_by_vlm'] == 1
