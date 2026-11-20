"""The inner-hits window of the region rows' OpenSearch half.

The row shapes of the region list routes moved to ``tests/curation/test_regions_route.py`` (a scripted
record read); this file goes with the OpenSearch half of ``region_rows``.
"""

from __future__ import annotations

import pytest

from curation.query_fakes import QueryFakeOpenSearch
from src.clients.curation_opensearch.ensure_overlay_fields import (
    ensure_items_inner_result_window,
    inner_result_window,
)
from src.config import IndexRole, index_name
from src.config.curation_accessors import base_curation_config


CFG = base_curation_config()
ITEMS = index_name(CFG, IndexRole.ITEMS)

pytestmark = pytest.mark.usefixtures('reference_region_profile')


@pytest.mark.asyncio
async def test_inner_window_ensure_issues_one_put_when_low_and_none_when_enough() -> None:
    fake = QueryFakeOpenSearch({ITEMS: {}})
    fake.max_inner_result_window = 20
    limit = CFG.region_max_boxes_per_write

    first = await ensure_items_inner_result_window(fake)
    second = await ensure_items_inner_result_window(fake)

    assert first['max_inner_result_window'] == limit
    assert second['max_inner_result_window'] == limit
    assert len(fake.settings_puts) == 1
    assert fake.settings_puts[0]['body'] == {'index': {'max_inner_result_window': limit}}
    assert inner_result_window(ITEMS) == limit


@pytest.mark.asyncio
async def test_inner_window_ensure_issues_no_put_when_the_default_window_covers_the_box_limit() -> (
    None
):
    # The box limit (74, k-NN issue 3623) is below OpenSearch's default window of 100.
    fake = QueryFakeOpenSearch({ITEMS: {}})

    result = await ensure_items_inner_result_window(fake)

    assert result['max_inner_result_window'] == 100
    assert fake.settings_puts == []


@pytest.mark.asyncio
async def test_inner_window_ensure_never_lowers_a_larger_window() -> None:
    fake = QueryFakeOpenSearch({ITEMS: {}})
    fake.max_inner_result_window = 10_000

    result = await ensure_items_inner_result_window(fake)

    assert result['max_inner_result_window'] == 10_000
    assert fake.settings_puts == []


def test_inner_hits_size_clamps_to_the_window_the_ensure_step_read_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients.curation_opensearch import ensure_overlay_fields
    from src.services.curation.region_rows import inner_hits_size

    limit = CFG.region_max_boxes_per_write
    # Never read back (the ensure step failed): OpenSearch's default window of 100 (above the
    # box limit), so the request can't 400.
    assert inner_hits_size(ITEMS) == limit
    monkeypatch.setitem(ensure_overlay_fields._INNER_RESULT_WINDOWS, ITEMS, 50)
    assert inner_hits_size(ITEMS) == 50
    monkeypatch.setitem(ensure_overlay_fields._INNER_RESULT_WINDOWS, ITEMS, limit + 1000)
    assert inner_hits_size(ITEMS) == limit
