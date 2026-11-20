"""Row shapes of the region list routes.

A row is the full wire item plus ``region_box_id``. A request that selects
boxes returns one row per matching box (all box filters matching the SAME
box); one that selects only items returns item rows with a null box id.
``total`` counts items and ``total_rows`` rows.
"""

from __future__ import annotations

from typing import Any

import pytest
from _region_profile_fixture import REFERENCE_REGION_DETECTOR_MODEL
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.clients.curation_opensearch.ensure_overlay_fields import (
    ensure_items_inner_result_window,
    inner_result_window,
)
from src.config import IndexRole, get_region_fields, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.region_boxes import RegionBox, boxes_write_fields


F = get_region_fields()
CFG = base_curation_config()
ITEMS = index_name(CFG, IndexRole.ITEMS)
PREFIX = '/curation/projects/default'

pytestmark = pytest.mark.usefixtures('reference_region_profile')


def _client(fake: Any) -> TestClient:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _box(box_id: str, state: str = 'accepted', **over: Any) -> RegionBox:
    n = int(box_id[1:])
    x = 0.01 * (n % 90)
    kwargs: dict[str, Any] = {
        'box_id': box_id,
        'bbox_norm': (x, 0.1, x + 0.05, 0.3),
        'state': state,
    }
    kwargs.update(over)
    return RegionBox(**kwargs)


def _item(crop_id: str, boxes: list[RegionBox], **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        **boxes_write_fields(boxes, current_src={}),
        F.status: 'detected',
        **extra,
    }


def _rows(body: dict[str, Any]) -> list[tuple[str, str | None]]:
    return [(r['crop_id'], r['region_box_id']) for r in body['items']]


def _get(docs: dict[str, dict[str, Any]] | TestClient, path: str, **params: Any) -> dict[str, Any]:
    """GET ``path``; ``docs`` is a doc set (one fake per call) or a client
    to reuse -- a test making several calls reuses one, since the first
    request's index bootstrap raises that fake's inner-hits window and the
    process remembers it."""
    client = docs if isinstance(docs, TestClient) else _client(QueryFakeOpenSearch({ITEMS: docs}))
    resp = client.get(f'{PREFIX}{path}', params=params)
    assert resp.status_code == 200, resp.text
    body: dict[str, Any] = resp.json()
    return body


def test_training_cohort_per_box_modes_return_a_row_per_box() -> None:
    from src.services.detection.profile_registry import region_profile_or_neutral

    seg = region_profile_or_neutral().segmenter_name
    docs = {
        'blind': _item(
            'blind',
            [_box('b1', detector=seg), _box('b2', detector=seg), _box('b3', detector='other')],
            **{F.verified: True, F.detector_chain: [f'{REFERENCE_REGION_DETECTOR_MODEL}:miss']},
        ),
    }

    body = _get(docs, '/regions/training_candidates', mode='detector_blind_spots')

    assert sorted(_rows(body)) == [('blind', 'b1'), ('blind', 'b2')]
    assert body['total'] == 1
    assert body['total_rows'] == 2
    assert {r['selection_reason'] for r in body['items']} == {body['selection_reason']}


def test_training_cohort_item_modes_return_one_item_row() -> None:
    docs = {
        'both': _item(
            'both',
            [_box('b1'), _box('b2')],
            **{F.detector_chain: ['det:hit', 'seg:hit'], F.label_source: 'human'},
        )
    }

    body = _get(docs, '/regions/training_candidates', mode='human_corrected')

    assert _rows(body) == [('both', None)]
    assert body['total'] == body['total_rows'] == 1


def test_fp_cohort_lists_the_fp_box_of_a_detected_item() -> None:
    docs = {'mixed': _item('mixed', [_box('b1'), _box('b2', 'false_positive')])}

    body = _get(docs, '/regions/training_candidates', mode='false_positives')

    assert _rows(body) == [('mixed', 'b2')]


# ---------------------------------------------------------------------------
# inner_hits window
# ---------------------------------------------------------------------------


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
