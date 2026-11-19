"""The review-dismissal list.

- ``GET /crops?review_dismissed=true`` lists items hidden from review;
  ``POST /crops/{id}/review_undismiss`` returns one to the queues;
  items carry ``review_dismissed_at``.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.crops_route_fakes import BASE, Scripted, counts, record, scripted_client
from curation.query_fakes import QueryFakeOpenSearch
from src.config import IndexRole, index_name
from src.config.curation_accessors import base_curation_config
from src.domain.list_totals import Total
from src.services.curation.crop_listing import CropPage


if TYPE_CHECKING:
    import pytest

CFG = base_curation_config()
ITEMS = CFG.items_index
IMAGES = index_name(CFG, IndexRole.IMAGES)
DISMISSED_AT = dt.datetime(2026, 9, 1, tzinfo=dt.UTC)


def _client(fake: Any) -> TestClient:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _fake() -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch(
        {
            ITEMS: {
                'a1': {'crop_id': 'a1', 'image_id': 'img-a', 'crop_rank_in_image': 1},
                'a2': {'crop_id': 'a2', 'image_id': 'img-a', 'crop_rank_in_image': 2},
                'b1': {
                    'crop_id': 'b1',
                    'image_id': 'img-b',
                    'review_dismissed_at': '2026-09-01T00:00:00+00:00',
                    'review_dismissed_by': 'human',
                },
            },
            IMAGES: {
                'img-a': {
                    'image_id': 'img-a',
                    'image_path': '/data/a.jpg',
                    'width': 1920,
                    'height': 1080,
                    'source': 'disk_a',
                    'indexed_at': '2026-09-01T00:00:00+00:00',
                    'pe_embedding': [0.0] * 4,
                }
            },
        }
    )


def test_dismissed_list_asks_for_the_dismissed_and_serves_the_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    script.page = CropPage(
        [record(1, review_dismissed_at=DISMISSED_AT)], None, counts(Total.exact(1))
    )
    client = scripted_client(monkeypatch, script)
    r = client.get(f'{BASE}/crops', params={'review_dismissed': 'true'})
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['filter'].review_dismissed is True
    assert r.json()['crops'][0]['review_dismissed_at'] == '2026-09-01T00:00:00+00:00'


def test_a_listed_item_that_is_not_dismissed_serves_no_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Scripted()
    script.page = CropPage([record(1)], None, counts(Total.exact(1)))
    client = scripted_client(monkeypatch, script)
    (served,) = client.get(f'{BASE}/crops', params={'review_dismissed': 'false'}).json()['crops']
    assert script.page_calls[-1]['filter'].review_dismissed is False
    assert served['review_dismissed_at'] is None


def test_undismiss_returns_the_item_to_the_queues() -> None:
    fake = _fake()
    client = _client(fake)
    r = client.post('/curation/projects/default/crops/b1/review_undismiss')
    assert r.status_code == 200, r.text
    assert r.json()['review_dismissed_at'] is None
    assert fake.docs(ITEMS)['b1'].get('review_dismissed_at') is None
