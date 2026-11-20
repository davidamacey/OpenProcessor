"""``on_negative_frame`` on the review queue: machine items an import found on
a reviewed-negative frame (likely false positives), served as a filter spec
and passed to the record's queue read on every tab. The rows each direction keeps are proved on
PostgreSQL by ``tests/db/test_item_reads.py``."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from curation.review_rail_fakes import review_client, serve_review_queue, serve_review_rail
from src.services.curation import review_tabs
from src.services.curation.review_listing import review_filter


BASE = '/curation/projects/default/review'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return review_client(monkeypatch)


def test_the_filter_reaches_the_queue_read_in_both_directions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = serve_review_queue(client.app, monkeypatch)
    for params in ({}, {'on_negative_frame': True}, {'on_negative_frame': False}):
        assert client.get(f'{BASE}/check_machine', params=params).status_code == 200
    assert [review_filter(t, f)[0].on_negative_frame for t, f, _kw in calls.pages] == [
        None,
        True,
        False,
    ]


def test_the_locate_route_honours_the_same_filter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = serve_review_queue(client.app, monkeypatch)
    crop = uuid.UUID(int=5).hex
    got = client.get(
        f'{BASE}/check_machine/locate', params={'crop_id': crop, 'on_negative_frame': True}
    )
    assert got.status_code == 200
    assert got.json()['in_queue'] is True
    assert [review_filter(t, f)[0].on_negative_frame for t, f, _kw in calls.locates] == [True]


def test_the_catalog_serves_the_spec_on_every_tab_that_honours_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_review_rail(client.app, monkeypatch)
    tabs = client.get(f'{BASE}/tabs').json()['tabs']

    assert tabs
    for tab in tabs:
        assert 'on_negative_frame' in tab['filters']
        spec = next(s for s in tab['filter_specs'] if s['param'] == 'on_negative_frame')
        assert [o['value'] for o in spec['options']] == [
            '',
            'true',
            'false',
        ]  # '' = Any: omit the param
    assert 'on_negative_frame' in review_tabs.COMMON_FILTERS
