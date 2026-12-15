"""The capture-date range on the review queue: every tab serves ``taken_from`` /
``taken_to`` as ``date`` specs, and the same params reach the record's queue read.

The rows the range keeps are proved on PostgreSQL by ``tests/db/test_photo_reads.py``."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from fastapi.testclient import TestClient

from curation.review_rail_fakes import review_client, serve_review_queue
from src.db.queries.item_filter.photos import _taken
from src.db.queries.item_filter.scope import Binder
from src.services.curation import review_tabs
from src.services.curation.review_filter_specs import FILTER_SPECS
from src.services.curation.review_listing import review_filter
from tests._fake_args import fake_as


BASE = '/curation/projects/default/review'


class _Binder:
    def bind(self, value: Any, *, cast: str | None = None) -> str:
        return f':{cast}'


def _compile(tab: str, filters: Any) -> None:
    _taken(review_filter(tab, filters)[0], fake_as(Binder, _Binder()), 'c')


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return review_client()


@pytest.mark.parametrize('tab', [t for t in review_tabs.QUEUES if t != 'regions'])
def test_every_tab_serves_the_capture_range_as_date_specs(tab: str) -> None:
    assert {'taken_from', 'taken_to'} <= set(review_tabs.tab_filters(tab))
    served = {t['id']: t for t in review_tabs.review_tab_catalog()}[tab]
    kinds = {s['param']: s['kind'] for s in served['filter_specs']}
    assert kinds['taken_from'] == kinds['taken_to'] == 'date'


def test_the_date_specs_are_optional_with_no_default() -> None:
    for param in ('taken_from', 'taken_to'):
        assert FILTER_SPECS[param]['default'] is None
        assert FILTER_SPECS[param]['allows_unset'] is True


def test_the_range_reaches_the_queue_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = serve_review_queue(client.app, monkeypatch)
    for params in (
        {'taken_from': '2024-03-01', 'taken_to': '2024-03-31'},
        {'taken_from': '2024-04-01'},
        {'taken_to': '2024-03-05'},
    ):
        assert client.get(f'{BASE}/check_machine', params=params).status_code == 200
    asked = [(f.item.taken_from, f.item.taken_to) for _tab, f, _kw in calls.pages]
    assert asked == [
        (dt.date(2024, 3, 1), dt.date(2024, 3, 31)),
        (dt.date(2024, 4, 1), None),
        (None, dt.date(2024, 3, 5)),
    ]


def test_a_bad_date_or_inverted_range_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_review_queue(client.app, monkeypatch, on_ask=_compile)
    assert (
        client.get(f'{BASE}/check_machine', params={'taken_from': 'not-a-date'}).status_code == 422
    )
    inverted = client.get(
        f'{BASE}/check_machine', params={'taken_from': '2024-06-01', 'taken_to': '2024-03-01'}
    )
    assert inverted.status_code == 400
    assert 'is after taken_to' in inverted.json()['detail']
