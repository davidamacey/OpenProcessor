"""`GET /review/{tab}` refuses a cursor minted for another sort.

Paging a queue to its end past 10,000 rows is proved on PostgreSQL by
``tests/db/test_review_routes.py::test_to_label_holds_the_open_unlabeled_items_and_pages_to_the_end``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from curation.review_rail_fakes import review_client, serve_review_rail
from src.services.curation.list_cursor import encode_cursor


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

BASE = '/curation/projects/default'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    client = review_client(monkeypatch)
    serve_review_rail(client.app, monkeypatch)
    return client


def test_cursor_of_another_sort_is_refused(client: TestClient) -> None:
    foreign = encode_cursor('detector_confidence:desc', [0.5, 1])
    r = client.get(
        f'{BASE}/review/to_label',
        params={'cursor': foreign, 'sort': 'recent'},
    )
    assert r.status_code == 400
    assert r.json()['detail']['error'] == 'cursor_invalid'
