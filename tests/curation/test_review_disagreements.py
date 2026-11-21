"""A tab id that is not a queue answers 404 ``not_a_queue``.

The ``disagreements`` queue reads the probe's result table on the record; its rules are proved on
PostgreSQL by ``tests/db/test_review_disagreements.py``. The standard queues' own rules are in
``tests/db/test_review_routes.py``.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from curation.review_rail_fakes import review_client, serve_review_rail


URL = '/curation/projects/default/review'


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    client = review_client(monkeypatch)
    serve_review_rail(client.app, monkeypatch)
    return client


def test_a_tab_that_is_not_a_queue_answers_404(app_client: TestClient) -> None:
    r = app_client.get(f'{URL}/totally-not-a-tab')
    assert r.status_code == 404
    assert r.json()['detail']['error'] == 'not_a_queue'
    assert 'disagreements' in r.json()['detail']['message']
