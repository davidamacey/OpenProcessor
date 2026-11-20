"""Read endpoints fail closed: an OpenSearch outage is a 503, never an
empty/zero answer that looks like real data.

``GET /ingest/region_drain`` used to answer ``total_unfinished: 0`` on an
outage — exactly the "worker has caught up" signal an ingest walker
waits for. Same shape of bug on ``/ingest/status``, ``/classes`` (counts)
and ``/stats/classes`` (registry join). Single-item reads tell a missing
item (404) from an outage (503).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError


# The regions queue exists only while a region profile is active (GH #51).
pytestmark = pytest.mark.usefixtures('reference_region_profile')


pytest_plugins = ['_records_world']


def _client(fake: Any, session: Any = None) -> TestClient:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    if session is not None:
        from src.core.db_session import get_db

        app.dependency_overrides[get_db] = session
    return TestClient(app)


def _down() -> AsyncMock:
    fake = AsyncMock()
    boom = AsyncMock(
        side_effect=OpenSearchConnectionError('N/A', 'connection refused', OSError('refused'))
    )
    fake.search = boom
    fake.count = boom
    fake.get = boom
    return fake


@pytest.mark.parametrize(
    'path',
    [
        '/curation/projects/default/ingest/region_drain',
        '/curation/projects/default/ingest/status',
        '/curation/projects/default/classes',
        '/curation/projects/default/review/regions/locate?crop_id=c1',
        '/curation/projects/default/crops/c1/history',
    ],
)
@pytest.mark.db
@pytest.mark.usefixtures('world')
def test_outage_is_503(path: str) -> None:
    r = _client(_down()).get(path)
    assert r.status_code == 503, (path, r.status_code, r.text)


def test_stats_classes_registry_failure_is_503(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenRegistry:
        async def snapshot(self, *_a: Any, **_k: Any) -> Any:
            raise OSError('registry unreadable')

    monkeypatch.setattr('src.routers.curation.get_class_registry', _BrokenRegistry)
    import uuid

    from src.services.curation.class_counts import ClassCounts

    async def no_session() -> Any:
        yield None

    monkeypatch.setattr(
        'src.services.curation.stats_classes.current_project_id', lambda: uuid.uuid4()
    )
    monkeypatch.setattr(
        'src.services.curation.stats_classes.read_class_counts',
        AsyncMock(return_value=ClassCounts()),
    )
    client = _client(AsyncMock(), session=no_session)
    r = client.get('/curation/projects/default/stats/classes')
    assert r.status_code == 503, r.text


@pytest.mark.db
@pytest.mark.usefixtures('world')
def test_missing_item_is_still_404() -> None:
    """The history is read from the item's claims, so an item that is not in the project is a 404
    of the record (pending the wave run: a database)."""
    missing = '00000000000000000000000000000001'
    assert (
        _client(AsyncMock()).get(f'/curation/projects/default/crops/{missing}/history').status_code
        == 404
    )
