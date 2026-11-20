"""A smaller backend-owned read-out. (The dismissals and the history are in
``test_label_undo_routes.py``.)

- ``GET /regions/suspected_false_positives`` defaults its threshold on the
  server and reports the default.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config.curation_accessors import base_curation_config


ITEMS = base_curation_config().items_index


def _client(fake: Any) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake

    async def no_session() -> object:
        return object()

    app.dependency_overrides[get_db] = no_session
    return TestClient(app)


@pytest.mark.usefixtures('reference_region_profile')
def test_suspected_fp_threshold_defaults_server_side(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.routers.curation import regions_fp

    class _Store:
        metadata: dict[str, Any] = {}

        def load(self) -> bool:
            return False

    monkeypatch.setattr('src.services.detection.fp_store.FalsePositiveCentroidStore', _Store)
    r = _client(QueryFakeOpenSearch({ITEMS: {}})).get(
        '/curation/projects/default/regions/suspected_false_positives'
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['threshold'] == regions_fp.SUSPECTED_FP_MAX_DISTANCE
    assert body['default_threshold'] == regions_fp.SUSPECTED_FP_MAX_DISTANCE
