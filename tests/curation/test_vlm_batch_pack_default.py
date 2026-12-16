"""``POST /vlm/label_batch`` pins the active pack into the job when the request names none; a
leftover settings-doc ``prompt_pack`` key does not override it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from curation.auto_label_fixtures import store_packs
    from src.routers.curation import router as curation_router

    store_packs('pallet_v1', 'food_v2')
    monkeypatch.setattr(
        'src.services.curation.settings_store.get_curation_settings',
        AsyncMock(return_value={'defaults': {'prompt_pack': 'food_v2'}}),
    )

    from _curation_app import shared_curation_app

    app = shared_curation_app(curation_router)
    from src.core.db_session import get_db

    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app)


def test_label_batch_pins_the_active_pack_not_a_stale_settings_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued: list[dict[str, Any]] = []

    async def start(_session: Any, kind: str, params: dict[str, Any]) -> dict[str, Any]:
        queued.append({'kind': kind, **params})
        return {'job_id': 'j1', 'status': 'queued'}

    monkeypatch.setattr('src.services.curation.vlm_batch_jobs.start', start)
    r = client.post('/curation/projects/default/vlm/label_batch', json={'crop_ids': ['a']})
    assert r.status_code == 202, r.text
    assert queued[0]['kind'] == 'vlm_label_batch'
    assert queued[0]['pack_name'] == 'pallet_v1'
