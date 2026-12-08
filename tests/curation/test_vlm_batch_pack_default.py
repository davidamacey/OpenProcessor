"""``POST /vlm/label_batch`` pins the active pack into the job when the request names none; a
leftover settings-doc ``prompt_pack`` key does not override it."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.curation import CurationConfig
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers.curation import router as curation_router

    paths = {}
    for name in ('pallet_v1', 'food_v2'):
        data = GENERIC_ITEM_PACK.to_dict()
        data['name'] = name
        paths[name] = tmp_path / f'{name}.json'
        paths[name].write_text(json.dumps(data))
    cfg = CurationConfig(prompt_pack_path=paths['pallet_v1'], prompt_pack_paths=(paths['food_v2'],))
    monkeypatch.setattr('src.config.curation_accessors.get_curation_config', lambda: cfg)
    monkeypatch.setattr(
        'src.services.curation.settings_store.get_curation_settings',
        AsyncMock(return_value={'defaults': {'prompt_pack': 'food_v2'}}),
    )

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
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
