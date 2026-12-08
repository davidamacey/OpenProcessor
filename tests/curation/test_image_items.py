"""`POST /images/{image_id}/items`: a person draws a box and it becomes an item.

The pure parts are tested here: a retry is answered from the stored item or refused as reused, a
refused box is a 422 before anything is read, an unknown class is a 422. The write itself (the
item row, the three claims, the hold-out freeze, one item for two parallel requests, the operation
row rolled back for the loser) is ``tests/db/test_draw_writes.py``, pending the wave run.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import RequestRejectedError
from src.services.curation import image_item_write as write


BASE = '/curation/projects/default'
BOX = [0.2, 0.2, 0.6, 0.7]
STORED = {'bbox_norm': BOX, 'class_name': 'Car', 'crop_id': 'c1'}


@pytest.fixture
def client() -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    return TestClient(app)


def _body(**over: Any) -> dict[str, Any]:
    return {'bbox_norm': BOX, 'class_name': 'car', 'request_id': str(uuid.uuid4()), **over}


def test_a_repeat_with_the_same_box_and_class_is_the_stored_item() -> None:
    assert write._repeat(STORED, BOX, ' car ') is STORED


@pytest.mark.parametrize(('box', 'class_name'), [([0.2, 0.2, 0.6, 0.8], 'car'), (BOX, 'truck')])
def test_a_reused_request_id_with_another_box_or_class_is_a_409_carrying_the_stored_item(
    box: list[float], class_name: str
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        write._repeat(STORED, box, class_name)
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'request_id_reused'
    assert refused.value.detail['item'] == STORED


@pytest.mark.parametrize(
    ('box', 'code'),
    [
        ([0.2, 0.2, 1.4, 0.7], 'box_out_of_image'),
        ([0.5, 0.2, 0.2, 0.7], 'degenerate_box'),
        ([0.2, 0.2, 0.201, 0.7], 'box_too_small'),
    ],
)
def test_box_refusals(client: TestClient, box: list[float], code: str) -> None:
    resp = client.post(f'{BASE}/images/img-1/items', json=_body(bbox_norm=box))
    assert (resp.status_code, resp.json()['detail']['error']) == (422, code)


@pytest.mark.asyncio
async def test_an_unknown_or_deprecated_class_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def none(_name: str) -> None:
        return None

    monkeypatch.setattr(write, 'class_id_for_name', none)
    with pytest.raises(RequestRejectedError) as refused:
        await write._active_class('ghost')
    assert refused.value.status_code == 422
