"""Live: draw a box, move it, delete it, undo it, against the record.

The drawn item is created on a seeded image, so the seeded cohorts other tests rely on are never
edited. Every claim is checked by reading the item back, not only in the response. Concurrent edits holding the
same revision: exactly one wins. The real COCO ingest checks (embed, re-detect) run in the opt-in
Cropwright write tier, because this harness has a fake frame engine.
"""

from __future__ import annotations

import concurrent.futures
import uuid
from typing import Any

import pytest

from src.domain.item_geometry import crop_revision

from ._record import crop_files, item_doc, served_url
from .conftest import CLASS_NAMES


pytestmark = pytest.mark.live

BOX = [0.2, 0.2, 0.5, 0.5]
MOVED = [0.3, 0.3, 0.7, 0.8]


@pytest.fixture(scope='module')
def image_id(api_client: Any) -> str:
    resp = api_client.get('/images', params={'limit': 1})
    assert resp.status_code == 200, resp.text
    return str(resp.json()['items'][0]['image_id'])


@pytest.fixture(scope='module')
def drawn(api_client: Any, image_id: str) -> dict[str, Any]:
    resp = api_client.post(
        f'/images/{image_id}/items',
        json={'bbox_norm': BOX, 'class_name': CLASS_NAMES[0], 'request_id': str(uuid.uuid4())},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_a_drawn_item_exists_with_a_human_class(api_client: Any, drawn: dict[str, Any]) -> None:
    doc = item_doc(api_client, drawn['item']['crop_id'])
    assert (doc['class_source'], doc['class_validated']) == ('human', True)
    assert (doc['geometry_source'], doc['geometry_revision'], doc['bbox_norm']) == ('human', 1, BOX)
    assert drawn['embedding_state'] in ('embedded', 'deferred')


def test_move_bumps_the_revision_and_changes_the_crop(
    api_client: Any, image_id: str, drawn: dict[str, Any]
) -> None:
    crop_id = drawn['item']['crop_id']
    before = api_client.get(f'/crops/{crop_id}/thumbnail')
    assert before.status_code == 200, before.text
    files_before = crop_files(image_id)
    assert files_before, 'the drawn box has no crop file in the store'
    resp = api_client.patch(
        f'/crops/{crop_id}/geometry', json={'bbox_norm': MOVED, 'expected_geometry_revision': 1}
    )
    assert resp.status_code == 200, resp.text
    # The URL carries the digest of the box the crop cuts, not the edit counter, and the photo's cache key.
    path, query = served_url(resp.json()['item']['thumbnail_url'])
    assert path.endswith(f'/crops/{crop_id}/thumbnail'), path
    assert query['v'] == str(crop_revision(MOVED)), query
    assert query['c'], query
    doc = item_doc(api_client, crop_id)
    assert (doc['geometry_revision'], doc['bbox_norm']) == (2, MOVED)
    # The file is named by the box, so a moved box is a new stored file. Its bytes cannot differ
    # here (the harness's stub engine writes the same JPEG for every file), and a stored picture
    # carries no ETag (the front sends the object Python names), so the store itself is the witness.
    after = api_client.get(f'/crops/{crop_id}/thumbnail')
    assert after.status_code == 200, after.text
    assert crop_files(image_id) - files_before, 'the moved box reused the old file'


def test_two_edits_with_the_same_revision_one_wins(api_client: Any, drawn: dict[str, Any]) -> None:
    crop_id = drawn['item']['crop_id']
    current = api_client.get(f'/crops/{crop_id}').json()['geometry_revision']

    def edit(box: list[float]) -> int:
        return api_client.patch(
            f'/crops/{crop_id}/geometry',
            json={'bbox_norm': box, 'expected_geometry_revision': current},
        ).status_code

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        codes = sorted(pool.map(edit, ([0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9])))
    assert codes == [200, 409]


def test_undo_restores_the_geometry(api_client: Any, drawn: dict[str, Any]) -> None:
    crop_id = drawn['item']['crop_id']
    before = item_doc(api_client, crop_id)
    resp = api_client.post(
        f'/crops/{crop_id}/geometry/undo',
        json={'expected_geometry_revision': before['geometry_revision']},
    )
    assert resp.status_code == 200, resp.text
    after = item_doc(api_client, crop_id)
    assert after['bbox_norm'] != before['bbox_norm']
    assert after['geometry_revision'] == before['geometry_revision'] + 1


def test_delete_as_not_an_object_and_restore(api_client: Any, drawn: dict[str, Any]) -> None:
    crop_id = drawn['item']['crop_id']
    gone = api_client.post(
        '/crops/batch_exclude', json={'crop_ids': [crop_id], 'reason': 'not_an_object'}
    )
    assert gone.status_code == 200, gone.text
    assert item_doc(api_client, crop_id)['class_excluded'] is True
    back = api_client.post('/crops/batch_unexclude', json={'crop_ids': [crop_id]})
    assert back.status_code == 200, back.text
    assert item_doc(api_client, crop_id)['class_excluded'] is False
