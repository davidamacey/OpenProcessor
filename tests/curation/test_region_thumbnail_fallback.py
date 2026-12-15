"""``GET /crops/{id}/region_thumbnail?box_id=`` renders one region box.

A rejected box (a ``verify_rejected`` item's only box) is still reviewable,
so it renders like any other state; the ``box_id`` is required and must
name a box the crop holds. This exercises the real FastAPI route (not just
the lower-level ``image_serving`` helpers already covered by
``test_curation_images.py``), so the ``_fetch_crop`` source-includes list
and the router's box lookup are proven together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.derived_fakes import IMAGE_ID
from curation.picture_world import PictureWorld, picture_client
from src.domain.region_boxes import RegionBox, boxes_write_fields
from tests._fake_args import fastapi_app


if TYPE_CHECKING:
    from fastapi.testclient import TestClient


@pytest.fixture
def app_client(
    photo_front: Any, derived_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    path = photo_front.put('source.jpg', b'\xff\xd8source')

    def doc(status: str, boxes: list[RegionBox] | None) -> dict[str, Any]:
        written = boxes_write_fields(boxes, current_src={}) if boxes else {}
        return {
            'image_id': IMAGE_ID,
            'image_path': path,
            'bbox_norm': [0.0, 0.0, 1.0, 1.0],
            'region_status': status,
            **written,
        }

    docs = {
        'rejected_only': doc(
            'verify_rejected',
            [RegionBox(box_id='b1', bbox_norm=(0.1, 0.1, 0.4, 0.4), state='rejected')],
        ),
        'no_boxes': doc('no_region_visible', None),
        'detected': doc(
            'detected',
            [
                RegionBox(box_id='b1', bbox_norm=(0.2, 0.2, 0.6, 0.6), state='accepted'),
                RegionBox(box_id='b2', bbox_norm=(0.5, 0.5, 0.9, 0.9), state='accepted'),
            ],
        ),
    }
    return picture_client(PictureWorld({}, docs), monkeypatch)


def _get(client: TestClient, crop_id: str, **params: str) -> Any:
    return client.get(f'/curation/projects/default/crops/{crop_id}/region_thumbnail', params=params)


def _docs_behind(client: TestClient, module: Any) -> dict[str, dict[str, Any]]:
    return fastapi_app(client).state.world.items


def test_region_thumbnail_renders_a_rejected_box(app_client: TestClient) -> None:
    r = _get(app_client, 'rejected_only', box_id='b1')
    assert r.status_code == 200, r.text
    # Python names the stored file; the front sends its bytes (``x-op-store-key``, empty body).
    assert r.content == b''
    assert r.headers['content-type'] == 'image/jpeg'
    assert r.headers['x-op-store-key'].startswith('projects/')


def test_region_thumbnail_renders_the_named_box_not_the_first(
    app_client: TestClient, derived_engine: Any
) -> None:
    """Each box is cut from its own coordinates: two boxes of one crop ask the engine for two
    different cuts."""
    first = _get(app_client, 'detected', box_id='b1')
    second = _get(app_client, 'detected', box_id='b2')
    assert first.status_code == second.status_code == 200
    asked = [call['derived'].cuts[0].box for call in derived_engine.calls]
    assert asked == [(0.2, 0.2, 0.6, 0.6), (0.5, 0.5, 0.9, 0.9)]


def test_region_thumbnail_requires_a_box_id(app_client: TestClient) -> None:
    r = _get(app_client, 'detected')
    assert r.status_code == 422
    assert r.json()['detail']['error'] == 'box_id_required'


def test_region_thumbnail_unknown_box_id_is_404(app_client: TestClient) -> None:
    r = _get(app_client, 'detected', box_id='b9')
    assert r.status_code == 404
    assert r.json()['detail']['error'] == 'unknown_box_id'


def test_region_thumbnail_404s_for_a_crop_with_no_boxes(app_client: TestClient) -> None:
    r = _get(app_client, 'no_boxes', box_id='b1')
    assert r.status_code == 404


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


def test_region_thumbnail_is_revalidated_not_cached_for_an_hour(app_client: TestClient) -> None:
    r = _get(app_client, 'detected', box_id='b1')

    assert r.status_code == 200
    assert r.headers['cache-control'] == 'no-cache'
    etag = r.headers['etag']
    same = app_client.get(
        '/curation/projects/default/crops/detected/region_thumbnail',
        params={'box_id': 'b1'},
        headers={'If-None-Match': etag},
    )
    assert same.status_code == 304
    assert same.content == b''
    assert _get(app_client, 'detected', box_id='b2').headers['etag'] != etag


def test_region_thumbnail_etag_changes_when_the_box_moves(
    app_client: TestClient,
) -> None:
    from src.routers.curation import images as curation_images

    before = _get(app_client, 'detected', box_id='b1').headers['etag']
    docs = _docs_behind(app_client, curation_images)
    docs['detected']['region_boxes'][0]['bbox_norm'] = [0.25, 0.25, 0.65, 0.65]

    moved = app_client.get(
        '/curation/projects/default/crops/detected/region_thumbnail',
        params={'box_id': 'b1'},
        headers={'If-None-Match': before},
    )

    assert moved.status_code == 200
    assert moved.headers['etag'] != before
