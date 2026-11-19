"""The image view: `GET /images` (gallery), `GET /images/{id}` (one image) and the pixel routes.

Counts equal an items-index aggregate, held-out and excluded items are hidden by default, an item
filter joins through the items, the sort options and the cursor are served, and the detail carries
every item with the boxes to draw (it replaces `GET /crops/{id}/context`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from curation.query_fakes import QueryFakeOpenSearch
from src.config import IndexRole, index_name
from src.config.curation_accessors import base_curation_config
from src.routers.curation import images_view as route


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _jpeg(size: tuple[int, int]) -> bytes:
    import io

    out = io.BytesIO()
    Image.new('RGB', size).save(out, format='JPEG')
    return out.getvalue()


CFG = base_curation_config()
ITEMS = CFG.items_index
IMAGES = index_name(CFG, IndexRole.IMAGES)
BASE = '/curation/projects/default'
ASC = {'sort': 'indexed_at:asc'}


def _client(fake: Any, monkeypatch: pytest.MonkeyPatch, policy: str = 'store') -> TestClient:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    async def _policy() -> str:
        return policy

    monkeypatch.setattr(route, 'get_location_policy', _policy)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return TestClient(app)


def _image(n: str, indexed: str, **extra: Any) -> dict[str, Any]:
    return {
        'image_id': n,
        'image_path': f'/data/{n}.jpg',
        'width': 640,
        'height': 480,
        'source': 'disk',
        'indexed_at': indexed,
        **extra,
    }


def _item(n: str, image: str, rank: int, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': n,
        'image_id': image,
        'crop_rank_in_image': rank,
        'bbox_norm': [0.1, 0.1, 0.5, 0.5],
        **extra,
    }


def _detail_fake() -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch(
        {
            ITEMS: {
                'a1': _item(
                    'a1',
                    'img-a',
                    1,
                    class_id=3,
                    class_name='sedan',
                    class_validated=True,
                    region_status='verify_rejected',
                    region_boxes=[
                        {'box_id': 'b1', 'bbox_norm': [0.15, 0.15, 0.2, 0.2], 'state': 'accepted'},
                        {
                            'box_id': 'b2',
                            'bbox_norm': [0.5, 0.5, 0.6, 0.6],
                            'state': 'rejected',
                            'rejection_reason': 'verifier_no_verdict',
                        },
                    ],
                ),
                'a2': _item('a2', 'img-a', 2, test_holdout=True),
                'b1': _item('b1', 'img-b', 1),
            },
            IMAGES: {
                'img-a': {
                    **_image('img-a', '2026-09-01T00:00:00', dataset_split='val'),
                    'width': 1920,
                    'height': 1080,
                    'capture': {
                        'taken_local': '2026-08-01T10:00:00',
                        'has_location': True,
                        'location': {'lat': 47.123456, 'lon': 8.654321},
                    },
                    'pe_embedding': [0.0] * 4,
                },
                'img-b': _image('img-b', '2026-09-02T00:00:00'),
            },
        }
    )


def _legacy_image_world(path: str) -> QueryFakeOpenSearch:
    return QueryFakeOpenSearch(
        {
            ITEMS: {},
            IMAGES: {
                'img-a': {
                    **_image('img-a', '2026-09-01T00:00:00'),
                    'image_path': path,
                    'width': None,
                    'height': None,
                }
            },
        }
    )


def test_the_documented_detail_model_matches_what_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client(_detail_fake(), monkeypatch)
    ref = client.app.openapi()['paths']['/curation/projects/{project}/images/{image_id}']['get'][  # type: ignore[attr-defined]
        'responses'
    ]['200']['content']['application/json']['schema']
    assert ref['$ref'].endswith('/ImageDetail')


# --- the pixels -------------------------------------------------------------------------------


def _pixels_client(
    photo_front: Any, docs: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    from curation.picture_world import PictureWorld, picture_client

    return picture_client(PictureWorld(docs, {}), monkeypatch)


def test_file_and_thumbnail_serve_the_original_and_the_stored_thumbnail_by_image_id(
    photo_front: Any, derived_store: Path, derived_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curation.derived_fakes import IMAGE_ID, put_derived

    original = b'\xff\xd8original bytes'
    put_derived(derived_store, 'thumbs', 'grid_360.jpg').write_bytes(b'\xff\xd8grid')
    client = _pixels_client(
        photo_front,
        {IMAGE_ID: {'image_id': IMAGE_ID, 'image_path': photo_front.put('a.jpg', original)}},
        monkeypatch,
    )
    assert client.get(f'{BASE}/images/{IMAGE_ID}/file').content == original
    assert client.get(f'{BASE}/images/{IMAGE_ID}/file', params={'max_dim': 128}).content == (
        b'\xff\xd8grid'
    )
    thumb = client.get(f'{BASE}/images/{IMAGE_ID}/thumbnail', params={'size': 64})
    assert thumb.status_code == 200
    assert thumb.content == b'\xff\xd8grid'
    assert derived_engine.calls == []


def test_pixels_of_an_image_the_project_does_not_hold_are_a_404_with_no_bytes(
    photo_front: Any, derived_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _pixels_client(photo_front, {}, monkeypatch)
    for suffix in ('file', 'thumbnail'):
        r = client.get(f'{BASE}/images/{"cd" * 16}/{suffix}')
        assert r.status_code == 404
        assert r.headers['content-type'].startswith('application/json')


def test_pixels_of_a_vanished_file_answer_the_typed_source_missing_body(
    photo_front: Any, derived_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curation.derived_fakes import IMAGE_ID

    gone = str(photo_front.root / 'x.jpg')
    client = _pixels_client(
        photo_front, {IMAGE_ID: {'image_id': IMAGE_ID, 'image_path': gone}}, monkeypatch
    )
    for suffix in ('file', 'thumbnail'):
        r = client.get(f'{BASE}/images/{IMAGE_ID}/{suffix}', params={'max_dim': 300})
        assert r.status_code == 404, r.text
        detail = r.json()['detail']
        assert detail['error'] == 'source_missing'
        assert detail['root_mounted'] is True
    r = client.get(f'{BASE}/images/{IMAGE_ID}/file')
    assert r.status_code == 404
    assert r.json()['detail']['error'] == 'source_missing'
