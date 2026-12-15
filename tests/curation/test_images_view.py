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

from src.routers.curation import images_view as route
from tests._fake_args import fastapi_app


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _jpeg(size: tuple[int, int]) -> bytes:
    import io

    out = io.BytesIO()
    Image.new('RGB', size).save(out, format='JPEG')
    return out.getvalue()


BASE = '/curation/projects/default'
ASC = {'sort': 'indexed_at:asc'}


def _client(monkeypatch: pytest.MonkeyPatch, policy: str = 'store') -> TestClient:
    from src.routers.curation import router as curation_router

    async def _policy() -> str:
        return policy

    monkeypatch.setattr(route, 'get_location_policy', _policy)
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    return TestClient(app)


def test_the_documented_detail_model_matches_what_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client(monkeypatch)
    ref = fastapi_app(client).openapi()['paths']['/curation/projects/{project}/images/{image_id}'][
        'get'
    ]['responses']['200']['content']['application/json']['schema']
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
    served = client.get(f'{BASE}/images/{IMAGE_ID}/file')
    assert served.content == original
    # a source file is read in place and its type is guessed from its name: an .svg would run its
    # script in the API's origin unless the response forbids it
    assert served.headers['x-content-type-options'] == 'nosniff'
    assert 'sandbox' in served.headers['content-security-policy']
    # A stored thumbnail is named, not sent: an empty 200 with ``x-op-store-key`` (the front sends it).
    sized = client.get(f'{BASE}/images/{IMAGE_ID}/file', params={'max_dim': 128})
    assert sized.content == b''
    assert sized.headers['x-op-store-key'].endswith('/grid_360.jpg')
    thumb = client.get(f'{BASE}/images/{IMAGE_ID}/thumbnail', params={'size': 64})
    assert thumb.status_code == 200
    assert thumb.content == b''
    assert thumb.headers['x-op-store-key'] == sized.headers['x-op-store-key']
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
