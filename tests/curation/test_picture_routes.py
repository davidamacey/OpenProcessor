"""The picture routes send a file the engine wrote; a miss makes the engine write it once."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.derived_fakes import BOX, IMAGE_ID, JPEG, PROJECT_KEY, FakeDerivedEngine, put_derived
from curation.picture_world import BASE, PictureWorld, picture_client
from src.domain import derived_keys
from src.domain.region_boxes import RegionBox, boxes_write_fields
from src.services.curation.ingest_gpu_decode import (
    CALL_FAILED,
    DERIVED_FAILED,
    OVERLOADED,
    EngineFailure,
)


if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

ORIGINAL = b'\xff\xd8the original, not re-encoded'
ITEM_ID = 'item-1'
BOX_ID = 'b1'


@pytest.fixture
def world(
    photo_front: Any,
    derived_store: Path,
    derived_engine: FakeDerivedEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    path = photo_front.put('a.jpg', ORIGINAL)
    images = {IMAGE_ID: {'image_id': IMAGE_ID, 'image_path': path, 'width': 400, 'height': 300}}
    boxes = boxes_write_fields(
        [RegionBox(box_id=BOX_ID, bbox_norm=BOX, state='accepted')], current_src={}
    )
    items = {ITEM_ID: {'image_id': IMAGE_ID, 'image_path': path, 'bbox_norm': list(BOX), **boxes}}
    return picture_client(PictureWorld(images, items), monkeypatch)


def _derived_key(kind: str, name: str) -> str:
    """The key the front is told, in the Rust form (no ``store/``)."""
    return f'projects/{PROJECT_KEY}/derived/{kind}/{IMAGE_ID}/{name}'


PREVIEW = {'pad': 0.6, 'min_side': 320, 'max_side': 1024}
PREVIEW_URL = f'{BASE}/crops/{ITEM_ID}/preview'

#: route, params, the kind of file it sends and its name
ROUTES: list[tuple[str, dict[str, Any], str, str]] = [
    (f'{BASE}/images/{IMAGE_ID}/thumbnail', {'size': 160}, 'thumbs', 'grid_360.jpg'),
    (f'{BASE}/images/{IMAGE_ID}/file', {'max_dim': 600}, 'thumbs', 'mid_720.jpg'),
    (f'{BASE}/images/{IMAGE_ID}/file', {'max_dim': 1600}, 'thumbs', 'preview_1600.jpg'),
    (
        f'{BASE}/images/{IMAGE_ID}/file',
        {'max_dim': 2560},
        'crops',
        derived_keys.crop_name((0, 0, 1, 1), 0, 0, 4096),
    ),
    (
        f'{BASE}/crops/{ITEM_ID}/thumbnail',
        {'size': 128},
        'crops',
        derived_keys.crop_name(BOX, 0, 0, 128),
    ),
    (
        f'{BASE}/crops/{ITEM_ID}/region_thumbnail',
        {'box_id': BOX_ID, 'size': 96},
        'crops',
        derived_keys.crop_name(BOX, 0, 0, 96),
    ),
    (PREVIEW_URL, PREVIEW, 'crops', derived_keys.crop_name(BOX, 0.6, 320, 1024)),
]


@pytest.mark.parametrize(('url', 'params', 'kind', 'name'), ROUTES)
def test_a_stored_file_is_sent_with_no_engine_call(
    world: TestClient,
    derived_store: Path,
    derived_engine: FakeDerivedEngine,
    url: str,
    params: dict[str, Any],
    kind: str,
    name: str,
) -> None:
    put_derived(derived_store, kind, name).write_bytes(b'\xff\xd8stored ' + name.encode())
    response = world.get(url, params=params)
    assert response.status_code == 200, response.text
    assert response.content == b''  # the front sends the object named by the header
    assert response.headers['x-op-store-key'] == _derived_key(kind, name)
    assert response.headers['content-type'] == 'image/jpeg'
    assert derived_engine.calls == []


@pytest.mark.parametrize(('url', 'params', 'kind', 'name'), ROUTES)
def test_a_missing_file_is_written_by_one_engine_call_then_sent(
    world: TestClient,
    derived_store: Path,
    derived_engine: FakeDerivedEngine,
    url: str,
    params: dict[str, Any],
    kind: str,
    name: str,
) -> None:
    response = world.get(url, params=params)
    assert response.status_code == 200, response.text
    assert response.content == b''
    key = response.headers['x-op-store-key']
    assert key == _derived_key(kind, name)
    assert (derived_store / key).read_bytes() == JPEG  # the engine wrote the file the key names
    [call] = derived_engine.calls
    spec = call['derived']
    assert call['plan'].branches == ()
    assert spec.image_id == IMAGE_ID
    wanted = [c.name for c in spec.cuts] + [f'{r}.jpg' for r in spec.renditions]
    assert wanted == [name]
    assert not spec.crops


def test_a_preview_asks_for_the_cut_with_its_padding_and_bounds(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    world.get(PREVIEW_URL, params={'pad': 0.25, 'min_side': 100, 'max_side': 500})
    [call] = derived_engine.calls
    [cut] = call['derived'].cuts
    assert (cut.box, cut.pad, cut.min_side, cut.max_side) == (BOX, 0.25, 100, 500)


def test_an_item_crop_asks_for_the_plain_crop_of_its_box(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    world.get(f'{BASE}/crops/{ITEM_ID}/thumbnail')
    [cut] = derived_engine.calls[0]['derived'].cuts
    assert (cut.box, cut.pad, cut.min_side, cut.max_side) == (BOX, 0.0, 0, 0)


@pytest.mark.parametrize(
    ('route', 'params'),
    [('thumbnail', {}), ('region_thumbnail', {'box_id': BOX_ID})],
    ids=['crop', 'region'],
)
@pytest.mark.parametrize(('size', 'cut_max_side'), [(None, 0), (160, 0), (512, 0), (159, 159)])
def test_a_crop_thumbnail_is_a_variant_only_when_the_crop_is_larger_than_the_size(
    world: TestClient,
    derived_store: Path,
    derived_engine: FakeDerivedEngine,
    route: str,
    params: dict[str, Any],
    size: int | None,
    cut_max_side: int,
) -> None:
    # the box is 160 by 120 px in the 400 by 300 photo: 160 px long
    if size is None:
        query = params
    else:
        query = {**params, 'size': size}
    plain = derived_keys.crop_name(BOX)
    put_derived(derived_store, 'crops', plain)
    response = world.get(f'{BASE}/crops/{ITEM_ID}/{route}', params=query)
    assert response.status_code == 200, response.text
    if cut_max_side == 0:
        assert derived_engine.calls == []
        assert response.headers['x-op-store-key'] == _derived_key('crops', plain)
    else:
        [call] = derived_engine.calls
        [cut] = call['derived'].cuts
        assert (cut.box, cut.pad, cut.min_side, cut.max_side) == (BOX, 0.0, 0, cut_max_side)


def test_a_crop_thumbnail_variant_is_written_once_and_then_served(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    url = f'{BASE}/crops/{ITEM_ID}/thumbnail'
    assert world.get(url, params={'size': 64}).status_code == 200
    assert world.get(url, params={'size': 64}).status_code == 200
    assert len(derived_engine.calls) == 1


@pytest.mark.parametrize(
    ('size', 'rendition'),
    [(32, 'grid_360'), (160, 'grid_360'), (360, 'grid_360'), (512, 'mid_720')],
)
def test_each_thumbnail_size_is_the_right_rendition(
    world: TestClient, derived_engine: FakeDerivedEngine, size: int, rendition: str
) -> None:
    assert (
        world.get(f'{BASE}/images/{IMAGE_ID}/thumbnail', params={'size': size}).status_code == 200
    )
    assert derived_engine.calls[0]['derived'].renditions == (rendition,)


def test_a_whole_frame_above_the_engine_bound_is_held_to_it(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    assert world.get(f'{BASE}/images/{IMAGE_ID}/file', params={'max_dim': 8192}).status_code == 200
    assert derived_engine.calls[0]['derived'].cuts[0].max_side == derived_keys.MAX_CUT_MAX_SIDE


def test_a_whole_frame_is_served_at_a_few_sizes_so_the_store_cannot_grow_per_request(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    """``max_dim`` above the largest thumbnail rounds up to 2048, 4096 or 8192: 2000 and 2048 are
    one stored file (one engine call), 2049 the next size."""
    url = f'{BASE}/images/{IMAGE_ID}/file'
    for max_dim in (2000, 2048, 2049):
        assert world.get(url, params={'max_dim': max_dim}).status_code == 200
    assert [c['derived'].cuts[0].max_side for c in derived_engine.calls] == [2048, 4096]


def test_without_max_dim_the_stored_original_is_sent_untouched(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    response = world.get(f'{BASE}/images/{IMAGE_ID}/file')
    assert response.status_code == 200
    assert response.content == ORIGINAL
    assert derived_engine.calls == []


@pytest.mark.parametrize(('url', 'params', 'kind', 'name'), ROUTES)
@pytest.mark.parametrize('reason', [CALL_FAILED, DERIVED_FAILED])
def test_a_busy_engine_is_a_503_with_retry_after(
    world: TestClient,
    derived_engine: FakeDerivedEngine,
    url: str,
    params: dict[str, Any],
    kind: str,
    name: str,
    reason: str,
) -> None:
    derived_engine.failure = EngineFailure(reason, 'busy')
    response = world.get(url, params=params)
    assert response.status_code == 503
    assert int(response.headers['retry-after']) > 0


def test_a_photo_the_engine_cannot_read_is_a_500_that_names_no_cause(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    derived_engine.failure = EngineFailure('corrupt', 'secret decoder detail')
    response = world.get(f'{BASE}/images/{IMAGE_ID}/thumbnail')
    assert response.status_code == 500
    assert 'secret' not in response.text


@pytest.mark.parametrize(('url', 'params', 'kind', 'name'), ROUTES)
def test_an_original_that_vanished_is_the_typed_404_never_a_500(
    world: TestClient,
    derived_engine: FakeDerivedEngine,
    url: str,
    params: dict[str, Any],
    kind: str,
    name: str,
) -> None:
    derived_engine.failure = EngineFailure('missing', 'gone')
    response = world.get(url, params=params)
    assert response.status_code == 404
    assert response.json()['detail']['error'] == 'source_missing'


@pytest.mark.parametrize(('url', 'params', 'kind', 'name'), ROUTES)
def test_an_original_that_changed_is_the_typed_409_never_a_500(
    world: TestClient,
    derived_engine: FakeDerivedEngine,
    url: str,
    params: dict[str, Any],
    kind: str,
    name: str,
) -> None:
    derived_engine.failure = EngineFailure('changed', 'size differs')
    response = world.get(url, params=params)
    assert response.status_code == 409
    detail = response.json()['detail']
    assert detail['error'] == 'source_changed'
    assert 're-scan' in detail['message']


def test_an_image_the_project_does_not_hold_is_a_404(world: TestClient) -> None:
    other = 'cd' * 16
    for suffix in ('file', 'thumbnail'):
        response = world.get(f'{BASE}/images/{other}/{suffix}', params={'max_dim': 300})
        assert response.status_code == 404
        assert response.headers['content-type'].startswith('application/json')


def test_the_preview_is_revalidated_and_a_matching_etag_is_a_304(
    world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    first = world.get(PREVIEW_URL)
    assert first.headers['cache-control'] == 'no-cache'
    again = world.get(PREVIEW_URL, headers={'If-None-Match': first.headers['etag']})
    assert again.status_code == 304
    assert len(derived_engine.calls) == 1
    other = world.get(PREVIEW_URL, params={'pad': 1.0})
    assert other.headers['etag'] != first.headers['etag']


def test_a_preview_has_no_outline_parameter(world: TestClient) -> None:
    response = world.get(PREVIEW_URL, params={'outline': 'true'})
    assert response.status_code == 200
    assert response.headers['x-op-store-key'] == _derived_key(
        'crops', derived_keys.crop_name(BOX, 0.6, 320, 1024)
    )


def _use_a_bucket(monkeypatch: pytest.MonkeyPatch, scratch: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(scratch))


def test_a_matching_etag_is_a_304_from_python_with_a_bucket_store(
    world: TestClient,
    derived_engine: FakeDerivedEngine,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    etag = world.get(PREVIEW_URL).headers['etag']
    derived_engine.calls.clear()
    _use_a_bucket(monkeypatch, tmp_path)
    again = world.get(PREVIEW_URL, headers={'If-None-Match': etag})
    assert (again.status_code, again.content) == (304, b'')
    assert 'x-op-store-key' not in again.headers
    assert derived_engine.calls == []


SHA = 'ab' * 32
STORED_ORIGINAL = f'store/projects/{PROJECT_KEY}/originals/ab/{SHA}'


@pytest.fixture
def stored_world(
    derived_store: Path, derived_engine: FakeDerivedEngine, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    original = derived_store / STORED_ORIGINAL.removeprefix('store/')
    original.parent.mkdir(parents=True)
    original.write_bytes(ORIGINAL)
    images = {
        IMAGE_ID: {
            'image_id': IMAGE_ID,
            'image_path': str(original),
            'storage_key': STORED_ORIGINAL,
            'width': 400,
            'height': 300,
        }
    }
    return picture_client(PictureWorld(images, {}), monkeypatch)


def test_a_stored_original_is_named_to_the_front_not_sent(
    stored_world: TestClient, derived_engine: FakeDerivedEngine
) -> None:
    response = stored_world.get(f'{BASE}/images/{IMAGE_ID}/file')
    assert response.status_code == 200
    assert response.content == b''
    assert response.headers['x-op-store-key'] == f'projects/{PROJECT_KEY}/originals/ab/{SHA}'
    assert response.headers['cache-control'] == 'private, max-age=3600'
    assert derived_engine.calls == []


def test_a_stored_original_that_is_gone_is_the_typed_404(
    stored_world: TestClient, derived_store: Path
) -> None:
    (derived_store / STORED_ORIGINAL.removeprefix('store/')).unlink()
    response = stored_world.get(f'{BASE}/images/{IMAGE_ID}/file')
    assert response.status_code == 404
    assert response.json()['detail']['error'] == 'source_missing'


@pytest.mark.parametrize('present', [True, False])
def test_with_a_bucket_the_original_is_asked_of_the_store_by_key(
    stored_world: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, present: bool
) -> None:
    from src.routers.curation import _derived_send

    asked: list[str] = []

    def stored(key: str) -> bool:
        asked.append(key)
        return present

    _use_a_bucket(monkeypatch, tmp_path)
    monkeypatch.setattr(_derived_send, 'stored_original_present', stored)
    response = stored_world.get(f'{BASE}/images/{IMAGE_ID}/file')
    assert asked == [STORED_ORIGINAL]
    if present:
        assert response.headers['x-op-store-key'] == f'projects/{PROJECT_KEY}/originals/ab/{SHA}'
    else:
        assert response.status_code == 404


def test_min_side_above_max_side_is_refused(world: TestClient) -> None:
    for suffix in ('preview', 'preview_box'):
        response = world.get(
            f'{BASE}/crops/{ITEM_ID}/{suffix}', params={'min_side': 900, 'max_side': 300}
        )
        assert response.status_code == 422
        assert response.json()['detail']['error'] == 'preview_sides'


def test_preview_box_places_the_box_inside_the_padded_cut(world: TestClient) -> None:
    # 400 x 300 photo, box (0.1, 0.2)-(0.5, 0.6): pixels (40, 60)-(200, 180), pad 0.5 grows it by
    # 80 x 60 to (0, 0)-(280, 240), so the box starts at 40 of 280 across and 60 of 240 down
    response = world.get(f'{BASE}/crops/{ITEM_ID}/preview_box', params={'pad': 0.5})
    assert response.status_code == 200
    assert response.json()['box'] == pytest.approx([40 / 280, 60 / 240, 200 / 280, 180 / 240])


@pytest.mark.parametrize(
    ('reason', 'code', 'words'),
    [
        (OVERLOADED, 'image_engine_busy', 'busy'),
        (DERIVED_FAILED, 'image_engine_busy', 'busy'),
        (CALL_FAILED, 'image_engine_unavailable', 'not running'),
    ],
)
def test_a_503_names_whether_the_engine_is_busy_or_not_running(
    world: TestClient, derived_engine: FakeDerivedEngine, reason: str, code: str, words: str
) -> None:
    derived_engine.failure = EngineFailure(reason, 'detail')
    response = world.get(f'{BASE}/images/{IMAGE_ID}/thumbnail')
    assert response.status_code == 503
    assert int(response.headers['retry-after']) > 0
    detail = response.json()['detail']
    assert detail['error'] == code
    assert words in detail['message']
