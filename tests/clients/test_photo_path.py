"""Photo keys (``file_key``, ``key_path``, ``originals_dir``) and the client of the front's calls."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from tenacity import wait_none

from src.clients import photo_path, photo_path_answers
from src.clients.photo_path import (
    ExportCopyItem,
    KeptFile,
    LandedObject,
    MotionAnswer,
    MotionItem,
    PhotoPathClient,
    SidecarItem,
    SidecarWritten,
    get_photo_path_client,
)
from src.clients.photo_path_answers import Fingerprint, RawPreview, tracks_read_timeout
from src.clients.photo_path_errors import (
    PhotoPathCallError,
    PhotoPathError,
    PhotoPathRefusedError,
    PhotoPathUnavailableError,
)
from src.clients.photo_path_keys import (
    UnservablePathError,
    file_key,
    kept_location,
    key_path,
    originals_dir,
)
from src.clients.storage.roots import RootNotConfiguredError
from src.config import curation_accessors
from src.config.curation import CurationConfig
from src.config.env import EnvError
from src.domain.capture_metadata import PARSER_VERSION, CaptureLocation, CaptureMetadata
from src.domain.content_ref import ContentRef
from src.domain.gps_track import (
    TRACKS_READER_VERSION,
    AudioStreamFacts,
    FileTracks,
    VideoStreamFacts,
)


if TYPE_CHECKING:
    from pathlib import Path

SHA = 'ab' + '0' * 62
SHA_B = 'cd' + '1' * 62


@dataclass
class World:
    source: Path
    archive: Path
    state: Path
    store: Path
    config: CurationConfig


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    source, archive, state, store = (tmp_path / n for n in ('src', 'arch', 'state', 'store'))
    for folder in (source, archive, state / 'projects', store):
        folder.mkdir(parents=True)
    curation_accessors.base_curation_config.cache_clear()
    monkeypatch.setenv('OP_SOURCE_ROOT', str(source))
    monkeypatch.setenv('OP_SOURCE_PATH_ALIASES', f'archive={archive}')
    monkeypatch.setenv('OP_STATE_DIR', str(state))
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store}')
    config = CurationConfig(
        source_root=source, source_path_aliases={'archive': archive}, state_dir=state
    )
    return World(source, archive, state, store, config)


def _original(world: World, project: int, sha: str) -> Path:
    path = world.store / 'projects' / str(project) / 'originals' / sha[:2] / sha
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x')
    return path


# ------------------------------------------------------------------ keys


def test_each_kind_of_root_maps_to_its_key_and_back(world: World) -> None:
    cases = {
        world.source / 'a' / 'b.jpg': 'source/source_root/a/b.jpg',
        world.archive / 'c.jpg': 'source/archive/c.jpg',
        world.state / 'projects' / 'cats' / 'uploads' / 'ab' / 'h.jpg': (
            'source/project_state/cats/uploads/ab/h.jpg'
        ),
        world.state / 'projects' / 'cats' / 'uploads' / 'datasets' / 'd.jpg': (
            'source/project_state/cats/uploads/datasets/d.jpg'
        ),
        _original(world, 12, SHA): f'store/projects/12/originals/ab/{SHA}',
        _original(world, 9, SHA_B): f'store/projects/9/originals/cd/{SHA_B}',
    }
    for path, key in cases.items():
        assert file_key(str(path), world.config) == key
        assert key_path(key) == path


def test_file_key_reads_the_bound_config_when_none_is_given(world: World) -> None:
    assert file_key(str(world.source / 'x.jpg')) == 'source/source_root/x.jpg'


@pytest.mark.parametrize(
    'where',
    ['outside', 'relative', 'store_not_an_original', 'store_wrong_prefix'],
)
def test_a_path_outside_every_root_is_unservable(world: World, where: str) -> None:
    paths = {
        'outside': '/etc/passwd',
        'relative': 'a/b.jpg',
        'store_not_an_original': str(world.store / 'landing' / 'x'),
        'store_wrong_prefix': str(world.store / 'projects' / '12' / 'originals' / 'zz' / SHA),
    }
    with pytest.raises(UnservablePathError):
        file_key(paths[where], world.config)


def test_a_path_that_escapes_through_dotdot_is_unservable(world: World) -> None:
    with pytest.raises(UnservablePathError):
        file_key(f'{world.source}/../elsewhere/x.jpg', world.config)


@pytest.mark.parametrize(
    'key',
    ['landing/12/x', 'source/nope/a.jpg', 'source/source_root', 'source/source_root/../a', 'x'],
)
def test_key_path_refuses_what_is_no_photo_key(world: World, key: str) -> None:
    with pytest.raises(UnservablePathError):
        key_path(key)


def test_originals_dir_is_the_projects_folder_in_the_store(world: World) -> None:
    assert originals_dir(12) == world.store / 'projects' / '12' / 'originals'


def test_no_local_store_gives_no_originals_dir_and_a_named_error(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://bucket')
    assert originals_dir(12) is None
    with pytest.raises(RootNotConfiguredError, match='OP_STORAGE_URL'):
        key_path(f'store/projects/12/originals/ab/{SHA}')


def test_a_kept_file_is_named_by_its_path_on_a_folder_store_and_by_its_key_in_a_bucket(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ingest result names what the store kept: the file's path, or, for an object of a bucket
    store (no path exists), the key; a source file keeps its path either way."""
    kept = f'store/projects/12/originals/ab/{SHA}'
    source = 'source/archive/c.jpg'
    assert kept_location(kept) == str(_original(world, 12, SHA))
    monkeypatch.setenv('OP_STORAGE_URL', 's3://bucket')
    assert kept_location(kept) == kept
    assert kept_location(source) == str(world.archive / 'c.jpg')
    with pytest.raises(UnservablePathError):
        kept_location('../etc/passwd')


# ------------------------------------------------------------------ the client


Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> PhotoPathClient:
    return PhotoPathClient('http://front', transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(photo_path, 'RETRY_WAIT', wait_none())


def _echo(results: Callable[[dict[str, Any]], list[dict[str, Any]]]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'results': results(json.loads(request.content))})

    return handler


@pytest.mark.asyncio
async def test_keep_sends_rust_keys_and_answers_python_keys() -> None:
    seen: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                'results': [
                    {
                        'from': 'landing/12/a',
                        'key': f'projects/12/originals/ab/{SHA}',
                        'size': 5,
                        'created': True,
                    },
                    {'from': 'x', 'error': {'kind': 'not_found', 'detail': 'gone'}},
                ]
            },
        )

    got = await _client(handler).keep(12, ['landing/12/a', f'store/projects/9/originals/ab/{SHA}'])
    assert seen == [
        (
            '/internal/photo-path/v1/keep',
            {'project_key': 12, 'keys': ['landing/12/a', f'projects/9/originals/ab/{SHA}']},
        )
    ]
    assert got == [
        KeptFile(key=f'store/projects/12/originals/ab/{SHA}', size=5, created=True),
        PhotoPathError(key=f'store/projects/9/originals/ab/{SHA}', kind='not_found', detail='gone'),
    ]


@pytest.mark.asyncio
async def test_originals_present_sends_rust_keys_and_maps_each_entry_in_order() -> None:
    bodies: list[Any] = []
    held, missing, foreign = (f'store/projects/{p}/originals/ab/{SHA}' for p in (12, 12, 9))

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                'results': [
                    {'key': f'projects/12/originals/ab/{SHA}', 'present': True},
                    {'key': f'projects/12/originals/ab/{SHA}', 'present': False},
                    {
                        'key': f'projects/9/originals/ab/{SHA}',
                        'error': {'kind': 'not_allowed', 'detail': 'another project'},
                    },
                ]
            },
        )

    got = await _client(handler).originals_present(12, [held, missing, foreign])

    assert bodies == [
        (
            '/internal/photo-path/v1/originals_present',
            {
                'project_key': 12,
                'keys': [f'projects/12/originals/ab/{SHA}'] * 2
                + [f'projects/9/originals/ab/{SHA}'],
            },
        )
    ]
    assert got == [
        True,
        False,
        PhotoPathError(key=foreign, kind='not_allowed', detail='another project'),
    ]


@pytest.mark.asyncio
async def test_raw_preview_sends_rust_keys_and_answers_the_python_key_of_each_picture() -> None:
    seen: list[Any] = []
    preview = f'projects/12/derived/raw_previews/ab/{SHA}.jpg'
    a, b, c = 'source/source_root/a.cr2', 'source/source_root/b.tif', 'source/source_root/c.raw'

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        refusal = {'kind': 'no_embedded_jpeg', 'detail': 'this IIQ file carries none'}
        return httpx.Response(
            200,
            json={
                'results': [
                    {
                        'key': a,
                        'preview_key': preview,
                        'size': 9,
                        'created': True,
                        'full_width': 5792,
                        'full_height': 4352,
                    },
                    {'key': b, 'error': refusal},
                    {
                        'key': c,
                        'preview_key': None,
                        'size': 77,
                        'created': False,
                        'full_width': None,
                        'full_height': None,
                    },
                ]
            },
        )

    got = await _client(handler).raw_preview(12, [a, b, c])

    assert seen == [('/internal/photo-path/v1/raw_preview', {'project_key': 12, 'keys': [a, b, c]})]
    assert got == [
        RawPreview(key=f'store/{preview}', size=9, created=True, full_size=(5792, 4352)),
        PhotoPathError(key=b, kind='no_embedded_jpeg', detail='this IIQ file carries none'),
        RawPreview(key=None, size=77, created=False, full_size=None),
    ]


@pytest.mark.asyncio
async def test_forget_originals_forms() -> None:
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={'deleted': 3})

    client = _client(handler)
    assert await client.forget_originals(12) == 3
    assert await client.forget_originals(12, [f'store/projects/12/originals/ab/{SHA}']) == 3
    assert bodies == [
        {'project_key': 12, 'all': True},
        {'project_key': 12, 'keys': [f'projects/12/originals/ab/{SHA}']},
    ]
    with pytest.raises(ValueError, match='forget_originals needs keys'):
        await client.forget_originals(12, [])


@pytest.mark.asyncio
async def test_fingerprint_keeps_order_and_turns_item_errors_into_values() -> None:
    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for key in body['keys']:
            if key.endswith('bad.jpg'):
                out.append({'key': key, 'error': {'kind': 'not_readable', 'detail': 'no'}})
            else:
                out.append(
                    {
                        'key': key,
                        'size': 7,
                        'imohash': 'a' * 32,
                        'sha256': SHA,
                        'width': 15,
                        'height': 23,
                    }
                )
        return out

    keys = ['source/source_root/1.jpg', 'source/source_root/bad.jpg', 'source/source_root/2.jpg']
    got = await _client(_echo(results)).fingerprint(keys, dimensions=True)
    ok = Fingerprint(size=7, imohash='a' * 32, sha256=SHA, width=15, height=23)
    assert got == [ok, PhotoPathError(keys[1], 'not_readable', 'no'), ok]
    assert isinstance(ok, ContentRef)
    assert (ok.width, ok.height) == (15, 23)


@pytest.mark.asyncio
async def test_the_size_is_asked_for_only_when_wanted_and_then_comes_back() -> None:
    bodies: list[dict[str, Any]] = []

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        bodies.append(body)
        sized = body.get('dimensions') is True
        return [
            {'key': k, 'size': 7, 'imohash': 'a' * 32, 'sha256': SHA}
            | ({'width': 15, 'height': 23} if sized else {})
            for k in body['keys']
        ]

    client = _client(_echo(results))
    [plain] = await client.fingerprint(['source/source_root/1.jpg'])
    [sized] = await client.fingerprint(['source/source_root/1.jpg'], dimensions=True)

    assert [set(b) for b in bodies] == [{'keys'}, {'keys', 'dimensions'}]
    assert plain == ContentRef(size=7, imohash='a' * 32, sha256=SHA)
    assert not isinstance(plain, Fingerprint)
    assert sized == Fingerprint(size=7, imohash='a' * 32, sha256=SHA, width=15, height=23)


@pytest.mark.asyncio
async def test_a_long_list_is_sent_in_calls_of_at_most_512() -> None:
    sizes: list[int] = []

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        sizes.append(len(body['keys']))
        return [
            {'key': k, 'size': 1, 'imohash': 'a' * 32, 'sha256': SHA, 'width': 1, 'height': 1}
            for k in body['keys']
        ]

    keys = [f'source/source_root/{i}.jpg' for i in range(1030)]
    got = await _client(_echo(results)).fingerprint(keys)
    assert sizes == [512, 512, 6]
    assert len(got) == 1030


REGION = {
    'name': 'Ann', 'source': 'mwg', 'x': 0.25, 'y': 0.3, 'w': 0.1, 'h': 0.2,
    'applied_w': 4000, 'applied_h': 3000,
}  # fmt: skip


@pytest.mark.asyncio
async def test_capture_builds_the_stored_document() -> None:
    document = {
        'exif_status': 'ok',
        'parser': PARSER_VERSION,
        'taken_local': '2024-07-14T18:03:27',
        'taken_utc': None,
        'offset_minutes': None,
        'time_source': 'exif_original',
        'offset_source': 'none',
        'time_precision': 'second',
        'camera_make': 'Apple',
        'camera_model': None,
        'lens_model': None,
        'focal_length_mm': 6.7,
        'focal_length_35mm': None,
        'orientation': 6,
        'location': {
            'latitude': 47.6,
            'longitude': -122.3,
            'altitude_m': None,
            'accuracy_m': None,
            'heading_deg': None,
            'precision': 'exact',
            'speed_mps': 3.5,
            'direction_ref': 'T',
            'datum': 'WGS-84',
        },
        'has_location': True,
        'camera_serial': 'SN-0042',
        'software': 'Editor 2',
        'title': 'A title',
        'caption': 'A caption',
        'keywords_read': ['cat', 'dog'],
        'face_regions': [REGION],
    }
    got = await _client(
        _echo(lambda b: [{'key': k, 'capture': document} for k in b['keys']])
    ).capture([f'store/projects/12/originals/ab/{SHA}'])
    assert got == [
        CaptureMetadata(
            exif_status='ok',
            taken_local='2024-07-14T18:03:27',
            time_source='exif_original',
            time_precision='second',
            camera_make='Apple',
            focal_length_mm=6.7,
            orientation=6,
            location=CaptureLocation(
                latitude=47.6, longitude=-122.3, speed_mps=3.5, direction_ref='T', datum='WGS-84'
            ),
            has_location=True,
            camera_serial='SN-0042',
            software='Editor 2',
            title='A title',
            caption='A caption',
            keywords_read=('cat', 'dog'),
            face_regions=[REGION],
        )
    ]


@pytest.mark.asyncio
async def test_a_capture_document_of_another_shape_is_a_call_error() -> None:
    client = _client(_echo(lambda b: [{'key': k, 'capture': {'surprise': 1}} for k in b['keys']]))
    with pytest.raises(PhotoPathCallError, match='CaptureMetadata'):
        await client.capture(['source/source_root/a.jpg'])


@dataclass(frozen=True)
class _Obj:
    bucket: str
    key: str
    etag: str = ''
    version_id: str | None = None
    size: int | None = None


@pytest.mark.asyncio
async def test_land_sends_the_object_refs_and_reads_the_landed_file() -> None:
    entry = {
        'bucket': 'b',
        'key': 'k/x.jpg',
        'etag': 'e',
        'version_id': None,
        'landing_key': 'landing/12/h.u.0',
        'extension': '.jpg',
        'size': 4,
        'imohash': 'a' * 32,
        'sha256': SHA,
    }
    seen: list[Any] = []

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        seen.append(body)
        return [entry, {'error': {'kind': 'too_large', 'detail': 'big'}}]

    got = await _client(_echo(results)).land(
        12, [_Obj('b', 'k/x.jpg', size=4), _Obj('b', 'big.jpg')]
    )
    assert seen[0]['objects'][0] == {
        'bucket': 'b',
        'key': 'k/x.jpg',
        'etag': '',
        'version_id': None,
        'size': 4,
    }
    assert isinstance(got[0], LandedObject)
    assert got[0].landing_key == 'landing/12/h.u.0'
    assert got[0].content == ContentRef(4, 'a' * 32, SHA)
    assert got[1] == PhotoPathError('s3://b/big.jpg', 'too_large', 'big')


@pytest.mark.asyncio
async def test_land_copy_names_the_target_library_and_the_recorded_hash_per_item() -> None:
    seen: list[Any] = []
    entry = {
        'key': 'projects/3/originals/ab/' + SHA,
        'landing_key': 'landing/12/h.u.0',
        'size': 4,
        'imohash': 'a' * 32,
        'sha256': SHA,
    }

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        seen.append(body)
        return [
            entry,
            {'key': 'source/x.jpg', 'error': {'kind': 'digest_mismatch', 'detail': 'no'}},
        ]

    got = await _client(_echo(results)).land_copy(
        12,
        [
            photo_path.CopyItem(f'store/projects/3/originals/ab/{SHA}', SHA),
            photo_path.CopyItem('source/x.jpg', SHA_B),
        ],
    )
    assert seen[0] == {
        'items': [
            {'key': f'projects/3/originals/ab/{SHA}', 'project_key': 12, 'sha256': SHA},
            {'key': 'source/x.jpg', 'project_key': 12, 'sha256': SHA_B},
        ]
    }
    assert got[0] == photo_path.LandedCopy(
        f'store/projects/3/originals/ab/{SHA}', 'landing/12/h.u.0', ContentRef(4, 'a' * 32, SHA)
    )
    assert got[1] == PhotoPathError('source/x.jpg', 'digest_mismatch', 'no')


@pytest.mark.asyncio
async def test_land_copy_names_a_kept_video_still_by_the_key_the_front_reads() -> None:
    seen: list[Any] = []
    still = 'projects/3/derived/video/' + 'ab' * 16 + '/stills/000012500.jpg'

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        seen.append(body)
        return [
            {
                'key': still,
                'landing_key': 'landing/12/h.u.0',
                'size': 4,
                'imohash': 'a' * 32,
                'sha256': SHA,
            }
        ]

    got = await _client(_echo(results)).land_copy(12, [photo_path.CopyItem(f'store/{still}', SHA)])
    assert seen[0] == {'items': [{'key': still, 'project_key': 12, 'sha256': SHA}]}
    assert got[0].key == f'store/{still}'


@pytest.mark.asyncio
async def test_land_copy_sends_at_most_512_items_a_call_and_keeps_the_order() -> None:
    sizes: list[int] = []

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        sizes.append(len(body['items']))
        return [
            {'landing_key': f'landing/12/{i["key"]}', 'size': 1, 'imohash': 'a' * 32, 'sha256': SHA}
            for i in body['items']
        ]

    items = [photo_path.CopyItem(f'source/{n}.jpg', SHA) for n in range(1100)]
    got = await _client(_echo(results)).land_copy(12, items)
    assert sizes == [512, 512, 76]
    assert [g.key for g in got] == [i.key for i in items]


IMAGE_A = 'a' * 32
IMAGE_B = 'b' * 32
CROP = '0123456789abcdef_0.jpg'


@pytest.mark.asyncio
async def test_forget_derived_forms() -> None:
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={'deleted': 2})

    client = _client(handler)
    assert await client.forget_derived(12) == 2
    assert await client.forget_derived(12, [IMAGE_A, IMAGE_B]) == 2
    assert (
        await client.forget_derived(12, names={IMAGE_A: [CROP, 'fedcba9876543210_1a2b3c4d.jpg']})
        == 2
    )
    assert await client.forget_derived(12, paths=[f'crops/{IMAGE_A}/{CROP}']) == 2
    assert await client.forget_derived(12, boxes={IMAGE_A: ['0123456789abcdef']}) == 2
    assert bodies == [
        {'project_key': 12, 'all': True},
        {'project_key': 12, 'image_ids': [IMAGE_A, IMAGE_B]},
        {
            'project_key': 12,
            'names': [{'image_id': IMAGE_A, 'names': [CROP, 'fedcba9876543210_1a2b3c4d.jpg']}],
        },
        {'project_key': 12, 'paths': [f'crops/{IMAGE_A}/{CROP}']},
        {'project_key': 12, 'boxes': [{'image_id': IMAGE_A, 'box_ids': ['0123456789abcdef']}]},
    ]


@pytest.mark.asyncio
async def test_forget_derived_sends_at_most_512_names_a_call_and_adds_the_counts() -> None:
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={'deleted': 1})

    names = {IMAGE_A: [f'{i:016x}_0.jpg' for i in range(300)], IMAGE_B: [CROP] * 300}
    assert await _client(handler).forget_derived(12, names=names) == 2
    sizes = [sum(len(e['names']) for e in b['names']) for b in bodies]
    assert sizes == [512, 88]
    assert [e['image_id'] for e in bodies[0]['names']] == [IMAGE_A, IMAGE_B]
    assert [e['image_id'] for e in bodies[1]['names']] == [IMAGE_B]


@pytest.mark.asyncio
async def test_forget_derived_refuses_a_mix_an_empty_form_and_a_bad_image_id() -> None:
    client = _client(lambda _r: httpx.Response(200, json={'deleted': 0}))
    with pytest.raises(ValueError, match='one of image_ids, names, boxes and paths'):
        await client.forget_derived(12, [IMAGE_A], paths=['crops/x'])
    empties: list[dict[str, Any]] = [{'image_ids': []}, {'names': {}}, {'boxes': {}}, {'paths': []}]
    for empty in empties:
        with pytest.raises(ValueError, match='non-empty'):
            await client.forget_derived(12, **empty)
    with pytest.raises(ValueError, match='image id'):
        await client.forget_derived(12, ['42'])


@pytest.mark.asyncio
async def test_a_503_is_retried_within_the_bound() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < photo_path.RETRIES + 1:
            return httpx.Response(503, headers={'Retry-After': '1'})
        return httpx.Response(200, json={'deleted': 1})

    assert await _client(handler).forget_originals(12) == 1
    assert calls == photo_path.RETRIES + 1


@pytest.mark.asyncio
async def test_a_503_past_the_bound_raises_unavailable() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    with pytest.raises(PhotoPathUnavailableError):
        await _client(handler).forget_originals(12)
    assert calls == photo_path.RETRIES + 1


@pytest.mark.asyncio
async def test_a_refused_connection_is_retried_then_raises_unavailable() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError('refused', request=request)

    with pytest.raises(PhotoPathUnavailableError, match='ConnectError'):
        await _client(handler).forget_originals(12)
    assert calls == photo_path.RETRIES + 1


@pytest.mark.asyncio
async def test_a_read_timeout_is_raised_and_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout('slow', request=request)

    with pytest.raises(PhotoPathUnavailableError, match='ReadTimeout'):
        await _client(handler).fingerprint(['source/source_root/a.jpg'])
    assert calls == 1


@pytest.mark.asyncio
async def test_a_refused_call_is_a_call_error_and_a_count_mismatch_too() -> None:
    with pytest.raises(PhotoPathCallError, match='422'):
        await _client(lambda r: httpx.Response(422, text='too many')).fingerprint(
            ['source/source_root/a']
        )
    with pytest.raises(PhotoPathCallError, match='0 results for 1 items'):
        await _client(_echo(lambda b: [])).fingerprint(['source/source_root/a'])


def test_the_client_needs_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    curation_accessors.base_curation_config.cache_clear()
    monkeypatch.delenv('OP_PHOTO_PATH_URL', raising=False)
    with pytest.raises(EnvError, match='OP_PHOTO_PATH_URL'):
        get_photo_path_client()
    monkeypatch.setenv('OP_PHOTO_PATH_URL', 'http://api:8001')
    curation_accessors.base_curation_config.cache_clear()
    assert get_photo_path_client() is get_photo_path_client()
    assert get_photo_path_client().base_url == 'http://api:8001'


# ------------------------------------------------------------------ the tracks call


def _tracks_document(**overrides: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        'reader': TRACKS_READER_VERSION,
        'has_track': True,
        'device': 'GoPro HERO10',
        'content_identifier': None,
        'streams': {
            'duration_s': 12.5,
            'width': 1920,
            'height': 1080,
            'frame_rate': 29.97,
            'rotation_deg': 0,
            'start_offset_s': 0.5,
            'container': 'mp4',
            'video': {
                'fourcc': 'hvc1',
                'codec_string': 'hvc1.2.4.L30.90',
                'bit_depth': 10,
                'transfer': 'hlg',
            },
            'audio': {'fourcc': 'mp4a', 'codec_string': 'mp4a.40.2'},
        },
        'segments': [
            {
                'points': [
                    {
                        't_utc': '2023-10-10T12:00:00.000Z',
                        't_media_s': 8.0,
                        'lat': 48.0,
                        'lon': 11.0,
                        'alt_m': 500.0,
                        'speed_mps': 1.5,
                        'heading_deg': None,
                    }
                ]
            }
        ],
    }
    return {**document, **overrides}


@pytest.mark.asyncio
async def test_tracks_sends_one_key_and_builds_the_typed_answer() -> None:
    seen: list[Any] = []

    def results(body: dict[str, Any]) -> list[dict[str, Any]]:
        seen.append(body)
        return [{'key': k, 'tracks': _tracks_document()} for k in body['keys']]

    got = await _client(_echo(results)).tracks('source/source_root/trip/gopro.mp4', 1024)
    assert seen == [{'keys': [photo_path.rust_key('source/source_root/trip/gopro.mp4')]}]
    assert isinstance(got, FileTracks)
    assert got.streams.video == VideoStreamFacts('hvc1', 'hvc1.2.4.L30.90', 10, 'hlg')
    assert got.streams.audio == AudioStreamFacts('mp4a', 'mp4a.40.2')
    assert got.streams.start_offset_s == 0.5
    fix = got.segments[0][0]
    assert fix.t_utc == datetime(2023, 10, 10, 12, 0, tzinfo=UTC)
    assert (fix.t_media_s, fix.lat, fix.speed_mps, fix.heading_deg) == (8.0, 48.0, 1.5, None)


@pytest.mark.asyncio
async def test_tracks_turns_an_item_error_into_a_value() -> None:
    client = _client(
        _echo(
            lambda b: [
                {'key': k, 'error': {'kind': 'too_large', 'detail': '54 segments'}}
                for k in b['keys']
            ]
        )
    )
    got = await client.tracks('source/source_root/a.mp4', 1)
    assert got == PhotoPathError(
        key='source/source_root/a.mp4', kind='too_large', detail='54 segments'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'document',
    [
        {**_tracks_document(), 'surprise': 1},
        {k: v for k, v in _tracks_document().items() if k != 'device'},
        _tracks_document(streams={**_tracks_document()['streams'], 'extra': 1}),
    ],
)
async def test_an_unknown_or_missing_key_in_the_tracks_answer_is_a_call_error(
    document: dict[str, Any],
) -> None:
    client = _client(_echo(lambda b: [{'key': k, 'tracks': document} for k in b['keys']]))
    with pytest.raises(PhotoPathCallError, match='tracks answer'):
        await client.tracks('source/source_root/a.mp4', 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'document',
    [
        _tracks_document(reader='tracks@1'),
        {k: v for k, v in _tracks_document().items() if k != 'reader'},
    ],
)
async def test_a_front_that_reads_tracks_another_way_than_this_code_expects_is_a_call_error(
    document: dict[str, Any],
) -> None:
    """The stored tracks name the reader that made them (``library_videos.tracks_reader``); a front
    whose reader version is not the one this code stores would stamp rows with a wrong version."""
    client = _client(_echo(lambda b: [{'key': k, 'tracks': document} for k in b['keys']]))
    with pytest.raises(PhotoPathCallError, match='tracks'):
        await client.tracks('source/source_root/a.mp4', 1)


def test_the_tracks_read_timeout_follows_the_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S', raising=False)
    monkeypatch.delenv('OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S', raising=False)
    margin = photo_path_answers.TRACKS_READ_MARGIN_SECONDS
    assert tracks_read_timeout(0) == 30 + margin
    assert tracks_read_timeout(2 * 1024**3) == 150 + margin
    assert tracks_read_timeout(10**15) == 4 * 3600 + margin
    monkeypatch.setenv('OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S', '5')
    monkeypatch.setenv('OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S', '10')
    assert tracks_read_timeout(1024**3) == 15 + margin


@pytest.mark.asyncio
async def test_tracks_waits_as_long_as_the_size_says(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_EXIFTOOL_TRACKS_TIMEOUT_BASE_S', raising=False)
    monkeypatch.delenv('OP_EXIFTOOL_TRACKS_TIMEOUT_PER_GB_S', raising=False)
    timeouts: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions['timeout']['read'])
        return httpx.Response(
            200,
            json={
                'results': [
                    {'key': k, 'tracks': _tracks_document()}
                    for k in json.loads(request.content)['keys']
                ]
            },
        )

    client = _client(handler)
    await client.tracks('source/source_root/small.mp4', 0)
    await client.tracks('source/source_root/big.mp4', 4 * 1024**3)
    assert timeouts == [tracks_read_timeout(0), tracks_read_timeout(4 * 1024**3)]
    assert timeouts[1] > timeouts[0]


@pytest.mark.asyncio
async def test_sidecar_sends_items_in_batches_and_turns_item_errors_into_values() -> None:
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append((request.url.path, body))
        return httpx.Response(
            200,
            json={
                'results': [
                    {'error': {'kind': 'not_allowed', 'detail': 'outside'}}
                    if item['destination'].endswith('bad.xmp')
                    else {'key': item['key'], 'destination': item['destination'], 'size': 700}
                    for item in body['items']
                ]
            },
        )

    ok = SidecarItem(
        'source/photos/a.jpg',
        'projects/12/derived/sidecars/photos/a.jpg.xmp',
        {'XMP-dc:Title': 'x', 'XMP-dc:Subject': ['p', 'q']},
    )
    bad = SidecarItem('source/photos/b.jpg', 'projects/12/derived/sidecars/bad.xmp', {})
    many = [ok] * 600
    got = await _client(handler).sidecar(12, [ok, bad])
    assert bodies[0] == (
        '/internal/photo-path/v1/sidecar',
        {
            'project_key': 12,
            'items': [
                {'key': ok.key, 'destination': ok.destination, 'tags': dict(ok.tags)},
                {'key': bad.key, 'destination': bad.destination, 'tags': {}},
            ],
        },
    )
    assert got == [
        SidecarWritten(ok.key, ok.destination, 700),
        PhotoPathError(key=bad.key, kind='not_allowed', detail='outside'),
    ]
    bodies.clear()
    assert len(await _client(handler).sidecar(12, many)) == 600
    assert [len(b['items']) for _p, b in bodies] == [512, 88]


@pytest.mark.asyncio
async def test_export_copy_sends_rust_keys_the_position_and_the_tags_only_when_given() -> None:
    bodies: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append((request.url.path, body))
        return httpx.Response(
            200,
            json={
                'results': [
                    {'error': {'kind': 'not_allowed', 'detail': 'a drop copy writes no position'}}
                    if item['location'] == 'drop'
                    else {'key': item['key'], 'destination': item['destination'], 'size': 90}
                    for item in body['items']
                ]
            },
        )

    dest = 'store/projects/12/derived/exports/w/1.copy'
    plain = ExportCopyItem('store/projects/12/originals/ab/cd', dest, 'strip')
    rich = ExportCopyItem(
        'source/photos/a.jpg',
        'store/projects/12/derived/exports/w/2.copy',
        'keep',
        position={'latitude': 48.1, 'longitude': -122.9},
        tags={'MWG:Keywords': ['a', 'b'], 'XMP-xmp:Rating': '5'},
    )
    refused = ExportCopyItem(
        'source/photos/b.jpg', 'store/projects/12/derived/exports/w/3.copy', 'drop'
    )
    got = await _client(handler).export_copy(12, [plain, rich, refused])
    assert bodies[0] == (
        '/internal/photo-path/v1/export_copy',
        {
            'project_key': 12,
            'items': [
                {
                    'key': 'projects/12/originals/ab/cd',
                    'destination': 'projects/12/derived/exports/w/1.copy',
                    'location': 'strip',
                    'allow_list': False,
                },
                {
                    'key': 'source/photos/a.jpg',
                    'destination': 'projects/12/derived/exports/w/2.copy',
                    'location': 'keep',
                    'allow_list': False,
                    'position': {'latitude': 48.1, 'longitude': -122.9},
                    'tags': {'MWG:Keywords': ['a', 'b'], 'XMP-xmp:Rating': '5'},
                },
                {
                    'key': 'source/photos/b.jpg',
                    'destination': 'projects/12/derived/exports/w/3.copy',
                    'location': 'drop',
                    'allow_list': False,
                },
            ],
        },
    )
    assert [type(g).__name__ for g in got] == ['ExportCopied', 'ExportCopied', 'PhotoPathError']


@pytest.mark.asyncio
async def test_motion_photos_sends_rust_keys_and_maps_a_clip_a_refusal_and_an_error() -> None:
    bodies: list[Any] = []
    image = 'a' * 32

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append((request.url.path, body))
        clip = f'projects/12/derived/thumbs/{image}/motion.mp4'
        return httpx.Response(
            200,
            json={
                'results': [
                    {'key': 'source/p/a.jpg', 'destination': clip, 'size': 900},
                    {'key': 'source/p/b.jpg', 'reason': 'no_ftyp'},
                    {'error': {'kind': 'not_readable', 'detail': 'x'}},
                ]
            },
        )

    items = [
        MotionItem('source/p/a.jpg', image),
        MotionItem('source/p/b.jpg', 'b' * 32),
        MotionItem('source/p/c.jpg', 'c' * 32),
    ]
    got = await _client(handler).motion_photos(12, items, max_bytes=1000)
    assert bodies[0] == (
        '/internal/photo-path/v1/motion_photo',
        {
            'project_key': 12,
            'max_bytes': 1000,
            'items': [{'key': i.key, 'image_id': i.image_id} for i in items],
        },
    )
    assert got == [
        MotionAnswer(
            'source/p/a.jpg', f'store/projects/12/derived/thumbs/{image}/motion.mp4', 900, None
        ),
        MotionAnswer('source/p/b.jpg', None, None, 'no_ftyp'),
        PhotoPathError(key='source/p/c.jpg', kind='not_readable', detail='x'),
    ]


@pytest.mark.asyncio
async def test_link_originals_sends_rust_keys_in_batches_and_maps_each_entry() -> None:
    bodies: list[Any] = []
    first, second = (
        f'store/projects/12/originals/ab/{SHA}',
        f'store/projects/12/originals/cd/{SHA_B}',
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        entries: list[dict[str, Any]] = [
            {'key': item['key'], 'linked': True} for item in body['links']
        ]
        if len(body['links']) == 2:
            entries[1] = {
                'key': body['links'][1]['key'],
                'error': {'kind': 'conflict', 'detail': 'x'},
            }
        return httpx.Response(200, json={'results': entries})

    got = await _client(handler).link_originals(
        12, 'lib', [(first, 'a/1.jpg'), (second, 'a/2.jpg')]
    )

    assert bodies == [
        {
            'project_key': 12,
            'slug': 'lib',
            'links': [
                {'key': f'projects/12/originals/ab/{SHA}', 'path': 'a/1.jpg'},
                {'key': f'projects/12/originals/cd/{SHA_B}', 'path': 'a/2.jpg'},
            ],
        }
    ]
    assert got == [True, PhotoPathError(key=second, kind='conflict', detail='x')]


@pytest.mark.asyncio
async def test_remove_links_sends_paths_and_a_whole_call_refusal_carries_its_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body['slug'] == 'bucket':
            return httpx.Response(
                409, json={'detail': {'error': 'store_not_local', 'message': 'not a folder'}}
            )
        return httpx.Response(
            200, json={'results': [{'path': p, 'removed': p == 'a.jpg'} for p in body['remove']]}
        )

    client = _client(handler)
    assert await client.remove_links(12, 'lib', ['a.jpg', 'b.jpg']) == [True, False]
    with pytest.raises(PhotoPathRefusedError) as refused:
        await client.remove_links(12, 'bucket', ['a.jpg'])
    assert refused.value.code == 'store_not_local'


@pytest.mark.asyncio
async def test_remove_tree_sends_the_whole_tree_form_and_a_missing_tree_is_false() -> None:
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={'results': [{'removed': len(sent) == 1}]})

    client = _client(handler)
    assert await client.remove_tree(12, 'lib') is True
    assert await client.remove_tree(12, 'lib') is False
    assert sent[0] == {'project_key': 12, 'slug': 'lib', 'remove_tree': True}
