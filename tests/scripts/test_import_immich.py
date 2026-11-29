"""``scripts/library/import_immich.py`` against a recorded Immich (v3.4.2 shapes) and a recorded product.

The recorded Immich is filled by EK9's own seeding script (``scripts/bench/immich_seed_library.py``) from EK9's
``immich`` set, then answers the read calls the importer makes with the shapes of the v3.4.2 OpenAPI file
(``AssetResponseDto``, ``ExifResponseDto``, ``AlbumResponseDto``, ``SearchResponseDto``). No server, no database.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _eval_sets_import as imp,
    immich_seed_library as seed,
)
from scripts.bench._eval_api import HttpApi
from scripts.library import import_immich as immich
from tests.scripts.test_completeness_eval import SRC


SENTINEL = 'zzz-sentinel-zzz'
NIL = '00000000-0000-4000-8000-'


def jpegs(folder: Path, n: int, prefix: str = 'p') -> list[Path]:
    """``n`` files with distinct bytes (the product here only reads their bytes)."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        path = folder / f'{prefix}{i:04d}.jpg'
        path.write_bytes(f'photo {prefix} {i}'.encode())
        paths.append(path)
    return paths


def sha1_b64(data: bytes) -> str:
    return base64.b64encode(hashlib.sha1(data, usedforsecurity=False).digest()).decode()


class FakeImmich:
    """A recorded Immich 3.4.2: the seeding calls fill it, the read calls the importer makes answer from it."""

    def __init__(self, version: str = 'v3.4.2') -> None:
        self.version = version
        self.assets: dict[str, dict[str, Any]] = {}
        self.blobs: dict[str, bytes] = {}
        self.albums: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []
        self.originals = 0
        self.fail_next: list[int] = []
        self.corrupt: set[str] = set()
        self.repeat_cursor = False
        self.work: Path | None = None

    # ---- the state the importer reads ----
    def add_asset(self, name: str, data: bytes, **over: Any) -> str:
        asset_id = f'{len(self.assets):08x}-0000-4000-8000-000000000000'
        stamp = '2020-01-01T00:00:00.000Z'
        asset = {
            'id': asset_id,
            'checksum': sha1_b64(data),
            'originalFileName': name,
            'originalPath': f'/data/upload/{asset_id}/{name}',
            'originalMimeType': 'image/jpeg',
            'type': 'IMAGE',
            'visibility': 'timeline',
            'isFavorite': False,
            'isArchived': False,
            'isTrashed': False,
            'isOffline': False,
            'isEdited': False,
            'libraryId': None,
            'livePhotoVideoId': None,
            'fileCreatedAt': stamp,
            'localDateTime': stamp,
            'exifInfo': {'fileSizeInByte': len(data)},
        }
        asset.update(over)
        self.assets[asset_id] = asset
        self.blobs[asset_id] = data
        return asset_id

    def add_album(self, name: str, members: list[str], description: str = '') -> str:
        album_id = f'{len(self.albums):08x}-1111-4000-8000-000000000000'
        self.albums[album_id] = {'name': name, 'members': list(members), 'description': description}
        return album_id

    # ---- the wire ----
    def handler(self, request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content) if request.content[:1] == b'{' else request.content
        self.calls.append((request.method, request.url.path, dict(request.url.params), body))
        assert SENTINEL not in str(request.url)
        if request.headers.get('x-api-key') != SENTINEL:
            return httpx.Response(401, json={'message': 'Invalid API key'})
        if self.fail_next:
            return httpx.Response(self.fail_next.pop(0))
        route = (request.method, request.url.path.removeprefix('/api'))
        if route == ('GET', '/server/about'):
            return httpx.Response(200, json={'version': self.version, 'licensed': False})
        if route == ('GET', '/albums'):
            return httpx.Response(200, json=[self._album_dto(i) for i in sorted(self.albums)])
        if route == ('POST', '/search/metadata'):
            return self._search(body)
        found = re.fullmatch(r'/assets/([^/]+)/original', route[1])
        if route[0] == 'GET' and found:
            return self._original(found.group(1), dict(request.url.params))
        return self._seeding(request, route)

    def _album_dto(self, album_id: str) -> dict[str, Any]:
        album = self.albums[album_id]
        return {
            'id': album_id,
            'albumName': album['name'],
            'description': album['description'],
            'assetCount': len(album['members']),
            'albumThumbnailAssetId': None,
            'albumUsers': [],
            'createdAt': '2020-01-01T00:00:00.000Z',
            'updatedAt': '2020-01-01T00:00:00.000Z',
            'hasSharedLink': False,
            'isActivityEnabled': True,
            'shared': False,
        }

    def _search(self, body: dict[str, Any]) -> httpx.Response:
        assert set(body) <= {'cursor', 'filter', 'orderBy', 'size', 'withExif', 'withPeople'}
        assert 1 <= body['size'] <= 1000
        flt = body.get('filter', {})
        assert set(flt) <= {'albumIds', 'visibility'}
        rows = [a for a in self.assets.values() if self._matches(a, flt)]
        rows.sort(key=lambda a: (a['fileCreatedAt'], a['id']))
        start = int(body.get('cursor', '0'))
        page = rows[start : start + body['size']]
        more = start + body['size'] < len(rows)
        items = [a if body.get('withExif') else {**a, 'exifInfo': None} for a in page]
        cursor = None
        if more:
            cursor = '0' if self.repeat_cursor else str(start + body['size'])
        empty = {'count': 0, 'facets': [], 'items': [], 'total': 0}
        return httpx.Response(
            200,
            json={
                'albums': empty,
                'assets': {
                    'count': len(items),
                    'facets': [],
                    'items': items,
                    'nextCursor': cursor,
                    'nextPage': None,
                    'total': len(rows),
                },
            },
        )

    def _matches(self, asset: dict[str, Any], flt: dict[str, Any]) -> bool:
        if 'albumIds' in flt:
            wanted = flt['albumIds']['any']
            if not any(asset['id'] in self.albums[a]['members'] for a in wanted):
                return False
        if 'visibility' in flt:
            return asset['visibility'] in flt['visibility']['in']
        return asset['visibility'] in ('timeline', 'archive')

    def _original(self, asset_id: str, query: dict[str, str]) -> httpx.Response:
        assert query == {'edited': 'false'}
        self.originals += 1
        data = self.blobs[asset_id]
        return httpx.Response(200, content=b'x' + data if asset_id in self.corrupt else data)

    # ---- the seeding calls of EK9's script ----
    def _seeding(self, request: httpx.Request, route: tuple[str, str]) -> httpx.Response:
        if route == ('POST', '/assets'):
            fields = dict(re.findall(rb'name="(\w+)"\r\n\r\n([^\r]*)\r\n', request.content))
            name = fields[b'filename'].decode()
            assert self.work is not None
            data = (self.work / 'immich' / 'photos' / name).read_bytes()
            stamp = fields[b'fileCreatedAt'].decode()
            asset_id = self.add_asset(name, data, fileCreatedAt=stamp, localDateTime=stamp)
            return httpx.Response(201, json={'id': asset_id, 'status': 'created'})
        found = re.fullmatch(r'/assets/([^/]+)', route[1])
        if route[0] == 'PUT' and found:
            put = json.loads(request.content)
            asset = self.assets[found.group(1)]
            asset['isFavorite'] = put['isFavorite']
            asset['fileCreatedAt'] = asset['localDateTime'] = put['dateTimeOriginal']
            exif = asset['exifInfo']
            exif['dateTimeOriginal'] = put['dateTimeOriginal']
            exif['description'] = put.get('description')
            exif['latitude'], exif['longitude'] = put.get('latitude'), put.get('longitude')
            return httpx.Response(200, json=asset)
        if route == ('POST', '/albums'):
            put = json.loads(request.content)
            album_id = self.add_album(put['albumName'], put['assetIds'])
            return httpx.Response(201, json=self._album_dto(album_id))
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


class Product:
    """The two routes the script calls, recorded: ingest answers a content id and ``duplicate`` for equal bytes."""

    def __init__(self) -> None:
        self.ids: dict[str, str] = {}
        self.batches: list[list[dict[str, Any]]] = []
        self.ingested: list[str] = []
        self.fail_batches = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith('/ingest/image'):
            digest = hashlib.sha256(Path(body['path']).read_bytes()).hexdigest()[:32]
            status = 'duplicate' if digest in self.ids else 'success'
            self.ids.setdefault(digest, digest)
            self.ingested.append(body['path'])
            return httpx.Response(200, json={'status': status, 'image_id': digest})
        assert request.url.path.endswith('/library/imports/immich/batch')
        assert len(body['items']) <= 500
        if self.fail_batches:
            return httpx.Response(500)
        self.batches.append(body['items'])
        return httpx.Response(
            200,
            json={
                'written': len(body['items']),
                'unchanged': 0,
                'kept_person_change': 0,
                'refused': 0,
                'no_zone': 0,
                'refusals': [],
            },
        )

    def factory(self, base: str, project: str, timeout: float) -> HttpApi:
        return HttpApi(base, project, timeout, transport=httpx.MockTransport(self.handler))

    @property
    def sent(self) -> list[dict[str, Any]]:
        return [item for batch in self.batches for item in batch]


def seeded(tmp_path: Path) -> tuple[FakeImmich, dict[str, Any]]:
    """EK9's immich set, seeded into a recorded Immich by EK9's own script; and the set's truth."""
    photos = jpegs(tmp_path / 'pool', imp.IMPORT_PHOTOS)
    manifest = imp.make_immich(sets.WorkTree(tmp_path / 'w'), photos, SRC, seed=7)
    fake = FakeImmich()
    fake.work = tmp_path / 'w'
    key_file = tmp_path / 'seed-key'
    key_file.write_text(SENTINEL)
    assert (
        seed.main(
            [
                '--base-url',
                'http://immich.test/api',
                '--key-file',
                str(key_file),
                '--work',
                str(fake.work),
            ],
            transport=fake.transport(),
        )
        == 0
    )
    fake.calls.clear()
    return fake, manifest['truth']['items']


def args(tmp_path: Path, *more: str) -> list[str]:
    key_file = tmp_path / 'key'
    key_file.write_text(SENTINEL + '\n')
    return [
        '--project', 'holiday',
        '--url', 'http://immich.test',
        '--key-file', str(key_file),
        '--landing', str(tmp_path / 'landing'),
        '--pause', '0',
        *more,
    ]  # fmt: skip


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(immich, 'RETRY_BACKOFF_SECONDS', 0.0)


def go(tmp_path: Path, fake: FakeImmich, product: Product, *more: str) -> int:
    return immich.run(
        args(tmp_path, *more), api_factory=product.factory, transport=fake.transport()
    )


@pytest.fixture(scope='module')
def ek9(tmp_path_factory: pytest.TempPathFactory) -> tuple[FakeImmich, dict[str, Any]]:
    return seeded(tmp_path_factory.mktemp('ek9'))


# ------------------------------------------------------------------ a whole run over the EK9 set


def test_the_set_comes_in_with_the_times_albums_favourites_descriptions_and_places_of_its_truth(
    ek9: tuple[FakeImmich, dict[str, Any]], tmp_path: Path
) -> None:
    fake, truth = ek9
    product = Product()
    report = tmp_path / 'report.json'
    before = fake.originals
    assert go(tmp_path, fake, product, '--report', str(report)) == 0
    albums = [i for i in product.sent if i.get('subject_kind') == 'album']
    photos = [i for i in product.sent if 'image_id' in i]
    assert product.sent[: len(albums)] == albums  # albums go first
    titles = {a['source_ref']: a['title'] for a in albums}
    assert len(photos) == len(truth) == 600
    by_name = {a['originalFileName']: a['id'] for a in fake.assets.values()}
    items = {i['source_ref']: i for i in photos}
    for name, t in truth.items():
        item = items[by_name[name]]
        assert item['taken_local'] == t['taken_local']
        assert 'offset_minutes' not in item  # the seeded set carries no zone
        assert sorted(titles[a] for a in item.get('albums', [])) == t['albums']
        assert item['favourite'] is t['favourite']
        assert item.get('description') == t['description']
        assert item.get('latitude') == t['latitude']
        assert item.get('longitude') == t['longitude']
        assert item['archived'] is False
    counts = json.loads(report.read_text())['counts']
    assert counts['photos downloaded'] == 600
    assert fake.originals - before == 600
    assert not counts.get('ingest failed')
    assert all(len(b) <= 500 for b in product.batches)


def test_a_second_run_downloads_nothing_and_sends_the_same_details(
    ek9: tuple[FakeImmich, dict[str, Any]], tmp_path: Path
) -> None:
    fake, _truth = ek9
    first, second = Product(), Product()
    before = fake.originals
    assert go(tmp_path, fake, first) == 0
    assert fake.originals - before == 600
    assert go(tmp_path, fake, second) == 0
    assert fake.originals - before == 600  # the landing folder already holds every original
    assert first.batches == second.batches


def test_a_field_changed_in_immich_changes_only_that_field_on_the_next_run(tmp_path: Path) -> None:
    fake = FakeImmich()
    asset = fake.add_asset('a.jpg', b'a', isFavorite=True)
    product, again = Product(), Product()
    assert go(tmp_path, fake, product) == 0
    fake.assets[asset]['isFavorite'] = False
    assert go(tmp_path, fake, again) == 0
    (before,), (after,) = product.sent, again.sent
    assert before['favourite'] is True
    assert after == {**before, 'favourite': False}


# ------------------------------------------------------------------ paging


def test_an_album_of_1200_photos_is_read_through_every_page_and_sent_in_batches_of_500(
    tmp_path: Path,
) -> None:
    fake = FakeImmich()
    ids = [fake.add_asset(f'n{i:04d}.jpg', f'bytes {i}'.encode()) for i in range(1200)]
    for i, asset_id in enumerate(ids):
        fake.assets[asset_id]['fileCreatedAt'] = f'2020-01-01T00:{i // 60:02d}:{i % 60:02d}.000Z'
    big = fake.add_album('Big', ids)
    fake.add_album('Small', ids[:5], description='five of them')
    product = Product()
    assert go(tmp_path, fake, product) == 0
    searches = [c for c in fake.calls if c[1].endswith('/search/metadata')]
    big_pages = [
        c for c in searches if big in c[3].get('filter', {}).get('albumIds', {}).get('any', [])
    ]
    assert len(big_pages) == 3  # 500 + 500 + 200
    assert [c[3].get('cursor') for c in big_pages] == [None, '500', '1000']
    assert all(c[3]['size'] <= 1000 for c in searches)
    photos = [i for i in product.sent if 'image_id' in i]
    assert len(photos) == 1200
    assert all(big in i['albums'] for i in photos)
    assert sum(1 for i in photos if len(i['albums']) == 2) == 5
    assert all(len(b) <= 500 for b in product.batches)
    small = next(i for i in product.sent if i.get('title') == 'Small')
    assert small['description'] == 'five of them'


def test_a_cursor_the_server_repeats_stops_the_run_instead_of_looping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeImmich()
    for i in range(3):
        fake.add_asset(f'n{i}.jpg', f'b{i}'.encode())
    fake.repeat_cursor = True
    monkeypatch.setattr(immich, 'PAGE_SIZE', 1)
    assert go(tmp_path, fake, Product()) == immich.EXIT_FAILED


# ------------------------------------------------------------------ the key


def test_the_key_goes_in_a_header_only_and_is_never_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeImmich()
    fake.add_asset('a.jpg', b'a')
    report = tmp_path / 'report.json'
    assert go(tmp_path, fake, Product(), '--report', str(report)) == 0
    assert fake.calls
    assert not any(SENTINEL in str(c) for c in fake.calls)
    out = capsys.readouterr()
    assert SENTINEL not in out.out + out.err + report.read_text()


def test_a_refused_key_stops_before_anything_with_a_message_that_does_not_hold_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeImmich()
    fake.add_asset('a.jpg', b'a')
    key_file = tmp_path / 'wrong'
    key_file.write_text('another-key')
    product = Product()
    argv = args(tmp_path)
    argv[argv.index('--key-file') + 1] = str(key_file)
    code = immich.run(argv, api_factory=product.factory, transport=fake.transport())
    assert code == immich.EXIT_PRECONDITION
    err = capsys.readouterr().err
    assert '401' in err
    assert 'another-key' not in err
    assert (product.ingested, product.batches) == ([], [])


def test_an_empty_or_missing_key_file_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / 'empty'
    empty.write_text('\n')
    for path in (empty, tmp_path / 'absent'):
        code = immich.run(
            [
                '--project',
                'p',
                '--url',
                'http://i.test',
                '--key-file',
                str(path),
                '--landing',
                str(tmp_path),
            ],
            api_factory=Product().factory,
            transport=FakeImmich().transport(),
        )
        assert code == immich.EXIT_PRECONDITION


# ------------------------------------------------------------------ the server and its answers


def test_a_server_of_another_release_line_is_refused_with_its_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeImmich(version='v2.7.1')
    fake.add_asset('a.jpg', b'a')
    product = Product()
    assert go(tmp_path, fake, product) == immich.EXIT_PRECONDITION
    assert 'v2.7.1' in capsys.readouterr().err
    assert (product.ingested, product.batches) == ([], [])
    assert go(tmp_path, fake, product, '--any-version') == 0


def test_a_patch_release_of_the_pinned_line_is_accepted(tmp_path: Path) -> None:
    fake = FakeImmich(version='v3.4.9')
    fake.add_asset('a.jpg', b'a')
    assert go(tmp_path, fake, Product()) == 0


def test_a_busy_server_is_asked_again_and_an_answer_that_never_comes_ends_the_run(
    tmp_path: Path,
) -> None:
    fake = FakeImmich()
    fake.add_asset('a.jpg', b'a')
    fake.fail_next = [503, 502]
    assert go(tmp_path, fake, Product()) == 0
    fake.fail_next = [503] * 10
    assert go(tmp_path, fake, Product()) == immich.EXIT_PRECONDITION


def test_only_visible_photos_are_asked_for_and_the_rest_is_counted_not_sent(tmp_path: Path) -> None:
    fake = FakeImmich()
    fake.add_asset('kept.jpg', b'kept')
    fake.add_asset('arch.jpg', b'arch', visibility='archive', isArchived=True)
    fake.add_asset('hid.jpg', b'hid', visibility='hidden')
    fake.add_asset('lock.jpg', b'lock', visibility='locked')
    fake.add_asset('clip.mp4', b'clip', type='VIDEO')
    fake.add_asset('gone.jpg', b'gone', isTrashed=True)
    fake.add_asset('off.jpg', b'off', isOffline=True)
    fake.add_asset('live.jpg', b'live', livePhotoVideoId='x')
    product = Product()
    report = tmp_path / 'r.json'
    assert go(tmp_path, fake, product, '--report', str(report)) == 0
    names = sorted(fake.assets[i['source_ref']]['originalFileName'] for i in product.sent)
    assert names == ['arch.jpg', 'kept.jpg', 'live.jpg']
    by = {fake.assets[i['source_ref']]['originalFileName']: i for i in product.sent}
    assert (by['arch.jpg']['archived'], by['kept.jpg']['archived']) == (True, False)
    searched = [
        c[3]['filter']['visibility'] for c in fake.calls if c[1].endswith('/search/metadata')
    ]
    assert searched[0] == {'in': ['timeline', 'archive']}
    counts = json.loads(report.read_text())['counts']
    assert counts['videos not imported'] == 1
    assert counts['trashed, skipped'] == 1
    assert counts['offline, skipped'] == 1
    assert counts['live photos (motion half not imported)'] == 1


# ------------------------------------------------------------------ one photo's fields


def asset_body(**over: Any) -> dict[str, Any]:
    base = {
        'id': 'a',
        'type': 'IMAGE',
        'isFavorite': False,
        'visibility': 'timeline',
        'fileCreatedAt': '2023-08-06T17:15:30.000Z',
        'localDateTime': '2023-08-06T18:15:30.000Z',
        'exifInfo': {'timeZone': 'Europe/Lisbon'},
    }
    return {**base, **over}


def test_the_wall_clock_is_the_local_time_and_the_offset_is_what_separates_it_from_the_instant() -> (
    None
):
    fields = immich.item_fields(asset_body())
    assert fields['taken_local'] == '2023-08-06T18:15:30'
    assert fields['offset_minutes'] == 60
    half = immich.item_fields(
        asset_body(fileCreatedAt='2023-08-06T12:45:30.000Z', exifInfo={'timeZone': 'Asia/Kolkata'})
    )
    assert half['offset_minutes'] == 330  # +05:30


def test_a_photo_with_no_time_zone_gets_no_offset_even_when_immich_shows_the_same_clock_twice() -> (
    None
):
    same = asset_body(fileCreatedAt='2023-08-06T18:15:30.000Z', exifInfo={})
    fields = immich.item_fields(same)
    assert fields['taken_local'] == '2023-08-06T18:15:30'
    assert 'offset_minutes' not in fields
    assert 'offset_minutes' not in immich.item_fields(asset_body(exifInfo=None))


def test_an_offset_that_is_no_time_zone_is_dropped() -> None:
    odd = asset_body(fileCreatedAt='2023-08-06T17:10:30.000Z')  # 65 minutes
    assert 'offset_minutes' not in immich.item_fields(odd)
    huge = asset_body(fileCreatedAt='2023-08-05T17:15:30.000Z')  # 25 hours
    assert 'offset_minutes' not in immich.item_fields(huge)


def test_an_empty_description_and_a_missing_position_say_nothing_and_other_fields_are_never_read() -> (
    None
):
    fields = immich.item_fields(
        asset_body(
            exifInfo={
                'description': '  ',
                'latitude': None,
                'longitude': None,
                'city': 'Lisbon',
                'rating': 5,
                'make': 'X',
            },
            tags=[{'value': 't'}],
            people=[{'name': 'Ana'}],
            stack={'id': 's'},
        )
    )
    assert not {'description', 'latitude', 'longitude'} & fields.keys()
    flat = json.dumps(fields)
    assert not any(word in flat for word in ('Lisbon', 'Ana', 'rating', 'tags'))


def test_a_position_needs_both_numbers_and_a_description_is_trimmed() -> None:
    one = immich.item_fields(asset_body(exifInfo={'latitude': 38.7}))
    assert 'latitude' not in one
    both = immich.item_fields(
        asset_body(exifInfo={'latitude': 38.7, 'longitude': -9.1, 'description': ' Sunset '})
    )
    assert (both['latitude'], both['longitude'], both['description']) == (38.7, -9.1, 'Sunset')
    assert both['place_is_estimate'] is False


# ------------------------------------------------------------------ where the files come from


def test_an_asset_of_an_external_library_is_ingested_from_where_the_api_sees_it_and_not_downloaded(
    tmp_path: Path,
) -> None:
    (tmp_path / 'api' / 'trips').mkdir(parents=True)
    (tmp_path / 'api' / 'trips' / 'a.jpg').write_bytes(b'external bytes')
    fake = FakeImmich()
    fake.add_asset(
        'a.jpg', b'external bytes', libraryId=NIL + '1', originalPath='/mnt/photos/trips/a.jpg'
    )
    fake.add_asset('b.jpg', b'uploaded bytes')  # an upload is still downloaded
    product = Product()
    code = go(tmp_path, fake, product, '--external-path', f'/mnt/photos={tmp_path / "api"}')
    assert code == 0
    assert str(tmp_path / 'api' / 'trips' / 'a.jpg') in product.ingested
    assert fake.originals == 1
    assert len(product.sent) == 2


def test_an_external_path_that_climbs_out_of_the_folder_is_refused(tmp_path: Path) -> None:
    fake = FakeImmich()
    fake.add_asset('a.jpg', b'a', libraryId=NIL + '1', originalPath='/mnt/photos/../../etc/passwd')
    product = Product()
    code = go(tmp_path, fake, product, '--external-path', f'/mnt/photos={tmp_path}')
    assert code == immich.EXIT_FAILED
    assert (product.ingested, fake.originals) == ([], 0)


def test_the_files_land_in_a_folder_named_by_id_and_a_name_with_a_slash_keeps_its_last_part(
    tmp_path: Path,
) -> None:
    fake = FakeImmich()
    asset = fake.add_asset('IMG 1/../x.jpg', b'a')
    product = Product()
    assert go(tmp_path, fake, product) == 0
    written = list((tmp_path / 'landing').rglob('*.jpg'))
    assert len(written) == 1
    assert written[0].parent.name == asset[:2]
    assert written[0].name == f'{asset}_x.jpg'
    assert product.ingested == [str(written[0])]


def test_the_api_reads_the_landing_folder_where_it_is_mounted() -> None:
    place = immich.Placement(Path('/here/landing'), Path('/mounted/landing'), None)
    mine, theirs = place.landed({'id': 'ab12', 'originalFileName': 'x.jpg'})
    assert (mine, theirs) == (
        Path('/here/landing/ab/ab12_x.jpg'),
        Path('/mounted/landing/ab/ab12_x.jpg'),
    )


def test_a_download_that_does_not_match_its_checksum_is_removed_and_reported(
    tmp_path: Path,
) -> None:
    fake = FakeImmich()
    bad = fake.add_asset('bad.jpg', b'bad')
    fake.add_asset('good.jpg', b'good')
    fake.corrupt.add(bad)
    product = Product()
    report = tmp_path / 'r.json'
    assert go(tmp_path, fake, product, '--report', str(report)) == immich.EXIT_FAILED
    assert [fake.assets[i['source_ref']]['originalFileName'] for i in product.sent] == ['good.jpg']
    assert not list((tmp_path / 'landing').rglob('*bad*'))
    assert json.loads(report.read_text())['counts']['download failed'] == 1


# ------------------------------------------------------------------ options and failures


def test_a_dry_run_lists_and_counts_and_changes_nothing(tmp_path: Path) -> None:
    fake = FakeImmich()
    fake.add_asset('a.jpg', b'a')
    product = Product()
    report = tmp_path / 'r.json'
    assert go(tmp_path, fake, product, '--dry-run', '--report', str(report)) == 0
    assert (product.ingested, product.batches, fake.originals) == ([], [], 0)
    assert not (tmp_path / 'landing').exists()
    assert json.loads(report.read_text())['counts']['photos that would be imported'] == 1


def test_a_batch_call_that_fails_stops_the_run_with_exit_1(tmp_path: Path) -> None:
    fake = FakeImmich()
    fake.add_asset('a.jpg', b'a')
    product = Product()
    product.fail_batches = True
    assert go(tmp_path, fake, product) == immich.EXIT_FAILED


@pytest.mark.parametrize(
    'bad',
    [
        ['--landing', None],  # neither a landing folder nor an external path
        ['--url', 'ftp://immich.test'],
        ['--external-path', 'no-equals-sign'],
        ['--external-path', 'relative=/x'],
    ],
)
def test_a_bad_option_is_refused_before_any_call(tmp_path: Path, bad: list[str | None]) -> None:
    fake = FakeImmich()
    argv = args(tmp_path)
    if bad[1] is None:
        i = argv.index('--landing')
        del argv[i : i + 2]
    elif bad[0] == '--url':
        argv[argv.index('--url') + 1] = str(bad[1])
    else:
        argv += [str(b) for b in bad]
    assert (
        immich.run(argv, api_factory=Product().factory, transport=fake.transport())
        == immich.EXIT_BAD_OPTION
    )
    assert fake.calls == []


def test_the_script_has_no_key_in_a_url_or_a_print() -> None:
    source = Path(immich.__file__).read_text()
    assert 'x-api-key' in source
    assert not re.search(r'print\([^)]*key', source, re.IGNORECASE)
