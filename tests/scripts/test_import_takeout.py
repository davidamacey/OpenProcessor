"""``scripts/library/import_takeout.py``: pairing a metadata file to its photo, what a file says, the archives,
and a whole run over the EK9 Takeout set against a recorded product (no server, no database)."""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bench import _eval_sets_ch9 as sets, _eval_sets_import as imp
from scripts.bench._eval_api import HttpApi
from scripts.library import _takeout_pairing as pairing, import_takeout as takeout
from tests.scripts.test_completeness_eval import SRC


def _pair(
    media: str, medias: list[str], jsons: list[str], titles: dict[str, str] | None = None
) -> pairing.Pairing:
    return pairing.pair(media, medias, jsons, lambda name: (titles or {}).get(name))


def jpegs(folder: Path, n: int, prefix: str = 'p') -> list[Path]:
    """``n`` files named ``.jpg`` with distinct bytes (the product here only reads their bytes; tiny real
    JPEGs collapse to a few hundred distinct files, which would merge photos the test means to keep apart)."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        path = folder / f'{prefix}{i:04d}.jpg'
        path.write_bytes(f'photo {prefix} {i}'.encode())
        paths.append(path)
    return paths


# ------------------------------------------------------------------ the six rules (RN9c's trap list)


def test_the_newer_and_the_older_sidecar_names_are_found_in_that_order() -> None:
    both = ['IMG_1.JPG.json', 'IMG_1.JPG.supplemental-metadata.json']
    assert _pair('IMG_1.JPG', ['IMG_1.JPG'], both) == pairing.Pairing(both[1], 'exact')
    assert _pair('IMG_1.JPG', ['IMG_1.JPG'], both[:1]) == pairing.Pairing(both[0], 'exact')


def test_a_name_takeout_cut_at_51_characters_is_found() -> None:
    media = 'PXL_20230806_181530412.MP.COVER_ORIGINAL_long.jpg'  # 49 characters
    cut = (media + '.supplemental-metadata')[:46] + '.json'
    assert len(cut) == pairing.SIDECAR_NAME_MAX
    assert _pair(media, [media], [cut]) == pairing.Pairing(cut, 'cut')


@pytest.mark.parametrize('piece', ['s', 'suppl', 'supplemental-metad'])
def test_a_supplemental_part_cut_anywhere_is_found(piece: str) -> None:
    name = f'IMG_1.JPG.{piece}.json'
    assert _pair('IMG_1.JPG', ['IMG_1.JPG'], [name]) == pairing.Pairing(name, 'cut')


def test_two_sidecars_that_both_fit_match_nothing_and_say_so() -> None:
    found = _pair('IMG_1.JPG', ['IMG_1.JPG'], ['IMG_1.JPG.s.json', 'IMG_1.JPG.su.json'])
    assert found == pairing.Pairing(None, reason='ambiguous')


@pytest.mark.parametrize(
    'sidecar', ['IMG_3479.JPG(1).json', 'IMG_3479.JPG.supplemental-metadata(1).json']
)
def test_the_counter_moves_to_the_end_of_the_sidecar_name(sidecar: str) -> None:
    medias = ['IMG_3479.JPG', 'IMG_3479(1).JPG']
    jsons = ['IMG_3479.JPG.json', sidecar]
    assert _pair('IMG_3479(1).JPG', medias, jsons) == pairing.Pairing(sidecar, 'counter')
    assert _pair('IMG_3479.JPG', medias, jsons) == pairing.Pairing('IMG_3479.JPG.json', 'exact')


def test_an_edited_copy_takes_its_originals_sidecar_whatever_the_language() -> None:
    for word in ('edited', 'bearbeitet', 'modifié'):
        edited = f'IMG_0042-{word}.JPG'
        found = _pair(edited, ['IMG_0042.JPG', edited], ['IMG_0042.JPG.supplemental-metadata.json'])
        assert found == pairing.Pairing('IMG_0042.JPG.supplemental-metadata.json', 'edited')


def test_a_dash_word_is_no_edit_when_no_original_is_in_the_folder() -> None:
    found = _pair('holiday-trip.JPG', ['holiday-trip.JPG'], [])
    assert found == pairing.Pairing(None, reason='none')


def test_a_shortened_media_name_is_found_by_the_title_inside_the_sidecar() -> None:
    media = 'a_very_long_photo_name_that_google_shortened_when_it_exported_this.jpg'
    found = _pair(
        media, [media], ['other.json', 'x.json'], {'x.json': media, 'other.json': 'other.jpg'}
    )
    assert found == pairing.Pairing('x.json', 'title')
    twice = _pair(media, [media], ['x.json', 'y.json'], {'x.json': media, 'y.json': media})
    assert twice == pairing.Pairing(None, reason='ambiguous')


def test_a_photo_with_no_sidecar_is_unpaired() -> None:
    assert _pair('IMG_9.JPG', ['IMG_9.JPG'], ['IMG_1.JPG.json']) == pairing.Pairing(
        None, reason='none'
    )


# ------------------------------------------------------------------ what a file says


def _body(**kw: Any) -> dict[str, Any]:
    base = {
        'title': 'IMG_1.JPG',
        'description': '',
        'creationTime': {'timestamp': '1700000000'},
        'photoTakenTime': {'timestamp': '1691345730'},
        'geoData': {'latitude': 0.0, 'longitude': 0.0, 'altitude': 0.0},
        'geoDataExif': {'latitude': 0.0, 'longitude': 0.0, 'altitude': 0.0},
    }
    return {**base, **kw}


def test_the_time_is_the_taken_time_in_utc_never_the_upload_time() -> None:
    fields = takeout.item_fields(_body())
    assert fields['taken_utc'] == '2023-08-06T18:15:30Z'
    assert '1700000000' not in json.dumps(fields)


def test_all_zero_means_no_location_and_the_camera_position_comes_first() -> None:
    assert 'latitude' not in takeout.item_fields(_body())
    estimated = takeout.item_fields(
        _body(geoData={'latitude': 38.7, 'longitude': -9.1, 'altitude': 5.0})
    )
    assert (estimated['latitude'], estimated['place_is_estimate']) == (38.7, True)
    both = takeout.item_fields(
        _body(
            geoData={'latitude': 1.0, 'longitude': 2.0, 'altitude': 0.0},
            geoDataExif={'latitude': 38.7, 'longitude': -9.1, 'altitude': 5.0},
        )
    )
    assert (both['latitude'], both['place_is_estimate'], both['altitude_m']) == (38.7, False, 5.0)


def test_an_empty_description_and_an_absent_flag_say_nothing() -> None:
    fields = takeout.item_fields(_body(description='   '))
    assert not {'description', 'favourite', 'archived'} & fields.keys()
    flagged = takeout.item_fields(_body(description=' Sunset ', favorited=True, archived=True))
    assert (flagged['description'], flagged['favourite'], flagged['archived']) == (
        'Sunset',
        True,
        True,
    )
    stated_false = takeout.item_fields(_body(favorited=False, archived=False))
    assert (stated_false['favourite'], stated_false['archived']) == (
        False,
        False,
    )  # a decision, sent


def test_a_field_the_note_does_not_list_is_never_read() -> None:
    fields = takeout.item_fields(
        _body(
            people=[{'name': 'Ana'}],
            url='https://photos.google.com/x',
            imageViews='9',
            category='x',
        )
    )
    assert 'Ana' not in json.dumps(fields)
    assert 'photos.google.com' not in json.dumps(fields)


# ------------------------------------------------------------------ the archives


def _zip(folder: Path, name: str, members: dict[str, bytes]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / name, 'w') as bundle:
        for member, data in members.items():
            bundle.writestr(member, data)


def test_archives_are_unpacked_into_one_tree(tmp_path: Path) -> None:
    _zip(
        tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'Takeout/Google Photos/a/1.jpg': b'1'}
    )
    _zip(
        tmp_path / 'z',
        'takeout-20241128T101010Z-002.zip',
        {'Takeout/Google Photos/a/1.jpg.json': b'{}'},
    )
    assert takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out') == []
    assert (tmp_path / 'out/Takeout/Google Photos/a/1.jpg').read_bytes() == b'1'
    assert (tmp_path / 'out/Takeout/Google Photos/a/1.jpg.json').is_file()


def test_a_missing_archive_stops_the_run_before_anything_is_unpacked(tmp_path: Path) -> None:
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'a': b'1'})
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-003.zip', {'b': b'1'})
    problems = takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out')
    assert problems
    assert 'missing' in problems[0]
    assert not (tmp_path / 'out').exists()


def test_a_member_that_would_leave_the_folder_is_refused(tmp_path: Path) -> None:
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'../escape.txt': b'x'})
    problems = takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out')
    assert problems
    assert 'leave the folder' in problems[0]
    assert not (tmp_path / 'escape.txt').exists()


def test_a_bad_member_in_a_later_archive_stops_everything_before_any_archive_is_unpacked(
    tmp_path: Path,
) -> None:
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'Takeout/a/1.jpg': b'1'})
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-002.zip', {'../escape.txt': b'x'})
    problems = takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out')
    assert problems
    assert 'leave the folder' in problems[0]
    assert not (tmp_path / 'out').exists()  # the first archive was not unpacked either


def test_an_export_bigger_than_the_cap_is_refused_before_unpacking(tmp_path: Path) -> None:
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'a': b'x' * 600})
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-002.zip', {'b': b'x' * 600})
    problems = takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out', max_bytes=1000)
    assert problems
    assert '1,200 bytes' in problems[0]
    assert not (tmp_path / 'out').exists()
    assert takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out', max_bytes=1200) == []


def test_an_export_bigger_than_the_free_disk_is_refused_before_unpacking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'a': b'x' * 600})
    usage = collections.namedtuple('usage', 'total used free')
    monkeypatch.setattr(takeout.shutil, 'disk_usage', lambda _p: usage(10_000, 9_700, 300))
    problems = takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out')
    assert problems
    assert 'free' in problems[0]
    assert not (tmp_path / 'out').exists()


def test_an_archive_that_is_not_a_zip_is_named_and_nothing_is_unpacked(tmp_path: Path) -> None:
    _zip(tmp_path / 'z', 'takeout-20241128T101010Z-001.zip', {'a': b'1'})
    (tmp_path / 'z' / 'takeout-20241128T101010Z-002.zip').write_bytes(b'not a zip')
    problems = takeout.unpack_archives(tmp_path / 'z', tmp_path / 'out')
    assert 'takeout-20241128T101010Z-002.zip' in problems[0]
    assert not (tmp_path / 'out').exists()


# ------------------------------------------------------------------ a whole run over the EK9 set


class Product:
    """The two routes the script calls, recorded: ingest answers a content id and ``duplicate`` for equal bytes."""

    def __init__(self) -> None:
        self.ids: dict[str, str] = {}
        self.batches: list[list[dict[str, Any]]] = []
        self.ingested = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith('/ingest/image'):
            digest = hashlib.sha256(Path(body['path']).read_bytes()).hexdigest()[:32]
            status = 'duplicate' if digest in self.ids else 'success'
            self.ids.setdefault(digest, digest)
            self.ingested += 1
            return httpx.Response(200, json={'status': status, 'image_id': digest})
        assert request.url.path.endswith('/library/imports/takeout/batch')
        assert len(body['items']) <= 500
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


@pytest.fixture(scope='module')
def ek9(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    work = tmp_path_factory.mktemp('ek9')
    photos = jpegs(work / 'pool', imp.IMPORT_PHOTOS)
    manifest = imp.make_takeout(sets.WorkTree(work / 'w'), photos, SRC, seed=7)
    return work / 'w' / 'takeout', manifest['truth']['items']


def test_the_set_comes_in_with_the_times_albums_favourites_descriptions_and_places_of_its_truth(
    ek9: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    folder, truth = ek9
    product = Product()
    report = tmp_path / 'report.json'
    code = takeout.run(
        ['--project', 'holiday', '--folder', str(folder), '--report', str(report)],
        api_factory=product.factory,
    )
    assert code == 0
    sent = [item for batch in product.batches for item in batch]
    albums = [i for i in sent if i.get('subject_kind') == 'album']
    photos = [i for i in sent if 'image_id' in i]
    assert sent[: len(albums)] == albums  # albums go first
    assert len(photos) == len(truth) == 600
    by_name = {i['source_ref'].split('/')[-1]: i for i in photos}
    right = 0
    for name, t in truth.items():
        item = by_name[name]
        same = (
            item.get('taken_utc') == t['taken_local'] + 'Z'
            and sorted(a.removeprefix('album:') for a in item.get('albums', [])) == t['albums']
            and item.get('favourite', False) == t['favourite']
            and item.get('description') == t['description']
            and item.get('latitude') == t['latitude']
            and item.get('longitude') == t['longitude']
        )
        right += same
    assert right / len(truth) >= 0.99
    assert all(len(b) <= 500 for b in product.batches)
    counts = json.loads(report.read_text())['counts']
    assert counts['photos (distinct content)'] == 600
    assert counts['photo files'] > 600  # the copies in album folders
    assert not counts.get('ingest failed')


def test_a_second_run_sends_the_same_details_so_the_product_can_find_nothing_to_change(
    ek9: tuple[Path, dict[str, Any]],
) -> None:
    folder, _truth = ek9
    first, second = Product(), Product()
    args = ['--project', 'holiday', '--folder', str(folder)]
    assert takeout.run(args, api_factory=first.factory) == 0
    assert takeout.run(args, api_factory=second.factory) == 0
    assert first.batches == second.batches


def test_an_unpaired_photo_is_still_ingested_and_listed(tmp_path: Path) -> None:
    root = tmp_path / 'Takeout' / 'Google Photos'
    (root / 'Photos from 2019').mkdir(parents=True)
    jpegs(root / 'Photos from 2019', 2)
    (root / 'Photos from 2019' / 'p0000.jpg.supplemental-metadata.json').write_text(
        json.dumps(_body(favorited=True))
    )
    product = Product()
    report = tmp_path / 'r.json'
    code = takeout.run(
        ['--project', 'p', '--folder', str(tmp_path / 'Takeout'), '--report', str(report)],
        api_factory=product.factory,
    )
    assert code == 0
    items = {i['source_ref']: i for b in product.batches for i in b}
    assert items['Photos from 2019/p0000.jpg']['favourite'] is True
    assert set(items['Photos from 2019/p0001.jpg']) == {
        'source_ref',
        'image_id',
    }  # no claim without a sidecar
    lists = json.loads(report.read_text())['lists']
    assert lists['no metadata file'] == ['Photos from 2019/p0001.jpg: none']


def test_a_trashed_photo_and_the_trash_folder_are_not_imported(tmp_path: Path) -> None:
    root = tmp_path / 'Takeout' / 'Google Photos'
    (root / 'Photos from 2019').mkdir(parents=True)
    (root / 'Trash').mkdir()
    jpegs(root / 'Photos from 2019', 1)
    jpegs(root / 'Trash', 1, prefix='t')
    (root / 'Photos from 2019' / 'p0000.jpg.json').write_text(json.dumps(_body(trashed=True)))
    product = Product()
    assert (
        takeout.run(
            ['--project', 'p', '--folder', str(tmp_path / 'Takeout')], api_factory=product.factory
        )
        == 0
    )
    assert not [i for b in product.batches for i in b if 'image_id' in i]
    assert product.ingested == 1  # the photo is ingested, the trash folder is never read


def test_a_dry_run_ingests_and_sends_nothing(ek9: tuple[Path, dict[str, Any]]) -> None:
    folder, _truth = ek9
    product = Product()
    assert (
        takeout.run(
            ['--project', 'p', '--folder', str(folder), '--dry-run'], api_factory=product.factory
        )
        == 0
    )
    assert (product.ingested, product.batches) == (0, [])


def test_a_batch_call_that_fails_stops_the_run_with_exit_1(tmp_path: Path) -> None:
    root = tmp_path / 'Takeout' / 'Google Photos' / 'Photos from 2019'
    root.mkdir(parents=True)
    jpegs(root, 1)

    def factory(base: str, project: str, timeout: float) -> HttpApi:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith('/ingest/image'):
                return httpx.Response(200, json={'status': 'success', 'image_id': 'a' * 32})
            return httpx.Response(500)

        return HttpApi(base, project, timeout, transport=httpx.MockTransport(handler))

    assert (
        takeout.run(['--project', 'p', '--folder', str(tmp_path / 'Takeout')], api_factory=factory)
        == takeout.EXIT_FAILED
    )


def test_the_utc_time_survives_the_round_trip_through_the_wire_model() -> None:
    from src.schemas.curation.library_tidy import ImportItem

    item = ImportItem.model_validate(
        {'source_ref': 'x', 'image_id': 'a' * 32, **takeout.item_fields(_body())}
    )
    assert dt.datetime.fromisoformat(item.taken_utc or '') == dt.datetime(
        2023, 8, 6, 18, 15, 30, tzinfo=dt.UTC
    )
