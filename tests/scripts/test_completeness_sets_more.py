"""The faces, text, formats, motion, takeout and immich sets of chapter 9 and the Immich seeding (lane EK9)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _eval_sets_import as imp,
    _eval_sets_media as media,
    _eval_sets_people_text as pt,
    immich_seed_library as seed,
)
from tests.scripts.test_completeness_eval import SRC, jpegs, tree_files


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

# ------------------------------------------------------------------ the missed-faces selector


def test_the_selector_keeps_exactly_the_faces_no_detection_overlaps_at_0_3() -> None:
    box = [0.0, 0.0, 0.5, 0.5]  # area 0.25
    candidates = [{'file': n, 'box': box} for n in 'abcd']
    detections = {
        'a': [[0.0, 0.0, 0.5, 0.5]],  # identical: IoU 1.0, a hit
        'b': [[0.25, 0.0, 0.75, 0.5]],  # overlap 0.125, union 0.375: IoU 0.333, a hit
        'c': [[0.30, 0.0, 0.80, 0.5]],  # overlap 0.1, union 0.4: IoU 0.25, missed
        'd': [],  # no detection at all: missed
    }
    assert [c['file'] for c in pt.select_missed_faces(candidates, detections)] == ['c', 'd']
    assert [c['file'] for c in pt.select_missed_faces(candidates, detections, want=1)] == ['c']


def test_the_selector_refuses_a_candidate_that_was_never_run() -> None:
    with pytest.raises(SystemExit):
        pt.select_missed_faces([{'file': 'a', 'box': [0, 0, 1, 1]}], {})


def test_the_region_value_holds_the_centre_and_the_size_of_the_box() -> None:
    value = pt.region_value(1000, 500, [0.2, 0.1, 0.4, 0.5], 'Ana')
    assert 'W=1000,H=500' in value
    assert 'X=0.30000,Y=0.30000,W=0.20000,H=0.40000' in value  # centre (0.3, 0.3), size 0.2 by 0.4
    assert 'Name=Ana,Type=Face' in value


class Recorder:
    def __init__(self) -> None:
        self.tags: list[tuple[str, Mapping[str, Any]]] = []

    def get_tag(self, path: Path, tag: str) -> str | None:
        return None

    def set_tags(self, path: Path, tags: Mapping[str, Any]) -> None:
        self.tags.append((path.name, dict(tags)))

    def write_xmp(self, path: Path, packet: bytes) -> None:
        data = path.read_bytes()  # stands in for ExifTool, which writes the packet in the header
        path.write_bytes(data[:2] + b'\xff\xe1' + packet + data[2:])


def test_make_regions_writes_one_region_per_photo_and_lists_the_names(tmp_path: Path) -> None:
    photos = jpegs(tmp_path / 'pool', 3)
    rows = [
        {'path': p, 'name': f'Person {i}', 'box': [0.1, 0.1, 0.3, 0.4], 'width': 24, 'height': 24}
        for i, p in enumerate(photos)
    ]
    rec = Recorder()
    m = pt.make_regions(sets.WorkTree(tmp_path / 'w'), rows, {p.name: SRC for p in photos}, rec)
    assert m['truth']['names'] == {p.name: f'Person {i}' for i, p in enumerate(photos)}
    assert len(rec.tags) == 3
    assert all('Name=Person' in t['XMP-mwg-rs:RegionInfo'] for _n, t in rec.tags)


# ------------------------------------------------------------------ TextOCR


def test_the_text_pick_takes_photos_with_three_legible_words_and_normalises_boxes() -> None:
    ann = {
        'imgs': {'a': {'width': 200, 'height': 100}, 'b': {'width': 100, 'height': 100}},
        'anns': {
            '1': {'image_id': 'a', 'bbox': [20, 10, 40, 20], 'utf8_string': 'OPEN'},
            '2': {'image_id': 'a', 'bbox': [0, 0, 10, 10], 'utf8_string': '.'},  # illegible
            '3': {'image_id': 'a', 'bbox': [60, 50, 20, 10], 'utf8_string': 'Exit'},
            '4': {'image_id': 'a', 'bbox': [0, 0, 10, 10], 'utf8_string': 'to'},  # shorter than 3
            '5': {'image_id': 'a', 'bbox': [100, 0, 100, 50], 'utf8_string': 'Cafe'},
            '6': {'image_id': 'b', 'bbox': [0, 0, 10, 10], 'utf8_string': 'STOP'},  # only 1 word
        },
    }
    picked = pt.pick_text_photos(ann, count=5)
    assert list(picked) == ['a']
    assert [w['text'] for w in picked['a']] == ['OPEN', 'Exit', 'Cafe']
    # OPEN: x 20..60 of 200, y 10..30 of 100
    assert picked['a'][0]['box'] == [0.1, 0.1, 0.3, 0.3]


def test_make_text_lists_each_photo_with_its_own_licence(tmp_path: Path) -> None:
    pool = jpegs(tmp_path / 'img', 2)
    images = {'a': pool[0], 'b': pool[1]}
    sources = {
        'a': sets.Source('oi-cc-by-2', 'https://example.org', 'CC BY 2.0'),
        'b': sets.Source('oi-cc-by-sa-2', 'https://example.org', 'CC BY-SA 2.0'),
    }
    words = {
        'a': [{'text': 'OPEN', 'box': [0, 0, 1, 1]}],
        'b': [{'text': 'STOP', 'box': [0, 0, 1, 1]}],
    }
    m = pt.make_text(sets.WorkTree(tmp_path / 'w'), words, images, sources)
    by = {f['path']: f['source'] for f in m['files']}
    assert by['photos/a.jpg'] == 'oi-cc-by-2'
    assert by['photos/b.jpg'] == 'oi-cc-by-sa-2'
    assert by['order.json'] == 'kit-generated'


# ------------------------------------------------------------------ takeout and immich


def test_the_takeout_set_has_the_layout_and_the_fields_of_the_note(tmp_path: Path) -> None:
    photos = jpegs(tmp_path / 'pool', imp.IMPORT_PHOTOS)
    m = imp.make_takeout(sets.WorkTree(tmp_path / 'w'), photos, SRC, seed=3)
    truth = m['truth']['items']
    assert len(truth) == 600
    base = tmp_path / 'w' / 'takeout' / 'Takeout' / 'Google Photos'
    name, t = next(
        (n, t)
        for n, t in sorted(truth.items())
        if t['favourite'] and t['description'] and t['latitude']
    )
    year = base / f'Photos from {t["taken_local"][:4]}'
    old = name in m['truth']['old_form_sidecars']
    meta = json.loads(
        (year / (f'{name}.json' if old else f'{name}.supplemental-metadata.json')).read_text()
    )
    assert meta['title'] == name
    assert meta['description'] == t['description']
    assert meta['favorited'] is True
    assert int(meta['photoTakenTime']['timestamp']) == int(
        __import__('datetime').datetime.fromisoformat(t['taken_local'] + '+00:00').timestamp()
    )
    assert meta['geoDataExif']['latitude'] == t['latitude']
    plain = next(n for n, t in sorted(truth.items()) if not t['favourite'])
    assert 'favorited' not in json.loads(
        next(
            (year.parent / f'Photos from {truth[plain]["taken_local"][:4]}').glob(f'{plain}*.json')
        ).read_text()
    )  # absent when not true
    for album in truth[name]['albums']:
        assert (base / album / name).read_bytes() == (year / name).read_bytes()
        assert json.loads((base / album / 'metadata.json').read_text()) == {'title': album}
    assert all(f['source'] in ('pool', 'kit-generated') for f in m['files'])
    assert {f['source'] for f in m['files'] if f['path'].endswith('.json')} == {'kit-generated'}


def test_the_immich_set_has_the_same_truth_as_the_takeout_set(tmp_path: Path) -> None:
    photos = jpegs(tmp_path / 'pool', imp.IMPORT_PHOTOS)
    a = imp.make_takeout(sets.WorkTree(tmp_path / 'a'), photos, SRC, seed=5)
    b = imp.make_immich(sets.WorkTree(tmp_path / 'b'), photos, SRC, seed=5)
    assert a['truth']['items'] == b['truth']['items']
    assert tree_files(tmp_path / 'b' / 'immich' / 'photos').keys() == {p.name for p in photos}


# ------------------------------------------------------------------ the Immich seeding


def test_the_seed_script_sends_each_field_once_and_never_the_key_in_a_url(tmp_path: Path) -> None:
    photos = jpegs(tmp_path / 'pool', imp.IMPORT_PHOTOS)
    imp.make_immich(sets.WorkTree(tmp_path / 'w'), photos, SRC, seed=1)
    key_file = tmp_path / 'key'
    key_file.write_text('SECRET-KEY\n')
    seen: list[tuple[str, str, bytes]] = []
    headers: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        headers.add(request.headers['x-api-key'])
        if request.method == 'POST' and request.url.path == '/api/assets':
            return httpx.Response(201, json={'id': f'a{len(seen)}', 'status': 'created'})
        return httpx.Response(200, json={})

    assert (
        seed.main(
            [
                '--base-url',
                'http://immich.test/api',
                '--key-file',
                str(key_file),
                '--work',
                str(tmp_path / 'w'),
            ],
            transport=httpx.MockTransport(handler),
        )
        == 0
    )
    truth = json.loads((tmp_path / 'w' / 'immich' / 'manifest.json').read_text())['truth']['items']
    uploads = [s for s in seen if s[0] == 'POST' and s[1] == '/api/assets']
    updates = [s for s in seen if s[0] == 'PUT']
    albums = [s for s in seen if s[1] == '/api/albums']
    assert len(uploads) == len(updates) == 600
    assert len(albums) == len({a for t in truth.values() for a in t['albums']})
    assert headers == {'SECRET-KEY'}
    assert not any('SECRET' in p for _m, p, _c in seen)
    favourites = sum(json.loads(c)['isFavorite'] for _m, _p, c in updates)
    assert favourites == sum(t['favourite'] for t in truth.values())
    placed = sum('latitude' in json.loads(c) for _m, _p, c in updates)
    assert placed == sum(t['latitude'] is not None for t in truth.values())


# ------------------------------------------------------------------ motion photos and formats


def tiny_clip(tmp_path: Path) -> Path:
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'\x00\x00\x00\x18ftypmp42' + bytes(range(256)) * 20)
    return clip


def claim(data: bytes, which: int) -> str:
    """The ``Item:Length`` of the ``which``-th item of the XMP packet found in the file's bytes."""
    return re.findall(rb'Item:Length="([^"]*)"', data)[which].decode()


def test_the_good_motion_photos_end_with_the_clip_their_xmp_names(tmp_path: Path) -> None:
    clip = tiny_clip(tmp_path)
    m = media.make_motion(
        sets.WorkTree(tmp_path / 'w'),
        jpegs(tmp_path / 'pool', 21, size=200),
        clip,
        [SRC],
        Recorder(),
    )
    data = clip.read_bytes()
    assert len(m['truth']['good']) == 8
    for g in m['truth']['good']:
        body = (tmp_path / 'w' / 'motion' / 'photos' / g['file']).read_bytes()
        assert g['file'].endswith('MP.jpg')
        assert claim(body, 0) == '0'  # the primary item
        assert claim(body, 1) == str(len(data)) == str(g['video_length'])
        assert body[-len(data) :] == data
        assert body.count(b'Camera:MotionPhoto="1"') == 1


def test_a_motion_photo_whose_still_ends_with_a_stray_byte_has_the_clip_right_after_the_image_end(
    tmp_path: Path,
) -> None:
    still = tmp_path / 'still.jpg'
    still.write_bytes(b'\xff\xd8' + b'scan' * 10 + b'\xff\xd9\n')  # a Commons still: FF D9 0A
    clip = tiny_clip(tmp_path)
    out = media.write_motion_photo(
        sets.WorkTree(tmp_path / 'w'), Recorder(), still, clip.read_bytes(), 'x.jpg', None
    )
    body = out.read_bytes()
    clip_bytes = clip.read_bytes()
    assert body[-len(clip_bytes) :] == clip_bytes
    assert body[: -len(clip_bytes)][-2:] == b'\xff\xd9'


def declared_padding(body: bytes) -> int:
    """The primary item's ``Item:Padding`` (the first one in the XMP packet)."""
    return int(re.findall(rb'Item:Padding="([^"]*)"', body)[0])


def real_gap(body: bytes, clip_len: int) -> int:
    """The bytes between the image's last end-of-image marker and the start of the appended clip."""
    image = body[:-clip_len]
    return len(image) - (image.rfind(b'\xff\xd9') + 2)


def test_every_good_motion_photo_declares_the_padding_it_really_has(tmp_path: Path) -> None:
    """The Motion Photo format 1.0 (Item:Padding: bytes between the end of the primary image and the next
    item; items are tightly packed otherwise) and the server's ``image_end`` check both read the gap."""
    clip = tiny_clip(tmp_path)
    data = clip.read_bytes()
    pool = jpegs(tmp_path / 'pool', 21, size=200)
    for stray in pool[::2]:  # half of the stills end FF D9 0A, as a Commons still can
        stray.write_bytes(stray.read_bytes() + b'\n')
    tree = sets.WorkTree(tmp_path / 'w')
    m = media.make_motion(tree, pool, clip, [SRC], Recorder())
    files = [tree.under('motion', 'photos', g['file']) for g in m['truth']['good']]
    files.append(media.write_motion_photo(tree, Recorder(), pool[1], data, 'good08MP.jpg', None))
    files.append(media.write_motion_photo(tree, Recorder(), pool[0], data, 'good09MP.jpg', None))
    assert len(files) == 10
    for path in files:
        body = path.read_bytes()
        assert declared_padding(body) == real_gap(body, len(data)), path.name


def test_the_crafted_motion_photos_have_the_bad_claims_they_name(tmp_path: Path) -> None:
    clip = tiny_clip(tmp_path)
    m = media.make_motion(
        sets.WorkTree(tmp_path / 'w'),
        jpegs(tmp_path / 'pool', 21, size=200),
        clip,
        [SRC],
        Recorder(),
    )
    n = len(clip.read_bytes())
    bad = {b['case']: b for b in m['truth']['bad']}
    assert len(bad) == 12
    body = {
        k: (tmp_path / 'w' / 'motion' / 'photos' / b['file']).read_bytes() for k, b in bad.items()
    }
    size = {k: len(v) for k, v in body.items()}
    assert int(claim(body['length_past_the_file'], 1)) > size['length_past_the_file']
    assert int(claim(body['length_is_the_file_size'], 1)) == size['length_is_the_file_size']
    assert (
        int(claim(body['length_is_the_file_size_plus_one'], 1))
        == size['length_is_the_file_size_plus_one'] + 1
    )
    assert claim(body['length_minus_one'], 1) == '-1'
    assert claim(body['length_int64_max'], 1) == '9223372036854775807'
    assert claim(body['length_wraps_32_bits'], 1) == '4294967297'
    assert claim(body['length_zero'], 1) == '0'
    assert claim(body['length_not_a_number'], 1) == 'abc'
    jpeg_part = size['start_ten_bytes_before_the_jpeg_end'] - n
    assert (
        size['start_ten_bytes_before_the_jpeg_end']
        - int(claim(body['start_ten_bytes_before_the_jpeg_end'], 1))
        == jpeg_part - 10
    )
    assert (
        size['start_inside_the_jpeg_data'] - int(claim(body['start_inside_the_jpeg_data'], 1))
        == size['start_inside_the_jpeg_data'] - n - 50_000
    )
    assert claim(body['padding_past_the_end'], 0) == '0'
    assert b'Item:Padding="1000000000"' in body['padding_past_the_end']


def test_the_format_samples_open_as_the_format_they_are_named_for(tmp_path: Path) -> None:
    from PIL import Image

    exts = ['jpg', 'png', 'gif', 'bmp', 'webp', 'tiff', 'avif', 'jp2', 'mpo', 'insp']
    pool = jpegs(tmp_path / 'pool', len(exts), size=64)
    m = media.make_formats(
        sets.WorkTree(tmp_path / 'w'), dict(zip(exts, pool, strict=True)), {}, SRC
    )
    expected = {'jpg': 'JPEG', 'png': 'PNG', 'gif': 'GIF', 'bmp': 'BMP', 'webp': 'WEBP', 'tiff': 'TIFF',
                'avif': 'AVIF', 'jp2': 'JPEG2000', 'mpo': 'MPO', 'insp': 'JPEG'}  # fmt: skip
    for ext, fmt in expected.items():
        with Image.open(tmp_path / 'w' / 'formats' / 'samples' / f'sample.{ext}') as img:
            assert img.format == fmt, ext
    assert (
        (tmp_path / 'w' / 'formats' / 'samples' / 'sample.insp')
        .read_bytes()
        .endswith(media.INSP_TRAILER)
    )
    assert set(m['truth']['made_by']) == set(exts)


def test_live_detections_post_the_image_field_with_the_key_and_read_the_boxes(
    tmp_path: Path,
) -> None:
    photo = tmp_path / 'a.jpg'
    photo.write_bytes(b'\xff\xd8jpeg')
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        field = re.search(rb'name="(\w+)"; filename=', request.content)
        if request.headers.get('authorization') != 'Bearer K' or not field:
            return httpx.Response(401)
        if field.group(1) != b'image':  # the route's form field (contracts/openapi/core.json)
            return httpx.Response(422)
        return httpx.Response(200, json={'faces': [{'box': [0.1, 0.1, 0.2, 0.2]}]})

    found = pt.live_detections(
        'http://api.test',
        [{'file': 'a.jpg', 'path': str(photo)}],
        {'Authorization': 'Bearer K'},
        transport=httpx.MockTransport(handler),
    )
    assert found == {'a.jpg': [[0.1, 0.1, 0.2, 0.2]]}
    assert [r.url.path for r in seen] == ['/faces/detect']
