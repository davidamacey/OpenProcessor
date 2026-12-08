"""The public-data fetchers of chapter 9 (lane EK9b): recorded replies only, no network.

Every expected value is counted by hand from the recorded fixtures below.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_fetch_ch9 as fetch,
    _eval_sets_ch9 as sets,
    _eval_sets_media as media,
)
from tests.scripts.test_completeness_eval import jpegs


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

CLASSES = 'ID,Name\n/m/0dzct,Human face\n/m/01g317,Person\n'
BOX_HEAD = 'ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n'
IMG_HEAD = 'ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n'
BY2 = 'https://creativecommons.org/licenses/by/2.0/'
NC2 = 'https://creativecommons.org/licenses/by-nc/2.0/'


def box_row(
    image: str,
    label: str = '/m/0dzct',
    box: tuple[float, ...] = (0.1, 0.2, 0.1, 0.2),
    flags: str = '0,0,0,0,0',
) -> str:
    return f'{image},xclick,{label},1,{box[0]},{box[1]},{box[2]},{box[3]},{flags}\n'


def image_row(image: str, licence: str = BY2) -> str:
    return f'{image},validation,https://farm/{image}.jpg,https://flickr.com/{image},{licence},p,Ann,t,1,m,t,0\n'


def serve(
    routes: Mapping[str, Callable[[httpx.Request], httpx.Response] | bytes | dict[str, Any]],
) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        for prefix, answer in routes.items():
            if str(request.url).startswith(prefix):
                if callable(answer):
                    return answer(request)
                if isinstance(answer, dict):
                    return httpx.Response(200, json=answer)
                return httpx.Response(200, content=answer)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler), headers=fetch.HEADERS), seen


def fetcher(tmp_path: Path, client: httpx.Client, budget: int = 10**6) -> fetch.Fetcher:
    return fetch.Fetcher(sets.WorkTree(tmp_path / 'dl'), client, budget=budget, delay=0.0)


# ------------------------------------------------------------------ the fetcher itself


def test_a_download_is_hashed_and_sent_with_a_generic_agent(tmp_path: Path) -> None:
    client, seen = serve({'https://x.org/a.bin': b'abc'})
    got = fetcher(tmp_path, client).download('https://x.org/a.bin', 'set', 'a.bin')
    assert got.sha256 == hashlib.sha256(b'abc').hexdigest()
    assert got.size == 3
    assert got.path.read_bytes() == b'abc'
    agent = seen[0].headers['user-agent']
    assert agent.startswith('dataset-fetcher/')
    assert '@' not in agent


def test_a_download_past_the_byte_budget_is_refused_and_leaves_no_file(tmp_path: Path) -> None:
    client, _ = serve({'https://x.org/': b'0123456789'})
    fet = fetcher(tmp_path, client, budget=15)
    fet.download('https://x.org/a', 'a')
    with pytest.raises(fetch.BudgetError):
        fet.download('https://x.org/b', 'b')  # 10 + 10 > 15
    assert not (tmp_path / 'dl' / 'b').exists()
    assert fet.spent == 10


def test_a_target_outside_the_fetch_folder_is_refused(tmp_path: Path) -> None:
    client, _ = serve({'https://x.org/': b'x'})
    with pytest.raises(sets.PathEscapeError):
        fetcher(tmp_path, client).download('https://x.org/a', '..', 'out.bin')


def test_a_rate_limited_reply_is_retried_after_the_wait_it_names(tmp_path: Path) -> None:
    calls: list[int] = []
    waits: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={'Retry-After': '7'})
        return httpx.Response(200, content=b'ok')

    client, _ = serve({'https://x.org/': answer})
    fet = fetch.Fetcher(sets.WorkTree(tmp_path / 'dl'), client, delay=0.0, sleep=waits.append)
    assert fet.download('https://x.org/a', 'a').path.read_bytes() == b'ok'
    assert 7.0 in waits
    assert len(calls) == 2


def test_a_redirect_is_followed_a_bounded_number_of_times(tmp_path: Path) -> None:
    def hop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={'Location': 'https://cdn.x.org/real.bin'})

    client, seen = serve({'https://x.org/': hop, 'https://cdn.x.org/': b'payload'})
    assert (
        fetcher(tmp_path, client).download('https://x.org/a', 'a').path.read_bytes() == b'payload'
    )
    assert [str(r.url) for r in seen] == ['https://x.org/a', 'https://cdn.x.org/real.bin']

    def loop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={'Location': 'https://x.org/again'})

    looping, hits = serve({'https://x.org/': loop})
    with pytest.raises(fetch.RedirectError):
        fetcher(tmp_path, looping).download('https://x.org/a', 'b')
    assert len(hits) == fetch.MAX_REDIRECTS + 1


# ------------------------------------------------------------------ Open Images faces


def test_the_face_class_id_is_read_by_name() -> None:
    assert fetch.class_id(CLASSES, 'Human face') == '/m/0dzct'
    with pytest.raises(LookupError):
        fetch.class_id(CLASSES, 'Unicorn')


def test_only_single_plain_small_cc_by_2_faces_become_candidates() -> None:
    boxes = BOX_HEAD + ''.join(
        [
            box_row('good1', box=(0.40, 0.45, 0.40, 0.46)),  # area 0.05 * 0.06 = 0.003, in range
            box_row('two', box=(0.1, 0.2, 0.1, 0.2)),
            box_row('two', box=(0.5, 0.6, 0.5, 0.6)),  # a second face: the photo is out
            box_row('group', box=(0.1, 0.2, 0.1, 0.2), flags='0,0,1,0,0'),  # IsGroupOf
            box_row('drawn', box=(0.1, 0.2, 0.1, 0.2), flags='0,0,0,1,0'),  # IsDepiction
            box_row('person', label='/m/01g317'),  # not a face
            box_row('huge', box=(0.0, 1.0, 0.0, 1.0)),  # area 1.0, too large to be a hard face
            box_row('tiny', box=(0.1, 0.1005, 0.1, 0.1005)),  # area 0.0000025, too small to see
            box_row('nc', box=(0.40, 0.45, 0.40, 0.46)),  # licence not CC BY 2.0
            box_row('noimage', box=(0.40, 0.45, 0.40, 0.46)),  # not in the images file
        ]
    )
    images = IMG_HEAD + ''.join(
        [image_row(i) for i in ('good1', 'two', 'group', 'drawn', 'huge', 'tiny')]
        + [image_row('nc', NC2)]
    )
    got = fetch.face_candidates(boxes, images, '/m/0dzct', want=10, seed=1)
    assert [c['image_id'] for c in got] == ['good1']
    assert got[0]['box'] == [0.4, 0.4, 0.45, 0.46]  # x1 y1 x2 y2 from XMin YMin XMax YMax
    assert got[0]['file'] == 'good1.jpg'
    assert got[0]['source']['licence'].startswith('CC BY 2.0')
    assert got[0]['source']['url'] == 'https://flickr.com/good1'


def test_the_candidate_pick_is_seeded_and_capped() -> None:
    names = [f'i{n:02d}' for n in range(20)]
    boxes = BOX_HEAD + ''.join(box_row(n, box=(0.4, 0.45, 0.4, 0.46)) for n in names)
    images = IMG_HEAD + ''.join(image_row(n) for n in names)
    a = fetch.face_candidates(boxes, images, '/m/0dzct', want=5, seed=3)
    b = fetch.face_candidates(boxes, images, '/m/0dzct', want=5, seed=3)
    c = fetch.face_candidates(boxes, images, '/m/0dzct', want=5, seed=4)
    assert a == b
    assert len(a) == 5
    assert [x['image_id'] for x in a] != [x['image_id'] for x in c]


def test_fetch_faces_downloads_each_candidate_and_records_the_sha(tmp_path: Path) -> None:
    boxes = BOX_HEAD + box_row('good1', box=(0.4, 0.45, 0.4, 0.46))
    images = IMG_HEAD + image_row('good1')
    client, seen = serve(
        {
            fetch.OI_CLASSES_URL: CLASSES.encode(),
            fetch.OI_BOXES_URL: boxes.encode(),
            fetch.OI_IMAGES_URL: images.encode(),
            'https://open-images-dataset.s3.amazonaws.com/validation/good1.jpg': b'JPEGDATA',
        }
    )
    spec = fetch.fetch_faces(fetcher(tmp_path, client), want=5, seed=1)
    row = spec['candidates'][0]
    assert row['file'] == 'good1.jpg'
    assert (tmp_path / 'dl' / 'faces' / 'good1.jpg').read_bytes() == b'JPEGDATA'
    assert row['path'] == str(tmp_path / 'dl' / 'faces' / 'good1.jpg')
    assert row['sha256'] == hashlib.sha256(b'JPEGDATA').hexdigest()
    assert all(r.headers['user-agent'].startswith('dataset-fetcher/') for r in seen)


# ------------------------------------------------------------------ TextOCR photos


def test_the_text_photos_are_those_with_a_cc_by_2_licence_and_enough_words(tmp_path: Path) -> None:
    ann = {
        'imgs': {k: {'id': k, 'width': 100, 'height': 100} for k in ('a1', 'b2', 'c3')},
        'anns': {
            f'{k}{n}': {'image_id': k, 'bbox': [0, 0, 10, 10], 'utf8_string': 'WORD'}
            for k in ('a1', 'b2', 'c3')
            for n in range(3)
        },
    }
    csv_path = tmp_path / 'oi.csv'
    csv_path.write_text(IMG_HEAD + image_row('a1') + image_row('b2', NC2))  # c3 is not listed
    ann_path = tmp_path / 'ann.json'
    ann_path.write_text(json.dumps(ann))
    client, _ = serve({'https://open-images-dataset.s3.amazonaws.com/train/a1.jpg': b'IMG'})
    spec = fetch.fetch_text(fetcher(tmp_path, client), ann_path, csv_path, seed=1, count=100)
    assert sorted(spec['images']) == ['a1']
    image = spec['images']['a1']
    assert image['source']['licence'].startswith('CC BY 2.0')
    assert image['sha256'] == hashlib.sha256(b'IMG').hexdigest()
    assert spec['annotations'] == str(ann_path)


# ------------------------------------------------------------------ Wikimedia Commons


def commons_reply(*files: tuple[str, int, int, int, str, str]) -> dict[str, Any]:
    pages = {
        str(n): {
            'title': f'File:{title}',
            'imageinfo': [
                {
                    'size': size,
                    'width': w,
                    'height': h,
                    'mime': mime,
                    'url': f'https://upload.wikimedia.org/{title}',
                    'descriptionurl': f'https://commons.wikimedia.org/wiki/File:{title}',
                    'extmetadata': {
                        'LicenseShortName': {'value': licence},
                        'Artist': {'value': '<a>Ann</a>'},
                    },
                }
            ],
        }
        for n, (title, size, w, h, mime, licence) in enumerate(files)
    }
    return {'query': {'pages': pages}}


def test_commons_files_keep_only_open_licences_the_right_shape_and_size() -> None:
    reply = commons_reply(
        ('ok.jpg', 5000, 2000, 1000, 'image/jpeg', 'CC BY-SA 4.0'),
        ('pd.jpg', 5000, 2000, 1000, 'image/jpeg', 'Public domain'),
        ('nc.jpg', 5000, 2000, 1000, 'image/jpeg', 'CC BY-NC 4.0'),
        ('nd.jpg', 5000, 2000, 1000, 'image/jpeg', 'CC BY-ND 2.0'),
        ('nolicence.jpg', 5000, 2000, 1000, 'image/jpeg', ''),
        ('big.jpg', 99_000_000, 2000, 1000, 'image/jpeg', 'CC0'),
        ('flat.jpg', 5000, 1500, 1000, 'image/jpeg', 'CC0'),
        ('png.png', 5000, 2000, 1000, 'image/png', 'CC0'),
    )
    got = fetch.commons_files(reply, mimes=('image/jpeg',), max_bytes=10_000_000, ratio=2.0)
    assert sorted(f.title for f in got) == ['File:ok.jpg', 'File:pd.jpg']
    assert {f.licence for f in got} == {'CC BY-SA 4.0', 'Public domain'}
    assert all(f.page.startswith('https://commons.wikimedia.org/wiki/File:') for f in got)


def test_fetch_panoramas_takes_the_listed_files_in_title_order(tmp_path: Path) -> None:
    reply = commons_reply(
        ('b.jpg', 8, 2000, 1000, 'image/jpeg', 'CC0'),
        ('a.jpg', 8, 2000, 1000, 'image/jpeg', 'CC BY 4.0'),
        ('c.jpg', 8, 2000, 1000, 'image/jpeg', 'CC0'),
    )
    client, seen = serve({fetch.COMMONS_API: reply, 'https://upload.wikimedia.org/': b'12345678'})
    spec = fetch.fetch_panoramas(fetcher(tmp_path, client), count=2)
    assert [Path(f['path']).name for f in spec['files']] == ['a.jpg', 'b.jpg']
    assert spec['files'][0]['source']['licence'] == 'CC BY 4.0'
    assert spec['files'][0]['sha256'] == hashlib.sha256(b'12345678').hexdigest()
    query = str(seen[0].url)
    assert 'Category%3A360' in query or 'Category:360' in query


def test_a_commons_file_already_complete_in_the_work_folder_is_not_fetched_again(
    tmp_path: Path,
) -> None:
    # a rate limit that ends one run part way must not cost the files it did get: the rerun resumes
    reply = commons_reply(
        ('a.jpg', 8, 2000, 1000, 'image/jpeg', 'CC0'),
        ('b.jpg', 8, 2000, 1000, 'image/jpeg', 'CC0'),
    )
    client, _ = serve({fetch.COMMONS_API: reply, 'https://upload.wikimedia.org/': b'12345678'})
    first = fetch.fetch_panoramas(fetcher(tmp_path, client), count=2)
    again, seen_again = serve(
        {fetch.COMMONS_API: reply, 'https://upload.wikimedia.org/': b'12345678'}
    )
    second = fetch.fetch_panoramas(fetcher(tmp_path, again), count=2)
    assert [str(r.url) for r in seen_again if 'upload.wikimedia.org' in str(r.url)] == []
    assert second == first


def test_a_commons_file_cut_short_in_the_work_folder_is_fetched_again(tmp_path: Path) -> None:
    reply = commons_reply(('a.jpg', 8, 2000, 1000, 'image/jpeg', 'CC0'))
    client, _ = serve({fetch.COMMONS_API: reply, 'https://upload.wikimedia.org/': b'12345678'})
    fet = fetcher(tmp_path, client)
    (fet.tree.under('panorama', 'a.jpg')).parent.mkdir(parents=True)
    fet.tree.under('panorama', 'a.jpg').write_bytes(b'1234')
    spec = fetch.fetch_panoramas(fet, count=1)
    assert spec['files'][0]['bytes'] == 8
    assert Path(spec['files'][0]['path']).read_bytes() == b'12345678'


class TagStore:
    """An ``Exif`` double: ``get_tag`` answers from ``have``, ``set_tags`` records."""

    def __init__(self, have: set[str]) -> None:
        self.have = have
        self.written: list[tuple[str, dict[str, Any]]] = []

    def get_tag(self, path: Path, tag: str) -> str | None:
        return 'equirectangular' if path.name in self.have else None

    def set_tags(self, path: Path, tags: Mapping[str, Any]) -> None:
        self.written.append((path.name, dict(tags)))

    def write_xmp(self, path: Path, packet: bytes) -> None:
        raise AssertionError('not used')


def test_the_panorama_set_writes_the_projection_only_where_a_file_lacks_it(tmp_path: Path) -> None:
    files = jpegs(tmp_path / 'in', 2, prefix='pano')
    rows = [
        {
            'path': str(p),
            'source': {'name': f'c-{p.stem}', 'url': 'https://c/' + p.stem, 'licence': 'CC0'},
        }
        for p in files
    ]
    exif = TagStore({files[0].name})
    manifest = media.make_panoramas(sets.WorkTree(tmp_path / 'work'), rows, exif, seed=1)
    assert exif.written == [(files[1].name, {'XMP-GPano:ProjectionType': 'equirectangular'})]
    assert manifest['truth']['gpano'] == {files[0].name: 'present', files[1].name: 'written'}
    assert len(manifest['files']) == 2
    assert {s['licence'] for s in manifest['sources']} == {'CC0'}
    assert all(len(f['sha256']) == 64 for f in manifest['files'])


# ------------------------------------------------------------------ the format samples


def test_the_smallest_jxl_over_the_floor_is_taken_with_the_repo_licence(tmp_path: Path) -> None:
    tree = {
        'tree': [
            {'path': 'jxl/tiny.jxl', 'type': 'blob', 'size': 80},
            {'path': 'jxl/b/mid.jxl', 'type': 'blob', 'size': 6000},
            {'path': 'jxl/big.jxl', 'type': 'blob', 'size': 90000},
            {'path': 'jxl/x.png', 'type': 'blob', 'size': 7000},
        ]
    }
    client, seen = serve(
        {
            'https://api.github.com/repos/libjxl/testdata/git/trees/': tree,
            'https://api.github.com/repos/libjxl/testdata/license': {
                'license': {'spdx_id': 'CC-BY-4.0'}
            },
            'https://raw.githubusercontent.com/libjxl/testdata/main/jxl/b/mid.jxl': b'JXL',
        }
    )
    got = fetch.fetch_jxl(fetcher(tmp_path, client))
    assert Path(got['path']).name == 'mid.jxl'
    assert got['source']['licence'] == 'CC-BY-4.0'
    assert got['sha256'] == hashlib.sha256(b'JXL').hexdigest()
    assert any('recursive=1' in str(r.url) for r in seen)


def test_the_svg_sample_is_a_commons_file_with_its_licence(tmp_path: Path) -> None:
    reply = commons_reply(
        ('nc.svg', 900, 10, 10, 'image/svg+xml', 'CC BY-NC 4.0'),
        ('ok.svg', 900, 10, 10, 'image/svg+xml', 'CC0'),
    )
    client, _ = serve({fetch.COMMONS_API: reply, 'https://upload.wikimedia.org/': b'<svg/>'})
    got = fetch.fetch_svg(fetcher(tmp_path, client))
    assert Path(got['path']).name == 'ok.svg'
    assert got['source']['licence'] == 'CC0'


def test_the_heic_sample_is_the_first_attribution_row_with_an_existing_file(tmp_path: Path) -> None:
    root = tmp_path / 'heic'
    (root / 'images').mkdir(parents=True)
    (root / 'images' / '2.heic').write_bytes(b'HEIC')
    (root / 'ATTRIBUTION.csv').write_text(
        'image_id,file_name,split,license_name,flickr_url\n'
        '1,1.heic,val2017,Attribution License,http://f/1\n'
        '2,2.heic,val2017,Attribution License,http://f/2\n'
    )
    got = fetch.heic_sample(root)
    assert Path(got['path']).name == '2.heic'
    assert got['source']['url'] == 'http://f/2'
    assert got['sha256'] == hashlib.sha256(b'HEIC').hexdigest()


def test_prepare_passes_the_given_samples_to_the_formats_set(tmp_path: Path) -> None:
    from scripts.bench import library_eval_completeness as kit

    sample = tmp_path / 'x.svg'
    sample.write_text('<svg/>')
    spec = {
        'formats': {
            'given': {
                'svg': {'path': str(sample), 'source': {'name': 'cm', 'url': 'u', 'licence': 'CC0'}}
            }
        }
    }
    given = kit.given_formats(spec)
    assert given['svg'][0] == sample
    assert given['svg'][1].licence == 'CC0'
    assert kit.given_formats({}) == {}


# ------------------------------------------------------------------ named faces for the regions set


def test_the_region_rows_take_one_photo_per_identity_with_its_licence() -> None:
    labels = [
        {
            'identity': 'Ana',
            'path': 'images/a/1.jpg',
            'licence': 'CC0',
            'file_page': 'p1',
            'author': 'x',
        },
        {
            'identity': 'Ana',
            'path': 'images/a/2.jpg',
            'licence': 'CC0',
            'file_page': 'p2',
            'author': 'x',
        },
        {
            'identity': 'Bo',
            'path': 'images/b/1.jpg',
            'licence': 'CC BY 4.0',
            'file_page': 'p3',
            'author': 'y',
        },
        {
            'identity': 'Cy',
            'path': 'images/c/1.jpg',
            'licence': 'CC BY-NC 4.0',
            'file_page': 'p4',
            'author': 'z',
        },
    ]
    detected = {  # path -> (width, height, [x1, y1, x2, y2] of the only detected face)
        'images/a/1.jpg': (100, 80, [0.1, 0.1, 0.3, 0.4]),
        'images/b/1.jpg': (200, 100, [0.2, 0.2, 0.4, 0.5]),
        'images/c/1.jpg': (200, 100, [0.2, 0.2, 0.4, 0.5]),
    }
    rows = fetch.region_rows(labels, detected, root=Path('/r'), want=10)
    assert [(r['name'], r['path']) for r in rows] == [
        ('Ana', '/r/images/a/1.jpg'),
        ('Bo', '/r/images/b/1.jpg'),
    ]
    assert rows[0]['width'] == 100
    assert rows[0]['box'] == [0.1, 0.1, 0.3, 0.4]
    assert rows[1]['source']['licence'] == 'CC BY 4.0'


def test_regions_are_read_from_the_recorded_faces_with_exactly_one_detection(
    tmp_path: Path,
) -> None:
    import numpy as np

    folder = tmp_path / 'cf'
    folder.mkdir()
    np.savez(
        folder / 'commons_faces.npz',
        files=np.array(['images/a/1.jpg', 'images/b/1.jpg', 'images/c/1.jpg']),
        width=np.array([100, 200, 300]),
        height=np.array([50, 60, 70]),
        face_img=np.array([0, 1, 1, 2]),  # photo 1 holds two faces, photos 0 and 2 one each
        box=np.array(
            [[0.1, 0.1, 0.5, 0.5], [0, 0, 1, 1], [0, 0, 1, 1], [0.2, 0.2, 0.4, 0.4]],
            dtype='float32',
        ),
    )
    labels = [
        {
            'identity': n,
            'path': f'images/{n.lower()}/1.jpg',
            'licence': 'CC0',
            'file_page': 'p',
            'author': 'x',
        }
        for n in ('A', 'B', 'C')
    ]
    (folder / 'labels.jsonl').write_text('\n'.join(json.dumps(r) for r in labels))
    rows = fetch.fetch_regions(folder, want=10)
    assert [r['name'] for r in rows['rows']] == ['A', 'C']  # B has two faces
    assert rows['rows'][0]['width'] == 100
    assert rows['rows'][1]['box'] == pytest.approx([0.2, 0.2, 0.4, 0.4])


def test_a_rate_limit_without_a_wait_backs_off_and_doubles(tmp_path: Path) -> None:
    calls: list[int] = []
    waits: list[float] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429) if len(calls) < 3 else httpx.Response(200, content=b'ok')

    client, _ = serve({'https://x.org/': answer})
    fet = fetch.Fetcher(sets.WorkTree(tmp_path / 'dl'), client, delay=0.0, sleep=waits.append)
    fet.download('https://x.org/a', 'a')
    assert waits == [fetch.BACKOFF_S, fetch.BACKOFF_S * 2]
