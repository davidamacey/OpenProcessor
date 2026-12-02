"""Chapter 9 kit rows faces_drawn, regions, places, text, formats and imports (lane EK9), hand-counted worlds."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _eval_rows_intake as intake,
    _eval_run_ch9 as run_mod,
    _eval_sets_ch9 as sets,
    _eval_wire_ch9 as wire,
    library_eval_completeness as kit,
)
from tests.scripts._completeness_fakes import FakeApi


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench._eval_api import Bar


def relaxed(row: str) -> dict[str, Bar]:
    return {b.name: replace(b, min_photos=1) for b in kit.ROW_BARS[row]}


def make_run(
    api: Any, tmp_path: Path, manifest: tuple[str, dict[str, Any]] | None = None
) -> run_mod.Run:
    tree = sets.WorkTree(tmp_path / 'work')
    if manifest:
        name, body = manifest
        files = [{'path': p} for p in body.pop('paths')]
        tree.write(json.dumps({'files': files, 'truth': body}).encode(), name, sets.MANIFEST_NAME)
    return run_mod.Run(api=api, project='p', work=tree, root='/data', timeout=5)


def ingest_route(api: FakeApi) -> None:
    api.on(
        'POST',
        '/ingest/image',
        lambda b: {
            'status': 'success',
            'image_id': 'I-' + b['path'].split('/')[-1].rsplit('.', 1)[0],
        },
    )


# ---- drawn faces

DRAWN = {
    'paths': ['missed/f0.jpg', 'missed/f1.jpg', 'missed/f2.jpg'],
    'missed': [
        {'file': f'missed/f{i}.jpg', 'box': [0.1, 0.1, 0.3, 0.3], 'name': f'drawn-{i}'}
        for i in range(3)
    ],
}


def drawn_world(vector_for: set[str], moves_after_regroup: set[str]) -> FakeApi:
    api = FakeApi()
    ingest_route(api)
    state: dict[str, str] = {}

    def draw(body: dict[str, Any], key: str) -> dict[str, Any]:
        state[key] = f'person-{key}'
        return {
            'face': {
                'face_id': f'face-{key}',
                'box': body['box'],
                'person_id': state[key],
                'name': body['name'],
            },
            'person': {'person_id': state[key], 'name': body['name']},
            'has_vector': key in vector_for,
            'op_id': 'op',
        }

    api.on('POST', wire.DRAW_FACE, draw)
    api.on('POST', '/library/people/grouping/runs', lambda _b: {'id': 'job'})
    api.on('GET', '/jobs/{key}', lambda _p, key: {'status': 'completed'})
    api.on(
        'GET',
        wire.PHOTO,
        lambda _p, key: {
            'faces': [
                {
                    'face_id': f'face-{key}',
                    'box': [0.1, 0.1, 0.3, 0.3],
                    'person_id': 'someone-else' if key in moves_after_regroup else state[key],
                    'name': None,
                }
            ]
        },
    )
    return api


def test_faces_drawn_counts_vectors_and_faces_that_stay_with_their_person(tmp_path: Path) -> None:
    # I-f0 and I-f1 get a vector; after the regrouping I-f1's face moved to another person: stays = 2 of 3
    api = drawn_world({'I-f0', 'I-f1'}, {'I-f1'})
    run = make_run(api, tmp_path, ('faces', json.loads(json.dumps(DRAWN))))
    by = {r['bar']: r for r in intake.row_faces_drawn(run, relaxed('faces_drawn'))}
    assert (by['drawn_faces_with_vector']['k'], by['drawn_faces_with_vector']['n']) == (2, 3)
    stay = by['drawn_faces_kept_with_person_after_regrouping']
    assert (stay['k'], stay['n']) == (2, 3)


# ------------------------------------------------------------------ regions


def test_regions_counts_the_names_read_after_the_photo_run_with_no_route_call(
    tmp_path: Path,
) -> None:
    body = {
        'paths': ['photos/a.jpg', 'photos/b.jpg', 'photos/c.jpg', 'photos/d.jpg'],
        'names': {'a.jpg': 'Ana', 'b.jpg': 'Ben', 'c.jpg': 'Cleo', 'd.jpg': 'Dan'},
    }
    api = FakeApi()
    ingest_route(api)
    served: dict[str, list[str | None]] = {
        'I-a': ['Ana'],
        'I-b': ['Ben'],
        'I-c': [None],
        'I-d': ['Dana'],
    }  # c unnamed, d misspelt
    api.on(
        'GET',
        wire.PHOTO,
        lambda _p, key: {
            'faces': [
                {'face_id': 'f', 'box': [0, 0, 1, 1], 'person_id': 'x', 'name': n}
                for n in served[key]
            ]
        },
    )
    out = intake.row_regions(make_run(api, tmp_path, ('regions', body)), relaxed('regions'))
    assert (out[0]['k'], out[0]['n']) == (2, 4)
    assert not [p for p in api.paths('POST') if 'import_regions' in p]  # no import route was called


# ------------------------------------------------------------------ places


def test_places_counts_the_photos_with_a_point_within_100_m(tmp_path: Path) -> None:
    labels = {
        'g0': 'near Café Nata, Lisbon',
        'g1': 'Lisbon, Portugal',
        'g2': 'near Museum, Porto',
        'g3': None,
    }
    api = FakeApi()
    api.on('GET', wire.BUCKETS, lambda _p: {'buckets': [{'key': '2020'}], 'undated_count': 0})
    api.on(
        'GET',
        wire.TIMELINE_PHOTOS,
        lambda _p: {'photos': [{'image_id': i} for i in labels], 'next_cursor': None},
    )
    api.on(
        'GET',
        wire.PHOTO,
        lambda _p, key: {'place': {'label': labels[key]} if labels[key] else None},
    )
    out = intake.row_places(make_run(api, tmp_path), relaxed('places'))
    assert (out[0]['k'], out[0]['n']) == (2, 4)


# ---- the text lines

TEXT = {
    'paths': ['photos/t0.jpg', 'photos/t1.jpg'],
    'photos': {
        't0.jpg': [
            {'text': 'OPEN', 'box': [0.10, 0.10, 0.30, 0.20]},
            {'text': 'Exit', 'box': [0.50, 0.50, 0.70, 0.60]},
        ],
        't1.jpg': [{'text': 'STOP', 'box': [0.20, 0.20, 0.40, 0.30]}],
    },
}


def test_text_finds_a_word_in_a_line_that_covers_half_of_its_box(tmp_path: Path) -> None:
    lines = {
        # "OPEN" sits in a line that covers all of its box; "Exit" is in a line that covers 0.4 of its box
        'I-t0': [
            {'seq': 0, 'text': 'We are open today', 'box': [0.05, 0.05, 0.60, 0.25]},
            {'seq': 1, 'text': 'exit', 'box': [0.50, 0.50, 0.58, 0.60]},
        ],
        # the text is right but far from the labelled box: not found
        'I-t1': [{'seq': 0, 'text': 'STOP', 'box': [0.60, 0.60, 0.90, 0.70]}],
    }
    api = FakeApi()
    ingest_route(api)
    api.on('GET', wire.TEXT_LINES, lambda _p, key: {'image_id': key, 'lines': lines[key]})
    out = intake.row_text(
        make_run(api, tmp_path, ('text', json.loads(json.dumps(TEXT)))), relaxed('text')
    )
    assert (out[0]['k'], out[0]['n']) == (1, 3)  # only OPEN of the three labelled words


# ---- the format samples


def test_formats_counts_the_samples_that_did_not_ingest(tmp_path: Path) -> None:
    body = {'paths': ['samples/a.avif', 'samples/b.jxl', 'samples/c.psd']}
    api = FakeApi()
    api.on(
        'POST',
        '/ingest/image',
        lambda b: (
            {'status': 'failed'}
            if b['path'].endswith('.jxl')
            else {'status': 'success', 'image_id': 'x' + b['path']}
        ),
    )
    out = intake.row_formats(make_run(api, tmp_path, ('formats', body)), relaxed('formats'))
    assert (out[0]['k'], out[0]['n']) == (1, 3)
    assert out[0]['verdict'] == 'fail'


# ---- the import rows (a source file read into the library)

ITEMS: dict[str, dict[str, Any]] = {
    f'p{i}.jpg': {
        'taken_local': f'2020-01-0{i + 1}T10:00:00',
        'albums': [f'Album {i}'],
        'favourite': i == 0,
        'description': f'caption {i}',
        'latitude': 38.0 + i if i < 2 else None,
        'longitude': -9.0 if i < 2 else None,
    }
    for i in range(4)
}


class ImportLibrary:
    """Photos p0..p3 that the import script already filled (p3 has a wrong time, p2 a wrong album)."""

    def __init__(self) -> None:
        self.p = {
            f'I-p{i}': dict(v, albums=list(v['albums'])) for i, v in enumerate(ITEMS.values())
        }
        self.p['I-p3']['taken_local'] = '1999-01-01T00:00:00'
        self.p['I-p2']['albums'] = ['Wrong']
        self.person_changed: set[str] = set()
        self.batches: list[dict[str, Any]] = []

    def api(self) -> FakeApi:
        api = FakeApi()
        ingest_route(api)
        api.on('GET', wire.PHOTO, lambda _p, key: self.detail(key))
        api.on('POST', wire.IMPORT_BATCH, self.batch)
        api.on('POST', wire.MEDIA_TEXT, self.person_edit)
        return api

    def detail(self, key: str) -> dict[str, Any]:
        v = self.p[key]
        loc = (
            {'latitude': v['latitude'], 'longitude': v['longitude']}
            if v['latitude'] is not None
            else None
        )
        return {
            'capture': {'taken_local': v['taken_local'], 'location': loc},
            'albums': [{'album_id': a, 'title': a} for a in v['albums']],
            'annotations': {'favourite': v['favourite']},
            'caption': v['description'],
        }

    def person_edit(self, body: dict[str, Any]) -> dict[str, Any]:
        for i in body['selection']['media_ids']:
            self.p[i]['description'] = body['caption']
            self.person_changed.add(i)
        return {}

    def batch(self, body: dict[str, Any], kind: str) -> dict[str, Any]:
        self.batches.append(body)
        written = kept = unchanged = 0
        for item in body['items']:
            cur = self.p[item['image_id']]
            if item['description'] == cur['description']:
                unchanged += 1
            elif item['image_id'] in self.person_changed:
                kept += 1
            else:
                cur['description'] = item['description']
                written += 1
        return {'n_items': len(body['items']), 'written': written, 'unchanged': unchanged,
                'kept_person_change': kept, 'refused': 0, 'refusals': [], 'op_id': 'op', 'sentence': ''}  # fmt: skip


def import_run(tmp_path: Path, lib: ImportLibrary) -> run_mod.Run:
    body = {'paths': [f'photos/{n}' for n in ITEMS], 'items': json.loads(json.dumps(ITEMS))}
    return make_run(lib.api(), tmp_path, ('takeout', body))


def test_imports_row_scores_each_field_against_the_source(tmp_path: Path) -> None:
    out = intake.row_imports(import_run(tmp_path, ImportLibrary()), relaxed('imports'))
    by = {r['bar']: r for r in out}
    assert (by['import_capture_times_match']['k'], by['import_capture_times_match']['n']) == (
        3,
        4,
    )  # p3 time wrong
    assert by['import_albums_match']['k'] == 3  # p2 album wrong
    assert by['import_favourites_match']['k'] == 4
    assert by['import_descriptions_match']['k'] == 4
    assert by['import_locations_match']['k'] == 4  # p0 and p1 placed, p2 and p3 have none


def test_imports_row_second_run_source_change_and_person_change(tmp_path: Path) -> None:
    lib = ImportLibrary()
    by = {r['bar']: r for r in intake.row_imports(import_run(tmp_path, lib), relaxed('imports'))}
    assert (
        by['import_second_run_changes']['k'] == 0
    )  # the repeat batch changed nothing: 4 of 4 unchanged
    # the source change (new description for the first 2 items) was applied to both; the person's edit of the next
    # 2 items was kept against a later source change: 2 of 2
    assert (by['import_source_change_applied']['k'], by['import_source_change_applied']['n']) == (
        2,
        2,
    )
    assert (by['import_person_change_kept']['k'], by['import_person_change_kept']['n']) == (2, 2)
