"""Chapter 9 kit rows faces_drawn, regions, places, text, formats and imports (lane EK9), hand-counted worlds."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    _eval_rows_intake as intake,
    _eval_run_ch9 as run_mod,
    _eval_sets_ch9 as sets,
    _eval_wire_ch9 as wire,
    library_eval_completeness as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION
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
                    'box': [0.1, 0.1, 0.18, 0.3],  # the engine's own box, not the drawn one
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


def test_faces_drawn_matches_by_face_id_when_the_engine_box_differs(tmp_path: Path) -> None:
    api = drawn_world(set(), set())  # the served box has IoU 0.4 to the drawn one
    run = make_run(api, tmp_path, ('faces', json.loads(json.dumps(DRAWN))))
    by = {r['bar']: r for r in intake.row_faces_drawn(run, relaxed('faces_drawn'))}
    assert by['drawn_faces_kept_with_person_after_regrouping']['k'] == 3


# ------------------------------------------------------------------ regions


def regions_world(tmp_path: Path) -> tuple[FakeApi, dict[str, Any], run_mod.Run]:
    """Face names are read from files only when the library's setting is on and a photo run (a folder source's
    run) read the photos; nothing else puts a name on a face."""
    body = {
        'paths': ['photos/a.jpg', 'photos/b.jpg', 'photos/c.jpg', 'photos/d.jpg'],
        'names': {'a.jpg': 'Ana', 'b.jpg': 'Ben', 'c.jpg': 'Cleo', 'd.jpg': 'Dan'},
    }
    api = FakeApi()
    ingest_route(api)
    state: dict[str, Any] = {'setting': False, 'revision': 4, 'ran': False, 'folder': None}
    served: dict[str, list[str | None]] = {
        'I-a': ['Ana'],
        'I-b': ['Ben'],
        'I-c': [None],
        'I-d': ['Dana'],
    }  # c unnamed, d misspelt

    def patch(b: dict[str, Any]) -> dict[str, Any]:
        assert b['expected_revision'] == state['revision']  # the route needs the revision it read
        state['setting'] = b['face_regions_import']
        state['revision'] += 1
        return {'face_regions_import': state['setting'], 'revision': state['revision']}

    def source(b: dict[str, Any]) -> dict[str, Any]:
        state['folder'] = b['folder']
        return {'source_id': 's1'}

    def run_source(_b: dict[str, Any], sid: str) -> dict[str, Any]:
        state['ran'] = True
        return {'run_id': 'r1'}

    def photo(_p: dict[str, Any], key: str) -> dict[str, Any]:
        read = state['setting'] and state['ran']
        return {
            'faces': [
                {'face_id': 'f', 'box': [0, 0, 1, 1], 'person_id': 'x', 'name': n if read else None}
                for n in served[key]
            ]
        }

    api.on('GET', '/library/settings', lambda _p: {'revision': state['revision']})
    api.on('PATCH', '/library/settings', patch)
    api.on('GET', '/ingest/sources', lambda _p: {'items': []})
    api.on('POST', '/ingest/sources', source)
    api.on('POST', '/ingest/sources/{sid}/run', run_source)
    api.on('GET', '/ingest/bulk/{rid}', lambda _p, rid: {'status': 'completed', 'progress': {}})
    api.on('GET', wire.PHOTO, photo)
    return api, state, make_run(api, tmp_path, ('regions', body))


def test_regions_counts_the_names_read_after_the_photo_run_with_no_route_call(
    tmp_path: Path,
) -> None:
    api, state, run = regions_world(tmp_path)
    out = intake.row_regions(run, relaxed('regions'))
    assert (out[0]['k'], out[0]['n']) == (2, 4)
    assert state['setting'] is True
    assert state['folder'] == '/data/regions/photos'  # the API's path of the set's photos
    assert not [p for p in api.paths('POST') if 'import_regions' in p]  # no import route was called


def test_regions_stops_when_the_photo_run_stored_nothing(tmp_path: Path) -> None:
    api, _state, run = regions_world(tmp_path)
    api.on('GET', '/ingest/bulk/{rid}', lambda _p, rid: {'status': 'failed', 'progress': {}})
    api._routes.reverse()  # the later handler answers first
    with pytest.raises(SystemExit) as stopped:
        intake.row_regions(run, relaxed('regions'))
    assert stopped.value.code == EXIT_PRECONDITION


# ------------------------------------------------------------------ places


def test_places_counts_the_photos_with_a_point_within_100_m(tmp_path: Path) -> None:
    # the structured `point` decides, whatever the display text says: g1 has a point and a plain label,
    # g2 has a "Near ..." label and no point
    places = {
        'g0': {'point': {'key': 'point:a', 'name': 'Café Nata'}, 'label': 'Near Café Nata, Lisbon'},
        'g1': {'point': {'key': 'point:b', 'name': 'Museum'}, 'label': 'Museum, Porto'},
        'g2': {'point': None, 'label': 'Near Osakor, Kyiv, Ukraine'},
        'g3': {'point': None, 'label': 'Lisbon, Portugal'},
        'g4': None,
    }
    api = FakeApi()
    api.on('GET', wire.BUCKETS, lambda _p: {'buckets': [{'key': '2020'}], 'undated_count': 0})
    api.on(
        'GET',
        wire.TIMELINE_PHOTOS,
        lambda _p: {'photos': [{'image_id': i} for i in places], 'next_cursor': None},
    )
    api.on('GET', wire.PHOTO, lambda _p, key: {'place': places[key]})
    out = intake.row_places(make_run(api, tmp_path), relaxed('places'))
    assert (out[0]['k'], out[0]['n']) == (2, 5)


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


LINE_PHOTOS = {
    'paths': ['photos/l0.jpg'],
    'photos': {
        'l0.jpg': [  # two lines: "OPEN NOW" (two words side by side) and "EXIT" below
            {'text': 'OPEN', 'box': [0.10, 0.10, 0.20, 0.15]},
            {'text': 'NOW', 'box': [0.22, 0.10, 0.30, 0.15]},
            {'text': 'EXIT', 'box': [0.10, 0.50, 0.20, 0.55]},
        ]
    },
}


def run_lines(tmp_path: Path, served: list[dict[str, Any]]) -> dict[str, Any]:
    api = FakeApi()
    ingest_route(api)
    api.on('GET', wire.TEXT_LINES, lambda _p, key: {'image_id': key, 'lines': served})
    run = make_run(api, tmp_path, ('text', json.loads(json.dumps(LINE_PHOTOS))))
    return intake.row_text(run, relaxed('text'))[0]


def test_text_groups_words_into_lines_and_a_correct_line_read_passes(tmp_path: Path) -> None:
    out = run_lines(
        tmp_path,
        [
            {'seq': 0, 'text': 'Open now', 'box': [0.09, 0.09, 0.31, 0.16]},
            {'seq': 1, 'text': 'exit', 'box': [0.09, 0.49, 0.21, 0.56]},
        ],
    )
    assert (out['k'], out['n']) == (2, 2)
    assert (out['words_found'], out['words_total']) == (3, 3)


def test_text_a_line_with_one_wrong_word_fails_that_line(tmp_path: Path) -> None:
    out = run_lines(
        tmp_path,
        [
            {'seq': 0, 'text': 'Open nov', 'box': [0.09, 0.09, 0.31, 0.16]},
            {'seq': 1, 'text': 'exit', 'box': [0.09, 0.49, 0.21, 0.56]},
        ],
    )
    assert (out['k'], out['n']) == (1, 2)
    assert out['words_found'] == 2  # OPEN and EXIT are read right; the diagnostic stays on words


def test_text_ingests_the_photos_only_not_the_sets_order_file(tmp_path: Path) -> None:
    body = json.loads(json.dumps(TEXT))
    body['paths'] = ['order.json', *body['paths']]  # the set lists its kit-made order file too
    api = FakeApi()
    api.on(
        'POST',
        '/ingest/image',
        lambda b: (
            {'status': 'failed'}
            if b['path'].endswith('.json')
            else {'status': 'success', 'image_id': 'I-' + b['path'].split('/')[-1][:-4]}
        ),
    )
    api.on('GET', wire.TEXT_LINES, lambda _p, key: {'image_id': key, 'lines': []})
    out = intake.row_text(make_run(api, tmp_path, ('text', body)), relaxed('text'))
    posted = [c[2]['path'] for c in api.calls if c[1] == '/ingest/image']
    assert len(posted) == 2
    assert not any(p.endswith('.json') for p in posted)
    assert out[0]['n'] == 3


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
