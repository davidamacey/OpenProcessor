"""library_eval_video, people row: the stills of each judged person (c14-people).

The truth holds no photo of any judged person, so no track could be asked to join the person of the same
actor's stills and no exclusion rule had a person. ``--prepare`` cuts them from the person's own clip.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_people_stills as stills,
    _video_eval_rows_search as ve_rows_search,
    _video_set_v_input as vin,
)
from tests.bench import _video_eval_fakes as fx
from tests.bench.test_library_eval_video_copy_shapes import _set_v


def _frame(video: str, t_s: float, *people: str) -> dict[str, Any]:
    return {'video': video, 't_s': t_s, 'people': list(people)}


def _face(video: str, t_s: float) -> dict[str, Any]:
    return {'video': video, 't_s': t_s}


def test_a_still_must_hold_one_judged_person_and_one_judged_face() -> None:
    frames = [
        _frame('v.ogv', 0.0, 'A'),
        _frame('v.ogv', 2.0, 'A', 'B'),  # two people: whose face is it?
        _frame('v.ogv', 4.0, 'A'),  # two faces
        _frame('v.ogv', 6.0, 'A'),  # no judged face
        _frame('v.ogv', 8.0),
    ]
    faces = [_face('v.ogv', 0.0), _face('v.ogv', 2.0), _face('v.ogv', 4.0), _face('v.ogv', 4.0)]
    assert stills.clean_frames(frames, faces) == {('v.ogv', 'A'): [0.0]}


def test_the_stills_are_spread_from_the_first_frame_to_the_last() -> None:
    assert stills.spread([float(t) for t in range(0, 20, 2)], 4) == [0.0, 6.0, 12.0, 18.0]
    assert stills.spread([2.0, 4.0], 4) == [2.0, 4.0]


def _prepare_ctx(tmp_path: Path, rows: list[dict[str, Any]]) -> tuple[Any, list[list[str]]]:
    calls: list[list[str]] = []

    def cut(argv: list[str]) -> None:
        calls.append(argv)
        (tmp_path / 'people_stills' / argv[-1].rsplit('/', 1)[-1]).write_bytes(b'jpeg')

    api = fx.FakeApi(
        {
            '/ingest/sources': {'items': []},
            '/ingest/bulk/r1': {'status': 'completed'},
            '/jobs/j1': {'status': 'completed'},
        },
        {
            '/ingest/sources': {'source_id': 's1'},
            '/ingest/sources/s1/run': {'run_id': 'r1'},
            '/library/people/grouping/runs': {'id': 'j1'},
        },
    )
    ctx = fx.make_ctx(api, _set_v(tmp_path), tmp_path, run_ffmpeg=cut)
    ctx.truth = fx.write_truth(tmp_path, 'people', rows)
    ctx.ingest_root = '/data/truth'
    (tmp_path / 'people_stills').mkdir()
    return ctx, calls


def test_prepare_cuts_four_stills_of_a_clean_person_and_scans_then_groups(tmp_path: Path) -> None:
    rows = [
        {'video': 'cv_a.ogv', 'label': 'A', 'start_s': 0.0, 'end_s': 12.0, 'live_action': True},
        {'video': 'cv_a.ogv', 'label': 'B', 'start_s': 20.0, 'end_s': 24.0, 'live_action': True},
    ]
    ctx, cuts = _prepare_ctx(tmp_path, rows)
    assert stills.prepare_people_stills(ctx) == 3  # one person is below the five the checks need
    written = json.loads((tmp_path / 'people_stills.json').read_text())['stills']
    assert [(s['video'], s['label'], s['t_s']) for s in written] == [
        ('cv_a.ogv', 'A', 0.0),
        ('cv_a.ogv', 'A', 4.0),
        ('cv_a.ogv', 'A', 6.0),
        ('cv_a.ogv', 'A', 10.0),
    ]
    assert cuts[0][:4] == ['-ss', '0.000', '-i', str(tmp_path / 'commons/cv_a.ogv')]
    sent = [(m, p) for m, p, _ in ctx.api.calls if m == 'POST']
    assert sent == [
        ('POST', '/ingest/sources'),
        ('POST', '/ingest/sources/s1/run'),
        ('POST', '/library/people/grouping/runs'),
    ]
    made = next(body for m, p, body in ctx.api.calls if (m, p) == ('POST', '/ingest/sources'))
    assert made['folder'] == '/data/truth/people_stills'


def test_prepare_writes_the_stills_where_the_api_reads_them(tmp_path: Path) -> None:
    # the API sees /data/source/lib, not the truth folder: the stills go to that folder's host path, and
    # the folder the scan names is the same one
    rows = [{'video': 'cv_a.ogv', 'label': 'A', 'start_s': 0.0, 'end_s': 12.0, 'live_action': True}]
    ctx, cuts = _prepare_ctx(tmp_path, rows)
    host = tmp_path / 'source'
    (host / 'people_stills').mkdir(parents=True)
    ctx.ingest_host_root, ctx.ingest_root = host, '/data/source/lib'
    ctx.run_ffmpeg = cuts.append
    stills.prepare_people_stills(ctx)
    assert cuts
    assert {Path(argv[-1]).parent for argv in cuts} == {host / 'people_stills'}
    assert (tmp_path / 'people_stills.json').is_file()
    made = next(body for m, p, body in ctx.api.calls if (m, p) == ('POST', '/ingest/sources'))
    assert made['folder'] == '/data/source/lib/people_stills'


def test_the_truth_rows_of_a_person_carry_the_stills_and_a_label_of_their_own_clip(
    tmp_path: Path,
) -> None:
    rows = [{'video': 'cv_a.ogv', 'label': 'A', 'start_s': 0.0, 'end_s': 12.0, 'live_action': True}]
    ctx, _ = _prepare_ctx(tmp_path, rows)
    stills.prepare_people_stills(ctx)
    (row,) = vin.truth_rows(tmp_path, ctx.set_v, 'people')
    assert row['label'] == 'cv_a.ogv:A'  # the letter A is a different person in every clip
    assert len(row['stills']) == 4
    assert row['still_times'] == [0.0, 4.0, 6.0, 10.0]


def test_a_track_over_the_frame_of_a_still_does_not_count_as_a_join(tmp_path: Path) -> None:
    rows = [
        {
            'video': 'cv_a.ogv', 'label': 'A', 'start_s': 4.0, 'end_s': 8.0, 'live_action': True,
        },
        {
            'video': 'cv_a.ogv', 'label': 'A', 'start_s': 20.0, 'end_s': 24.0, 'live_action': True,
        },
    ]  # fmt: skip
    set_v = _set_v(tmp_path)
    photo = fx.tile('ph1', media_kind='photo')
    gets = fx.library([fx.tile('ih'), photo], {'ih': 'cv_a.mp4'})
    gets['/library/videos/ih'] = fx.detail('cv_a.mp4', folder='derived/phone_h264')
    gets['/library/photos/ph1'] = {'file_name': 's1.jpg'}
    gets['/library/people'] = {'people': [{'person_id': 'p1'}], 'next_cursor': None}
    gets['/library/people/p1'] = {'face_count': 2}
    gets['/library/people/p1/photos'] = {'photos': [photo], 'next_cursor': None}
    tracks = [
        {'track_no': n, 'person_id': 'p1', 'start_s': s, 'end_s': e}
        for n, (s, e) in enumerate([(4.0, 8.0), (20.0, 24.0)])
    ]
    gets['/library/videos/ih/face_tracks'] = {'tracks': tracks, 'next_cursor': None}
    gets['/library/videos/ih/people'] = {
        'people': [{'person_id': 'p1', 'spans': [{'start_s': 4.0, 'end_s': 8.0}, {'start_s': 20.0, 'end_s': 24.0}]}]
    }  # fmt: skip
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)
    ctx.truth = fx.write_truth(tmp_path, 'people', rows)
    (tmp_path / 'people_stills.json').write_text(
        json.dumps(
            {
                'schema': 1,
                'stills': [{'video': 'cv_a.ogv', 'label': 'A', 't_s': 6.0, 'file': 's1.jpg'}],
            }
        )
    )
    got = {r['bar']: r for r in ve_rows_search.row_people(ctx)}[ve_bars.PEOPLE_JOIN.name]
    assert (got['k'], got['n']) == (1, 1)
