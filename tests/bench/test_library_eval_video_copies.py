"""library_eval_video: truth names judged originals, the library holds their derived copies (K14-6)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_ctx as ve_ctx,
    _video_eval_rows_judged as ve_rows_judged,
    _video_eval_rows_search as ve_rows_search,
    _video_set_v_input as vin,
)
from tests.bench import _video_eval_fakes as fx


if TYPE_CHECKING:
    from pathlib import Path


H264 = {'video_codec': 'h264', 'width': 1920, 'height': 1080, 'duration_s': 40.0, 'fps': 30.0}
OGV = {'video_codec': 'theora', 'width': 320, 'height': 240, 'duration_s': 40.0}


def _original(entry_id: str, path: str) -> dict[str, Any]:
    return fx.dv_entry(entry_id, path, 'source', facts=OGV)


def _copy(
    entry_id: str, path: str, parents: list[str], op: str, seek: float | None = None, **facts: Any
) -> dict[str, Any]:
    args = ['-i', '$ROOT/x', *(['-ss', str(seek)] if seek is not None else []), '$ROOT/' + path]
    return fx.dv_entry(
        entry_id,
        path,
        'derived',
        facts=H264 | facts,
        derived_from=parents,
        derive={'op': op, 'args': args},
    )


def _manifest(tmp_path: Path, planted: list[dict[str, Any]] | None = None) -> Path:
    """cv_a: two copies and a copy of a copy; cv_b: two copies that share a file name; cv_gone: none;
    film: a cut at 30 s and one at 85 s."""
    entries = [
        _original('cv_a', 'commons/cv_a.ogv'),
        _copy('a_h264', 'derived/phone_h264/cv_a.mp4', ['cv_a'], 'phone_h264'),
        _copy('a_hevc', 'derived/phone_hevc/cv_a.mov', ['cv_a'], 'phone_hevc'),
        _copy('a_rot', 'derived/rot90/cv_a.mp4', ['a_h264'], 'rot90'),
        _original('cv_b', 'commons/cv_b.ogv'),
        _copy('b_text', 'derived/mov_text/cvb.mp4', ['cv_b'], 'phone_h264'),
        _copy('b_side', 'derived/sidecar/cvb.mp4', ['cv_b'], 'phone_h264'),
        _original('cv_gone', 'commons/cv_gone.ogv'),
        _original('film', 'films/film.mkv'),
        _copy('film_0', 'film_00.mp4', ['film'], 'av1_1080p', 30.0, duration_s=20.0),
        _copy('film_1', 'film_01.mp4', ['film'], 'av1_1080p', 85.0, duration_s=20.0),
    ]
    for e in entries:  # the planting manifest names the burned-in strings of a file
        spans = [
            {'text': r['string'], 'start_s': r['start_s'], 'end_s': r['end_s']}
            for r in planted or []
            if r['video'] == e['path'].rsplit('/', 1)[-1]
        ]
        if spans:
            e['text_spans'] = spans
    path = tmp_path / 'video_set_v.json'
    path.write_text(json.dumps({'schema': 1, 'set': 'video_set_v', 'tools': {}, 'files': entries}))
    return path


def _by_key(set_v: vin.SetV, original: str) -> dict[str, vin.Copy]:
    return {c.key: c for c in set_v.copies[original]}


def test_each_judged_original_maps_to_the_library_clips_derived_from_it(tmp_path: Path) -> None:
    set_v = vin.load_set_v(_manifest(tmp_path))
    assert set(_by_key(set_v, 'cv_a.ogv')) == {  # the copy of a copy counts; two share a name
        'derived/phone_h264/cv_a.mp4',
        'derived/rot90/cv_a.mp4',
        'cv_a.mov',
    }
    assert set_v.copies['cv_gone.ogv'] == ()
    assert set_v.without_copy() == ['cv_gone.ogv']
    assert set_v.origins['derived/sidecar/cvb.mp4'][0] == 'cv_b.ogv'


def test_a_name_set_v_holds_in_several_folders_maps_by_path(tmp_path: Path) -> None:
    set_v = vin.load_set_v(_manifest(tmp_path))
    assert {c.key for c in set_v.copies['cv_b.ogv']} == {
        'derived/mov_text/cvb.mp4',
        'derived/sidecar/cvb.mp4',
    }
    assert set_v.key_of('cvb.mp4', 'Trips/derived/sidecar') == 'derived/sidecar/cvb.mp4'


def test_a_cut_copy_starts_after_the_original_and_covers_only_its_part(tmp_path: Path) -> None:
    set_v = vin.load_set_v(_manifest(tmp_path))
    first = _by_key(set_v, 'film.mkv')['film_00.mp4']
    assert (first.offset_s, first.end_s) == (30.0, 50.0)
    assert [c.key for c in set_v.covering('film.mkv', 35.0, 37.0)] == ['film_00.mp4']
    assert set_v.covering('film.mkv', 60.0, 70.0) == []
    whole = _by_key(set_v, 'cv_a.ogv')['cv_a.mov']
    assert whole.end_s is None
    assert whole.covers(900.0, 901.0)


def test_a_copy_of_a_copy_adds_the_seeks_up_to_the_root(tmp_path: Path) -> None:
    entries = [
        _original('o', 'commons/o.ogv'),
        _copy('mid', 'derived/a/o.mp4', ['o'], 'x', 10.0),
        _copy('leaf', 'derived/b/o.mp4', ['mid'], 'y', 5.0),
    ]
    path = tmp_path / 'video_set_v.json'
    path.write_text(json.dumps({'schema': 1, 'set': 'video_set_v', 'tools': {}, 'files': entries}))
    set_v = vin.load_set_v(path)
    assert _by_key(set_v, 'o.ogv')['derived/b/o.mp4'].offset_s == 15.0


def _library(tmp_path: Path, spec: dict[str, tuple[str, str]]) -> fx.FakeApi:
    """``spec``: image id to (file name, folder) of each video the library holds."""
    gets = fx.library([fx.tile(i) for i in spec], {i: n for i, (n, _) in spec.items()})
    for i, (name, folder) in spec.items():
        gets[f'/library/videos/{i}'] = fx.detail(name, folder=folder)
    return fx.FakeApi(gets)


COPIES = {
    'ia': ('cv_a.mov', 'derived/phone_hevc'),
    'ib': ('cvb.mp4', 'derived/sidecar'),
    'if0': ('film_00.mp4', 'derived/av1'),
    'if1': ('film_01.mp4', 'derived/av1'),
}


def _moment_rows(tmp_path: Path, hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    set_v = vin.load_set_v(_manifest(tmp_path))
    spans = [
        {'video': 'cv_a.ogv', 'start_s': 4.0, 'end_s': 6.0},
        {'video': 'cv_b.ogv', 'start_s': 4.0, 'end_s': 6.0},
        {'video': 'cv_gone.ogv', 'start_s': 1.0, 'end_s': 2.0},
        {'video': 'film.mkv', 'start_s': 35.0, 'end_s': 37.0},
    ]
    truth = fx.write_truth(
        tmp_path, 'moments', [{'query_id': 'q1', 'query': 'dog', 'spans': spans}]
    )
    api = _library(tmp_path, COPIES)
    api.gets['/library/search'] = fx.search_answer(hits)
    ctx = fx.make_ctx(api, set_v, tmp_path)
    ctx.truth = truth
    return {r['bar']: r for r in ve_rows_search.row_moments(ctx)}


def test_moments_find_a_judged_original_through_its_derived_copy(tmp_path: Path) -> None:
    hits = [
        {'image_id': 'ia', 'moment': {'t_s': 5.0}},
        {'image_id': 'ib', 'moment': {'t_s': 5.0}},
        {'image_id': 'if0', 'moment': {'t_s': 6.0}},  # 36 s of the film
    ]
    rows = _moment_rows(tmp_path, hits)
    assert (rows[ve_bars.MOMENT_IN_SPAN.name]['k'], rows[ve_bars.MOMENT_IN_SPAN.name]['n']) == (
        3,
        3,
    )
    assert rows[ve_bars.MOMENT_RECALL_RATIO.name]['video_recall10'] == pytest.approx(1.0)


def test_a_cut_copy_that_misses_the_judged_span_is_not_a_hit(tmp_path: Path) -> None:
    rows = _moment_rows(tmp_path, [{'image_id': 'if1', 'moment': {'t_s': 6.0}}])  # film 91 s
    assert rows[ve_bars.MOMENT_RECALL_RATIO.name]['video_recall10'] == 0.0


def test_a_judged_original_without_a_copy_is_not_measurable_and_does_not_crash(
    tmp_path: Path,
) -> None:
    rows = _moment_rows(tmp_path, [{'image_id': 'ia', 'moment': {'t_s': 5.0}}])
    for bar in (ve_bars.MOMENT_RECALL_RATIO, ve_bars.MOMENT_IN_SPAN):
        assert rows[bar.name]['not_measurable'] == ['cv_gone.ogv: not measurable: no derived copy']


def test_the_moment_of_a_cut_copy_is_moved_to_the_originals_time(tmp_path: Path) -> None:
    # 6 s into the cut is 36 s of the film: inside 35-37; 1 s into it is 31 s: outside
    inside = _moment_rows(tmp_path, [{'image_id': 'if0', 'moment': {'t_s': 6.0}}])
    assert inside[ve_bars.MOMENT_IN_SPAN.name]['k'] == 1
    outside = _moment_rows(tmp_path, [{'image_id': 'if0', 'moment': {'t_s': 1.0}}])
    assert outside[ve_bars.MOMENT_IN_SPAN.name]['k'] == 0


def _text_ctx(
    tmp_path: Path,
    planted: list[dict[str, Any]],
    hit: dict[str, Any],
    natural: list[dict[str, Any]] | None = None,
) -> ve_ctx.Ctx:
    set_v = vin.load_set_v(_manifest(tmp_path, planted))
    api = _library(tmp_path, COPIES)
    api.gets['/library/search'] = fx.search_answer([hit])
    ctx = fx.make_ctx(api, set_v, tmp_path)
    ctx.truth = fx.write_truth(
        tmp_path,
        'text',
        natural or [{'video': 'cv_b.ogv', 'string': 'ZZ', 'start_s': 0.0, 'end_s': 1.0}],
    )
    return ctx


def _text_rows(ctx: ve_ctx.Ctx) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in ve_rows_search.row_text(ctx)}


def test_text_row_scores_a_planted_string_on_any_copy_and_lists_a_missing_copy(
    tmp_path: Path,
) -> None:
    rows = [
        {'video': 'cv_a.ogv', 'string': 'EXIT', 'start_s': 10.0, 'end_s': 14.0},
        {'video': 'cv_gone.ogv', 'string': 'STOP', 'start_s': 1.0, 'end_s': 2.0},
    ]
    ctx = _text_ctx(tmp_path, rows, {'image_id': 'ia', 'moment': {'t_s': 11.0}})
    row = _text_rows(ctx)[ve_bars.TEXT_FOUND_AT_MOMENT.name]
    assert (row['k'], row['n']) == (1, 1)
    assert row['not_measurable'] == ['cv_gone.ogv: not measurable: no derived copy']


def test_text_row_moves_a_cut_copys_moment_to_the_film_time(tmp_path: Path) -> None:
    rows = [{'video': 'film.mkv', 'string': 'EXIT', 'start_s': 40.0, 'end_s': 44.0}]
    bar = ve_bars.TEXT_FOUND_AT_MOMENT.name
    ctx = _text_ctx(tmp_path, rows, {'image_id': 'if0', 'moment': {'t_s': 11.0}})  # 41 s
    assert _text_rows(ctx)[bar]['k'] == 1
    ctx = _text_ctx(tmp_path, rows, {'image_id': 'if0', 'moment': {'t_s': 1.0}})  # 31 s
    assert _text_rows(ctx)[bar]['k'] == 0


def test_natural_text_is_reported_beside_the_planted_bar_and_never_judged_by_it(
    tmp_path: Path,
) -> None:
    planted = [{'video': 'cv_a.ogv', 'string': 'EXIT', 'start_s': 10.0, 'end_s': 14.0}]
    natural = [
        {'video': 'cv_a.ogv', 'string': 'BAKERY', 'start_s': 30.0, 'end_s': 32.0},
        {'video': 'cv_a.ogv', 'string': 'OPEN', 'start_s': 20.0, 'end_s': 22.0},
    ]
    ctx = _text_ctx(tmp_path, planted, {'image_id': 'ia', 'moment': {'t_s': 11.0}}, natural)
    rows = _text_rows(ctx)
    bar = rows[ve_bars.TEXT_FOUND_AT_MOMENT.name]
    assert (bar['k'], bar['n'], bar['verdict']) == (1, 1, 'pass')
    info = rows['natural_text_found_within_2s']
    assert (info['verdict'], info['n'], info['k'], info['found_any_moment']) == ('info', 2, 0, 2)
    assert 'threshold' not in info


def _span(s: float, e: float) -> dict[str, float]:
    return {'start_s': s, 'end_s': e}


def _people_api(tmp_path: Path, served: list[dict[str, Any]]) -> ve_ctx.Ctx:
    set_v = vin.load_set_v(_manifest(tmp_path))
    api = _library(tmp_path, {'if0': COPIES['if0'], 'ia': COPIES['ia']})
    api.gets['/library/videos/if0/people'] = {'people': served}
    api.gets['/library/videos/ia/people'] = {'people': []}
    tracks = [
        {'track_no': 0, 'person_id': p['person_id'], 'start_s': sp['start_s'], 'end_s': sp['end_s']}
        for p in served
        for sp in p['spans']
    ]
    api.gets['/library/videos/if0/face_tracks'] = {'tracks': tracks, 'next_cursor': None}
    api.gets['/library/videos/ia/face_tracks'] = {'tracks': [], 'next_cursor': None}
    api.gets['/library/people'] = {'people': [], 'next_cursor': None}
    ctx = fx.make_ctx(api, set_v, tmp_path)
    rows = [
        {'video': 'film.mkv', 'label': 'c0:A', 'start_s': 35.0, 'end_s': 45.0, 'live_action': True},
        {'video': 'cv_gone.ogv', 'label': 'A', 'start_s': 0.0, 'end_s': 4.0, 'live_action': True},
    ]
    ctx.truth = fx.write_truth(tmp_path, 'people', rows)
    return ctx


def test_people_row_scores_a_cut_copy_against_the_films_time(tmp_path: Path) -> None:
    ctx = _people_api(tmp_path, [{'person_id': 'p1', 'spans': [_span(5, 15)]}])  # film 35-45
    rows = {r['bar']: r for r in ve_rows_search.row_people(ctx)}
    assert rows[ve_bars.PEOPLE_PURITY.name]['value'] == 1.0
    assert (
        rows[ve_bars.PEOPLE_APPEARANCES.name]['k'],
        rows[ve_bars.PEOPLE_APPEARANCES.name]['n'],
    ) == (
        1,
        1,
    )
    missing = ['cv_gone.ogv: not measurable: no derived copy']
    assert rows[ve_bars.PEOPLE_APPEARANCES.name]['not_measurable'] == missing


def test_people_row_a_span_that_misses_the_films_appearance_is_not_found(tmp_path: Path) -> None:
    ctx = _people_api(tmp_path, [{'person_id': 'p1', 'spans': [_span(0, 3)]}])  # film 30-33
    rows = {r['bar']: r for r in ve_rows_search.row_people(ctx)}
    assert rows[ve_bars.PEOPLE_APPEARANCES.name]['k'] == 0


def _exclusion_ctx(tmp_path: Path, with_copy: bool) -> ve_ctx.Ctx:
    set_v = vin.load_set_v(_manifest(tmp_path))
    video = 'cv_a.ogv' if with_copy else 'cv_gone.ogv'
    api = _library(tmp_path, {'ia': COPIES['ia']})
    gets = api.gets
    photo = fx.tile('ph1', media_kind='photo')
    gets['/library/timeline/photos'] = {'photos': [fx.tile('ia'), photo], 'next_cursor': None}
    gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
    gets['/library/people'] = {'people': [{'person_id': 'p1'}], 'next_cursor': None}
    gets['/library/people/p1/photos'] = {'photos': [photo], 'next_cursor': None}
    gets['/library/search'] = fx.search_answer([])
    gets['/library/memories'] = {'memories': [], 'next_cursor': None}
    gets['/library/exclusions/r1'] = {'revision': 2}
    api.posts['/library/exclusions'] = {
        'rule': {'rule_id': 'r1', 'revision': 1},
        'sweep_job_id': None,
    }
    ctx = fx.make_ctx(api, set_v, tmp_path)
    row = {'video': video, 'label': 'X', 'start_s': 0.0, 'end_s': 4.0, 'stills': ['sx.jpg']}
    ctx.truth = fx.write_truth(tmp_path, 'people', [row])
    fx.write_truth(tmp_path, 'moments', [{'query_id': 'q', 'query': 'dog', 'spans': []}])
    return ctx


def test_exclusion_row_counts_a_derived_copy_of_the_excluded_persons_original(
    tmp_path: Path,
) -> None:
    rows = {r['bar']: r for r in ve_rows_search.row_exclusion(_exclusion_ctx(tmp_path, True))}
    leak = rows[ve_bars.EXCLUSION_HIDE_LEAKS.name]
    assert (leak['value'], leak['verdict'], leak['label_videos']) == (
        1,
        'fail',
        3,
    )  # ia shows; three copies


def test_exclusion_row_refuses_a_person_whose_originals_have_no_copy(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stop:
        ve_rows_search.row_exclusion(_exclusion_ctx(tmp_path, False))
    assert stop.value.code == 8


def _highlight_ctx(tmp_path: Path, stills: list[str]) -> ve_ctx.Ctx:
    set_v = vin.load_set_v(_manifest(tmp_path))
    api = _library(tmp_path, {'if0': COPIES['if0']})
    api.gets['/library/videos/if0'] = fx.detail(
        'film_00.mp4', folder='derived/av1', highlight={'start_s': 5.0, 'end_s': 8.0}
    )
    photo = fx.tile('ph1', media_kind='photo')
    api.gets['/library/timeline/photos'] = {'photos': [fx.tile('if0'), photo], 'next_cursor': None}
    api.gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
    api.gets['/library/people'] = {'people': [{'person_id': 'p1'}], 'next_cursor': None}
    api.gets['/library/people/p1/photos'] = {'photos': [photo], 'next_cursor': None}
    ctx = fx.make_ctx(api, set_v, tmp_path)
    ctx.run_ffmpeg = fx.FakeFfmpeg()
    row = {'video': 'film.mkv', 'label': 'X', 'start_s': 36.0, 'end_s': 40.0, 'stills': stills}
    ctx.truth = fx.write_truth(tmp_path, 'people', [row])
    return ctx


def _flag(tmp_path: Path) -> Any:
    sheet = (tmp_path / 'highlight_sheet.jsonl').read_text().splitlines()
    return json.loads(sheet[0])['in_excluded_span']


def test_a_highlight_of_a_cut_copy_is_checked_in_the_films_time(tmp_path: Path) -> None:
    ve_rows_judged.prepare_highlight(_highlight_ctx(tmp_path, ['sx.jpg']))
    assert _flag(tmp_path) is True  # 5-8 s of the cut is 35-38 s of the film; X is there 36-40


def test_a_highlight_has_no_excluded_flag_when_no_judged_person_is_grouped(tmp_path: Path) -> None:
    ve_rows_judged.prepare_highlight(_highlight_ctx(tmp_path, []))
    assert _flag(tmp_path) is None  # not 'false': nothing was checked


def test_every_text_row_carries_the_keys_the_report_prints(tmp_path: Path) -> None:
    planted = [{'video': 'cv_a.ogv', 'string': 'EXIT', 'start_s': 10.0, 'end_s': 14.0}]
    ctx = _text_ctx(tmp_path, planted, {'image_id': 'ia', 'moment': {'t_s': 11.0}})
    rows = ve_rows_search.row_text(ctx)
    assert all({'bar', 'verdict', 'value'} <= set(r) for r in rows)
    info = rows[1]
    assert (info['verdict'], info['value']) == ('info', 0.0)
