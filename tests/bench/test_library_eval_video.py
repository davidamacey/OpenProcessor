"""library_eval_video: the bars, the speed formulas and the rows up to storage, on small fixtures with a known answer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_ctx as ve_ctx,
    _video_eval_names as ve_names,
    _video_eval_rows_intake as ve_rows_intake,
    _video_eval_rows_play as ve_rows_play,
    _video_eval_rows_search as ve_rows_search,
    _video_rubrics as rub,
    _video_set_v_input as vin,
    library_eval_video as ev,
)
from tests.bench import _video_eval_fakes as fx


def _bars() -> list[ve_bars.Threshold]:
    return [v for v in vars(ve_bars).values() if isinstance(v, ve_bars.Threshold)]


# --- step 1: the pre-registered bars ---------------------------------------------------------------


def test_every_bar_names_its_source_line_in_the_chapter() -> None:
    bars = _bars()
    assert len(bars) >= 30
    for bar in bars:
        assert bar.source.startswith(
            ('chapters/14_video.md section 5', '14_video_rescope_deepstream.md section 7.2')
        ), bar.name
    assert len({b.name for b in bars}) == len(bars)


def test_the_registry_lists_every_bar_once() -> None:
    assert sorted(b.name for b in ve_bars.BARS) == sorted(b.name for b in _bars())


def test_bars_are_printed_before_anything_is_scored(capsys: pytest.CaptureFixture[str]) -> None:
    assert ev.main(['--bars']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert len(printed) == len(ve_bars.BARS)
    assert {'name', 'op', 'bar', 'source', 'min_n'} <= set(printed[0])


def test_moment_recall_bar_needs_the_sixty_queries_of_the_chapter() -> None:
    assert ve_bars.MOMENT_RECALL_RATIO.min_n == 60
    assert ve_bars.HIGHLIGHT_GOOD.min_n == 40


# --- step 2: formulas, verdicts, ingest, poster, decode, speed ----------------------------------------


@pytest.mark.parametrize(
    ('op', 'bar', 'value', 'expected'),
    [
        ('>=', 0.9, 0.9, 'pass'),
        ('>=', 0.9, 0.8999, 'fail'),
        ('<=', 6.0, 6.0, 'pass'),
        ('<=', 6.0, 6.01, 'fail'),
        ('==', 0.0, 0.0, 'pass'),
        ('==', 0.0, 1.0, 'fail'),
    ],
)
def test_threshold_judges_the_point_estimate(
    op: Any, bar: float, value: float, expected: str
) -> None:
    th = ve_bars.Threshold('t', op, bar, 'chapters/14_video.md section 5, test')
    assert ve_bars.judge_threshold(th, value)['verdict'] == expected


def test_a_sample_below_the_minimum_is_too_few_not_a_pass() -> None:
    th = ve_bars.Threshold('t', '>=', 0.8, 'chapters/14_video.md section 5, test', min_n=40)
    assert ve_bars.judge_threshold(th, 1.0, n=39)['verdict'] == 'too_few'
    assert ve_bars.judge_threshold(th, 1.0, n=40)['verdict'] == 'pass'


def test_a_value_that_could_not_be_computed_is_not_measured() -> None:
    th = ve_bars.Threshold('t', '>=', 0.8, 'chapters/14_video.md section 5, test')
    assert ve_bars.judge_threshold(th, None)['verdict'] == 'not_measured'


def test_a_rate_is_judged_on_its_point_and_reports_its_bounds() -> None:
    row = ve_bars.judge_rate(ve_bars.MOMENT_IN_SPAN, 17, 20)  # 0.85 exactly
    assert row['verdict'] == 'pass'
    assert row['value'] == pytest.approx(0.85)
    assert 0.0 < row['lower95'] < 0.85 < row['upper95'] <= 1.0


def test_ratio_of_the_share_bar() -> None:
    assert ve_bars.ratio(450.0, 500.0) == pytest.approx(0.9)
    assert ve_bars.ratio(1.0, 0.0) is None


def test_a_timing_under_load_above_the_bar_is_void_re_run_alone() -> None:
    ok = ve_bars.judge_threshold(ve_bars.ENGINE_SHARE_OF_NVDEC_CEILING, 0.95)
    loaded = ve_bars.void_under_load(ok, load_average=ve_bars.LOAD_AVERAGE_MAX + 0.1)
    assert loaded['verdict'] == 'void'
    assert loaded['note'] == 'void, re-run alone'
    assert ve_bars.void_under_load(ok, load_average=ve_bars.LOAD_AVERAGE_MAX)['verdict'] == 'pass'
    bad = ve_bars.judge_threshold(ve_bars.ENGINE_SHARE_OF_NVDEC_CEILING, 0.5)
    assert ve_bars.void_under_load(bad, load_average=99.0)['verdict'] == 'void'


def test_exit_code_orders_fail_before_incomplete() -> None:
    p = {'verdict': 'pass'}
    assert ve_bars.row_exit_code([p, p]) == 0
    assert ve_bars.row_exit_code([p, {'verdict': 'void'}]) == 3
    assert ve_bars.row_exit_code([p, {'verdict': 'not_measured'}]) == 3
    assert ve_bars.row_exit_code([{'verdict': 'too_few'}, {'verdict': 'fail'}]) == 1


# the ffmpeg side: argument lists and the files the filters write


def test_parse_ssim_all_takes_the_mean_of_the_frames() -> None:
    text = 'n:1 Y:0.99 U:0.99 V:0.99 All:0.96 (14.0)\nn:2 Y:0.9 U:0.9 V:0.9 All:0.94 (12.2)\n'
    assert rub.parse_ssim_all(text) == pytest.approx(0.95)
    assert rub.parse_ssim_all('') is None


def test_parse_luma_reads_the_yavg_lines_of_a_metadata_print_file() -> None:
    text = 'frame:0    pts:0       pts_time:0\nlavfi.signalstats.YAVG=123.466\n'
    assert rub.parse_luma(text) == pytest.approx(123.466)
    assert rub.parse_luma('frame:0 pts:0') is None


def test_the_filter_graphs_write_to_a_file_not_to_stderr(tmp_path: Path) -> None:
    a, b = tmp_path / 'a.jpg', tmp_path / 'b.png'
    assert f'ssim=stats_file={tmp_path / "s.txt"}' in rub.ssim_argv(a, b, tmp_path / 's.txt')[5]
    luma = rub.luma_argv(a, tmp_path / 'l.txt')
    assert 'signalstats' in luma[3]
    assert f'file={tmp_path / "l.txt"}' in luma[3]
    ref = rub.reference_frame_argv(a, 12.5, b)
    assert ref[:2] == ['-ss', '12.500000']  # microseconds: a millisecond can round past a frame
    # full chroma, not chroma at half the output width
    assert 'scale=360:-2:flags=bicubic+accurate_rnd+full_chroma_int' in ref


def test_a_failing_ffmpeg_raises_with_its_last_line() -> None:
    with pytest.raises(rub.FfmpegError):
        rub.run_ffmpeg('/nonexistent/ffmpeg', ['-version'])


# the storyboard check


@pytest.mark.parametrize(
    ('duration', 'tiles'), [(0.5, 1), (2.0, 1), (2.1, 2), (60.0, 30), (399.0, 200), (3600.0, 200)]
)
def test_expected_tile_count_is_min_200_ceil_duration_over_2(duration: float, tiles: int) -> None:
    assert ve_rows_intake.expected_tiles(duration) == tiles


def test_parse_xywh_reads_the_cue_payload() -> None:
    assert ve_rows_intake.parse_xywh('sheet_0.jpg#xywh=160,90,160,90') == (
        'sheet_0.jpg',
        160,
        90,
        160,
        90,
    )
    assert ve_rows_intake.parse_xywh('sheet_0.jpg') is None
    assert ve_rows_intake.parse_xywh('sheet_0.jpg#xywh=1,2,3') is None


def test_a_cue_must_lie_inside_a_ten_by_ten_sheet() -> None:
    assert ve_rows_intake.cue_inside_sheet(0, 0, 160, 90)
    assert ve_rows_intake.cue_inside_sheet(1440, 810, 160, 90)  # the last tile of a sheet
    assert not ve_rows_intake.cue_inside_sheet(1441, 810, 160, 90)
    assert not ve_rows_intake.cue_inside_sheet(1440, 811, 160, 90)
    assert not ve_rows_intake.cue_inside_sheet(1600, 0, 160, 90)  # the eleventh column
    assert not ve_rows_intake.cue_inside_sheet(0, 0, 0, 90)


def test_storyboard_check_counts_tiles_and_cues_outside() -> None:
    inside = [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    assert ve_rows_intake.check_storyboard(9.5, inside) == (True, 0)
    assert ve_rows_intake.check_storyboard(9.5, inside[:4]) == (False, 0)
    assert ve_rows_intake.check_storyboard(9.5, [*inside[:4], ('s0.jpg', 1600, 0, 160, 90)]) == (
        True,
        1,
    )


def test_a_manifest_missing_a_key_the_kit_reads_is_refused(tmp_path: Path) -> None:
    bad = fx.manifest(tmp_path, [{'id': 'a', 'file': 'a.mp4'}])
    with pytest.raises(SystemExit) as exc:
        vin.load_set_v(bad)
    assert exc.value.code == 8
    good = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    assert good.files[0].duration_s == 10.0


def test_ingest_row_fails_a_file_that_was_not_registered(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a'), fx.file_entry('b')]))
    api = fx.FakeApi(fx.library([fx.tile('i1')], {'i1': 'a.mp4'}))
    rows = ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
    failed = next(r for r in rows if r['bar'] == ve_bars.INGEST_FAILED_FILES.name)
    assert (failed['verdict'], failed['value']) == ('fail', 1)


def test_ingest_row_refuses_an_erased_video_that_came_back(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    api = fx.FakeApi(fx.library([fx.tile('i1'), fx.tile('i2')], {'i1': 'a.mp4', 'i2': 't.mp4'}))
    ctx = fx.make_ctx(api, set_v, tmp_path, measurements={'erased': ['t.mp4']})
    rows = ve_rows_intake.row_ingest(ctx)
    tomb = next(r for r in rows if r['bar'] == ve_bars.INGEST_TOMBSTONES_REGISTERED.name)
    assert (tomb['verdict'], tomb['value']) == ('fail', 1)


def test_ingest_row_checks_the_code_a_crafted_file_is_refused_with(tmp_path: Path) -> None:
    crafted = fx.file_entry('c', kind='crafted_bad', refusal_code='video_unreadable')
    set_v = vin.load_set_v(fx.manifest(tmp_path, [crafted]))
    gets = fx.library([fx.tile('i1')], {'i1': 'c.mp4'})
    gets['/jobs/h1'] = {'status': 'completed'}
    gets['/library/health_report'] = {'findings': [], 'next_cursor': None}
    posts = {'/library/health_report/run': {'id': 'h1'}}
    gets['/library/videos/i1'] = fx.detail(
        'c.mp4', analysis={'state': 'refused', 'refusal': 'video_codec'}
    )
    row = next(
        r
        for r in ve_rows_intake.row_ingest(fx.make_ctx(fx.FakeApi(gets, posts), set_v, tmp_path))
        if r['bar'] == ve_bars.INGEST_REFUSAL_CODE_WRONG.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)
    gets['/library/videos/i1'] = fx.detail(
        'c.mp4', analysis={'state': 'refused', 'refusal': 'video_unreadable'}
    )
    row = next(
        r
        for r in ve_rows_intake.row_ingest(fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ve_bars.INGEST_REFUSAL_CODE_WRONG.name
    )
    assert row['verdict'] == 'pass'


def test_ingest_row_a_rescan_that_adds_an_item_fails(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    api = fx.FakeApi(fx.library([fx.tile('i1')], {'i1': 'a.mp4'}))
    after = {'photos': [fx.tile('i1'), fx.tile('i2')], 'next_cursor': None}
    api.gets['/library/timeline/photos'] = [{'photos': [fx.tile('i1')], 'next_cursor': None}, after]
    ctx = fx.make_ctx(api, set_v, tmp_path, rescan=lambda: None)
    row = next(
        r
        for r in ve_rows_intake.row_ingest(ctx)
        if r['bar'] == ve_bars.INGEST_RESCAN_NEW_ITEMS.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_ingest_row_without_a_rescan_hook_does_not_pass_the_rescan_bar(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    api = fx.FakeApi(fx.library([fx.tile('i1')], {'i1': 'a.mp4'}))
    row = next(
        r
        for r in ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
        if r['bar'] == ve_bars.INGEST_RESCAN_NEW_ITEMS.name
    )
    assert row['verdict'] == 'not_measured'


def test_ingest_row_an_item_without_date_length_or_poster_fails(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    gets = fx.library([fx.tile('i1', duration_s=None)], {'i1': 'a.mp4'})
    row = next(
        r
        for r in ve_rows_intake.row_ingest(fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ve_bars.INGEST_INCOMPLETE_ITEMS.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_ingest_row_a_live_still_without_its_clip_fails(tmp_path: Path) -> None:
    pairs = fx.file_entry('s', kind='live_still', live_clip='m.mov') | {'file': 's.jpg'}
    set_v = vin.load_set_v(fx.manifest(tmp_path, [pairs]))
    gets = fx.library([fx.tile('i1', media_kind='photo', motion_url=None)], {})
    gets['/library/photos/i1'] = {'file_name': 's.jpg'}
    row = next(
        r
        for r in ve_rows_intake.row_ingest(fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ve_bars.INGEST_LIVE_PAIRS_MISSING.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


# the poster row (the ffmpeg steps are injected, no child runs)


def test_poster_row_fails_a_dark_or_dissimilar_poster(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    texts = {'/library/videos/i1/storyboard.vtt': 'WEBVTT'}
    ctx = fx.make_ctx(
        fx.FakeApi(gets),
        set_v,
        tmp_path,
        fetch=fx.FakeFetch(texts),
        frame_checks=lambda *a: rub.PosterMeasure(0.90, 0, 12.0, 120.0),
    )
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}
    assert rows[ve_bars.POSTER_SSIM.name]['verdict'] == 'fail'
    assert rows[ve_bars.POSTER_LUMA_MIN.name]['verdict'] == 'fail'
    assert rows[ve_bars.POSTER_LUMA_MAX.name]['verdict'] == 'pass'
    assert rows[ve_bars.STORYBOARD_TILES_WRONG.name]['verdict'] == 'pass'  # 10 s -> 5 tiles


def test_poster_row_counts_an_analysed_video_with_no_poster(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    gets['/library/videos/i1'] = fx.detail('a.mp4', poster_url=None)
    fetch = fx.FakeFetch({'/library/videos/i1/storyboard.vtt': 'WEBVTT'})
    ctx = fx.make_ctx(
        fx.FakeApi(gets),
        set_v,
        tmp_path,
        fetch=fetch,
        frame_checks=lambda *a: rub.PosterMeasure(1.0, 0, 100.0, 120.0),
    )
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ve_rows_intake.row_poster(ctx)}
    assert rows[ve_bars.POSTER_MISSING.name]['verdict'] == 'fail'


# the command line


def test_help_lists_every_row_of_this_step(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    out = capsys.readouterr().out
    for row in ('ingest', 'poster', 'engine', 'objects', 'transcript'):
        assert row in out


def test_check_names_reports_what_the_contract_lacks() -> None:
    contract: dict[str, Any] = {'paths': {}, 'components': {'schemas': {}}}
    models: dict[str, Any] = {
        'components': {'schemas': {'VideoDetail': {'properties': {'file_name': {}}}}}
    }
    missing = ve_names.check_names(contract, models)
    assert any('VideoDetail.poster_url' in m for m in missing)
    assert not any('VideoDetail.file_name' in m for m in missing)


def test_check_names_reads_the_models_file_beside_the_routes_file() -> None:
    root = Path(__file__).resolve().parents[2] / 'contracts' / 'openapi'
    contract = json.loads((root / 'curation.json').read_text())
    models = json.loads((root / 'library_models.json').read_text())
    assert [m for m in ve_names.check_names(contract, models) if not m.startswith('/')] == []
    routes_only = {'paths': contract['paths']}
    owed = ve_names.check_names(routes_only)
    assert any(m.startswith('VideoAnalysis.') for m in owed)
    assert [m for m in ve_names.check_names(routes_only, models) if not m.startswith('/')] == []


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs the ffmpeg CLI on the PATH')
def test_the_filters_write_what_the_parsers_read(tmp_path: Path) -> None:
    """A tiny synthetic picture through the real ssim and signalstats filters: identical pictures score 1."""
    pic = tmp_path / 'p.png'
    rub.run_ffmpeg(
        'ffmpeg', ['-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=1', '-frames:v', '1', str(pic)]
    )
    ssim_file, luma_file = tmp_path / 'ssim.txt', tmp_path / 'luma.txt'
    rub.run_ffmpeg('ffmpeg', rub.ssim_argv(pic, pic, ssim_file))
    rub.run_ffmpeg('ffmpeg', rub.luma_argv(pic, luma_file))
    assert rub.parse_ssim_all(ssim_file.read_text()) == pytest.approx(1.0)
    assert 16.0 < (rub.parse_luma(luma_file.read_text()) or 0.0) < 235.0


# --- step 3: moments, text, people, exclusions, captions ------------------------------------------------


def test_recall_at_k_counts_relevant_over_the_smaller_of_k_and_the_relevant() -> None:
    assert ve_rows_search.recall_at_k(['a', 'x', 'b'], {'a', 'b'}, 10) == 1.0
    assert ve_rows_search.recall_at_k(['x', 'y', 'a'], {'a', 'b'}, 2) == 0.0
    assert (
        ve_rows_search.recall_at_k(['a'], {'a', 'b', 'c'}, 1) == 1.0
    )  # k caps what could be found
    assert ve_rows_search.recall_at_k(['a'], set(), 10) is None


def test_a_moment_three_seconds_outside_its_span_fails_and_two_is_the_edge() -> None:
    spans = [(10.0, 20.0)]
    assert ve_rows_search.in_span(22.0, spans, ve_rows_search.MOMENT_SLACK_S)
    assert not ve_rows_search.in_span(23.0, spans, ve_rows_search.MOMENT_SLACK_S)
    assert not ve_rows_search.in_span(7.9, spans, ve_rows_search.MOMENT_SLACK_S)


def test_track_purity_is_the_share_of_judged_frames_with_the_majority_letter() -> None:
    frames = [{'t_s': float(t), 'people': ['a'] if t < 98 else ['b']} for t in range(100)]
    assert ve_rows_search.track_purity(0.0, 100.0, frames) == (0.98, 100)
    assert not ve_bars._passes('>=', 0.98, ve_bars.PEOPLE_PURITY.bar)
    assert ve_rows_search.track_purity(0.0, 98.0, frames) == (1.0, 98)
    assert ve_bars._passes('>=', 1.0, ve_bars.PEOPLE_PURITY.bar)
    assert ve_rows_search.track_purity(200.0, 210.0, frames) is None  # no judged frame: not counted


def test_an_appearance_is_found_when_served_spans_cover_half_of_it() -> None:
    row = {'start_s': 10.0, 'end_s': 20.0}
    assert ve_rows_search.appearance_found(row, [('p1', 15.0, 40.0)])
    assert not ve_rows_search.appearance_found(row, [('p1', 16.0, 40.0)])
    assert not ve_rows_search.appearance_found(row, [('p1', 10.0, 20.0)], person='p2')


def test_match_person_takes_the_person_holding_most_stills() -> None:
    assert (
        ve_rows_search.match_person({'s1', 's2'}, {'p1': {'s1'}, 'p2': {'s1', 's2', 'x'}}) == 'p2'
    )
    assert ve_rows_search.match_person({'s1'}, {'p1': {'x'}}) is None


def test_a_webvtt_cue_two_ms_off_fails_and_one_ms_passes() -> None:
    truth = [(1.0, 2.0, 'hello')]
    assert ve_rows_search.compare_cues(truth, [(1.001, 2.0, 'hello')]) == 0
    assert ve_rows_search.compare_cues(truth, [(1.002, 2.0, 'hello')]) == 1
    assert ve_rows_search.compare_cues(truth, []) == 1  # a missing cue counts


def test_cue_text_is_compared_with_whitespace_collapsed_and_stripped_on_both_sides() -> None:
    truth = [(1.0, 2.0, 'Go! Move  your asses! ')]
    assert ve_rows_search.compare_cues(truth, [(1.0, 2.0, 'Go! Move your asses!')]) == 0
    assert ve_rows_search.compare_cues([(1.0, 2.0, 'a b')], [(1.0, 2.0, ' a\n b ')]) == 0
    assert ve_rows_search.compare_cues(truth, [(1.0, 2.0, 'Go! Move your asses')]) == 1
    assert ve_rows_search.compare_cues(truth, [(1.5, 2.0, 'Go! Move your asses!')]) == 1
    two = [(1.0, 2.0, 'a '), (3.0, 4.0, 'b ')]
    assert ve_rows_search.compare_cues(two, []) == 2


def test_probe_words_are_the_words_no_other_video_has() -> None:
    texts = {'a.mp4': 'The quick fox jumps over lazy dogs', 'b.mp4': 'The quick brown bears'}
    probes = ve_rows_search.probe_words(texts)
    assert 'brown' in probes['b.mp4']
    assert 'quick' not in probes['b.mp4']
    assert 'quick' not in probes['a.mp4']
    assert 'jumps' in probes['a.mp4']


def test_probe_words_keep_an_accented_word_whole() -> None:
    texts = {'a.mp4': "C'est bientôt fini, mon café", 'b.mp4': 'Nothing else here'}
    probes = ve_rows_search.probe_words(texts)
    assert 'bientôt' in probes['a.mp4']
    assert 'bient' not in probes['a.mp4']


def test_load_truth_stops_on_a_missing_file_or_key(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    with pytest.raises(SystemExit) as exc:
        vin.truth_rows(tmp_path, set_v, 'moments')
    assert exc.value.code == 8


def test_truth_rows_read_dv14s_truth_folder(tmp_path: Path) -> None:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    fx.write_truth(
        tmp_path,
        'moments',
        [
            {
                'query_id': 'q',
                'query': 'dog',
                'spans': [{'video': 'a.mp4', 'start_s': 4.0, 'end_s': 6.0}],
            }
        ],
    )
    assert vin.truth_rows(tmp_path, set_v, 'moments') == [
        {
            'query_id': 'q',
            'query': 'dog',
            'spans': [{'video': 'a.mp4', 'start_s': 4.0, 'end_s': 6.0}],
        }
    ]
    fx.write_truth(tmp_path, 'frames', [{'video': 'a.mp4', 't_s': 4.0, 'file': ''}])
    assert vin.truth_rows(tmp_path, set_v, 'frames') == [
        {'video': 'a.mp4', 't_s': 4.0, 'file': 'frames/a/00003.jpg'}
    ]
    fx.write_truth(
        tmp_path, 'people', [{'video': 'a.mp4', 'label': 'A', 'start_s': 0.0, 'end_s': 2.0}]
    )
    (person,) = vin.truth_rows(tmp_path, set_v, 'people')
    assert (person['label'], person['live_action'], person['stills']) == ('a.mp4:A', True, [])


def _moment_ctx(
    tmp_path: Path,
    main_tiles: list[dict[str, Any]],
    ref_tiles: list[dict[str, Any]] | None,
    n_queries: int = 60,
) -> ve_ctx.Ctx:
    truth = fx.write_truth(
        tmp_path,
        'moments',
        [
            {
                'query_id': f'q{i}',
                'query': f'dog {i}',
                'spans': [{'video': 'a.mp4', 'start_s': 4.0, 'end_s': 6.0}],
            }
            for i in range(n_queries)
        ],
    )
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    gets['/library/search'] = fx.search_answer(main_tiles)
    ctx = fx.make_ctx(fx.FakeApi(gets), None, tmp_path)
    ctx.truth = truth
    if ref_tiles is not None:
        ref_gets = {'/library/search': fx.search_answer(ref_tiles)}
        ctx.ref_api = fx.FakeApi(ref_gets)
        ctx.reference_map = tmp_path / 'ref.json'
        ctx.reference_map.write_text(json.dumps({'r1': 'a.mp4'}))
    return ctx


def test_moments_row_compares_video_recall_with_the_photo_reference(tmp_path: Path) -> None:
    hit = [{'image_id': 'i1', 'moment': {'t_s': 5.0}}]
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_moments(_moment_ctx(tmp_path, hit, [{'image_id': 'r1'}]))
    }
    assert rows[ve_bars.MOMENT_RECALL_RATIO.name]['verdict'] == 'pass'
    assert rows[ve_bars.MOMENT_IN_SPAN.name]['verdict'] == 'pass'


def test_moments_row_fails_a_video_arm_that_finds_less_than_the_reference(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_moments(_moment_ctx(tmp_path, [], [{'image_id': 'r1'}]))
    }
    row = rows[ve_bars.MOMENT_RECALL_RATIO.name]
    assert (row['verdict'], row['value']) == ('fail', 0.0)


def test_moments_row_fails_a_served_moment_three_seconds_outside_the_span(tmp_path: Path) -> None:
    late = [{'image_id': 'i1', 'moment': {'t_s': 9.1}}]  # span 4 to 6, slack 2
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_moments(_moment_ctx(tmp_path, late, [{'image_id': 'r1'}]))
    }
    assert rows[ve_bars.MOMENT_IN_SPAN.name]['verdict'] == 'fail'


def test_moments_row_without_a_reference_does_not_pass_the_ratio(tmp_path: Path) -> None:
    hit = [{'image_id': 'i1', 'moment': {'t_s': 5.0}}]
    rows = {r['bar']: r for r in ve_rows_search.row_moments(_moment_ctx(tmp_path, hit, None))}
    assert rows[ve_bars.MOMENT_RECALL_RATIO.name]['verdict'] == 'not_measured'


def test_moments_row_with_fewer_than_sixty_queries_is_too_few(tmp_path: Path) -> None:
    hit = [{'image_id': 'i1', 'moment': {'t_s': 5.0}}]
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_moments(
            _moment_ctx(tmp_path, hit, [{'image_id': 'r1'}], n_queries=59)
        )
    }
    assert rows[ve_bars.MOMENT_RECALL_RATIO.name]['verdict'] == 'too_few'


def test_prepare_moments_ingests_the_judged_frames_as_photos_and_maps_them(tmp_path: Path) -> None:
    truth = fx.write_truth(
        tmp_path,
        'frames',
        [
            {'video': 'a.mp4', 't_s': 0.0, 'file': 'f/a_0.jpg'},
            {'video': 'b.mp4', 't_s': 2.0, 'file': 'f/b_2.jpg'},
        ],
    )
    counter = iter(['r1', 'r2'])
    api = fx.FakeApi(
        {}, {'/ingest/image': lambda body: {'status': 'success', 'image_id': next(counter)}}
    )
    ctx = fx.make_ctx(api, None, tmp_path)
    ctx.truth = truth
    ctx.project, ctx.ingest_root = 'ref', '/data/truth'
    assert ve_rows_search.prepare_moments(ctx) == 0
    assert json.loads((tmp_path / 'reference_ref.json').read_text()) == {
        'r1': 'a.mp4',
        'r2': 'b.mp4',
    }
    assert api.calls[0][2]['path'] == '/data/truth/frames/a/00001.jpg'


def test_text_row_needs_the_moment_within_two_seconds(tmp_path: Path) -> None:
    planted = fx.file_entry('a', text_spans=[{'text': 'EXIT 42', 'start_s': 10.0, 'end_s': 14.0}])
    set_v = vin.load_set_v(fx.manifest(tmp_path, [planted]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    gets['/library/search'] = fx.search_answer([{'image_id': 'i1', 'moment': {'t_s': 15.5}}])
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)
    ctx.truth = fx.write_truth(
        tmp_path, 'text', [{'video': 'a.mp4', 'string': 'x', 'start_s': 0.0, 'end_s': 1.0}]
    )
    assert ve_rows_search.row_text(ctx)[0]['verdict'] == 'pass'
    gets['/library/search'] = fx.search_answer([{'image_id': 'i1', 'moment': {'t_s': 17.0}}])
    row = ve_rows_search.row_text(ctx)[0]
    assert (row['verdict'], row['found_any_moment']) == ('fail', 1)


def _tracks_of(persons: list[dict[str, Any]]) -> dict[str, Any]:
    tracks = [
        {'track_no': n, 'person_id': p['person_id'], 'start_s': sp['start_s'], 'end_s': sp['end_s']}
        for n, (p, sp) in enumerate((p, sp) for p in persons for sp in p['spans'])
    ]
    return {'image_id': 'i1', 'tracks': tracks, 'next_cursor': None, 'note': ''}


def _people_ctx(tmp_path: Path, persons: list[dict[str, Any]]) -> ve_ctx.Ctx:
    rows = [
        {
            'video': 'a.mp4',
            'label': 'X',
            'start_s': 0.0,
            'end_s': 10.0,
            'live_action': True,
            'stills': ['sx.jpg'],
        },
        {
            'video': 'a.mp4',
            'label': 'Y',
            'start_s': 20.0,
            'end_s': 30.0,
            'live_action': True,
            'stills': [],
        },
    ]
    gets = fx.library([fx.tile('i1'), fx.tile('ph1', media_kind='photo')], {'i1': 'a.mp4'})
    gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
    gets['/library/videos/i1/people'] = {'people': persons}
    gets['/library/videos/i1/face_tracks'] = _tracks_of(persons)
    gets['/library/people'] = {'people': [{'person_id': 'p1'}], 'next_cursor': None}
    gets['/library/people/p1/photos'] = {
        'photos': [
            {'image_id': 'ph1', 'media_kind': 'photo'},
            {'image_id': 'i1', 'media_kind': 'video'},
        ],
        'next_cursor': None,
    }
    gets['/library/people/p1'] = {'face_count': 2}
    ctx = fx.make_ctx(fx.FakeApi(gets), None, tmp_path)
    ctx.truth = fx.write_truth(tmp_path, 'people', rows)
    return ctx


def _span(s: float, e: float) -> dict[str, float]:
    return {'start_s': s, 'end_s': e}


def test_people_row_fails_a_track_that_holds_two_judged_people(tmp_path: Path) -> None:
    mixed = [{'person_id': 'p1', 'spans': [_span(0, 30)]}]  # one track over X's and Y's frames
    rows = {r['bar']: r for r in ve_rows_search.row_people(_people_ctx(tmp_path, mixed))}
    assert rows[ve_bars.PEOPLE_PURITY.name]['verdict'] == 'fail'
    assert rows[ve_bars.PEOPLE_PURITY.name]['min_track_purity'] == pytest.approx(0.5)


def test_people_row_passes_clean_persons_that_join_the_stills_person(tmp_path: Path) -> None:
    clean = [
        {'person_id': 'p1', 'spans': [_span(0, 10)]},
        {'person_id': 'p2', 'spans': [_span(20, 30)]},
    ]
    rows = {r['bar']: r for r in ve_rows_search.row_people(_people_ctx(tmp_path, clean))}
    assert rows[ve_bars.PEOPLE_PURITY.name]['value'] == 1.0
    assert rows[ve_bars.PEOPLE_APPEARANCES.name]['value'] == 1.0
    assert rows[ve_bars.PEOPLE_JOIN.name]['value'] == 1.0
    assert rows[ve_bars.PEOPLE_COUNT_MISMATCH.name]['verdict'] == 'pass'  # 1 still + 1 exemplar = 2


def test_people_row_a_face_count_not_stills_plus_exemplars_fails(tmp_path: Path) -> None:
    clean = [{'person_id': 'p1', 'spans': [_span(0, 10)]}]
    ctx = _people_ctx(tmp_path, clean)
    ctx.api.gets['/library/people/p1'] = {'face_count': 5}  # a non-exemplar face counted
    rows = {r['bar']: r for r in ve_rows_search.row_people(ctx)}
    assert (
        rows[ve_bars.PEOPLE_COUNT_MISMATCH.name]['verdict'],
        rows[ve_bars.PEOPLE_COUNT_MISMATCH.name]['value'],
    ) == ('fail', 1)


def test_people_row_counts_the_exemplars_in_every_video_the_person_is_in(tmp_path: Path) -> None:
    # a Live Photo or motion clip is a video of the library that is no copy of a judged original; its
    # exemplar of the person is a face the person holds all the same
    clean = [{'person_id': 'p1', 'spans': [_span(0, 10)]}]
    ctx = _people_ctx(tmp_path, clean)
    ctx.api.gets['/library/people/p1/photos']['photos'].append(
        {'image_id': 'clip1', 'media_kind': 'video'}
    )
    ctx.api.gets['/library/videos/clip1/people'] = {
        'people': [{'person_id': 'p1', 'spans': [_span(0, 2), _span(4, 6)]}]
    }
    ctx.api.gets['/library/people/p1'] = {'face_count': 4}  # 1 still + 1 + 2 exemplars
    rows = {r['bar']: r for r in ve_rows_search.row_people(ctx)}
    assert rows[ve_bars.PEOPLE_COUNT_MISMATCH.name]['verdict'] == 'pass'


def test_people_row_a_missed_appearance_fails_the_rate(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_people(
            _people_ctx(tmp_path, [{'person_id': 'p1', 'spans': [_span(0, 10)]}])
        )
    }
    assert rows[ve_bars.PEOPLE_APPEARANCES.name]['value'] == 0.5
    assert rows[ve_bars.PEOPLE_APPEARANCES.name]['verdict'] == 'fail'


def _exclusion_ctx(
    tmp_path: Path, timeline_tiles: list[dict[str, Any]], memory_items: list[dict[str, Any]]
) -> ve_ctx.Ctx:
    ctx = _people_ctx(tmp_path, [])
    fx.write_truth(tmp_path, 'moments', [{'query_id': 'q', 'query': 'dog', 'spans': []}])
    gets = ctx.api.gets
    gets.update(fx.library(timeline_tiles, {'i1': 'a.mp4', 'i2': 'b.mp4', 'ph1': 'sx.jpg'}))
    gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
    gets['/library/videos/i1/people'] = {'people': []}
    gets['/library/search'] = fx.search_answer([])
    gets['/library/memories'] = {'memories': [{'memory_id': 'm1'}], 'next_cursor': None}
    gets['/library/memories/m1/timeline'] = {'timeline': {'items': memory_items}}
    gets['/library/exclusions/r1'] = {'revision': 2}
    ctx.api.posts['/library/exclusions'] = {
        'rule': {'rule_id': 'r1', 'revision': 1},
        'sweep_job_id': None,
    }
    return ctx


def test_exclusion_row_passes_when_no_video_of_the_person_shows_anywhere(tmp_path: Path) -> None:
    tiles = [fx.tile('i2'), fx.tile('ph1', media_kind='photo')]  # b.mp4 holds nobody judged
    ctx = _exclusion_ctx(tmp_path, tiles, [{'image_id': 'i2'}])
    rows = {r['bar']: r for r in ve_rows_search.row_exclusion(ctx)}
    assert rows[ve_bars.EXCLUSION_HIDE_LEAKS.name]['verdict'] == 'pass'
    assert rows[ve_bars.EXCLUSION_BLOCK_LEAKS.name]['verdict'] == 'pass'
    levels = [c[2] for c in ctx.api.calls if c[0] == 'POST' and c[1] == '/library/exclusions']
    assert levels[0]['level'] == 'hide'


def test_exclusion_row_a_leak_of_one_video_in_a_view_or_a_memory_fails(tmp_path: Path) -> None:
    ctx = _exclusion_ctx(
        tmp_path, [fx.tile('i1'), fx.tile('ph1', media_kind='photo')], [{'image_id': 'i2'}]
    )
    rows = {r['bar']: r for r in ve_rows_search.row_exclusion(ctx)}
    assert (
        rows[ve_bars.EXCLUSION_HIDE_LEAKS.name]['verdict'],
        rows[ve_bars.EXCLUSION_HIDE_LEAKS.name]['value'],
    ) == ('fail', 1)
    ctx = _exclusion_ctx(
        tmp_path, [fx.tile('i2'), fx.tile('ph1', media_kind='photo')], [{'image_id': 'i1'}]
    )
    photos = [fx.tile('i2'), fx.tile('ph1', media_kind='photo')]
    shown = {'photos': photos, 'next_cursor': None}
    everything = {'photos': [fx.tile('i1'), *photos], 'next_cursor': None}
    ctx.api.gets['/library/timeline/photos'] = [
        everything,
        shown,
    ]  # the second read is the view under the rule
    rows = {r['bar']: r for r in ve_rows_search.row_exclusion(ctx)}
    assert (
        rows[ve_bars.EXCLUSION_BLOCK_LEAKS.name]['verdict'],
        rows[ve_bars.EXCLUSION_BLOCK_LEAKS.name]['value'],
    ) == ('fail', 2)  # both levels


def test_exclusion_row_without_any_memory_shot_is_too_few_not_a_pass(tmp_path: Path) -> None:
    ctx = _exclusion_ctx(tmp_path, [fx.tile('i2'), fx.tile('ph1', media_kind='photo')], [])
    rows = {r['bar']: r for r in ve_rows_search.row_exclusion(ctx)}
    assert rows[ve_bars.EXCLUSION_BLOCK_LEAKS.name]['verdict'] == 'too_few'


def test_exclusion_row_switches_the_rule_off_again(tmp_path: Path) -> None:
    ctx = _exclusion_ctx(
        tmp_path, [fx.tile('i2'), fx.tile('ph1', media_kind='photo')], [{'image_id': 'i2'}]
    )
    ve_rows_search.row_exclusion(ctx)
    patches = [c[2] for c in ctx.api.calls if c[0] == 'PATCH']
    assert patches[-1] == {'enabled': False, 'expected_revision': 2}


def _caption_ctx(tmp_path: Path, served: list[vin.Cue]) -> ve_ctx.Ctx:
    entry = fx.file_entry('a') | {
        'caption_truth': [('embedded', [(1.0, 2.0, 'zebra crossing ahead')])]
    }
    set_v = vin.load_set_v(fx.manifest(tmp_path, [entry]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    gets['/library/videos/i1'] = fx.detail(
        'a.mp4', captions=[{'source': 'embedded', 'caption_id': 'c1'}]
    )
    gets['/library/search'] = fx.search_answer([{'image_id': 'i1'}])
    fetch = fx.FakeFetch({'/library/videos/i1/captions/c1.vtt': 'WEBVTT'})
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path, fetch=fetch)
    ctx.vtt_cues = lambda text: served
    return ctx


def test_captions_row_passes_equal_cues_and_finds_their_words(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_captions(
            _caption_ctx(tmp_path, [(1.0, 2.0, 'zebra crossing ahead')])
        )
    }
    assert rows[ve_bars.CAPTION_CUE_MISMATCHES.name]['verdict'] == 'pass'
    assert rows[ve_bars.CAPTION_WORDS_FOUND.name]['verdict'] == 'pass'


def test_captions_row_fails_a_cue_two_milliseconds_off(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ve_rows_search.row_captions(
            _caption_ctx(tmp_path, [(1.002, 2.0, 'zebra crossing ahead')])
        )
    }
    assert (
        rows[ve_bars.CAPTION_CUE_MISMATCHES.name]['verdict'],
        rows[ve_bars.CAPTION_CUE_MISMATCHES.name]['value'],
    ) == ('fail', 1)


def test_captions_row_counts_a_source_the_library_does_not_serve(tmp_path: Path) -> None:
    ctx = _caption_ctx(tmp_path, [])
    ctx.api.gets['/library/videos/i1'] = fx.detail('a.mp4', captions=[])
    row = next(
        r
        for r in ve_rows_search.row_captions(ctx)
        if r['bar'] == ve_bars.CAPTION_CUE_MISMATCHES.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_the_vtt_reader_parses_a_real_file_when_webvtt_is_installed() -> None:
    pytest.importorskip('webvtt')
    cues = ve_rows_search.vtt_cues('WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nhello\n')
    assert cues == [(1.0, 2.5, 'hello')]


def test_help_lists_the_search_and_people_rows(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    out = capsys.readouterr().out
    for row in ('moments', 'text', 'people', 'exclusion', 'captions', '--prepare', '--truth'):
        assert row in out


# --- step 4: playback, motion, trim, storage ----------------------------------------------------------------


@pytest.mark.parametrize(
    ('cls', 'container', 'audio', 'profile', 'mode'),
    [
        ('h264_1080p', 'mp4', 'aac', 'chrome', 'direct'),
        ('h264_1080p', 'mp4', 'aac', 'firefox', 'direct'),
        ('hevc_4k_10bit', 'mp4', 'aac', 'chrome', 'direct'),
        ('hevc_4k_10bit', 'mp4', 'aac', 'firefox', 'transcode'),
        # a .mov is served as video/mp4 (the same ISO base media boxes): a browser that decodes the codec plays it
        ('hevc_4k_10bit', 'mov', 'aac', 'safari', 'direct'),
        ('h264_1080p', 'mov', 'mp3', 'chrome', 'direct'),
        # sound no browser decodes in MP4 (PCM) is re-encoded in a copy of the picture
        ('h264_1080p', 'mov', 'pcm_s16le', 'chrome', 'remux'),
        ('h264_1080p', 'mov', 'pcm_s16le', 'safari', 'remux'),
        ('hevc_4k_10bit', 'mov', 'pcm_s16le', 'firefox', 'transcode'),
        ('av1', 'mp4', 'aac', 'safari', 'transcode'),
        ('av1', 'mp4', 'aac', 'firefox', 'direct'),
        ('prores', 'mov', None, 'chrome', 'transcode'),
        ('prores', 'mov', None, 'safari', 'transcode'),
        # chapter 14 accepts ISO base media only: WebM, Ogg and Matroska files have no container stored
        ('vp8_480p', 'webm', 'vorbis', 'chrome', 'none'),
        ('theora_480p', 'ogv', 'vorbis', 'firefox', 'none'),
        ('h264_1080p', 'mkv', 'ac3', 'safari', 'none'),
    ],
)
def test_expected_mode_per_codec_class_and_browser(
    cls: str, container: str, audio: str | None, profile: str, mode: str
) -> None:
    prof = next(p for p in ve_rows_play.PROFILES if p.name == profile)
    assert ve_rows_play.expected_mode(cls, container, prof, audio) == mode


def test_a_probe_is_supported_when_its_codec_family_is_decoded() -> None:
    probes: list[dict[str, Any]] = [
        {'key': 'original', 'video': {'content_type': 'video/mp4; codecs="hvc1.2.4.L153.B0"'}},
        {'key': 'remux', 'video': {'content_type': 'video/mp4; codecs="hvc1.2.4.L153.B0"'}},
        {'key': 'transcode', 'video': {'content_type': 'video/mp4; codecs="avc1.640028"'}},
        {'key': 'extra', 'video': None},
    ]
    chrome, firefox = ve_rows_play.PROFILES[0], ve_rows_play.PROFILES[1]
    assert ve_rows_play.probe_support(chrome, probes) == ['original', 'remux', 'transcode']
    assert ve_rows_play.probe_support(firefox, probes) == ['transcode']
    assert ve_rows_play.content_type_family('video/mp4; codecs="av01.0.08M.08"') == 'av1'
    assert ve_rows_play.content_type_family('video/mp4') is None


def test_a_probe_with_sound_no_browser_decodes_in_mp4_is_not_supported() -> None:
    def probe(key: str, audio: str | None) -> dict[str, Any]:
        return {
            'key': key,
            'video': {'content_type': 'video/mp4; codecs="avc1.640028"'},
            'audio': None if audio is None else {'content_type': f'audio/mp4; codecs="{audio}"'},
        }

    chrome = ve_rows_play.PROFILES[0]
    probes = [
        probe('original', 'pcm_s16le'),
        probe('remux', 'mp4a.40.2'),
        probe('transcode', None),
        probe('extra', 'mp4a.6B'),
        probe('opus', 'opus'),
    ]
    assert ve_rows_play.probe_support(chrome, probes) == ['remux', 'transcode', 'extra', 'opus']


def _probe(key: str, codec: str) -> dict[str, Any]:
    return {'key': key, 'video': {'content_type': f'video/mp4; codecs="{codec}"'}}


def _playback_ctx(tmp_path: Path, served: Any, cls: str = 'hevc_4k_10bit') -> ve_ctx.Ctx:
    entry = fx.file_entry('a', codec_class=cls)
    set_v = vin.load_set_v(fx.manifest(tmp_path, [entry]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    probes: list[dict[str, Any]] = [
        _probe('original', 'hvc1.2.4.L153.B0'),
        _probe('remux', 'hvc1.2.4.L153.B0'),
        _probe('transcode', 'avc1.640028'),
    ]
    gets['/library/videos/i1'] = fx.detail('a.mp4', probe_types=probes)
    gets['/library/videos/i1/playback'] = lambda params: served(params['supported'])
    return fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)


def _decision(supported: list[str]) -> dict[str, Any]:
    mode = {'original': 'direct', 'remux': 'remux', 'transcode': 'transcode'}[supported[0]]
    return {'mode': mode, 'state': 'ready', 'url': '/u'}


def test_playback_row_passes_when_the_server_follows_the_table(tmp_path: Path) -> None:
    row = next(
        r
        for r in ve_rows_play.row_playback(_playback_ctx(tmp_path, _decision))
        if r['bar'] == ve_bars.PLAYBACK_MODE_WRONG.name
    )
    assert (row['verdict'], row['n']) == ('pass', 3)


def test_playback_row_fails_a_direct_play_the_browser_cannot_decode(tmp_path: Path) -> None:
    def always_direct(supported: list[str]) -> dict[str, Any]:
        return {'mode': 'direct', 'state': 'ready', 'url': '/u'}

    row = next(
        r
        for r in ve_rows_play.row_playback(_playback_ctx(tmp_path, always_direct))
        if r['bar'] == ve_bars.PLAYBACK_MODE_WRONG.name
    )
    assert row['verdict'] == 'fail'
    assert row['cases'] == ['a.mp4/firefox']


def _sdr_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: dict[str, str], states: list[str]
) -> ve_ctx.Ctx:
    ctx = _playback_ctx(
        tmp_path,
        lambda supported: {
            'mode': 'transcode',
            'state': states.pop(0) if len(states) > 1 else states[0],
            'url': '/index',
        },
        cls='prores',
    )
    ctx.api.posts['/library/videos/i1/playback'] = {'state': 'preparing'}
    ctx.fetch = fx.FakeFetch({'/index': '#EXTM3U\nseg_00000.m4s\n#EXT-X-ENDLIST'})
    ctx.sleep = lambda s: None
    monkeypatch.setattr(rub, 'run_ffprobe', lambda probe, argv: json.dumps({'streams': [tags]}))
    return ctx


def test_playback_row_a_transcode_with_hdr_tags_is_not_sdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hdr = {'color_space': 'bt2020nc', 'color_transfer': 'smpte2084', 'color_primaries': 'bt2020'}
    row = next(
        r
        for r in ve_rows_play.row_playback(_sdr_ctx(tmp_path, monkeypatch, hdr, ['ready']))
        if r['bar'] == ve_bars.PLAYBACK_NOT_SDR.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)
    sdr = {'color_space': 'bt709', 'color_transfer': 'bt709', 'color_primaries': 'bt709'}
    row = next(
        r
        for r in ve_rows_play.row_playback(_sdr_ctx(tmp_path, monkeypatch, sdr, ['ready']))
        if r['bar'] == ve_bars.PLAYBACK_NOT_SDR.name
    )
    assert row['verdict'] == 'pass'


def test_playback_row_a_transcode_that_never_gets_ready_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter(range(0, 100_000, 400))
    ctx = _sdr_ctx(tmp_path, monkeypatch, {}, ['preparing'])
    ctx.clock = lambda: float(next(ticks))
    row = next(
        r for r in ve_rows_play.row_playback(ctx) if r['bar'] == ve_bars.PLAYBACK_NOT_SDR.name
    )
    assert (row['verdict'], row['never_ready']) == ('fail', 1)


def test_hover_preview_longer_than_six_seconds_or_with_sound_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _playback_ctx(tmp_path, _decision)
    ctx.api.gets['/library/timeline/photos'] = {
        'photos': [fx.tile('i1', preview_url='/pv')],
        'next_cursor': None,
    }
    media = {
        'format': {'duration': '7.5'},
        'streams': [{'codec_type': 'video', 'width': 480}, {'codec_type': 'audio'}],
    }
    monkeypatch.setattr(rub, 'run_ffprobe', lambda probe, argv: json.dumps(media))
    rows = {r['bar']: r for r in ve_rows_play.row_playback(ctx)}
    assert rows[ve_bars.HOVER_MAX_SECONDS.name]['verdict'] == 'fail'
    assert rows[ve_bars.HOVER_MAX_PIXELS.name]['verdict'] == 'pass'
    assert rows[ve_bars.HOVER_AUDIO_STREAMS.name]['verdict'] == 'fail'


def test_hover_rows_without_any_prepared_preview_are_not_measured(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in ve_rows_play.row_playback(_playback_ctx(tmp_path, _decision))}
    assert rows[ve_bars.HOVER_MAX_SECONDS.name]['verdict'] == 'not_measured'


def _motion_ctx(
    tmp_path: Path,
    details: dict[str, dict[str, Any]],
    tiles: dict[str, dict[str, Any]],
    mode: str = 'direct',
) -> ve_ctx.Ctx:
    files = [
        fx.file_entry('c', kind='motion_crafted', refusal_code='outside_file') | {'file': 'c.jpg'},
        fx.file_entry('g', kind='motion_good') | {'file': 'g.jpg'},
        fx.file_entry('k', kind='live_collision') | {'file': 'k.jpg'},
    ]
    set_v = vin.load_set_v(fx.manifest(tmp_path, files))
    gets = fx.library(
        [fx.tile(i, media_kind='photo', **tiles.get(i, {})) for i in ('i1', 'i2', 'i3')], {}
    )
    for i, name in (('i1', 'c.jpg'), ('i2', 'g.jpg'), ('i3', 'k.jpg')):
        gets[f'/library/photos/{i}'] = {'file_name': name} | details.get(i, {})
    gets['/library/photos/i2/motion/playback'] = {'mode': mode}
    return fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)


def test_motion_row_passes_the_right_code_a_playing_clip_and_no_pairing(tmp_path: Path) -> None:
    ctx = _motion_ctx(tmp_path, {'i1': {'motion': {'code': 'outside_file'}}}, {})
    assert {r['verdict'] for r in ve_rows_play.row_motion(ctx)} == {'pass'}


def test_motion_row_fails_a_wrong_code_a_dead_clip_and_a_wrong_pair(tmp_path: Path) -> None:
    ctx = _motion_ctx(
        tmp_path, {'i1': {'motion': {'code': 'other'}}}, {'i3': {'motion_url': '/m'}}, mode='none'
    )
    rows = {r['bar']: r for r in ve_rows_play.row_motion(ctx)}
    assert {r['verdict'] for r in rows.values()} == {'fail'}
    assert rows[ve_bars.MOTION_WRONG_PAIRS.name]['value'] == 1


def test_trim_helpers() -> None:
    assert ve_rows_play.trim_span(10.0) == (1.0, 4.0)
    assert ve_rows_play.span_equal({'start_s': 1.0004, 'end_s': 4.0}, 1.0, 4.0)
    assert not ve_rows_play.span_equal({'start_s': 1.002, 'end_s': 4.0}, 1.0, 4.0)
    assert not ve_rows_play.span_equal(None, 1.0, 4.0)
    assert ve_rows_play.frames_off(3.034, 3.0, 30.0) == pytest.approx(1.02)


def _trim_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    served_trim: dict[str, Any] | None,
    copy_s: float,
    rescan_trim: dict[str, Any] | None,
) -> ve_ctx.Ctx:
    (tmp_path / 'a.mp4').write_bytes(b'original bytes')
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a', duration_s=10.0)]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    gets['/library/videos/i1'] = [fx.detail('a.mp4'), fx.detail('a.mp4', trim=rescan_trim)]
    gets['/library/videos/i1/clip'] = {'state': 'done', 'file_url': '/f'}
    gets['/jobs/j1'] = {'status': 'completed'}
    api = fx.FakeApi(gets, {'/library/videos/i1/clip': {'id': 'j1'}})
    api.put_answer = lambda path, body: {'trim': served_trim}
    ctx = fx.make_ctx(api, set_v, tmp_path, rescan=lambda: None)
    monkeypatch.setattr(
        rub,
        'run_ffprobe',
        lambda probe, argv: json.dumps({'format': {'duration': str(copy_s)}, 'streams': []}),
    )
    return ctx


def test_trim_row_passes_exact_trim_copy_within_a_frame_and_survival(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trim = {'start_s': 1.0, 'end_s': 4.0, 'revision': 1}
    rows = ve_rows_play.row_trim(_trim_ctx(tmp_path, monkeypatch, trim, 3.02, trim))
    assert {r['verdict'] for r in rows} == {'pass'}


def test_trim_row_fails_each_broken_fact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trim = {'start_s': 1.0, 'end_s': 4.0, 'revision': 1}
    rows = {
        r['bar']: r
        for r in ve_rows_play.row_trim(
            _trim_ctx(tmp_path, monkeypatch, {'start_s': 1.5, 'end_s': 4.0}, 3.2, None)
        )
    }
    assert rows[ve_bars.TRIM_SPAN_WRONG.name]['verdict'] == 'fail'
    assert (
        rows[ve_bars.TRIM_COPY_FRAMES_OFF.name]['verdict'] == 'fail'
    )  # 0.2 s at 30 fps is 6 frames
    assert rows[ve_bars.TRIM_LOST_AFTER_RESCAN.name]['verdict'] == 'fail'
    assert trim  # silence the unused name


def test_trim_row_a_changed_original_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trim = {'start_s': 1.0, 'end_s': 4.0, 'revision': 1}
    ctx = _trim_ctx(tmp_path, monkeypatch, trim, 3.0, trim)
    original = ctx.api.put_answer

    def touch(path: str, body: dict[str, Any]) -> Any:
        (tmp_path / 'a.mp4').write_bytes(b'rewritten')
        return original(path, body)

    ctx.api.put_answer = touch
    row = next(
        r for r in ve_rows_play.row_trim(ctx) if r['bar'] == ve_bars.TRIM_ORIGINAL_CHANGED.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_relative_error_and_walk_bytes(tmp_path: Path) -> None:
    assert ve_rows_play.relative_error(101, 100) == pytest.approx(0.01)
    assert ve_rows_play.relative_error(0, 0) == 0.0
    assert ve_rows_play.relative_error(5, 0) == 1.0
    (tmp_path / 'thumbs' / 'a').mkdir(parents=True)
    (tmp_path / 'thumbs' / 'a' / 'x').write_bytes(b'12345')
    (tmp_path / 'thumbs' / 'y').write_bytes(b'123')
    (tmp_path / 'thumbs' / 'link').symlink_to(tmp_path / 'thumbs' / 'y')
    assert ve_rows_play.walk_bytes(tmp_path, ['thumbs']) == 8


def _storage_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    served_bytes: int,
    bucket: dict[str, Any] | None = None,
) -> ve_ctx.Ctx:
    (tmp_path / 'derived').mkdir(exist_ok=True)
    (tmp_path / 'derived' / 'f').write_bytes(b'x' * 1000)
    roots = [
        {
            'root_id': 'store',
            'kind': 'local',
            'free_bytes': 500,
            'bars': [{'kind': 'storyboards', 'size_bytes': served_bytes}],
        }
    ]
    roots += [bucket] if bucket else []
    use = {'roots': roots}
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a', duration_s=3600.0)]))
    ctx = fx.make_ctx(
        fx.FakeApi({'/library/storage': use}),
        set_v,
        tmp_path,
        measurements={
            'kind_dirs': {'storyboards': ['derived']},
            'root_paths': {'store': str(tmp_path)},
        },
    )
    ctx.store_root = tmp_path
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: type('U', (), {'free': 500})())
    return ctx


def test_storage_row_passes_within_one_percent_and_fails_beyond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {
        r['bar']: r for r in ve_rows_play.row_storage(_storage_ctx(tmp_path, monkeypatch, 1009))
    }
    assert rows[ve_bars.STORAGE_BAR_VS_WALK.name]['verdict'] == 'pass'
    assert rows[ve_bars.STORAGE_FREE_VS_DF.name]['verdict'] == 'pass'
    rows = {
        r['bar']: r for r in ve_rows_play.row_storage(_storage_ctx(tmp_path, monkeypatch, 1020))
    }
    assert rows[ve_bars.STORAGE_BAR_VS_WALK.name]['verdict'] == 'fail'


def test_storage_row_a_bucket_root_must_say_not_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = {'root_id': 's3', 'kind': 'bucket', 'bars': [], 'free_bytes': 12345}
    rows = {
        r['bar']: r
        for r in ve_rows_play.row_storage(_storage_ctx(tmp_path, monkeypatch, 1000, bucket=claims))
    }
    assert rows[ve_bars.STORAGE_BUCKET_NOT_UNKNOWN.name]['verdict'] == 'fail'
    honest = claims | {'free_bytes': None}
    rows = {
        r['bar']: r
        for r in ve_rows_play.row_storage(_storage_ctx(tmp_path, monkeypatch, 1000, bucket=honest))
    }
    assert rows[ve_bars.STORAGE_BUCKET_NOT_UNKNOWN.name]['verdict'] == 'pass'


def test_storage_row_reports_derived_bytes_per_video_hour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _storage_ctx(tmp_path, monkeypatch, 1000)
    info = next(
        r for r in ve_rows_play.row_storage(ctx) if r['bar'] == 'derived_bytes_per_video_hour'
    )
    assert info['value'] == 1000.0  # 1,000 derived bytes over one video hour


def test_colour_and_media_parsers_and_ffprobe_path() -> None:
    assert rub.parse_colour(json.dumps({'streams': [{'color_space': 'bt709'}]})) == (
        'bt709',
        None,
        None,
    )
    assert rub.is_bt709(('bt709', 'bt709', 'bt709'))
    assert not rub.is_bt709(('bt709', None, 'bt709'))  # an absent tag is not SDR proof
    media = {
        'format': {'duration': '5.5'},
        'streams': [{'codec_type': 'video', 'width': 320}, {'codec_type': 'audio'}],
    }
    assert rub.parse_media(json.dumps(media)) == {
        'duration_s': 5.5,
        'width_px': 320,
        'audio_streams': 1,
    }
    assert rub.ffprobe_of('ffmpeg', '/x/ffprobe') == '/x/ffprobe'


def test_ffprobe_is_the_explicit_one_then_the_one_beside_ffmpeg_then_the_one_on_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rub.shutil, 'which', lambda name: '/host/bin/ffprobe')
    alone = tmp_path / 'image' / 'ffmpeg'  # the product image ships ffmpeg alone
    alone.parent.mkdir()
    alone.touch()
    assert rub.ffprobe_of(str(alone)) == '/host/bin/ffprobe'
    (alone.parent / 'ffprobe').touch()
    assert rub.ffprobe_of(str(alone)) == str(alone.parent / 'ffprobe')
    assert rub.ffprobe_of(str(alone), '/chosen/ffprobe') == '/chosen/ffprobe'
    assert rub.ffprobe_of('ffmpeg') == '/host/bin/ffprobe'
    monkeypatch.setattr(rub.shutil, 'which', lambda name: None)
    assert rub.ffprobe_of('ffmpeg') == 'ffprobe'


def test_the_kit_help_names_the_engine_row_and_has_no_decode_or_speed_row() -> None:
    from scripts.bench import library_eval_video as kit

    assert 'engine' in kit.ROWS
    assert 'decode' not in kit.ROWS
    assert 'speed' not in kit.ROWS
    assert '--ffprobe' in kit.build_parser().format_help()


@pytest.mark.skipif(shutil.which('ffprobe') is None, reason='needs the ffprobe CLI on the PATH')
def test_ffprobe_reads_a_tiny_synthetic_clip(tmp_path: Path) -> None:
    clip = tmp_path / 'c.mp4'
    rub.run_ffmpeg(
        'ffmpeg',
        [
            '-f',
            'lavfi',
            '-i',
            'testsrc=size=64x64:rate=5:duration=2',
            '-pix_fmt',
            'yuv420p',
            str(clip),
        ],
    )
    facts = rub.parse_media(rub.run_ffprobe('ffprobe', rub.media_argv(clip)))
    assert facts['width_px'] == 64
    assert facts['duration_s'] == pytest.approx(2.0, abs=0.3)
    assert facts['audio_streams'] == 0


def test_help_lists_the_last_four_rows_of_this_step(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    out = capsys.readouterr().out
    for row in ('playback', 'motion', 'trim', 'storage', '--store-root'):
        assert row in out


def test_every_row_parses_without_the_engine_options() -> None:
    """A row run names no engine option; the context reads ``compose_project`` from the parser all the same."""
    ns = ev.build_parser().parse_args(['--row', 'ingest', '--compose-project', 'op-x'])
    assert ns.compose_project == 'op-x'
    assert ev.build_parser().parse_args(['--row', 'ingest']).compose_project is None


def test_motion_row_counts_a_photo_without_a_clip_as_not_playing(tmp_path: Path) -> None:
    """The route answers 404 for a motion photo the product read no clip from: a red row, not a crash."""
    ctx = _motion_ctx(tmp_path, {'i1': {'motion': {'code': 'outside_file'}}}, {})
    request = httpx.Request('GET', 'http://x/library/photos/i2/motion/playback')

    def gone(_params: dict[str, Any]) -> Any:
        raise httpx.HTTPStatusError(
            '404', request=request, response=httpx.Response(404, request=request)
        )

    ctx.api.gets['/library/photos/i2/motion/playback'] = gone
    rows = {r['bar']: r for r in ve_rows_play.row_motion(ctx)}
    assert rows[ve_bars.MOTION_GOOD_NOT_PLAYING.name]['verdict'] == 'fail'
    assert rows[ve_bars.MOTION_GOOD_NOT_PLAYING.name]['value'] == 1


def _same_name_library(tmp_path: Path) -> tuple[Any, fx.FakeApi]:
    """``tos_00.mp4`` in two folders of set V (``derived/av1``, ``derived/uhd4k``), both registered."""
    set_v = vin.load_set_v(
        fx.manifest(
            tmp_path,
            [
                fx.file_entry('p', file='derived/av1/tos_00.mp4', codec_class='av1'),
                fx.file_entry('q', file='derived/uhd4k/tos_00.mp4', codec_class='hevc_4k_10bit'),
            ],
        )
    )
    gets = fx.library([fx.tile('i1'), fx.tile('i2')], {})
    gets['/library/videos/i1'] = fx.detail('tos_00.mp4', folder='ek14v/derived/av1')
    gets['/library/videos/i2'] = fx.detail('tos_00.mp4', folder='ek14v/derived/uhd4k')
    return set_v, fx.FakeApi(gets)


def test_a_name_set_v_holds_in_two_folders_is_two_items_told_apart_by_the_served_folder(
    tmp_path: Path,
) -> None:
    set_v, api = _same_name_library(tmp_path)
    assert {f.name for f in set_v.of_kind('clip')} == {
        'derived/av1/tos_00.mp4',
        'derived/uhd4k/tos_00.mp4',
    }
    items = ve_ctx.library_items(api, ve_ctx.library_tiles(api), set_v)
    assert {n: i.image_id for n, i in items.items()} == {
        'derived/av1/tos_00.mp4': 'i1',
        'derived/uhd4k/tos_00.mp4': 'i2',
    }


def test_ingest_row_registers_both_files_of_a_repeated_name(tmp_path: Path) -> None:
    set_v, api = _same_name_library(tmp_path)
    rows = ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
    failed = next(r for r in rows if r['bar'] == ve_bars.INGEST_FAILED_FILES.name)
    assert (failed['verdict'], failed['value'], failed['n']) == ('pass', 0, 2)


def test_a_container_the_product_does_not_accept_is_no_library_clip(tmp_path: Path) -> None:
    set_v = vin.load_set_v(
        fx.manifest(
            tmp_path,
            [
                fx.file_entry('a'),
                fx.file_entry('o', file='commons/cv_1.ogv'),
                fx.file_entry('w', file='commons/cv_2.webm'),
                fx.file_entry('k', file='films/film.mkv'),
            ],
        )
    )
    assert [f.name for f in set_v.of_kind('clip')] == ['a.mp4']
    api = fx.FakeApi(fx.library([fx.tile('i1')], {'i1': 'a.mp4'}))
    rows = ve_rows_intake.row_ingest(fx.make_ctx(api, set_v, tmp_path))
    failed = next(r for r in rows if r['bar'] == ve_bars.INGEST_FAILED_FILES.name)
    assert (failed['verdict'], failed['value'], failed['n']) == ('pass', 0, 1)


def test_the_kit_lists_every_photo_of_a_stack_not_one_per_stack() -> None:
    api = fx.FakeApi(fx.library([fx.tile('i1')], {'i1': 'a.mp4'}))
    ve_ctx.library_tiles(api)
    asked = [(path, params) for _verb, path, params in api.calls]
    assert asked[0] == ('/library/timeline/buckets', {'collapse_stacks': 'false'})
    assert asked[1][1]['collapse_stacks'] == 'false'


def _track(s: float, e: float, person: str | None) -> dict[str, Any]:
    return {'track_no': 0, 'person_id': person, 'start_s': s, 'end_s': e}


def _tracks_ctx(tmp_path: Path, tracks: list[dict[str, Any]]) -> ve_ctx.Ctx:
    """X's appearance is 0-10 s and Y's 20-30 s; the people route serves nobody, only face tracks exist."""
    ctx = _people_ctx(tmp_path, [])
    ctx.api.gets['/library/videos/i1/face_tracks'] = {
        'image_id': 'i1',
        'tracks': tracks,
        'next_cursor': None,
        'note': '',
    }
    return ctx


def _found_and_joined(ctx: ve_ctx.Ctx) -> tuple[int, int, int]:
    rows = {r['bar']: r for r in ve_rows_search.row_people(ctx)}
    found, joined = rows[ve_bars.PEOPLE_APPEARANCES.name], rows[ve_bars.PEOPLE_JOIN.name]
    return found['k'], joined['k'], joined['n']


def test_people_row_a_track_no_person_holds_finds_the_appearance_but_does_not_join(
    tmp_path: Path,
) -> None:
    ctx = _tracks_ctx(tmp_path, [_track(0, 10, None)])
    assert _found_and_joined(ctx) == (1, 0, 1)


def test_people_row_a_track_of_the_stills_person_finds_and_joins(tmp_path: Path) -> None:
    ctx = _tracks_ctx(tmp_path, [_track(0, 10, 'p1')])
    assert _found_and_joined(ctx) == (1, 1, 1)


def test_people_row_a_track_of_another_person_finds_but_does_not_join(tmp_path: Path) -> None:
    ctx = _tracks_ctx(tmp_path, [_track(0, 10, 'p9')])
    assert _found_and_joined(ctx) == (1, 0, 1)


def test_people_row_no_covering_track_finds_nothing(tmp_path: Path) -> None:
    ctx = _tracks_ctx(tmp_path, [_track(12, 18, 'p1')])
    assert _found_and_joined(ctx) == (0, 0, 1)


def test_people_row_a_one_sample_track_inside_the_appearance_counts(tmp_path: Path) -> None:
    assert _found_and_joined(_tracks_ctx(tmp_path, [_track(4, 4, None)])) == (1, 0, 1)
    assert _found_and_joined(_tracks_ctx(tmp_path, [_track(15, 15, None)])) == (0, 0, 1)


def test_people_row_reads_every_page_of_face_tracks(tmp_path: Path) -> None:
    ctx = _tracks_ctx(tmp_path, [])
    first = {'tracks': [_track(15, 18, None)], 'next_cursor': 'c2'}
    second = {'tracks': [_track(0, 10, None)], 'next_cursor': None}
    ctx.api.gets['/library/videos/i1/face_tracks'] = [first, second]
    assert _found_and_joined(ctx)[0] == 1


def _hidden(_params: dict[str, Any]) -> Any:
    request = httpx.Request('GET', 'http://x/library/videos/i1/face_tracks')
    raise httpx.HTTPStatusError(
        'hidden', request=request, response=httpx.Response(404, request=request)
    )


def test_people_row_a_hidden_video_is_named_not_measurable_not_zero_tracks(tmp_path: Path) -> None:
    ctx = _tracks_ctx(tmp_path, [])
    ctx.api.gets['/library/videos/i1/face_tracks'] = _hidden
    rows = {r['bar']: r for r in ve_rows_search.row_people(ctx)}
    found = rows[ve_bars.PEOPLE_APPEARANCES.name]
    assert found['n'] == 0
    assert found['not_measurable'] == [
        'a.mp4: not measurable: hidden by a rule (the face-tracks route answers 404)'
    ]


def test_main_prints_every_kind_of_row_including_diagnostics_and_unmeasured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bar = ve_bars.TEXT_FOUND_AT_MOMENT
    rows = [
        ve_bars.judge_rate(bar, 1, 1),
        ve_bars.judge_threshold(bar, None),
        ve_bars.info_row('natural_text_found_within_2s', None, n=0, k=0),
    ]
    monkeypatch.setitem(ev.ROWS, 'text', lambda _ctx: rows)
    api = fx.FakeApi({ev.ROUTE_ENCODER: {'encoder': 'pe'}})
    code = ev.main(
        ['--row', 'text', '--project', 'p', '--work', str(tmp_path / 'w')],
        api=api,
        fetch=fx.FakeFetch(),
    )
    out = capsys.readouterr().out
    assert code == 3
    assert 'natural_text_found_within_2s: info (value None)' in out
    assert f'{bar.name}: not_measured (value None, bar' in out
