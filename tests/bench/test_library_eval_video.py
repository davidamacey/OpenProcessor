"""library_eval_video: every scoring function of the video gate rows, on small fixtures with a known answer."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import _video_rubrics as rub, library_eval_video as ev


if TYPE_CHECKING:
    from pathlib import Path


def _bars() -> list[ev.Threshold]:
    return [v for v in vars(ev).values() if isinstance(v, ev.Threshold)]


# --- step 1: the pre-registered bars ---------------------------------------------------------------


def test_every_bar_names_its_source_line_in_the_chapter() -> None:
    bars = _bars()
    assert len(bars) >= 30
    for bar in bars:
        assert bar.source.startswith('chapters/14_video.md section 5'), bar.name
    assert len({b.name for b in bars}) == len(bars)


def test_the_registry_lists_every_bar_once() -> None:
    assert sorted(b.name for b in ev.BARS) == sorted(b.name for b in _bars())


def test_bars_are_printed_before_anything_is_scored(capsys: pytest.CaptureFixture[str]) -> None:
    assert ev.main(['--bars']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert len(printed) == len(ev.BARS)
    assert {'name', 'op', 'bar', 'source', 'min_n'} <= set(printed[0])


def test_moment_recall_bar_needs_the_sixty_queries_of_the_chapter() -> None:
    assert ev.MOMENT_RECALL_RATIO.min_n == 60
    assert ev.HIGHLIGHT_GOOD.min_n == 40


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
    th = ev.Threshold('t', op, bar, 'chapters/14_video.md section 5, test')
    assert ev.judge_threshold(th, value)['verdict'] == expected


def test_a_sample_below_the_minimum_is_too_few_not_a_pass() -> None:
    th = ev.Threshold('t', '>=', 0.8, 'chapters/14_video.md section 5, test', min_n=40)
    assert ev.judge_threshold(th, 1.0, n=39)['verdict'] == 'too_few'
    assert ev.judge_threshold(th, 1.0, n=40)['verdict'] == 'pass'


def test_a_value_that_could_not_be_computed_is_not_measured() -> None:
    th = ev.Threshold('t', '>=', 0.8, 'chapters/14_video.md section 5, test')
    assert ev.judge_threshold(th, None)['verdict'] == 'not_measured'


def test_a_rate_is_judged_on_its_point_and_reports_its_bounds() -> None:
    row = ev.judge_rate(ev.MOMENT_IN_SPAN, 17, 20)  # 0.85 exactly
    assert row['verdict'] == 'pass'
    assert row['value'] == pytest.approx(0.85)
    assert 0.0 < row['lower95'] < 0.85 < row['upper95'] <= 1.0


def test_predicted_rate_on_worked_numbers() -> None:
    # 30 decoded and 1 sampled per video second; decode 900 frames/s, sample 20 frames/s:
    # 30/900 + 1/20 = 0.0833 wall seconds per video second -> 12 video seconds per wall second
    assert ev.predicted_rate(30.0, 900.0, 1.0, 20.0) == pytest.approx(12.0)
    assert ev.predicted_rate(30.0, 1800.0, 1.0, 20.0) == pytest.approx(15.0)


def test_ratios_of_the_speed_bars() -> None:
    assert ev.ratio(450.0, 500.0) == pytest.approx(0.9)
    assert ev.ratio(1.0, 0.0) is None
    assert ev.video_minutes_per_wall_minute(600.0, 30.0) == pytest.approx(20.0)


def test_a_timing_under_load_above_the_bar_is_void_re_run_alone() -> None:
    ok = ev.judge_threshold(ev.DECODE_RATIO, 0.95)
    loaded = ev.void_under_load(ok, load_average=ev.LOAD_AVERAGE_MAX + 0.1)
    assert loaded['verdict'] == 'void'
    assert loaded['note'] == 'void, re-run alone'
    assert ev.void_under_load(ok, load_average=ev.LOAD_AVERAGE_MAX)['verdict'] == 'pass'
    bad = ev.judge_threshold(ev.DECODE_RATIO, 0.5)
    assert ev.void_under_load(bad, load_average=99.0)['verdict'] == 'void'


def test_the_floor_is_refused_until_the_coordinator_confirms_it() -> None:
    assert ev.FLOOR_CONFIRMED_FROM_MS14 is False
    with pytest.raises(SystemExit) as exc:
        ev.require_confirmed_floor()
    assert exc.value.code == 8


def test_exit_code_orders_fail_before_incomplete() -> None:
    p = {'verdict': 'pass'}
    assert ev.row_exit_code([p, p]) == 0
    assert ev.row_exit_code([p, {'verdict': 'void'}]) == 3
    assert ev.row_exit_code([p, {'verdict': 'not_measured'}]) == 3
    assert ev.row_exit_code([{'verdict': 'too_few'}, {'verdict': 'fail'}]) == 1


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
    assert ref[:2] == ['-ss', '12.500']
    assert 'scale=360:-2' in ref


def test_a_failing_ffmpeg_raises_with_its_last_line() -> None:
    with pytest.raises(rub.FfmpegError):
        rub.run_ffmpeg('/nonexistent/ffmpeg', ['-version'])


# the storyboard check


@pytest.mark.parametrize(
    ('duration', 'tiles'), [(0.5, 1), (2.0, 1), (2.1, 2), (60.0, 30), (399.0, 200), (3600.0, 200)]
)
def test_expected_tile_count_is_min_200_ceil_duration_over_2(duration: float, tiles: int) -> None:
    assert ev.expected_tiles(duration) == tiles


def test_parse_xywh_reads_the_cue_payload() -> None:
    assert ev.parse_xywh('sheet_0.jpg#xywh=160,90,160,90') == ('sheet_0.jpg', 160, 90, 160, 90)
    assert ev.parse_xywh('sheet_0.jpg') is None
    assert ev.parse_xywh('sheet_0.jpg#xywh=1,2,3') is None


def test_a_cue_must_lie_inside_a_ten_by_ten_sheet() -> None:
    assert ev.cue_inside_sheet(0, 0, 160, 90)
    assert ev.cue_inside_sheet(1440, 810, 160, 90)  # the last tile of a sheet
    assert not ev.cue_inside_sheet(1441, 810, 160, 90)
    assert not ev.cue_inside_sheet(1440, 811, 160, 90)
    assert not ev.cue_inside_sheet(1600, 0, 160, 90)  # the eleventh column
    assert not ev.cue_inside_sheet(0, 0, 0, 90)


def test_storyboard_check_counts_tiles_and_cues_outside() -> None:
    inside = [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    assert ev.check_storyboard(9.5, inside) == (True, 0)
    assert ev.check_storyboard(9.5, inside[:4]) == (False, 0)
    assert ev.check_storyboard(9.5, [*inside[:4], ('s0.jpg', 1600, 0, 160, 90)]) == (True, 1)


# set V's manifest


def _manifest(tmp_path: Path, files: list[dict[str, Any]]) -> Path:
    path = tmp_path / 'video_set_v.json'
    path.write_text(json.dumps({'root': str(tmp_path), 'files': files}))
    return path


def _file(fid: str, **kw: Any) -> dict[str, Any]:
    return {
        'id': fid,
        'file': f'{fid}.mp4',
        'kind': 'clip',
        'codec_class': 'h264_1080p',
        'duration_s': 10.0,
    } | kw


def test_a_manifest_missing_a_key_the_kit_reads_is_refused(tmp_path: Path) -> None:
    bad = _manifest(tmp_path, [{'id': 'a', 'file': 'a.mp4'}])
    with pytest.raises(SystemExit) as exc:
        ev.load_set_v(bad)
    assert exc.value.code == 8
    good = ev.load_set_v(_manifest(tmp_path, [_file('a')]))
    assert good.files[0].duration_s == 10.0


# fakes


class FakeApi:
    """GET answers by path (a list is served in turn); POST answers by path; every call is recorded."""

    def __init__(self, gets: dict[str, Any], posts: dict[str, Any] | None = None) -> None:
        self.gets, self.posts = gets, posts or {}
        self.calls: list[tuple[str, str, Any]] = []
        self.put_answer: Any = lambda path, body: {}

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append(('GET', path, params))
        found = self.gets[path]
        if isinstance(found, list):
            return found.pop(0) if len(found) > 1 else found[0]
        return found(params) if callable(found) else found

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('POST', path, body))
        found = self.posts[path]
        return found(body) if callable(found) else found

    def put(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('PUT', path, body))
        return self.put_answer(path, body)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('PATCH', path, body))
        return {'level': body.get('level', 'hide')}


class FakeFetch:
    def __init__(self, texts: dict[str, str] | None = None) -> None:
        self.texts: dict[str, Any] = texts or {}

    def get_text(self, path: str) -> str:
        return self.texts[path]

    def get_file(self, path: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.texts.get(path, 'x').encode())
        return dest

    def get_url_text(self, url: str) -> str:
        text = self.texts[url]
        return str(text.pop(0) if isinstance(text, list) else text)


def _tile(image_id: str, **kw: Any) -> dict[str, Any]:
    return {
        'image_id': image_id,
        'media_kind': 'video',
        'taken_local': '2026-01-01T10:00:00',
        'duration_s': 10.0,
        'motion_url': None,
    } | kw


def _detail(name: str, **kw: Any) -> dict[str, Any]:
    return {
        'file_name': name,
        'poster_url': '/p',
        'analysis': {'state': 'done', 'code': None, 'poster_t_s': 1.0},
    } | kw


def _library(tiles: list[dict[str, Any]], names: dict[str, str]) -> dict[str, Any]:
    gets: dict[str, Any] = {
        '/library/timeline/buckets': {'buckets': [{'key': '2026-01'}], 'undated_count': 0},
        '/library/timeline/photos': {'photos': tiles, 'next_cursor': None},
    }
    gets.update({f'/library/videos/{i}': _detail(n) for i, n in names.items()})
    return gets


def _ctx(api: Any, set_v: Any, tmp_path: Path, **kw: Any) -> ev.Ctx:
    return ev.Ctx(api=api, fetch=kw.pop('fetch', FakeFetch()), set_v=set_v, work=tmp_path, **kw)


def test_ingest_row_fails_a_file_that_was_not_registered(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a'), _file('b')]))
    api = FakeApi(_library([_tile('i1')], {'i1': 'a.mp4'}))
    rows = ev.row_ingest(_ctx(api, set_v, tmp_path))
    failed = next(r for r in rows if r['bar'] == ev.INGEST_FAILED_FILES.name)
    assert (failed['verdict'], failed['value']) == ('fail', 1)


def test_ingest_row_refuses_an_erased_video_that_came_back(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a'), _file('t', kind='tombstone')]))
    api = FakeApi(_library([_tile('i1'), _tile('i2')], {'i1': 'a.mp4', 'i2': 't.mp4'}))
    rows = ev.row_ingest(_ctx(api, set_v, tmp_path))
    tomb = next(r for r in rows if r['bar'] == ev.INGEST_TOMBSTONES_REGISTERED.name)
    assert (tomb['verdict'], tomb['value']) == ('fail', 1)


def test_ingest_row_checks_the_code_a_crafted_file_is_refused_with(tmp_path: Path) -> None:
    crafted = _file('c', kind='crafted_bad', refusal_code='video_unreadable')
    set_v = ev.load_set_v(_manifest(tmp_path, [crafted]))
    gets = _library([_tile('i1')], {'i1': 'c.mp4'})
    gets['/library/videos/i1'] = _detail(
        'c.mp4', analysis={'state': 'refused', 'code': 'video_codec'}
    )
    row = next(
        r
        for r in ev.row_ingest(_ctx(FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ev.INGEST_REFUSAL_CODE_WRONG.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)
    gets['/library/videos/i1'] = _detail(
        'c.mp4', analysis={'state': 'refused', 'code': 'video_unreadable'}
    )
    row = next(
        r
        for r in ev.row_ingest(_ctx(FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ev.INGEST_REFUSAL_CODE_WRONG.name
    )
    assert row['verdict'] == 'pass'


def test_ingest_row_a_rescan_that_adds_an_item_fails(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a')]))
    api = FakeApi(_library([_tile('i1')], {'i1': 'a.mp4'}))
    after = {'photos': [_tile('i1'), _tile('i2')], 'next_cursor': None}
    api.gets['/library/timeline/photos'] = [{'photos': [_tile('i1')], 'next_cursor': None}, after]
    ctx = _ctx(api, set_v, tmp_path, rescan=lambda: None)
    row = next(r for r in ev.row_ingest(ctx) if r['bar'] == ev.INGEST_RESCAN_NEW_ITEMS.name)
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_ingest_row_without_a_rescan_hook_does_not_pass_the_rescan_bar(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a')]))
    api = FakeApi(_library([_tile('i1')], {'i1': 'a.mp4'}))
    row = next(
        r
        for r in ev.row_ingest(_ctx(api, set_v, tmp_path))
        if r['bar'] == ev.INGEST_RESCAN_NEW_ITEMS.name
    )
    assert row['verdict'] == 'not_measured'


def test_ingest_row_an_item_without_date_length_or_poster_fails(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a')]))
    gets = _library([_tile('i1', duration_s=None)], {'i1': 'a.mp4'})
    row = next(
        r
        for r in ev.row_ingest(_ctx(FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ev.INGEST_INCOMPLETE_ITEMS.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_ingest_row_a_live_still_without_its_clip_fails(tmp_path: Path) -> None:
    pairs = _file('s', kind='live_still', live_clip='m.mov') | {'file': 's.jpg'}
    set_v = ev.load_set_v(_manifest(tmp_path, [pairs]))
    gets = _library([_tile('i1', media_kind='photo', motion_url=None)], {})
    gets['/library/photos/i1'] = {'file_name': 's.jpg'}
    row = next(
        r
        for r in ev.row_ingest(_ctx(FakeApi(gets), set_v, tmp_path))
        if r['bar'] == ev.INGEST_LIVE_PAIRS_MISSING.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)


# the poster row (the ffmpeg steps are injected, no child runs)


def test_poster_row_fails_a_dark_or_dissimilar_poster(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a')]))
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    texts = {'/library/videos/i1/storyboard.vtt': 'WEBVTT'}
    ctx = _ctx(
        FakeApi(gets),
        set_v,
        tmp_path,
        fetch=FakeFetch(texts),
        frame_checks=lambda src, poster, t_s: (0.90, 12.0),
    )
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ev.row_poster(ctx)}
    assert rows[ev.POSTER_SSIM.name]['verdict'] == 'fail'
    assert rows[ev.POSTER_LUMA_MIN.name]['verdict'] == 'fail'
    assert rows[ev.POSTER_LUMA_MAX.name]['verdict'] == 'pass'
    assert rows[ev.STORYBOARD_TILES_WRONG.name]['verdict'] == 'pass'  # 10 s -> 5 tiles


def test_poster_row_counts_an_analysed_video_with_no_poster(tmp_path: Path) -> None:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a')]))
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    gets['/library/videos/i1'] = _detail('a.mp4', poster_url=None)
    fetch = FakeFetch({'/library/videos/i1/storyboard.vtt': 'WEBVTT'})
    ctx = _ctx(FakeApi(gets), set_v, tmp_path, fetch=fetch, frame_checks=lambda *a: (1.0, 100.0))
    ctx.storyboard_cues = lambda text: [('s0.jpg', i * 160, 0, 160, 90) for i in range(5)]
    rows = {r['bar']: r for r in ev.row_poster(ctx)}
    assert rows[ev.POSTER_MISSING.name]['verdict'] == 'fail'


# the decode row reads the measurements of L-VD1b and MS14


def _decode_entry(
    cls: str, engine: list[float], ffmpeg: list[float], load: float = 0.5
) -> dict[str, Any]:
    return {
        'codec_class': cls,
        'engine_fps': engine,
        'ffmpeg_fps': ffmpeg,
        'load_average': [load] * len(engine),
    }


def _all_classes(engine: float = 900.0) -> list[dict[str, Any]]:
    return [_decode_entry(c, [engine] * 3, [1000.0] * 3) for c in ev.DECODE_CLASSES]


def test_decode_row_passes_at_exactly_nine_tenths_and_fails_below(tmp_path: Path) -> None:
    ok = ev.row_decode(
        _ctx(None, None, tmp_path, measurements={'decode': _all_classes(900.0)}, timing=True)
    )
    assert {r['verdict'] for r in ok} == {'pass'}
    low = ev.row_decode(
        _ctx(None, None, tmp_path, measurements={'decode': _all_classes(899.0)}, timing=True)
    )
    assert {r['verdict'] for r in low} == {'fail'}


def test_decode_row_needs_the_av1_class_and_reports_it_missing(tmp_path: Path) -> None:
    entries = [e for e in _all_classes() if e['codec_class'] != 'av1']
    rows = ev.row_decode(_ctx(None, None, tmp_path, measurements={'decode': entries}, timing=True))
    assert [r['verdict'] for r in rows if r['codec_class'] == 'av1'] == ['not_measured']


def test_decode_row_with_timing_needs_three_repetitions_and_a_quiet_host(tmp_path: Path) -> None:
    short = [_decode_entry(c, [900.0], [1000.0]) for c in ev.DECODE_CLASSES]
    rows = ev.row_decode(_ctx(None, None, tmp_path, measurements={'decode': short}, timing=True))
    assert {r['verdict'] for r in rows} == {'too_few'}
    busy = [_decode_entry(c, [900.0] * 3, [1000.0] * 3, load=5.0) for c in ev.DECODE_CLASSES]
    rows = ev.row_decode(_ctx(None, None, tmp_path, measurements={'decode': busy}, timing=True))
    assert {r['verdict'] for r in rows} == {'void'}


# the speed row


ENGINE = 'http://engine/metrics'


def _metrics(
    decoded: float,
    sampled: float,
    decode_s: float,
    model_s: float,
    host: float,
    gpu_w: int,
    prep_w: int,
) -> str:
    s = ev.ENGINE_SERIES
    return (
        f'{s["decoded"]}_total {decoded}\n{s["sampled"]}_total {sampled}\n'
        f'{s["decode_seconds"]}_total {decode_s}\n{s["model_seconds"]}_total {model_s}\n'
        f'{s["host_bytes"]}_total{{route="video_gpu"}} {host}\n'
        f'{s["windows"]}_total{{route="video_gpu"}} {gpu_w}\n'
        f'{s["windows"]}_total{{route="video_prepared"}} {prep_w}\n# EOF\n'
    )


def _speed_ctx(tmp_path: Path, after: str, wall_s: float = 30.0, load: float = 0.2) -> ev.Ctx:
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a', duration_s=600.0)]))
    gets = _library([_tile('i1', duration_s=600.0)], {'i1': 'a.mp4'})
    gets['/jobs/j1'] = {'status': 'completed'}
    api = FakeApi(gets, {'/library/videos/analyse': {'id': 'j1'}})
    ticks = iter([0.0, wall_s] * 4)
    fetch = FakeFetch()
    fetch.texts[ENGINE] = [_metrics(0, 0, 0, 0, 0, 0, 0), after]
    return _ctx(
        api, set_v, tmp_path, fetch=fetch, engine_metrics_url=ENGINE, clock=lambda: next(ticks),
        load_average=lambda: load, measurements={'photo': {'photos_per_s': [20.0]}},
    )  # fmt: skip


def test_speed_row_refuses_to_score_before_the_floor_is_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _speed_ctx(tmp_path, _metrics(1, 1, 1, 1, 0, 1, 0))
    with pytest.raises(SystemExit) as exc:
        ev.row_speed(ctx)
    assert exc.value.code == 8


def test_speed_row_scores_the_ratios_the_floor_and_zero_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ev, 'FLOOR_CONFIRMED_FROM_MS14', True)
    # 600 s of video, 18,000 frames decoded in 20 s (900/s), 600 sampled in 30 s (20/s); photo engine 20/s;
    # predicted 1 / (30/900 + 1/20) = 12 video s per wall s; measured 600 s in 30 s = 20 -> ratio 1.67
    after = _metrics(18_000, 600, 20, 30, 0, 10, 2)
    rows = {r['bar']: r for r in ev.row_speed(_speed_ctx(tmp_path, after))}
    assert rows[ev.SAMPLE_RATIO.name]['value'] == pytest.approx(1.0)
    assert rows[ev.END_TO_END_RATIO.name]['value'] == pytest.approx(20.0 / 12.0)
    assert rows[ev.VIDEO_MIN_PER_WALL_MIN.name]['value'] == pytest.approx(20.0)
    assert rows[ev.VIDEO_MIN_PER_WALL_MIN.name]['verdict'] == 'pass'
    zero = rows[ev.HOST_FRAME_BYTES.name]
    assert (zero['verdict'], zero['video_gpu_windows'], zero['video_prepared_windows']) == (
        'pass',
        10,
        2,
    )


def test_speed_row_fails_any_host_frame_byte_and_a_loaded_host_is_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ev, 'FLOOR_CONFIRMED_FROM_MS14', True)
    after = _metrics(18_000, 600, 20, 30, 4096, 10, 0)
    rows = {r['bar']: r for r in ev.row_speed(_speed_ctx(tmp_path, after))}
    assert rows[ev.HOST_FRAME_BYTES.name]['verdict'] == 'fail'
    loaded = {r['bar']: r for r in ev.row_speed(_speed_ctx(tmp_path, after, load=9.0))}
    assert loaded[ev.SAMPLE_RATIO.name]['verdict'] == 'void'
    assert loaded[ev.HOST_FRAME_BYTES.name]['verdict'] == 'fail'  # a byte count is not a timing


def test_speed_row_no_video_gpu_window_means_zero_copy_was_not_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ev, 'FLOOR_CONFIRMED_FROM_MS14', True)
    after = _metrics(18_000, 600, 20, 30, 0, 0, 3)
    rows = {r['bar']: r for r in ev.row_speed(_speed_ctx(tmp_path, after))}
    assert rows[ev.HOST_FRAME_BYTES.name]['verdict'] == 'not_measured'


# the command line


def test_help_lists_every_row_of_this_step(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    out = capsys.readouterr().out
    for row in ('ingest', 'poster', 'decode', 'speed'):
        assert row in out


def test_check_names_reports_what_the_contract_lacks() -> None:
    contract: dict[str, Any] = {
        'paths': {},
        'components': {'schemas': {'VideoDetail': {'properties': {'file_name': {}}}}},
    }
    missing = ev.check_names(contract)
    assert any('VideoDetail.poster_url' in m for m in missing)
    assert not any('VideoDetail.file_name' in m for m in missing)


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
    assert ev.recall_at_k(['a', 'x', 'b'], {'a', 'b'}, 10) == 1.0
    assert ev.recall_at_k(['x', 'y', 'a'], {'a', 'b'}, 2) == 0.0
    assert ev.recall_at_k(['a'], {'a', 'b', 'c'}, 1) == 1.0  # k caps what could be found
    assert ev.recall_at_k(['a'], set(), 10) is None


def test_a_moment_three_seconds_outside_its_span_fails_and_two_is_the_edge() -> None:
    spans = [(10.0, 20.0)]
    assert ev.in_span(22.0, spans, ev.MOMENT_SLACK_S)
    assert not ev.in_span(23.0, spans, ev.MOMENT_SLACK_S)
    assert not ev.in_span(7.9, spans, ev.MOMENT_SLACK_S)


def test_a_purity_of_098_fails_and_099_passes() -> None:
    a49: list[str | None] = ['a'] * 49
    mixed: dict[str, list[str | None]] = {'p1': [*a49, 'b']}
    majority, labelled = ev.purity_counts(mixed)
    assert (majority, labelled) == (49, 50)
    assert not ev._passes('>=', majority / labelled, ev.PEOPLE_PURITY.bar)
    a99: list[str | None] = ['a'] * 99
    groups: dict[str, list[str | None]] = {'p1': [*a99, 'b'], 'p2': [None, 'c']}
    clean, total = ev.purity_counts(groups)
    assert (clean, total) == (100, 101)  # a span no judge covered is not counted
    assert ev._passes('>=', 99 / 100, ev.PEOPLE_PURITY.bar)


def test_label_of_span_takes_the_judged_person_with_most_shared_time() -> None:
    judged = [
        {'label': 'a', 'start_s': 0.0, 'end_s': 10.0},
        {'label': 'b', 'start_s': 8.0, 'end_s': 30.0},
    ]
    assert ev.label_of_span(5.0, 20.0, judged) == 'b'
    assert ev.label_of_span(40.0, 50.0, judged) is None


def test_an_appearance_is_found_when_served_spans_cover_half_of_it() -> None:
    row = {'start_s': 10.0, 'end_s': 20.0}
    assert ev.appearance_found(row, [('p1', 15.0, 40.0)])
    assert not ev.appearance_found(row, [('p1', 16.0, 40.0)])
    assert not ev.appearance_found(row, [('p1', 10.0, 20.0)], person='p2')


def test_match_person_takes_the_person_holding_most_stills() -> None:
    assert ev.match_person({'s1', 's2'}, {'p1': {'s1'}, 'p2': {'s1', 's2', 'x'}}) == 'p2'
    assert ev.match_person({'s1'}, {'p1': {'x'}}) is None


def test_a_webvtt_cue_two_ms_off_fails_and_one_ms_passes() -> None:
    truth = [(1.0, 2.0, 'hello')]
    assert ev.compare_cues(truth, [(1.001, 2.0, 'hello')]) == 0
    assert ev.compare_cues(truth, [(1.002, 2.0, 'hello')]) == 1
    assert ev.compare_cues(truth, [(1.0, 2.0, 'hello ')]) == 1
    assert ev.compare_cues(truth, []) == 1  # a missing cue counts


def test_probe_words_are_the_words_no_other_video_has() -> None:
    texts = {'a.mp4': 'The quick fox jumps over lazy dogs', 'b.mp4': 'The quick brown bears'}
    probes = ev.probe_words(texts)
    assert 'brown' in probes['b.mp4']
    assert 'quick' not in probes['b.mp4']
    assert 'quick' not in probes['a.mp4']
    assert 'jumps' in probes['a.mp4']


def test_load_truth_stops_on_a_missing_file_or_key(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        ev.load_truth(tmp_path, 'moments', ('query',))
    assert exc.value.code == 8
    (tmp_path / 'moments.jsonl').write_text('{"query": "dog"}\n')
    assert ev.load_truth(tmp_path, 'moments', ('query',)) == [{'query': 'dog'}]
    with pytest.raises(SystemExit):
        ev.load_truth(tmp_path, 'moments', ('query', 'spans'))


def _truth(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    (tmp_path / f'{name}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    return tmp_path


def _search(by_q: Any) -> Any:
    return lambda params: {'photos': by_q(params['q']) if callable(by_q) else by_q}


def _moment_ctx(
    tmp_path: Path,
    main_tiles: list[dict[str, Any]],
    ref_tiles: list[dict[str, Any]] | None,
    n_queries: int = 60,
) -> ev.Ctx:
    truth = _truth(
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
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    gets['/library/search'] = _search(main_tiles)
    ctx = _ctx(FakeApi(gets), None, tmp_path)
    ctx.truth = truth
    if ref_tiles is not None:
        ref_gets = {'/library/search': _search(ref_tiles)}
        ctx.ref_api = FakeApi(ref_gets)
        ctx.reference_map = tmp_path / 'ref.json'
        ctx.reference_map.write_text(json.dumps({'r1': 'a.mp4'}))
    return ctx


def test_moments_row_compares_video_recall_with_the_photo_reference(tmp_path: Path) -> None:
    hit = [{'image_id': 'i1', 'moment': {'t_s': 5.0}}]
    rows = {r['bar']: r for r in ev.row_moments(_moment_ctx(tmp_path, hit, [{'image_id': 'r1'}]))}
    assert rows[ev.MOMENT_RECALL_RATIO.name]['verdict'] == 'pass'
    assert rows[ev.MOMENT_IN_SPAN.name]['verdict'] == 'pass'


def test_moments_row_fails_a_video_arm_that_finds_less_than_the_reference(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in ev.row_moments(_moment_ctx(tmp_path, [], [{'image_id': 'r1'}]))}
    row = rows[ev.MOMENT_RECALL_RATIO.name]
    assert (row['verdict'], row['value']) == ('fail', 0.0)


def test_moments_row_fails_a_served_moment_three_seconds_outside_the_span(tmp_path: Path) -> None:
    late = [{'image_id': 'i1', 'moment': {'t_s': 9.1}}]  # span 4 to 6, slack 2
    rows = {r['bar']: r for r in ev.row_moments(_moment_ctx(tmp_path, late, [{'image_id': 'r1'}]))}
    assert rows[ev.MOMENT_IN_SPAN.name]['verdict'] == 'fail'


def test_moments_row_without_a_reference_does_not_pass_the_ratio(tmp_path: Path) -> None:
    hit = [{'image_id': 'i1', 'moment': {'t_s': 5.0}}]
    rows = {r['bar']: r for r in ev.row_moments(_moment_ctx(tmp_path, hit, None))}
    assert rows[ev.MOMENT_RECALL_RATIO.name]['verdict'] == 'not_measured'


def test_moments_row_with_fewer_than_sixty_queries_is_too_few(tmp_path: Path) -> None:
    hit = [{'image_id': 'i1', 'moment': {'t_s': 5.0}}]
    rows = {
        r['bar']: r
        for r in ev.row_moments(_moment_ctx(tmp_path, hit, [{'image_id': 'r1'}], n_queries=59))
    }
    assert rows[ev.MOMENT_RECALL_RATIO.name]['verdict'] == 'too_few'


def test_prepare_moments_ingests_the_judged_frames_as_photos_and_maps_them(tmp_path: Path) -> None:
    truth = _truth(
        tmp_path,
        'frames',
        [
            {'video': 'a.mp4', 't_s': 0.0, 'file': 'f/a_0.jpg'},
            {'video': 'b.mp4', 't_s': 2.0, 'file': 'f/b_2.jpg'},
        ],
    )
    counter = iter(['r1', 'r2'])
    api = FakeApi(
        {}, {'/ingest/image': lambda body: {'status': 'success', 'image_id': next(counter)}}
    )
    ctx = _ctx(api, None, tmp_path)
    ctx.truth = truth
    assert ev.prepare_moments(ctx, 'ref', '/data/truth') == 0
    assert json.loads((tmp_path / 'reference_ref.json').read_text()) == {
        'r1': 'a.mp4',
        'r2': 'b.mp4',
    }
    assert api.calls[0][2]['path'] == '/data/truth/f/a_0.jpg'


def test_text_row_needs_the_moment_within_two_seconds(tmp_path: Path) -> None:
    truth = _truth(
        tmp_path, 'text', [{'video': 'a.mp4', 'string': 'EXIT 42', 'start_s': 10.0, 'end_s': 14.0}]
    )
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    gets['/library/search'] = _search([{'image_id': 'i1', 'moment': {'t_s': 15.5}}])
    ctx = _ctx(FakeApi(gets), None, tmp_path)
    ctx.truth = truth
    assert ev.row_text(ctx)[0]['verdict'] == 'pass'
    gets['/library/search'] = _search([{'image_id': 'i1', 'moment': {'t_s': 17.0}}])
    row = ev.row_text(ctx)[0]
    assert (row['verdict'], row['found_any_moment']) == ('fail', 1)


def _people_ctx(tmp_path: Path, persons: list[dict[str, Any]]) -> ev.Ctx:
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
    gets = _library([_tile('i1'), _tile('ph1', media_kind='photo')], {'i1': 'a.mp4'})
    gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
    gets['/library/videos/i1/people'] = {'persons': persons}
    gets['/library/people'] = {'people': [{'person_id': 'p1'}], 'next_cursor': None}
    gets['/library/people/p1/photos'] = {
        'photos': [{'image_id': 'ph1', 'media_kind': 'photo'}],
        'next_cursor': None,
    }
    gets['/library/people/p1'] = {'face_count': 2}
    ctx = _ctx(FakeApi(gets), None, tmp_path)
    ctx.truth = _truth(tmp_path, 'people', rows)
    return ctx


def _span(s: float, e: float) -> dict[str, float]:
    return {'start_s': s, 'end_s': e}


def test_people_row_fails_a_person_that_holds_two_judged_people(tmp_path: Path) -> None:
    mixed = [{'person_id': 'p1', 'spans': [_span(0, 10), _span(20, 30)]}]
    rows = {r['bar']: r for r in ev.row_people(_people_ctx(tmp_path, mixed))}
    assert rows[ev.PEOPLE_PURITY.name]['verdict'] == 'fail'


def test_people_row_passes_clean_persons_that_join_the_stills_person(tmp_path: Path) -> None:
    clean = [
        {'person_id': 'p1', 'spans': [_span(0, 10)]},
        {'person_id': 'p2', 'spans': [_span(20, 30)]},
    ]
    rows = {r['bar']: r for r in ev.row_people(_people_ctx(tmp_path, clean))}
    assert rows[ev.PEOPLE_PURITY.name]['value'] == 1.0
    assert rows[ev.PEOPLE_APPEARANCES.name]['value'] == 1.0
    assert rows[ev.PEOPLE_JOIN.name]['value'] == 1.0
    assert rows[ev.PEOPLE_COUNT_MISMATCH.name]['verdict'] == 'pass'  # 1 still + 1 exemplar = 2


def test_people_row_a_face_count_not_stills_plus_exemplars_fails(tmp_path: Path) -> None:
    clean = [{'person_id': 'p1', 'spans': [_span(0, 10)]}]
    ctx = _people_ctx(tmp_path, clean)
    ctx.api.gets['/library/people/p1'] = {'face_count': 5}  # a non-exemplar face counted
    rows = {r['bar']: r for r in ev.row_people(ctx)}
    assert (
        rows[ev.PEOPLE_COUNT_MISMATCH.name]['verdict'],
        rows[ev.PEOPLE_COUNT_MISMATCH.name]['value'],
    ) == ('fail', 1)


def test_people_row_a_missed_appearance_fails_the_rate(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ev.row_people(
            _people_ctx(tmp_path, [{'person_id': 'p1', 'spans': [_span(0, 10)]}])
        )
    }
    assert rows[ev.PEOPLE_APPEARANCES.name]['value'] == 0.5
    assert rows[ev.PEOPLE_APPEARANCES.name]['verdict'] == 'fail'


def _exclusion_ctx(
    tmp_path: Path, timeline_tiles: list[dict[str, Any]], memory_items: list[dict[str, Any]]
) -> ev.Ctx:
    ctx = _people_ctx(tmp_path, [])
    _truth(tmp_path, 'moments', [{'query_id': 'q', 'query': 'dog', 'spans': []}])
    gets = ctx.api.gets
    gets.update(_library(timeline_tiles, {'i1': 'a.mp4', 'i2': 'b.mp4', 'ph1': 'sx.jpg'}))
    gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
    gets['/library/videos/i1/people'] = {'persons': []}
    gets['/library/search'] = _search([])
    gets['/library/memories'] = {'memories': [{'memory_id': 'm1'}], 'next_cursor': None}
    gets['/library/memories/m1/timeline'] = {'timeline': {'items': memory_items}}
    gets['/library/exclusions/r1'] = {'revision': 2}
    ctx.api.posts['/library/exclusions'] = {
        'rule': {'rule_id': 'r1', 'revision': 1},
        'sweep_job_id': None,
    }
    return ctx


def test_exclusion_row_passes_when_no_video_of_the_person_shows_anywhere(tmp_path: Path) -> None:
    tiles = [_tile('i2'), _tile('ph1', media_kind='photo')]  # b.mp4 holds nobody judged
    ctx = _exclusion_ctx(tmp_path, tiles, [{'image_id': 'i2'}])
    rows = {r['bar']: r for r in ev.row_exclusion(ctx)}
    assert rows[ev.EXCLUSION_HIDE_LEAKS.name]['verdict'] == 'pass'
    assert rows[ev.EXCLUSION_BLOCK_LEAKS.name]['verdict'] == 'pass'
    levels = [c[2] for c in ctx.api.calls if c[0] == 'POST' and c[1] == '/library/exclusions']
    assert levels[0]['level'] == 'hide'


def test_exclusion_row_a_leak_of_one_video_in_a_view_or_a_memory_fails(tmp_path: Path) -> None:
    ctx = _exclusion_ctx(
        tmp_path, [_tile('i1'), _tile('ph1', media_kind='photo')], [{'image_id': 'i2'}]
    )
    rows = {r['bar']: r for r in ev.row_exclusion(ctx)}
    assert (
        rows[ev.EXCLUSION_HIDE_LEAKS.name]['verdict'],
        rows[ev.EXCLUSION_HIDE_LEAKS.name]['value'],
    ) == ('fail', 1)
    ctx = _exclusion_ctx(
        tmp_path, [_tile('i2'), _tile('ph1', media_kind='photo')], [{'image_id': 'i1'}]
    )
    photos = [_tile('i2'), _tile('ph1', media_kind='photo')]
    shown = {'photos': photos, 'next_cursor': None}
    everything = {'photos': [_tile('i1'), *photos], 'next_cursor': None}
    ctx.api.gets['/library/timeline/photos'] = [
        everything,
        shown,
    ]  # the second read is the view under the rule
    rows = {r['bar']: r for r in ev.row_exclusion(ctx)}
    assert (
        rows[ev.EXCLUSION_BLOCK_LEAKS.name]['verdict'],
        rows[ev.EXCLUSION_BLOCK_LEAKS.name]['value'],
    ) == ('fail', 2)  # both levels


def test_exclusion_row_without_any_memory_shot_is_too_few_not_a_pass(tmp_path: Path) -> None:
    ctx = _exclusion_ctx(tmp_path, [_tile('i2'), _tile('ph1', media_kind='photo')], [])
    rows = {r['bar']: r for r in ev.row_exclusion(ctx)}
    assert rows[ev.EXCLUSION_BLOCK_LEAKS.name]['verdict'] == 'too_few'


def test_exclusion_row_switches_the_rule_off_again(tmp_path: Path) -> None:
    ctx = _exclusion_ctx(
        tmp_path, [_tile('i2'), _tile('ph1', media_kind='photo')], [{'image_id': 'i2'}]
    )
    ev.row_exclusion(ctx)
    patches = [c[2] for c in ctx.api.calls if c[0] == 'PATCH']
    assert patches[-1] == {'enabled': False, 'expected_revision': 2}


def _caption_ctx(tmp_path: Path, served: list[ev.SrtCue]) -> ev.Ctx:
    entry = _file('a') | {'caption_truth': [['embedded', 'a.srt']]}
    set_v = ev.load_set_v(_manifest(tmp_path, [entry]))
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    gets['/library/videos/i1'] = _detail(
        'a.mp4', captions=[{'source': 'embedded', 'caption_id': 'c1'}]
    )
    gets['/library/search'] = _search([{'image_id': 'i1'}])
    fetch = FakeFetch({'/library/videos/i1/captions/c1.vtt': 'WEBVTT'})
    ctx = _ctx(FakeApi(gets), set_v, tmp_path, fetch=fetch)
    ctx.srt_cues = lambda path: [(1.0, 2.0, 'zebra crossing ahead')]
    ctx.vtt_cues = lambda text: served
    return ctx


def test_captions_row_passes_equal_cues_and_finds_their_words(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ev.row_captions(_caption_ctx(tmp_path, [(1.0, 2.0, 'zebra crossing ahead')]))
    }
    assert rows[ev.CAPTION_CUE_MISMATCHES.name]['verdict'] == 'pass'
    assert rows[ev.CAPTION_WORDS_FOUND.name]['verdict'] == 'pass'


def test_captions_row_fails_a_cue_two_milliseconds_off(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ev.row_captions(_caption_ctx(tmp_path, [(1.002, 2.0, 'zebra crossing ahead')]))
    }
    assert (
        rows[ev.CAPTION_CUE_MISMATCHES.name]['verdict'],
        rows[ev.CAPTION_CUE_MISMATCHES.name]['value'],
    ) == ('fail', 1)


def test_captions_row_counts_a_source_the_library_does_not_serve(tmp_path: Path) -> None:
    ctx = _caption_ctx(tmp_path, [])
    ctx.api.gets['/library/videos/i1'] = _detail('a.mp4', captions=[])
    row = next(r for r in ev.row_captions(ctx) if r['bar'] == ev.CAPTION_CUE_MISMATCHES.name)
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_the_vtt_reader_parses_a_real_file_when_webvtt_is_installed() -> None:
    pytest.importorskip('webvtt')
    cues = ev.vtt_cues('WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nhello\n')
    assert cues == [(1.0, 2.5, 'hello')]


def test_help_lists_the_search_and_people_rows(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    out = capsys.readouterr().out
    for row in ('moments', 'text', 'people', 'exclusion', 'captions', '--prepare', '--truth'):
        assert row in out


# --- step 4: playback, motion, trim, storage ----------------------------------------------------------------


@pytest.mark.parametrize(
    ('cls', 'container', 'profile', 'mode'),
    [
        ('h264_1080p', 'mp4', 'chrome', 'direct'),
        ('h264_1080p', 'mp4', 'firefox', 'direct'),
        ('hevc_4k_10bit', 'mp4', 'chrome', 'direct'),
        ('hevc_4k_10bit', 'mp4', 'firefox', 'transcode'),
        ('hevc_4k_10bit', 'mov', 'safari', 'remux'),
        ('av1', 'mp4', 'safari', 'transcode'),
        ('av1', 'mp4', 'firefox', 'direct'),
        ('prores', 'mov', 'chrome', 'transcode'),
        ('prores', 'mov', 'safari', 'transcode'),
    ],
)
def test_expected_mode_per_codec_class_and_browser(
    cls: str, container: str, profile: str, mode: str
) -> None:
    prof = next(p for p in ev.PROFILES if p.name == profile)
    assert ev.expected_mode(cls, container, prof) == mode


def test_a_probe_is_supported_when_its_codec_family_is_decoded() -> None:
    probes: list[dict[str, Any]] = [
        {'key': 'original', 'video': {'content_type': 'video/mp4; codecs="hvc1.2.4.L153.B0"'}},
        {'key': 'remux', 'video': {'content_type': 'video/mp4; codecs="hvc1.2.4.L153.B0"'}},
        {'key': 'transcode', 'video': {'content_type': 'video/mp4; codecs="avc1.640028"'}},
        {'key': 'extra', 'video': None},
    ]
    chrome, firefox = ev.PROFILES[0], ev.PROFILES[1]
    assert ev.probe_support(chrome, probes) == ['original', 'remux', 'transcode']
    assert ev.probe_support(firefox, probes) == ['transcode']
    assert ev.content_type_family('video/mp4; codecs="av01.0.08M.08"') == 'av1'
    assert ev.content_type_family('video/mp4') is None


def _probe(key: str, codec: str) -> dict[str, Any]:
    return {'key': key, 'video': {'content_type': f'video/mp4; codecs="{codec}"'}}


def _playback_ctx(tmp_path: Path, served: Any, cls: str = 'hevc_4k_10bit') -> ev.Ctx:
    entry = _file('a', codec_class=cls)
    set_v = ev.load_set_v(_manifest(tmp_path, [entry]))
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    probes: list[dict[str, Any]] = [
        _probe('original', 'hvc1.2.4.L153.B0'),
        _probe('remux', 'hvc1.2.4.L153.B0'),
        _probe('transcode', 'avc1.640028'),
    ]
    gets['/library/videos/i1'] = _detail('a.mp4', probe_types=probes)
    gets['/library/videos/i1/playback'] = lambda params: served(params['supported'])
    return _ctx(FakeApi(gets), set_v, tmp_path)


def _decision(supported: list[str]) -> dict[str, Any]:
    mode = {'original': 'direct', 'remux': 'remux', 'transcode': 'transcode'}[supported[0]]
    return {'mode': mode, 'state': 'ready', 'url': '/u'}


def test_playback_row_passes_when_the_server_follows_the_table(tmp_path: Path) -> None:
    row = next(
        r
        for r in ev.row_playback(_playback_ctx(tmp_path, _decision))
        if r['bar'] == ev.PLAYBACK_MODE_WRONG.name
    )
    assert (row['verdict'], row['n']) == ('pass', 3)


def test_playback_row_fails_a_direct_play_the_browser_cannot_decode(tmp_path: Path) -> None:
    def always_direct(supported: list[str]) -> dict[str, Any]:
        return {'mode': 'direct', 'state': 'ready', 'url': '/u'}

    row = next(
        r
        for r in ev.row_playback(_playback_ctx(tmp_path, always_direct))
        if r['bar'] == ev.PLAYBACK_MODE_WRONG.name
    )
    assert row['verdict'] == 'fail'
    assert (
        row['cases'] == ['hevc_4k_10bit/firefox', 'hevc_4k_10bit/safari']
        or 'hevc_4k_10bit/firefox' in row['cases']
    )


def _sdr_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: dict[str, str], states: list[str]
) -> ev.Ctx:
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
    ctx.fetch = FakeFetch({'/index': '#EXTM3U\nseg_00000.m4s\n#EXT-X-ENDLIST'})
    ctx.sleep = lambda s: None
    monkeypatch.setattr(rub, 'run_ffprobe', lambda probe, argv: json.dumps({'streams': [tags]}))
    return ctx


def test_playback_row_a_transcode_with_hdr_tags_is_not_sdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hdr = {'color_space': 'bt2020nc', 'color_transfer': 'smpte2084', 'color_primaries': 'bt2020'}
    row = next(
        r
        for r in ev.row_playback(_sdr_ctx(tmp_path, monkeypatch, hdr, ['ready']))
        if r['bar'] == ev.PLAYBACK_NOT_SDR.name
    )
    assert (row['verdict'], row['value']) == ('fail', 1)
    sdr = {'color_space': 'bt709', 'color_transfer': 'bt709', 'color_primaries': 'bt709'}
    row = next(
        r
        for r in ev.row_playback(_sdr_ctx(tmp_path, monkeypatch, sdr, ['ready']))
        if r['bar'] == ev.PLAYBACK_NOT_SDR.name
    )
    assert row['verdict'] == 'pass'


def test_playback_row_a_transcode_that_never_gets_ready_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter(range(0, 100_000, 400))
    ctx = _sdr_ctx(tmp_path, monkeypatch, {}, ['preparing'])
    ctx.clock = lambda: float(next(ticks))
    row = next(r for r in ev.row_playback(ctx) if r['bar'] == ev.PLAYBACK_NOT_SDR.name)
    assert (row['verdict'], row['never_ready']) == ('fail', 1)


def test_hover_preview_longer_than_six_seconds_or_with_sound_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _playback_ctx(tmp_path, _decision)
    ctx.api.gets['/library/timeline/photos'] = {
        'photos': [_tile('i1', preview_url='/pv')],
        'next_cursor': None,
    }
    media = {
        'format': {'duration': '7.5'},
        'streams': [{'codec_type': 'video', 'width': 480}, {'codec_type': 'audio'}],
    }
    monkeypatch.setattr(rub, 'run_ffprobe', lambda probe, argv: json.dumps(media))
    rows = {r['bar']: r for r in ev.row_playback(ctx)}
    assert rows[ev.HOVER_MAX_SECONDS.name]['verdict'] == 'fail'
    assert rows[ev.HOVER_MAX_PIXELS.name]['verdict'] == 'pass'
    assert rows[ev.HOVER_AUDIO_STREAMS.name]['verdict'] == 'fail'


def test_hover_rows_without_any_prepared_preview_are_not_measured(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in ev.row_playback(_playback_ctx(tmp_path, _decision))}
    assert rows[ev.HOVER_MAX_SECONDS.name]['verdict'] == 'not_measured'


def _motion_ctx(
    tmp_path: Path,
    details: dict[str, dict[str, Any]],
    tiles: dict[str, dict[str, Any]],
    mode: str = 'direct',
) -> ev.Ctx:
    files = [
        _file('c', kind='motion_crafted', refusal_code='motion_range') | {'file': 'c.jpg'},
        _file('g', kind='motion_good') | {'file': 'g.jpg'},
        _file('k', kind='live_collision') | {'file': 'k.jpg'},
    ]
    set_v = ev.load_set_v(_manifest(tmp_path, files))
    gets = _library(
        [_tile(i, media_kind='photo', **tiles.get(i, {})) for i in ('i1', 'i2', 'i3')], {}
    )
    for i, name in (('i1', 'c.jpg'), ('i2', 'g.jpg'), ('i3', 'k.jpg')):
        gets[f'/library/photos/{i}'] = {'file_name': name} | details.get(i, {})
    gets['/library/photos/i2/motion/playback'] = {'mode': mode}
    return _ctx(FakeApi(gets), set_v, tmp_path)


def test_motion_row_passes_the_right_code_a_playing_clip_and_no_pairing(tmp_path: Path) -> None:
    ctx = _motion_ctx(tmp_path, {'i1': {'motion': {'code': 'motion_range'}}}, {})
    assert {r['verdict'] for r in ev.row_motion(ctx)} == {'pass'}


def test_motion_row_fails_a_wrong_code_a_dead_clip_and_a_wrong_pair(tmp_path: Path) -> None:
    ctx = _motion_ctx(
        tmp_path, {'i1': {'motion': {'code': 'other'}}}, {'i3': {'motion_url': '/m'}}, mode='none'
    )
    rows = {r['bar']: r for r in ev.row_motion(ctx)}
    assert {r['verdict'] for r in rows.values()} == {'fail'}
    assert rows[ev.MOTION_WRONG_PAIRS.name]['value'] == 1


def test_trim_helpers() -> None:
    assert ev.trim_span(10.0) == (1.0, 4.0)
    assert ev.span_equal({'start_s': 1.0004, 'end_s': 4.0}, 1.0, 4.0)
    assert not ev.span_equal({'start_s': 1.002, 'end_s': 4.0}, 1.0, 4.0)
    assert not ev.span_equal(None, 1.0, 4.0)
    assert ev.frames_off(3.034, 3.0, 30.0) == pytest.approx(1.02)


def _trim_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    served_trim: dict[str, Any] | None,
    copy_s: float,
    rescan_trim: dict[str, Any] | None,
) -> ev.Ctx:
    (tmp_path / 'a.mp4').write_bytes(b'original bytes')
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a', duration_s=10.0)]))
    gets = _library([_tile('i1')], {'i1': 'a.mp4'})
    gets['/library/videos/i1'] = [_detail('a.mp4'), _detail('a.mp4', trim=rescan_trim)]
    gets['/library/videos/i1/clip'] = {'state': 'done', 'file_url': '/f'}
    gets['/jobs/j1'] = {'status': 'completed'}
    api = FakeApi(gets, {'/library/videos/i1/clip': {'id': 'j1'}})
    api.put_answer = lambda path, body: {'trim': served_trim}
    ctx = _ctx(api, set_v, tmp_path, rescan=lambda: None)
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
    rows = ev.row_trim(_trim_ctx(tmp_path, monkeypatch, trim, 3.02, trim))
    assert {r['verdict'] for r in rows} == {'pass'}


def test_trim_row_fails_each_broken_fact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trim = {'start_s': 1.0, 'end_s': 4.0, 'revision': 1}
    rows = {
        r['bar']: r
        for r in ev.row_trim(
            _trim_ctx(tmp_path, monkeypatch, {'start_s': 1.5, 'end_s': 4.0}, 3.2, None)
        )
    }
    assert rows[ev.TRIM_SPAN_WRONG.name]['verdict'] == 'fail'
    assert rows[ev.TRIM_COPY_FRAMES_OFF.name]['verdict'] == 'fail'  # 0.2 s at 30 fps is 6 frames
    assert rows[ev.TRIM_LOST_AFTER_RESCAN.name]['verdict'] == 'fail'
    assert trim  # silence the unused name


def test_trim_row_a_changed_original_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trim = {'start_s': 1.0, 'end_s': 4.0, 'revision': 1}
    ctx = _trim_ctx(tmp_path, monkeypatch, trim, 3.0, trim)
    original = ctx.api.put_answer

    def touch(path: str, body: dict[str, Any]) -> Any:
        (tmp_path / 'a.mp4').write_bytes(b'rewritten')
        return original(path, body)

    ctx.api.put_answer = touch
    row = next(r for r in ev.row_trim(ctx) if r['bar'] == ev.TRIM_ORIGINAL_CHANGED.name)
    assert (row['verdict'], row['value']) == ('fail', 1)


def test_relative_error_and_walk_bytes(tmp_path: Path) -> None:
    assert ev.relative_error(101, 100) == pytest.approx(0.01)
    assert ev.relative_error(0, 0) == 0.0
    assert ev.relative_error(5, 0) == 1.0
    (tmp_path / 'thumbs' / 'a').mkdir(parents=True)
    (tmp_path / 'thumbs' / 'a' / 'x').write_bytes(b'12345')
    (tmp_path / 'thumbs' / 'y').write_bytes(b'123')
    (tmp_path / 'thumbs' / 'link').symlink_to(tmp_path / 'thumbs' / 'y')
    assert ev.walk_bytes(tmp_path, ['thumbs']) == 8


def _storage_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    served_bytes: int,
    bucket: dict[str, Any] | None = None,
) -> ev.Ctx:
    (tmp_path / 'derived').mkdir(exist_ok=True)
    (tmp_path / 'derived' / 'f').write_bytes(b'x' * 1000)
    roots = [
        {'root': 'store', 'kind': 'local', 'path': str(tmp_path), 'free_bytes': 500, 'known': True}
    ]
    roots += [bucket] if bucket else []
    use = {'bars': [{'kind': 'storyboards', 'bytes': served_bytes}], 'roots': roots}
    set_v = ev.load_set_v(_manifest(tmp_path, [_file('a', duration_s=3600.0)]))
    ctx = _ctx(
        FakeApi({'/library/storage': use}),
        set_v,
        tmp_path,
        measurements={'kind_dirs': {'storyboards': ['derived']}},
    )
    ctx.store_root = tmp_path
    monkeypatch.setattr(ev.shutil, 'disk_usage', lambda path: type('U', (), {'free': 500})())
    return ctx


def test_storage_row_passes_within_one_percent_and_fails_beyond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {r['bar']: r for r in ev.row_storage(_storage_ctx(tmp_path, monkeypatch, 1009))}
    assert rows[ev.STORAGE_BAR_VS_WALK.name]['verdict'] == 'pass'
    assert rows[ev.STORAGE_FREE_VS_DF.name]['verdict'] == 'pass'
    rows = {r['bar']: r for r in ev.row_storage(_storage_ctx(tmp_path, monkeypatch, 1020))}
    assert rows[ev.STORAGE_BAR_VS_WALK.name]['verdict'] == 'fail'


def test_storage_row_a_bucket_root_must_say_not_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = {'root': 's3', 'kind': 'bucket', 'path': None, 'free_bytes': 12345, 'known': True}
    rows = {
        r['bar']: r
        for r in ev.row_storage(_storage_ctx(tmp_path, monkeypatch, 1000, bucket=claims))
    }
    assert rows[ev.STORAGE_BUCKET_NOT_UNKNOWN.name]['verdict'] == 'fail'
    honest = claims | {'free_bytes': None, 'known': False}
    rows = {
        r['bar']: r
        for r in ev.row_storage(_storage_ctx(tmp_path, monkeypatch, 1000, bucket=honest))
    }
    assert rows[ev.STORAGE_BUCKET_NOT_UNKNOWN.name]['verdict'] == 'pass'


def test_storage_row_reports_derived_bytes_per_video_hour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _storage_ctx(tmp_path, monkeypatch, 1000)
    info = next(r for r in ev.row_storage(ctx) if r['bar'] == 'derived_bytes_per_video_hour')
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
    assert rub.ffprobe_of('/opt/ffmpeg/ffmpeg') == '/opt/ffmpeg/ffprobe'
    assert rub.ffprobe_of('ffmpeg') == 'ffprobe'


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
