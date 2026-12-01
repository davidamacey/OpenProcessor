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

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append(('GET', path, params))
        found = self.gets[path]
        if isinstance(found, list):
            return found.pop(0) if len(found) > 1 else found[0]
        return found(params) if callable(found) else found

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('POST', path, body))
        return self.posts[path]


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
