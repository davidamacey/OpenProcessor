"""library_eval_video: the highlight and memories rows and their ffmpeg-side rubrics."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_ctx as ve_ctx,
    _video_eval_rows_intake as ve_rows_intake,
    _video_eval_rows_judged as ve_rows_judged,
    _video_rubrics as rub,
    _video_set_v_input as vin,
    library_eval_video as ev,
)
from tests.bench import _video_eval_fakes as fx


# --- highlights and memories with clips ---


def test_momentary_curve_is_read_from_the_ametadata_file_not_from_stderr() -> None:
    text = (
        'frame:0    pts:0       pts_time:0\nlavfi.r128.M=-120.691\nlavfi.r128.S=-120.691\nlavfi.r128.I=-70.000\n'
        'frame:1    pts:4410    pts_time:0.1\nlavfi.r128.M=-23.5\nlavfi.r128.S=-30.0\n'
    )
    curve = rub.parse_momentary(text)
    assert curve == [(0.0, -120.691), (0.1, -23.5)]
    assert rub.loudness_near(curve, 0.09) == -23.5
    assert rub.loudness_near([], 1.0) is None


def test_the_loudness_graph_writes_through_ametadata_into_a_work_file(tmp_path: Path) -> None:
    argv = rub.loudness_argv(tmp_path / 'a.mp4', 12.0, 4.0, tmp_path / 'm.txt')
    graph = argv[argv.index('-af') + 1]
    assert graph == f'ebur128=metadata=1,ametadata=mode=print:file={tmp_path / "m.txt"}'
    assert argv[:4] == ['-ss', '12.000', '-t', '4.000']


def test_energy_mean_of_momentary_values_and_silence() -> None:
    assert rub.energy_mean_lufs([-20.0, -20.0]) == pytest.approx(-20.0)
    assert rub.energy_mean_lufs([-20.0, float('-inf')]) == pytest.approx(-23.0103, abs=1e-3)
    assert rub.energy_mean_lufs([]) is None


def test_music_below_speech_on_worked_numbers() -> None:
    # speech -20 LUFS; a mix at -19 holds music of 10^-1.9 - 10^-2 = 0.00259 -> -25.9 LUFS: 5.9 dB down, a miss
    assert rub.music_below_speech_db(-20.0, -19.0) == pytest.approx(5.9, abs=0.05)
    assert rub.music_below_speech_db(-20.0, -19.5) == pytest.approx(9.1, abs=0.1)
    assert (
        rub.music_below_speech_db(-20.0, -20.5) == rub.MUSIC_INAUDIBLE_DB
    )  # a mix quieter than the speech
    assert ve_bars.MEMORY_MUSIC_BELOW_SPEECH_DB.bar == 6.0


def test_a_highlight_is_good_with_a_subject_unblurred_and_not_cut_mid_word() -> None:
    good = {'id': 'a', 'subject_in_view': True, 'blurred': False, 'cut_mid_word': None}
    assert rub.good_by_rubric(good)
    assert not rub.good_by_rubric(good | {'subject_in_view': False})
    assert not rub.good_by_rubric(good | {'blurred': True})
    assert not rub.good_by_rubric(good | {'cut_mid_word': True})
    assert rub.good_by_rubric(good | {'cut_mid_word': False})


def test_the_judge_file_is_checked_against_the_sheet() -> None:
    ok = {'id': 'a', 'subject_in_view': True, 'blurred': False, 'cut_mid_word': None}
    assert rub.answer_problems([ok], ['a']) == []
    assert rub.answer_problems([], ['a']) == ['no answer for a']
    assert 'unknown id z' in rub.answer_problems([ok, ok | {'id': 'z'}], ['a'])
    assert any('twice' in p for p in rub.answer_problems([ok, ok], ['a']))
    assert any(
        'blurred' in p
        for p in rub.answer_problems(
            [{'id': 'a', 'subject_in_view': True, 'cut_mid_word': None}], ['a']
        )
    )
    assert any('blurred' in p for p in rub.answer_problems([ok | {'blurred': 'no'}], ['a']))
    assert not any(
        'cut_mid_word' in p for p in rub.answer_problems([ok], ['a'])
    )  # null is allowed there


def test_rubric_names_the_three_questions_and_forbids_names() -> None:
    for key in ('subject_in_view', 'blurred', 'cut_mid_word'):
        assert key in rub.HIGHLIGHT_RUBRIC
    assert 'Do not name anyone' in rub.HIGHLIGHT_RUBRIC


def test_span_times_are_three_frames_inside_the_span() -> None:
    assert ve_rows_judged.span_times(10.0, 20.0) == [11.0, 15.0, 19.0]


def _highlight_ctx(tmp_path: Path, n: int = 2, with_truth: bool = True) -> ve_ctx.Ctx:
    files = [fx.file_entry(f'v{i}', duration_s=60.0) for i in range(n)]
    set_v = vin.load_set_v(fx.manifest(tmp_path, files))
    tiles = [fx.tile(f'i{i}') for i in range(n)]
    gets = fx.library(tiles, {f'i{i}': f'v{i}.mp4' for i in range(n)})
    for i in range(n):
        gets[f'/library/videos/i{i}'] = fx.detail(
            f'v{i}.mp4', highlight={'start_s': 10.0, 'end_s': 20.0}
        )
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)
    ctx.run_ffmpeg = fx.FakeFfmpeg()
    if with_truth:
        rows = [
            {
                'video': 'v0.mp4',
                'label': 'X',
                'start_s': 15.0,
                'end_s': 18.0,
                'live_action': True,
                'stills': ['sx.jpg'],
            }
        ]
        ctx.truth = fx.write_truth(tmp_path, 'people', rows)
        gets['/library/timeline/photos'] = {
            'photos': [*tiles, fx.tile('ph1', media_kind='photo')],
            'next_cursor': None,
        }
        gets['/library/photos/ph1'] = {'file_name': 'sx.jpg'}
        gets['/library/people'] = {'people': [{'person_id': 'p1'}], 'next_cursor': None}
        gets['/library/people/p1/photos'] = {'photos': [{'image_id': 'ph1'}], 'next_cursor': None}
    return ctx


def test_prepare_highlight_writes_frames_loudness_and_the_excluded_flag(tmp_path: Path) -> None:
    ctx = _highlight_ctx(tmp_path)
    assert (
        ve_rows_judged.prepare_highlight(ctx) == 3
    )  # fewer than 40 highlights: too few, but the sheet is written
    rows = [json.loads(x) for x in (tmp_path / 'highlight_sheet.jsonl').read_text().splitlines()]
    assert [r['video'] for r in rows] == ['v0.mp4', 'v1.mp4']
    assert len(rows[0]['frames']) == 3
    assert rows[0]['loud_at_start'] == -20.0
    assert (rows[0]['in_excluded_span'], rows[1]['in_excluded_span']) == (True, False)
    assert 'subject_in_view' in (tmp_path / 'highlight_rubric.txt').read_text()
    assert isinstance(ctx.run_ffmpeg, fx.FakeFfmpeg)
    assert any('ebur128' in ' '.join(c) for c in ctx.run_ffmpeg.calls)


def test_a_highlight_of_a_clip_without_audio_has_its_frames_and_no_loudness(tmp_path: Path) -> None:
    ctx = _highlight_ctx(tmp_path)
    ctx.run_ffprobe = fx.FakeFfprobe(silent=('v1.mp4',))
    ve_rows_judged.prepare_highlight(ctx)
    rows = [json.loads(x) for x in (tmp_path / 'highlight_sheet.jsonl').read_text().splitlines()]
    silent, sound = rows[1], rows[0]
    assert len(silent['frames']) == 3
    assert (silent['loud_at_start'], silent['loud_at_end']) == (None, None)
    assert silent['loud_note'] == 'no audio stream'
    assert (sound['loud_at_start'], sound['loud_note']) == (-20.0, None)
    assert isinstance(ctx.run_ffmpeg, fx.FakeFfmpeg)
    ebur = [c for c in ctx.run_ffmpeg.calls if 'ebur128' in ' '.join(c)]
    assert (
        len(ebur) == 2
    )  # the clip with sound: span ends and whole file; the silent clip got neither


def test_the_rubric_says_a_missing_loudness_is_not_judged_rather_than_quiet() -> None:
    assert 'null' in rub.HIGHLIGHT_RUBRIC
    assert 'no audio' in rub.HIGHLIGHT_RUBRIC


class _SeriesFfmpeg(fx.FakeFfmpeg):
    """A whole-file ebur128 run (no ``-ss``) writes the canned series; other runs behave as the base fake."""

    def __init__(self, series: list[float]) -> None:
        super().__init__()
        self.series = series

    def __call__(self, argv: list[str]) -> None:
        if 'ebur128' in ' '.join(argv) and '-ss' not in argv:
            self.calls.append(argv)
            out = next(a for a in argv if 'file=' in a).split('file=')[1]
            Path(out).write_text(
                ''.join(
                    f'frame:{n} pts:0 pts_time:{n}\nlavfi.r128.M={v}\n'
                    for n, v in enumerate(self.series)
                )
            )
        else:
            super().__call__(argv)


def _sheet_rows(tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (tmp_path / 'highlight_sheet.jsonl').read_text().splitlines()]


def test_sheet_rule_applies_with_a_pause_in_the_file(tmp_path: Path) -> None:
    ctx = _highlight_ctx(tmp_path)
    ctx.run_ffmpeg = _SeriesFfmpeg([-20.0, -20.0, -50.0, -20.0])
    ve_rows_judged.prepare_highlight(ctx)
    row = _sheet_rows(tmp_path)[0]
    assert (row['file_has_pause'], row['file_has_cues'], row['cut_rule_applies']) == (
        True,
        False,
        True,
    )


def test_sheet_rule_does_not_apply_to_continuous_ambient_sound(tmp_path: Path) -> None:
    ctx = _highlight_ctx(tmp_path)
    ctx.run_ffmpeg = _SeriesFfmpeg([-30.0, -28.0, -33.0, -31.0])
    ve_rows_judged.prepare_highlight(ctx)
    row = _sheet_rows(tmp_path)[0]
    assert (row['file_has_pause'], row['file_has_cues'], row['cut_rule_applies']) == (
        False,
        False,
        False,
    )


def test_sheet_rule_applies_with_caption_cues_and_no_pause(tmp_path: Path) -> None:
    ctx = _highlight_ctx(tmp_path)
    set_v = ctx.set_v
    assert set_v
    set_v.files[0] = replace(set_v.files[0], caption_truth=(('embedded', ((1.0, 2.0, 'hi'),)),))
    ctx.run_ffmpeg = _SeriesFfmpeg([-30.0, -30.0, -30.0])
    ve_rows_judged.prepare_highlight(ctx)
    row = _sheet_rows(tmp_path)[0]
    assert (row['file_has_pause'], row['file_has_cues'], row['cut_rule_applies']) == (
        False,
        True,
        True,
    )


def test_a_dip_inside_the_first_momentary_window_is_not_a_pause() -> None:
    assert not rub.file_has_pause([(0.0, -90.0), (0.1, -60.0), (1.0, -30.0)])


def test_rubric_makes_cut_mid_word_null_where_the_rule_does_not_apply() -> None:
    assert 'cut_rule_applies is false, cut_mid_word must be null' in rub.HIGHLIGHT_RUBRIC
    assert 'no audio' in rub.HIGHLIGHT_RUBRIC


def _cut_answers(tmp_path: Path, applies: bool) -> None:
    (tmp_path / 'highlight_sheet.jsonl').write_text(
        json.dumps({'id': 'a', 'in_excluded_span': False, 'cut_rule_applies': applies}) + '\n'
    )
    (tmp_path / 'highlight_answers.jsonl').write_text(
        json.dumps({'id': 'a', 'subject_in_view': True, 'blurred': False, 'cut_mid_word': True})
        + '\n'
    )


def test_score_ignores_cut_mid_word_where_the_rule_does_not_apply_and_counts_it_where_it_does(
    tmp_path: Path,
) -> None:
    _cut_answers(tmp_path, False)
    assert ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))[0]['value'] == 1.0
    _cut_answers(tmp_path, True)
    assert ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))[0]['value'] == 0.0


def test_score_refuses_an_old_sheet_without_cut_rule_applies(tmp_path: Path) -> None:
    _cut_answers(tmp_path, True)
    (tmp_path / 'highlight_sheet.jsonl').write_text(
        json.dumps({'id': 'a', 'in_excluded_span': False}) + '\n'
    )
    with pytest.raises(SystemExit) as exc:
        ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))
    assert exc.value.code == 8


def _answers(tmp_path: Path, ids: list[str], good: int) -> None:
    rows = [
        {'id': i, 'subject_in_view': n < good, 'blurred': False, 'cut_mid_word': None}
        for n, i in enumerate(ids)
    ]
    (tmp_path / 'highlight_answers.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def _sheet(tmp_path: Path, n: int, flagged: int = 0) -> list[str]:
    ids = [f'v{i}' for i in range(n)]
    rows = [
        {'id': i, 'in_excluded_span': k < flagged, 'cut_rule_applies': True}
        for k, i in enumerate(ids)
    ]
    (tmp_path / 'highlight_sheet.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return ids


def test_score_highlight_passes_at_32_of_40_and_fails_at_31(tmp_path: Path) -> None:
    ids = _sheet(tmp_path, 40)
    _answers(tmp_path, ids, 32)
    rows = {r['bar']: r for r in ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))}
    assert rows[ve_bars.HIGHLIGHT_GOOD.name]['verdict'] == 'pass'
    assert rows[ve_bars.HIGHLIGHT_EXCLUDED_PERSON.name]['verdict'] == 'pass'
    _answers(tmp_path, ids, 31)
    assert ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))[0]['verdict'] == 'fail'


def test_score_highlight_with_fewer_than_forty_rated_is_too_few(tmp_path: Path) -> None:
    ids = _sheet(tmp_path, 12)
    _answers(tmp_path, ids, 12)
    assert (
        ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))[0]['verdict'] == 'too_few'
    )


def test_score_highlight_one_highlight_in_an_excluded_span_fails(tmp_path: Path) -> None:
    ids = _sheet(tmp_path, 40, flagged=1)
    _answers(tmp_path, ids, 40)
    rows = {r['bar']: r for r in ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))}
    assert (
        rows[ve_bars.HIGHLIGHT_EXCLUDED_PERSON.name]['verdict'],
        rows[ve_bars.HIGHLIGHT_EXCLUDED_PERSON.name]['value'],
    ) == ('fail', 1)


def test_score_highlight_refuses_an_invalid_judge_file_and_a_missing_one(tmp_path: Path) -> None:
    ids = _sheet(tmp_path, 3)
    with pytest.raises(SystemExit) as exc:
        ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))
    assert exc.value.code == 8
    _answers(tmp_path, ids[:2], 2)
    with pytest.raises(SystemExit):
        ve_rows_judged.row_highlight(fx.make_ctx(None, None, tmp_path))


def _memory_ctx(
    tmp_path: Path, ffmpeg: fx.FakeFfmpeg, n_memories: int = 1, with_truth: bool = False
) -> ve_ctx.Ctx:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a', duration_s=60.0)]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    gets['/library/memories'] = {
        'memories': [{'memory_id': f'm{k}'} for k in range(n_memories)],
        'next_cursor': None,
    }
    clip = {'image_id': 'i1', 'start_s': 10.0, 'end_s': 20.0, 'with_sound': True}
    for k in range(n_memories):
        gets[f'/library/memories/m{k}/timeline'] = {
            'timeline': {
                'items': [
                    {'image_id': 'i1', 'start_s': 3.0, 'duration_s': 10.0, 'clip': clip},
                    {'image_id': 'i9', 'start_s': 0.0, 'duration_s': 3.0, 'clip': None},
                ]
            }
        }
    gets['/library/renders/r1'] = {'status': 'done', 'file_url': '/render.mp4'}
    gets['/jobs/j1'] = {'status': 'completed'}
    api = fx.FakeApi(
        gets,
        {
            f'/library/memories/m{k}/renders': {'render_id': 'r1', 'job_id': 'j1'}
            for k in range(n_memories)
        }
        | {'/library/media/capture_time': {}},
    )
    ctx = fx.make_ctx(api, set_v, tmp_path)
    ctx.run_ffmpeg = ffmpeg
    return ctx


@pytest.fixture(autouse=True)
def builds(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The product's event and memories builds are the memories kit's ``build``; here it only records."""
    calls: list[Any] = []

    def record(api: Any, timeout: float) -> int:
        calls.append(list(api.calls))
        return 1

    monkeypatch.setattr(ve_rows_judged, 'build_memories', record)
    return calls


def test_clip_dates_are_fixed_and_fall_on_a_few_distinct_days() -> None:
    names = [f'c{n:02d}.mp4' for n in range(ve_rows_judged.DATED_CLIPS)]
    dates = ve_rows_judged.clip_dates(names)
    assert dates == ve_rows_judged.clip_dates(names)  # no clock, no randomness
    assert len(set(dates.values())) == len(names)
    assert len({d[:10] for d in dates.values()}) == ve_rows_judged.DATED_DAYS
    assert all(len(d) == len('2023-06-10T10:00:00') and 'Z' not in d for d in dates.values())


def test_prepare_memories_dates_the_clips_then_builds_then_renders(
    tmp_path: Path, builds: list[Any]
) -> None:
    ctx = _memory_ctx(tmp_path, fx.FakeFfmpeg())
    ve_rows_judged.prepare_memories(ctx)
    dated = [c for c in ctx.api.calls if c[1] == '/library/media/capture_time']
    assert dated == [
        (
            'POST',
            '/library/media/capture_time',
            {'selection': {'media_ids': ['i1']}, 'set_taken_local': '2023-06-10T10:00:00'},
        )
    ]
    assert json.loads((tmp_path / 'memories_dates.json').read_text()) == {
        'a.mp4': '2023-06-10T10:00:00'
    }
    assert len(builds) == 1  # one build, after the dates and before any memory is read
    assert builds[0][-1][:2] == ('POST', '/library/media/capture_time')
    assert not any(c[1] == '/library/memories' for c in builds[0])


def test_prepare_memories_refuses_when_no_set_v_clip_is_in_the_library(tmp_path: Path) -> None:
    ctx = _memory_ctx(tmp_path, fx.FakeFfmpeg())
    ctx.api.gets['/library/timeline/photos'] = {'photos': [], 'next_cursor': None}
    with pytest.raises(SystemExit):
        ve_rows_judged.prepare_memories(ctx)


def test_prepare_memories_stop_message_carries_the_last_served_job_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx = _memory_ctx(tmp_path, fx.FakeFfmpeg())
    ctx.api.gets['/jobs/j1'] = {
        'status': 'failed',
        'error_code': 'encoder_unavailable',
        'error_message': 'the render service has no working video encoder',
        'attempt': 1,
        'max_attempts': 1,
        'progress': {'done': 3},
    }
    with pytest.raises(SystemExit) as stop:
        ve_rows_judged.prepare_memories(ctx)
    assert stop.value.code == 8
    err = capsys.readouterr().err
    assert 'the render of memory m0 did not complete' in err
    assert 'job j1 ended failed after' in err
    assert "error_code='encoder_unavailable'" in err
    assert 'attempt=1/1' in err


def test_prepare_memories_records_a_silent_render_as_not_measurable(tmp_path: Path) -> None:
    fake = fx.FakeFfmpeg()
    ctx = _memory_ctx(tmp_path, fake)
    ctx.run_ffprobe = fx.FakeFfprobe(silent=('render.mp4',))
    assert ve_rows_judged.prepare_memories(ctx) == 3
    clip = json.loads((tmp_path / 'memories_prepare.json').read_text())[0]['clips'][0]
    assert clip['mix_lufs'] is None
    assert clip['speech_lufs'] == pytest.approx(-20.0)
    assert not any('render.mp4' in ' '.join(a) and 'ebur128' in ' '.join(a) for a in fake.calls)


def test_prepare_memories_renders_measures_and_writes_the_records(tmp_path: Path) -> None:
    ctx = _memory_ctx(tmp_path, fx.FakeFfmpeg(speech='-20', mix='-26', ssim=0.97))
    assert ve_rows_judged.prepare_memories(ctx) == 3  # one memory: fewer than ten
    clip = json.loads((tmp_path / 'memories_prepare.json').read_text())[0]['clips'][0]
    assert clip['ssim'] == pytest.approx(0.97)
    assert (clip['speech_lufs'], clip['mix_lufs']) == (pytest.approx(-20.0), pytest.approx(-26.0))
    assert clip['with_sound'] is True
    posted = [c for c in ctx.api.calls if c[0] == 'POST' and c[1].endswith('/renders')]
    assert posted[0][2] == {'preset': 'landscape_1080p'}


def _records(tmp_path: Path, clips: list[dict[str, Any]], memories: int = 10) -> ve_ctx.Ctx:
    records = [{'memory_id': f'm{k}', 'clips': clips} for k in range(memories)]
    (tmp_path / 'memories_prepare.json').write_text(json.dumps(records))
    return fx.make_ctx(None, None, tmp_path)


def _clip(**kw: Any) -> dict[str, Any]:
    return {
        'video': 'a.mp4',
        'with_sound': True,
        'ssim': 0.95,
        'speech_lufs': -20.0,
        'mix_lufs': -19.5,
        'in_excluded_span': False,
    } | kw


def test_score_memories_passes_matching_frames_audible_speech_and_ducked_music(
    tmp_path: Path,
) -> None:
    assert {r['verdict'] for r in ve_rows_judged.row_memories(_records(tmp_path, [_clip()]))} == {
        'pass'
    }


def test_score_memories_names_how_many_clips_the_kit_dated(tmp_path: Path) -> None:
    ctx = _records(tmp_path, [_clip()])
    assert ve_rows_judged.row_memories(ctx)[0]['dated_clips'] is None
    (tmp_path / 'memories_dates.json').write_text(json.dumps({'a.mp4': 'x', 'b.mp4': 'y'}))
    assert ve_rows_judged.row_memories(ctx)[0]['dated_clips'] == 2


def test_score_memories_fails_each_broken_fact(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ve_rows_judged.row_memories(
            _records(
                tmp_path,
                [_clip(ssim=0.85, mix_lufs=-19.0, speech_lufs=-55.0, in_excluded_span=True)],
            )
        )
    }
    assert {r['verdict'] for r in rows.values()} == {'fail'}
    assert rows[ve_bars.MEMORY_EXCLUDED_CLIPS.name]['value'] == 10


def test_score_memories_with_fewer_than_ten_memories_is_too_few(tmp_path: Path) -> None:
    assert (
        ve_rows_judged.row_memories(_records(tmp_path, [_clip()], memories=9))[0]['verdict']
        == 'too_few'
    )


def test_score_memories_a_silent_clip_is_left_out_of_the_sound_bars(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in ve_rows_judged.row_memories(
            _records(tmp_path, [_clip(with_sound=False, mix_lufs=None)])
        )
    }
    assert rows[ve_bars.MEMORY_MUSIC_BELOW_SPEECH_DB.name]['verdict'] == 'not_measured'


def test_help_lists_highlight_memories_and_the_two_steps(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    out = capsys.readouterr().out
    for word in ('highlight', 'memories', '--prepare', '--score', '--answers'):
        assert word in out


def test_prepare_and_score_together_are_refused() -> None:
    with pytest.raises(SystemExit):
        ev.main(
            ['--row', 'highlight', '--prepare', '--score', '--project', 'x', '--work', '/tmp/x']
        )


# --- the ingest row asks for a date only of clips whose container carries one ---


def _ingest_ctx(tmp_path: Path, undated: tuple[str, ...]) -> ve_ctx.Ctx:
    names = ('d0', 'd1', 'n0', 'n1')
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry(n) for n in names]))
    tiles = [
        fx.tile(f'i{n}', taken_local=None) if n in ('d1', 'n1') else fx.tile(f'i{n}') for n in names
    ]
    ctx = fx.make_ctx(
        fx.FakeApi(fx.library(tiles, {f'i{n}': f'{n}.mp4' for n in names})), set_v, tmp_path
    )
    ctx.run_ffprobe = fx.FakeFfprobe(undated=undated)
    return ctx


def _incomplete(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(r for r in rows if r['bar'] == ve_bars.INGEST_INCOMPLETE_ITEMS.name)


def test_a_clip_without_a_container_date_is_exempt_from_the_date_but_one_with_it_is_not(
    tmp_path: Path,
) -> None:
    ctx = _ingest_ctx(tmp_path, undated=('n0.mp4', 'n1.mp4'))
    row = _incomplete(ve_rows_intake.row_ingest(ctx))
    assert row['files'] == ['d1.mp4']  # dated container, no date served
    assert row['value'] == 1
    assert row['exempt_no_container_date'] == 2


def test_a_missing_poster_still_fails_a_clip_with_no_container_date(tmp_path: Path) -> None:
    ctx = _ingest_ctx(tmp_path, undated=('n0.mp4', 'n1.mp4'))
    ctx.api.gets['/library/videos/in1'] = fx.detail('n1.mp4', poster_url=None)
    assert _incomplete(ve_rows_intake.row_ingest(ctx))['files'] == ['d1.mp4', 'n1.mp4']


def test_each_file_is_probed_once_and_the_answer_is_kept_in_the_work_dir(tmp_path: Path) -> None:
    ctx = _ingest_ctx(tmp_path, undated=('n0.mp4',))
    ve_rows_intake.row_ingest(ctx)
    assert isinstance(ctx.run_ffprobe, fx.FakeFfprobe)
    first = len(ctx.run_ffprobe.calls)
    ve_rows_intake.row_ingest(ctx)
    assert first == 4
    assert len(ctx.run_ffprobe.calls) == first
    kept = json.loads((tmp_path / 'container_dates.json').read_text())
    assert kept == {'d0.mp4': True, 'd1.mp4': True, 'n0.mp4': False, 'n1.mp4': True}
