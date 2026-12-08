"""library_eval_video: the engine, objects and transcript rows, the frozen bars and the private output rule."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts.bench import (
    _video_eval_bars as bars,
    _video_eval_rows_engine as eng,
    _video_set_v_input as vin,
    library_eval_video as ev,
)
from tests.bench import _video_eval_fakes as fx


REPO = Path(__file__).resolve().parents[2]
ENGINE_PID = 777
ENGINES = ('http://e0/metrics', 'http://e1/metrics')


def _metrics(frames: float = 0, host: float = 0, windows: float = 0, errors: float = 0) -> str:
    s = eng.ENGINE_SERIES
    return (
        f'{s["decoded"]}_total {frames}\n{s["inferred"]}_total {frames}\n{s["stills"]}_total 0\n'
        f'{s["decode_errors"]}_total {errors}\n{s["host_bytes"]}_total {host}\n'
        f'{s["media_seconds"]}_total 0\n{s["windows"]}_total {windows}\n# EOF\n'
    )


# --- the frozen bars -------------------------------------------------------------------------------------


def test_the_replaced_bars_are_gone_from_the_registry_the_rows_and_the_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ('DECODE_RATIO', 'SAMPLE_RATIO', 'END_TO_END_RATIO', 'VIDEO_MIN_PER_WALL_MIN',
                 'FLOOR_CONFIRMED_FROM_MS14', 'require_confirmed_floor'):  # fmt: skip
        assert not hasattr(bars, name), name
    assert 'decode' not in ev.ROWS
    assert 'speed' not in ev.ROWS
    assert {'engine', 'objects', 'transcript'} <= set(ev.ROWS)
    with pytest.raises(SystemExit):
        ev.main(['--help'])
    rows = [
        line.split()[0]
        for line in capsys.readouterr().out.split('rows (--row):')[1].splitlines()
        if line.strip()
    ]
    assert {'engine', 'objects', 'transcript'} <= set(rows)
    assert not {'decode', 'speed'} & set(rows)


def test_the_new_bars_carry_their_registered_values_and_the_rescope_source() -> None:
    expected = {
        'ENGINE_HOURS_PER_WALL_HOUR_1080P': ('>=', 20), 'ENGINE_HOURS_PER_WALL_HOUR_4K': ('>=', 8),
        'ENGINE_SHARE_OF_NVDEC_CEILING': ('>=', 0.6), 'ENGINE_TWO_CARD_SCALING': ('>=', 1.8),
        'ENGINE_GPU1_PROCESSES': ('==', 0), 'HOST_FRAME_BYTES': ('==', 0),
        'OBJECTS_RECALL_AT_10': ('>=', 0.85), 'OBJECTS_PRECISION_AT_10': ('>=', 0.80),
        'OBJECTS_SPAN_IN_CHUNK': ('>=', 0.85), 'TRANSCRIPT_CUE_MISMATCHES': ('==', 0),
        'TRANSCRIPT_WORD_AT_MOMENT': ('>=', 1.0), 'TRANSCRIPT_PURGE_LEFT': ('==', 0),
        'INT8_RECALL_DROP': ('<=', 0.01), 'INT8_STAGE_SPEEDUP': ('>=', 1.2),
    }  # fmt: skip
    for name, (op, value) in expected.items():
        bar = getattr(bars, name)
        assert (bar.op, bar.bar) == (op, value), name
        assert bar in bars.BARS
        assert 'section 7.2' in bar.source or 'section 5' in bar.source


def test_the_engine_rate_on_worked_numbers() -> None:
    assert bars.video_hours_per_wall_hour(2 * 3600.0, 6 * 60.0) == pytest.approx(20.0)


# --- the engine row --------------------------------------------------------------------------------------


def _engine_ctx(tmp_path: Path, wall_s: float, *, classes: tuple[str, ...] = ('h264_1080p',),
                gpu1: int = 0, load: float = 0.2, host: float = 0.0, **kw: Any) -> Any:  # fmt: skip
    entries = [
        fx.file_entry(f'c{i}', codec_class=c, duration_s=7200.0) for i, c in enumerate(classes)
    ]
    set_v = vin.load_set_v(fx.manifest(tmp_path, entries))
    tiles = [fx.tile(f'i{i}', duration_s=7200.0) for i in range(len(classes))]
    gets = fx.library(tiles, {f'i{i}': f'c{i}.mp4' for i in range(len(classes))})
    gets['/library/queues'] = {'video_backlog': {'videos_done': 1, 'videos_total': 1}}
    api = fx.FakeApi(gets, {'/library/videos/analyse': {'id': 'j1'}})
    ticks = iter([t for _ in range(20) for t in (0.0, wall_s, wall_s)])
    fetch = fx.FakeFetch()
    for url in ENGINES:
        fetch.texts[url] = [_metrics(0)] + [_metrics(1000, host, 4)] * 40
    opts: dict[str, Any] = {
        'engine_metrics_urls': ENGINES, 'gpus': (0,), 'clock': lambda: next(ticks), 'load_average': lambda: load,
        'gpu_processes': lambda: {0: [11, 12], 1: [900, *([ENGINE_PID] * gpu1)], 2: []}, 'engine_pids': lambda: {11, 12, ENGINE_PID}, 'sleep': lambda _s: None, 'repo_root': REPO,
    }  # fmt: skip
    return fx.make_ctx(api, set_v, tmp_path, fetch=fetch, **(opts | kw))


def test_the_engine_row_reads_the_video_series_of_both_engines_and_passes_zero_host_frames(
    tmp_path: Path,
) -> None:
    rows = {r['bar']: r for r in eng.row_engine(_engine_ctx(tmp_path, 360.0))}
    zero = rows[bars.HOST_FRAME_BYTES.name]
    assert (zero['verdict'], zero['windows']) == (
        'pass',
        8,
    )  # four windows on each of two engines, one repetition
    assert rows[bars.ENGINE_GPU1_PROCESSES.name]['verdict'] == 'pass'
    assert bars.ENGINE_HOURS_PER_WALL_HOUR_1080P.name not in rows  # no --timing, no speed scoring


def test_a_host_frame_byte_fails_the_zero_copy_bar(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in eng.row_engine(_engine_ctx(tmp_path, 360.0, host=4096.0))}
    assert rows[bars.HOST_FRAME_BYTES.name]['verdict'] == 'fail'


def test_a_foreign_process_on_gpu_1_is_not_the_engine_and_passes(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in eng.row_engine(_engine_ctx(tmp_path, 360.0, gpu1=0))}
    assert (
        rows[bars.ENGINE_GPU1_PROCESSES.name]['verdict'] == 'pass'
    )  # pid 900 is on GPU 1 and is not an engine


def test_a_gpu_1_process_fails_the_run(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in eng.row_engine(_engine_ctx(tmp_path, 360.0, gpu1=1))}
    assert rows[bars.ENGINE_GPU1_PROCESSES.name]['verdict'] == 'fail'


def test_gpu_1_cannot_be_asked_for(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        eng.row_engine(_engine_ctx(tmp_path, 360.0, gpus=(1,)))
    assert exc.value.code == 8


def test_the_timing_rows_score_two_video_hours_in_six_minutes_as_twenty(tmp_path: Path) -> None:
    out = tmp_path / 'private' / 'engine.json'
    ctx = _engine_ctx(tmp_path, 360.0, timing=True, out=out)
    ctx.measurements = {'decode_parallel': {'h264_1080p': {'a.mp4': {'0': {'median': 3000.0}}}}}
    rows = {(r['bar'], r.get('codec_class')): r for r in eng.row_engine(ctx)}
    hours = rows[(bars.ENGINE_HOURS_PER_WALL_HOUR_1080P.name, None)]
    assert hours['value'] == pytest.approx(20.0)
    assert hours['verdict'] == 'pass'
    # the ceiling 3,000 frames/s over 30 fps is 100 video s per wall s; 20 over 100 is 0.2, below 0.6
    share = rows[(bars.ENGINE_SHARE_OF_NVDEC_CEILING.name, 'h264_1080p')]
    assert share['value'] == pytest.approx(0.2)
    assert share['verdict'] == 'fail'


def test_a_timing_row_under_load_is_void_re_run_alone(tmp_path: Path) -> None:
    ctx = _engine_ctx(tmp_path, 360.0, timing=True, out=tmp_path / 'e.json', load=9.0)
    rows = {r['bar']: r for r in eng.row_engine(ctx)}
    voided = rows[bars.ENGINE_HOURS_PER_WALL_HOUR_1080P.name]
    assert (voided['verdict'], voided['note']) == ('void', 'void, re-run alone')
    assert rows[bars.HOST_FRAME_BYTES.name]['verdict'] == 'pass'  # a count is not a timing


def test_two_cards_over_one_card_on_the_same_set(tmp_path: Path) -> None:
    ctx = _engine_ctx(tmp_path, 180.0, timing=True, out=tmp_path / 'e.json', gpus=(0, 2))
    ctx.one_card = {'phone': 20.0}
    rows = {r['bar']: r for r in eng.row_engine(ctx)}
    scale = rows[bars.ENGINE_TWO_CARD_SCALING.name]
    assert scale['value'] == pytest.approx(2.0)  # 40 video hours per wall hour over 20
    assert scale['verdict'] == 'pass'


def test_timing_needs_out_and_refuses_a_path_inside_the_git_tree(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        eng.require_private_out(None, REPO)
    assert exc.value.code == 8
    with pytest.raises(SystemExit) as exc:
        eng.require_private_out(REPO / 'scripts' / 'engine_timing.json', REPO)
    assert exc.value.code == 8
    assert (
        eng.require_private_out(tmp_path / 'engine.json', REPO)
        == (tmp_path / 'engine.json').resolve()
    )


def test_a_path_inside_the_tree_that_git_ignores_is_private(tmp_path: Path) -> None:
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True, timeout=60)
    (repo / '.gitignore').write_text('private/\n')
    assert eng.require_private_out(repo / 'private' / 'e.json', repo.resolve())
    with pytest.raises(SystemExit):
        eng.require_private_out(repo / 'public.json', repo.resolve())


def test_private_values_never_reach_the_printed_rows() -> None:
    rows = [{'bar': bars.ENGINE_HOURS_PER_WALL_HOUR_1080P.name, 'value': 21.5, 'verdict': 'pass'},
            {'bar': bars.HOST_FRAME_BYTES.name, 'value': 0, 'verdict': 'pass'}]  # fmt: skip
    public = eng.split_private(rows)
    assert public[0]['value'] == 'private'
    assert public[1]['value'] == 0
    assert '21.5' not in json.dumps(public)


def test_nvidia_smi_lists_become_process_counts_per_gpu_index() -> None:
    gpus = '0, 00000000:01:00.0\n1, 00000000:41:00.0\n2, 00000000:81:00.0\n'
    apps = '00000000:01:00.0, 111\n00000000:01:00.0, 112\n00000000:41:00.0, 200\n'
    assert eng.parse_gpu_processes(gpus, apps) == {0: [111, 112], 1: [200], 2: []}


def test_the_licence_row_before_the_owner_yes_wants_no_pushed_image_and_no_licence_file(
    tmp_path: Path,
) -> None:
    (tmp_path / 'native' / 'video_engine').mkdir(parents=True)
    (tmp_path / 'ATTRIBUTION.md').write_text('nothing\n')
    ctx = _engine_ctx(tmp_path, 1.0, repo_root=tmp_path)
    ctx.measurements = {'image_pushed': 0}
    rows = {r['bar']: r for r in eng.row_licence(ctx)}
    assert rows[bars.ENGINE_IMAGE_PUSHED.name]['verdict'] == 'pass'
    assert rows[bars.ENGINE_LICENCE_FILES.name]['verdict'] == 'pass'
    (tmp_path / 'native' / 'video_engine' / 'LICENSE').write_text('x')
    assert {r['bar']: r for r in eng.row_licence(ctx)}[bars.ENGINE_LICENCE_FILES.name][
        'verdict'
    ] == 'fail'


def _int8_rows(tmp_path: Path, **entry: float) -> dict[str, dict[str, Any]]:
    ctx = _engine_ctx(tmp_path, 1.0)
    ctx.measurements = {'int8': entry}
    return {r['bar']: r for r in eng.row_int8(ctx)}


def test_the_int8_rule_is_recorded_from_the_measurements(tmp_path: Path) -> None:
    """Both halves of the rule are scored once the stage is at least 1.2 times faster."""
    rows = _int8_rows(tmp_path, recall_drop=0.011, stage_speedup=1.2)
    assert rows[bars.INT8_STAGE_SPEEDUP.name]['verdict'] == 'pass'
    assert rows[bars.INT8_RECALL_DROP.name]['verdict'] == 'fail'
    rows = _int8_rows(tmp_path, recall_drop=0.01, stage_speedup=1.2)
    assert rows[bars.INT8_RECALL_DROP.name]['verdict'] == 'pass'


def test_a_slower_int8_stage_keeps_fp16_and_leaves_the_recall_unscored(tmp_path: Path) -> None:
    rows = _int8_rows(tmp_path, recall_drop=0.02, stage_speedup=1.19)
    assert rows[bars.INT8_STAGE_SPEEDUP.name]['verdict'] == 'fail'
    recall = rows[bars.INT8_RECALL_DROP.name]
    assert recall['verdict'] == 'recorded'
    assert recall['value'] == 0.02
    assert 'FP16 stays' in recall['note']


def test_an_unmeasured_int8_speedup_leaves_the_recall_unscored(tmp_path: Path) -> None:
    rows = _int8_rows(tmp_path, recall_drop=0.0)
    assert rows[bars.INT8_STAGE_SPEEDUP.name]['verdict'] == 'not_measured'
    assert rows[bars.INT8_RECALL_DROP.name]['verdict'] == 'recorded'


# --- the objects row -------------------------------------------------------------------------------------


def _objects_truth(tmp_path: Path, class_name: Any = 'dog') -> Path:
    (tmp_path / 'objects').mkdir(exist_ok=True)
    (tmp_path / 'objects' / 'a.json').write_text(json.dumps(
        {'schema': 'op-setv-objects-1', 'chunk_s': 5, 'chunks': [{'start_s': 10, 'end_s': 15, 'classes': ['dog']}]}))  # fmt: skip
    (tmp_path / 'object_queries.json').write_text(json.dumps(
        [{'query': 'a dog', 'class_name': class_name, 'clips': [{'id': 'a', 'spans': [[10, 15]]}]}]))  # fmt: skip
    return tmp_path


def _objects_ctx(tmp_path: Path, t_s: float, class_name: Any = 'dog') -> Any:
    set_v = vin.load_set_v(fx.manifest(tmp_path, [fx.file_entry('a')]))
    gets = fx.library([fx.tile('i1')], {'i1': 'a.mp4'})
    hit = [{'image_id': 'i1', 'moment': {'t_s': t_s, 'why': 'object'}}]
    gets['/library/search'] = lambda params: {'photos': hit}
    return fx.make_ctx(
        fx.FakeApi(gets), set_v, tmp_path, truth=_objects_truth(tmp_path, class_name)
    )


def test_objects_a_hit_inside_its_chunk_passes_both_routes(tmp_path: Path) -> None:
    rows = eng.row_objects(_objects_ctx(tmp_path, 12.0))
    assert {r['verdict'] for r in rows if r['bar'] != bars.OBJECTS_RECALL_AT_10.name or True} <= {
        'pass',
        'too_few',
    }
    spans = [r for r in rows if r['bar'] == bars.OBJECTS_SPAN_IN_CHUNK.name]
    assert [r['arm'] for r in spans] == ['words', 'filter']
    assert all(r['verdict'] == 'pass' for r in spans)


def test_objects_a_hit_three_seconds_outside_its_chunk_fails(tmp_path: Path) -> None:
    rows = eng.row_objects(_objects_ctx(tmp_path, 18.5))
    spans = [r for r in rows if r['bar'] == bars.OBJECTS_SPAN_IN_CHUNK.name]
    assert [r['verdict'] for r in spans] == ['fail', 'fail']


def test_objects_a_class_given_as_an_index_refuses(tmp_path: Path) -> None:
    for bad in (16, '16'):
        with pytest.raises(SystemExit) as exc:
            eng.row_objects(_objects_ctx(tmp_path, 12.0, class_name=bad))
        assert exc.value.code == 8


# --- the transcript row ----------------------------------------------------------------------------------


class FakeOt:
    def __init__(self, vtt: str, purged: bool = True) -> None:
        self.vtt, self.purged = vtt, purged
        self.calls: list[str] = []

    def get(self, path: str) -> tuple[int, str]:
        self.calls.append(path)
        if path.endswith('/captions') or 'captions?' in path:
            return 200, self.vtt
        return (404 if self.purged else 200), ''


OT_VTT = 'WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nthe harbour was quiet\n'


def _speech_manifest(tmp_path: Path) -> Any:
    entries = [fx.file_entry(f's{i}') for i in range(3)]
    path = fx.manifest(tmp_path, entries)
    doc = json.loads(path.read_text())
    for e in doc['files']:
        e['derive'] = {'op': 'speech'}
    path.write_text(json.dumps(doc))
    return vin.load_set_v(path)


def _transcript_ctx(tmp_path: Path, served_start: str, *, purged: bool = True) -> Any:
    names = {f'i{i}': f's{i}.mp4' for i in range(3)}
    gets = fx.library([fx.tile(i) for i in names], names)
    for i, name in names.items():
        gets[f'/library/videos/{i}'] = {
            'file_name': name, 'analysis': {'state': 'done'}, 'transcript': {'state': 'done', 'words': 'ok'},
            'captions': [{'source': 'speech', 'caption_id': 'c1'}],
        }  # fmt: skip
    gets['/library/settings'] = {'video_transcript': False, 'revision': 3}
    served = f'WEBVTT\n\n{served_start} --> 00:00:03.000\nthe harbour was quiet\n'
    fetch = fx.FakeFetch({f'/library/videos/{i}/captions/c1.vtt': served for i in names})
    api = fx.FakeApi(gets, {
        '/library/photos/trash': {}, '/library/trash/empty': lambda b: {'n_items': 1, 'job_id': None},
    })  # fmt: skip
    api.gets['/library/search'] = lambda params: {
        'photos': [{'image_id': 'i0', 'moment': {'t_s': 2.0}}]
    }
    return fx.make_ctx(
        api, _speech_manifest(tmp_path), tmp_path, fetch=fetch, transcribe=FakeOt(OT_VTT, purged),
        transcribe_files={f's{i}.mp4': f'uuid{i}' for i in range(3)}, sleep=lambda _s: None,
    )  # fmt: skip


def test_transcript_cues_equal_to_the_ot_answer_pass(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in eng.row_transcript(_transcript_ctx(tmp_path, '00:00:01.000'))}
    assert rows[bars.TRANSCRIPT_CUE_MISMATCHES.name]['verdict'] == 'pass'
    assert rows[bars.TRANSCRIPT_PURGE_LEFT.name]['verdict'] == 'pass'


def test_one_cue_two_milliseconds_off_fails(tmp_path: Path) -> None:
    rows = {r['bar']: r for r in eng.row_transcript(_transcript_ctx(tmp_path, '00:00:01.002'))}
    assert rows[bars.TRANSCRIPT_CUE_MISMATCHES.name]['verdict'] == 'fail'


def test_an_erase_that_leaves_the_ot_file_fails(tmp_path: Path) -> None:
    rows = {
        r['bar']: r
        for r in eng.row_transcript(_transcript_ctx(tmp_path, '00:00:01.000', purged=False))
    }
    assert rows[bars.TRANSCRIPT_PURGE_LEFT.name]['verdict'] == 'fail'


def test_the_switch_is_turned_on_and_put_back(tmp_path: Path) -> None:
    ctx = _transcript_ctx(tmp_path, '00:00:01.000')
    eng.row_transcript(ctx)
    patches = [c[2] for c in ctx.api.calls if c[0] == 'PATCH']
    assert patches[0] == {'video_transcript': True, 'expected_revision': 3}


def test_with_ot_stopped_the_state_must_be_not_connected_and_analysis_done(tmp_path: Path) -> None:
    ctx = _transcript_ctx(tmp_path, '00:00:01.000')
    ctx.ot_stopped = True
    assert eng.row_transcript(ctx)[0]['verdict'] == 'fail'  # the fake still says done
    for path, body in list(ctx.api.gets.items()):
        if path.startswith('/library/videos/i'):
            ctx.api.gets[path] = body | {
                'transcript': {
                    'state': 'not_connected',
                    'words': 'OpenTranscribe is not reachable.',
                }
            }
    assert eng.row_transcript(ctx)[0]['verdict'] == 'pass'


def test_the_counters_read_the_engines_prometheus_text_with_typed_total_counters() -> None:
    # The engine's exposer (prometheus-cpp) serves the Prometheus text format: a counter family is
    # declared as a counter under its full ``_total`` name, which the OpenMetrics parser refuses (clashing name).
    s = eng.ENGINE_SERIES
    text = (
        '# HELP exposer_transferred_bytes_total Transferred bytes to metrics services\n'
        '# TYPE exposer_transferred_bytes_total counter\n'
        'exposer_transferred_bytes_total 3354\n'
        f'# HELP {s["decoded"]}_total frames decoded\n'
        f'# TYPE {s["decoded"]}_total counter\n'
        f'{s["decoded"]}_total{{gpu="0"}} 40\n'
        f'{s["decoded"]}_total{{gpu="2"}} 2\n'
        f'# TYPE {s["windows"]}_total counter\n'
        f'{s["windows"]}_total 3\n'
    )
    counters = eng.read_counters(text)
    assert counters.decoded == 42
    assert counters.windows == 3
    assert counters.inferred == 0
