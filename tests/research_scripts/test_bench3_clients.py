"""The client wrappers: the last line is {"value","unit","raw"}, a failing client gives no number (fakes, no stack)."""

from __future__ import annotations

import asyncio
import json
import stat
from argparse import Namespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.research.bench3.clients import common, ingest, loadgen, video
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path


ROW = {
    'schema': 'op-fe-loadgen/2',
    'mode': 'engine',
    'photos': 2000,
    'failed': 0,
    'photos_per_s': 412.5,
    'p50_ms': 20.0,
    'hostname': 'x',
}


def _script(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text('#!/bin/bash\n' + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _last(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_the_result_line_is_value_unit_raw() -> None:
    assert json.loads(common.result_line(1.5, 'ms', {'a': 1})) == {
        'value': 1.5,
        'unit': 'ms',
        'raw': {'a': 1},
    }


def test_loadgen_value_is_photos_per_second() -> None:
    assert loadgen.row_value(ROW) == 412.5


@pytest.mark.parametrize(
    'patch',
    [
        {'failed': 3},
        {'photos': 0},
        {'schema': 'x/2'},
        {'schema': 'op-fe-loadgen/1'},
        {'photos_per_s': None},
    ],
)
def test_loadgen_refuses_a_row_that_is_not_clean(patch: dict[str, Any]) -> None:
    with pytest.raises(common.ClientError):
        loadgen.row_value({**ROW, **patch})


def test_loadgen_wrapper_prints_the_row_whole_under_raw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _script(tmp_path, 'op-fe-loadgen', f"echo progress >&2\necho '{json.dumps(ROW)}'\n")
    assert loadgen.main(['--binary', str(fake), '--', 'engine', '--url', '127.0.0.1:6905']) == 0
    line = _last(capsys)
    assert (line['value'], line['unit']) == (412.5, 'photos/s')
    assert line['raw'] == ROW


def test_loadgen_wrapper_passes_everything_after_the_dashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = tmp_path / 'args.txt'
    fake = _script(tmp_path, 'lg', f"printf '%s ' \"$@\" > {seen}\necho '{json.dumps(ROW)}'\n")
    assert loadgen.main(['--binary', str(fake), '--', 'engine', '--in-flight', '8']) == 0
    assert seen.read_text().strip() == 'engine --in-flight 8'


def test_loadgen_wrapper_fails_without_a_number_when_the_client_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _script(tmp_path, 'lg', 'echo broken >&2\nexit 3\n')
    assert loadgen.main(['--binary', str(fake), '--', 'engine']) == 1
    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'broken' in captured.err


def _ingest_args(tmp_path: Path, **kw: Any) -> Namespace:
    base: dict[str, Any] = {
        'python': 'py',
        'api_url': 'http://127.0.0.1:6903',
        'manifest': tmp_path / 'm.json',
        'prefix': 'b3a',
        'path_map': ['/data/x=/bench-data/x'],
    }
    return Namespace(**{**base, **kw})


def test_the_ingest_command_is_one_fresh_unwarmed_repetition(tmp_path: Path) -> None:
    cmd = ingest.baseline_command(_ingest_args(tmp_path), tmp_path / 'out', ['--clients', '4'])
    assert cmd[:2] == ['py', 'scripts/bench/run_baseline.py']
    assert cmd[cmd.index('--reps') + 1] == '1'
    assert cmd[cmd.index('--warmup') + 1] == '0'
    assert cmd[cmd.index('--stages') + 1] == 'ingest'
    assert cmd[cmd.index('--path-map') + 1] == '/data/x=/bench-data/x'
    assert cmd[-2:] == ['--clients', '4']
    assert '--api-key' not in cmd


def _report(tmp_path: Path, **ingest_kw: Any) -> Path:
    path = tmp_path / 'report.json'
    path.write_text(
        json.dumps(
            {
                'ingest': {'images_per_s': 55.0, **ingest_kw},
                'config': {'project': 'b3a-1210000000'},
                'failed_photos': [],
            }
        )
    )
    return path


def test_the_report_gives_images_per_second_and_the_project(tmp_path: Path) -> None:
    value, slug, block = ingest.read_report(_report(tmp_path))
    assert (value, slug) == (55.0, 'b3a-1210000000')
    assert block['images_per_s'] == 55.0


def test_failed_photos_or_no_rate_in_the_report_are_errors(tmp_path: Path) -> None:
    bad = json.loads(_report(tmp_path).read_text())
    bad['failed_photos'] = ['x.jpg']
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(bad))
    with pytest.raises(common.ClientError, match='failed to ingest'):
        ingest.read_report(path)
    with pytest.raises(common.ClientError, match='images_per_s'):
        ingest.read_report(_report(tmp_path, images_per_s=0))


def test_delete_project_accepts_gone_and_refuses_errors() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(500 if 'bad' in request.url.path else 204)

    with httpx.Client(base_url='http://x', transport=httpx.MockTransport(handler)) as client:
        ingest.delete_project(client, '/curation', 'good')
        with pytest.raises(common.ClientError, match='500'):
            ingest.delete_project(client, '/curation', 'bad')
    assert seen[0] == ('DELETE', '/curation/projects/good')


def test_the_ingest_wrapper_runs_in_the_worktree_and_deletes_the_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = json.loads(_report(tmp_path).read_text())
    fake = _script(
        tmp_path,
        'py',
        '[ "$OP_API_KEY" = sekret ] || exit 3\n'
        'while [ $# -gt 0 ]; do [ "$1" = --out ] && out="$2"; shift; done\n'
        f'pwd > "$out.cwd"\necho \'{json.dumps(report)}\' > "$out.json"\n',
    )
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        deleted.append(
            f'{request.method} {request.url.path} {request.headers.get("authorization")}'
        )
        return httpx.Response(204)

    wt = tmp_path / 'wt'
    wt.mkdir()
    code = ingest.main(
        ['--worktree', str(wt), '--python', str(fake), '--api-url', 'http://127.0.0.1:1', '--manifest',
         str(tmp_path / 'm.json'), '--prefix', 'b3a', '--api-key', 'sekret'],
        transport=httpx.MockTransport(handler),
    )  # fmt: skip
    assert code == 0
    assert deleted == ['DELETE /curation/projects/b3a-1210000000 Bearer sekret']
    line = _last(capsys)
    assert (line['value'], line['unit']) == (55.0, 'images/s')
    assert line['raw']['project_deleted'] is True
    assert 'sekret' not in json.dumps(line)


def test_a_prefix_too_long_for_the_slug_is_refused(tmp_path: Path) -> None:
    code = ingest.main(
        ['--worktree', str(tmp_path), '--python', 'x', '--api-url', 'http://x', '--manifest', 'm',
         '--prefix', 'p' * 30],
    )  # fmt: skip
    assert code == 2


class _FakeApi:
    """The same shape as VideoEngineClient.analyse: an async generator of events per clip."""

    def __init__(self, refuse: set[str] | None = None, endless: set[str] | None = None) -> None:
        self.refuse = refuse or set()
        self.endless = endless or set()
        self.requests: list[pb.AnalyseRequest] = []

    async def analyse(
        self, url: str, request: pb.AnalyseRequest, *, event_wait_s: float
    ) -> AsyncGenerator[pb.AnalyseEvent, None]:
        self.requests.append(request)
        if request.path in self.refuse:
            yield pb.AnalyseEvent(refusal=pb.Refusal(code=pb.VIDEO_CODEC, detail='codec'))
            return
        yield pb.AnalyseEvent(
            window_end=pb.WindowEnd(
                window_no=0,
                done=request.path not in self.endless,
                counters=pb.WindowCounters(frames_decoded=30),
            )
        )


def _video_args(**kw: Any) -> Namespace:
    return Namespace(
        **{
            'slots': 2,
            'sample_every_s': 1.0,
            'max_stills': 0,
            'want_faces': False,
            'classes': [],
            **kw,
        }
    )


def _clips() -> list[dict[str, Any]]:
    return [
        {'path': f'/bench-data/c{i}.mp4', 'duration_s': 60.0, 'frame_rate': 30.0} for i in range(4)
    ]


def test_video_hours_per_wall_hour_is_video_seconds_over_wall_seconds() -> None:
    ticks = iter([0.0, 120.0])
    api = _FakeApi()
    wall, results = asyncio.run(
        video.run_clips(api, 'u', _clips(), _video_args(), clock=lambda: next(ticks))
    )
    assert wall == 120.0
    assert len(results) == 4
    assert video.hours_per_hour(wall, results) == pytest.approx(2.0)
    assert all(r.windows == 1 and r.frames_decoded == 30 for r in results)


def test_every_clip_is_requested_with_the_same_sampling() -> None:
    api = _FakeApi()
    asyncio.run(
        video.run_clips(
            api, 'u', _clips(), _video_args(sample_every_s=2.0, max_stills=3), clock=lambda: 1.0
        )
    )
    assert {(r.sample_every_s, r.max_stills) for r in api.requests} == {(2.0, 3)}
    assert {r.video_ref for r in api.requests} == {'b3-0', 'b3-1', 'b3-2', 'b3-3'}


def test_every_clip_states_the_default_tasks_so_both_engines_do_the_same_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_VIDEO_OBJECT_MODEL', raising=False)
    api = _FakeApi()
    asyncio.run(video.run_clips(api, 'u', _clips(), _video_args(), clock=lambda: 1.0))
    assert {(r.tasks_version, r.run_objects, r.object_model) for r in api.requests} == {
        (2, True, 'yolo26_small_trt')
    }


def test_a_refused_clip_is_an_error_not_a_smaller_number() -> None:
    api = _FakeApi(refuse={'/bench-data/c1.mp4'})
    with pytest.raises(common.ClientError, match='refused'):
        asyncio.run(video.run_clips(api, 'u', _clips(), _video_args(), clock=lambda: 1.0))


def test_a_stream_that_never_reaches_its_last_window_is_an_error() -> None:
    api = _FakeApi(endless={'/bench-data/c0.mp4'})
    with pytest.raises(common.ClientError, match='last window'):
        asyncio.run(video.run_clips(api, 'u', _clips(), _video_args(), clock=lambda: 1.0))


def test_no_completed_clip_gives_no_rate() -> None:
    with pytest.raises(common.ClientError, match='no clip'):
        video.hours_per_hour(10.0, [])
