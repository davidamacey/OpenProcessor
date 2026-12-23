"""A placed model's TensorRT engines are built by the script that builds the product's engines.

``src/services/models/engine_build.py``: the running frame engine says which engines the model needs
(``src/clients/engine_needs.py``, ``GET /engines/needed``) and ``export/trt/build_engines.py --needed -`` builds
them in a process of its own, as the installer's ``engines`` group runs it. The script is a stub here (no
TensorRT); what is real is the command, the request lines on its stdin, the parsing of its status lines and the
refusal of a required engine that failed.
"""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from src.clients import engine_needs
from src.config import frame_engine
from src.services.models import convert_run, engine_build


REPO = Path(__file__).resolve().parents[2]
LINE = json.dumps(
    {
        'model': 'wheels',
        'version': 1,
        'family': 'yolo',
        'precision': 'fp16',
        'profiles': [{'min': [640, 640], 'opt': [640, 640], 'max': [640, 640]}],
        'max_batch': 16,
        'opt_batch': 16,
        'required': False,
    }
)

#: Stands in for build_engines.py: keeps its stdin and argv, logs a line, then prints the status lines of
#: OUTCOME (one per request line) and exits with its code.
STUB = textwrap.dedent(
    """
    import json, os, pathlib, sys
    text = sys.stdin.read()
    pathlib.Path(os.environ['STUB_SEEN']).write_text(json.dumps({'argv': sys.argv[1:], 'stdin': text}))
    print('2026-12-19 | INFO | building', file=sys.stderr, flush=True)
    status, code = os.environ['STUB_OUTCOME'].split(':')
    for line in text.splitlines():
        need = json.loads(line)
        out = {'model': need['model'], 'precision': need['precision'], 'status': status}
        out.update({'key': 'k1'} if status == 'built' else {'reason': 'BuildError: no plan'})
        print(json.dumps(out), flush=True)
    sys.exit(int(code))
    """
)


@pytest.fixture
def stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / 'build_engines_stub.py'
    script.write_text(STUB)
    seen = tmp_path / 'seen.json'
    monkeypatch.setenv('STUB_SEEN', str(seen))
    monkeypatch.setattr(
        engine_build,
        'build_command',
        lambda models_dir: [sys.executable, str(script), '--models-dir', str(models_dir)],
    )
    return seen


def _needs(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> list[str]:
    asked: list[str] = []

    async def needed_lines(model: str) -> list[str]:
        asked.append(model)
        return lines

    monkeypatch.setattr(engine_needs, 'needed_lines', needed_lines)
    return asked


def _build(models_dir: Path) -> Any:
    return asyncio.run(engine_build.build_model_engines('wheels', models_dir))


def test_the_build_is_the_installers_script_on_the_engines_lines() -> None:
    cmd = engine_build.build_command(Path('/app/models'))
    assert Path(cmd[1]) == REPO / 'export' / 'trt' / 'build_engines.py'
    assert cmd[2:] == ['--needed', '-', '--models-dir', '/app/models']
    installer = (REPO / 'scripts' / 'lib' / 'model_setup.sh').read_text()
    assert (
        'python /app/export/trt/build_engines.py \\\n        --needed - --models-dir /app/models'
        in installer
    )


def test_a_model_the_settings_need_no_engine_for_runs_no_build(
    monkeypatch: pytest.MonkeyPatch, stub: Path, tmp_path: Path
) -> None:
    asked = _needs(monkeypatch, [])
    built = _build(tmp_path)
    assert asked == ['wheels']
    assert built == engine_build.EngineBuild()
    assert built.message is None
    assert not stub.exists()


def test_the_lines_go_to_the_script_and_its_status_lines_come_back(
    monkeypatch: pytest.MonkeyPatch, stub: Path, tmp_path: Path
) -> None:
    _needs(monkeypatch, [LINE])
    monkeypatch.setenv('STUB_OUTCOME', 'built:0')
    built = _build(tmp_path)
    seen = json.loads(stub.read_text())
    assert seen == {'argv': ['--models-dir', str(tmp_path)], 'stdin': LINE + '\n'}
    assert built.statuses == (
        {'model': 'wheels', 'precision': 'fp16', 'status': 'built', 'key': 'k1'},
    )
    assert built.message is None


def test_an_engine_auto_only_prefers_that_failed_is_a_message_not_a_refusal(
    monkeypatch: pytest.MonkeyPatch, stub: Path, tmp_path: Path
) -> None:
    _needs(monkeypatch, [LINE])
    monkeypatch.setenv('STUB_OUTCOME', 'failed:0')
    built = _build(tmp_path)
    assert built.message is not None
    assert 'serves the model on rust' in built.message
    assert 'fp16: BuildError: no plan' in built.message


def test_a_run_that_fails_is_refused_with_each_failed_engines_reason(
    monkeypatch: pytest.MonkeyPatch, stub: Path, tmp_path: Path
) -> None:
    _needs(monkeypatch, [LINE])
    monkeypatch.setenv('STUB_OUTCOME', 'failed:1')
    with pytest.raises(engine_build.EngineBuildFailedError, match='fp16: BuildError: no plan'):
        _build(tmp_path)


def test_each_engine_that_starts_is_told_while_the_script_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _needs(monkeypatch, [LINE, LINE])
    script = tmp_path / 'two.py'
    script.write_text(
        'import sys\nsys.stdin.read()\n'
        "print('2026-12-23 | INFO     | engine 1 of 2 wheels: building fp16', file=sys.stderr, flush=True)\n"
        "print('2026-12-23 | INFO     | engine 1 of 2 wheels: built in 41 s', file=sys.stderr, flush=True)\n"
        "print('2026-12-23 | INFO     | engine 2 of 2 wheels: building fp32', file=sys.stderr, flush=True)\n"
    )
    monkeypatch.setattr(engine_build, 'build_command', lambda _d: [sys.executable, str(script)])
    told: list[engine_build.EngineStarted] = []

    async def on_engine(engine: engine_build.EngineStarted) -> None:
        told.append(engine)

    asyncio.run(engine_build.build_model_engines('wheels', tmp_path, on_engine=on_engine))
    assert told == [
        engine_build.EngineStarted(1, 2, 'fp16'),
        engine_build.EngineStarted(2, 2, 'fp32'),
    ]


def test_a_cancelled_build_stops_the_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _needs(monkeypatch, [LINE])
    script = tmp_path / 'hang.py'
    script.write_text('import sys, time\nsys.stdin.read()\ntime.sleep(60)\n')
    monkeypatch.setattr(engine_build, 'build_command', lambda _d: [sys.executable, str(script)])
    monkeypatch.setattr(convert_run, 'POLL_S', 0.05)
    result = asyncio.run(
        engine_build.build_model_engines('wheels', tmp_path, cancelled=lambda: True)
    )
    assert result is None


# ------------------------------------------------------------------------------ the engine's answer


def _client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real = httpx.AsyncClient

    def client(**kw: Any) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(engine_needs.httpx, 'AsyncClient', client)


def test_the_engines_answer_is_asked_at_the_engines_host_and_metrics_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'engine-host:9001')
    monkeypatch.delenv('OP_FRAME_ENGINE_METRICS_PORT', raising=False)
    assert frame_engine.engines_needed_url() == 'http://engine-host:8002/engines/needed'
    monkeypatch.setenv('OP_FRAME_ENGINE_METRICS_PORT', '9102')
    assert frame_engine.engines_needed_url() == 'http://engine-host:9102/engines/needed'
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, text=LINE + '\n')

    _client(monkeypatch, handler)
    assert asyncio.run(engine_needs.needed_lines('wheels')) == [LINE]
    assert asked == ['http://engine-host:9102/engines/needed?model=wheels']


@pytest.mark.parametrize(
    'handler',
    [
        lambda _r: httpx.Response(404, text='wheels: no such model in the repository'),
        lambda r: (_ for _ in ()).throw(httpx.ConnectError('refused', request=r)),
    ],
    ids=['refused', 'down'],
)
def test_an_engine_that_does_not_answer_is_named_not_taken_for_no_engines(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> None:
    _client(monkeypatch, handler)
    with pytest.raises(engine_needs.EngineNeedsUnavailableError, match='wheels'):
        asyncio.run(engine_needs.needed_lines('wheels'))


def test_the_metrics_port_default_is_the_engines_own() -> None:
    settings = (REPO / 'engine/crates/frame_engine/src/settings.rs').read_text()
    assert f'metrics_port: {frame_engine.METRICS_PORT_DEFAULT},' in settings
    assert f'"{frame_engine.METRICS_PORT_VAR}", d.metrics_port, 1, 65_535' in settings
    needed = (REPO / 'engine/crates/frame_engine/src/models/trt/needed.rs').read_text()
    assert f'pub const NEEDED_PATH: &str = "{frame_engine.ENGINES_NEEDED_PATH}";' in needed


class _Ctx:
    job_id = 'job-1'
    params = {'served_name': 'car', 'source_file': '/nowhere/car.pt', 'auto_load': False}

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


def test_the_export_job_builds_with_this_builder_and_reports_what_was_not_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import export_tasks
    import export_worker

    from src.services.models.native_export import ConvertedModel
    from tests._fake_args import fake_job_context

    seen: dict[str, Any] = {}
    failed = {'model': 'car', 'precision': 'fp16', 'status': 'failed', 'reason': 'BuildError: x'}

    async def build_model(job: Any, models_dir: Path, **kw: Any) -> Any:
        seen.update(kw)
        return export_worker.BuiltModel(
            1, ConvertedModel('yolo26', ('car',), 64, 'detect'), engine_build.EngineBuild((failed,))
        )

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(export_tasks, 'build_model', build_model)
    monkeypatch.setattr(export_tasks, '_sweep_staged_uploads', nothing)
    monkeypatch.setattr(export_tasks, '_set_model_facts', nothing)
    result = asyncio.run(export_tasks.export_model(fake_job_context(_Ctx())))

    assert seen['build_engines'].func is engine_build.build_model_engines
    assert set(seen['build_engines'].keywords) == {'cancelled', 'card', 'on_engine'}
    assert result['engines'] == [failed]
    assert 'serves the model on rust' in result['engine_message']


def test_the_export_page_is_told_which_engine_of_how_many_is_being_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Found in the release test: the page showed 40% and "Building" for up to 20 minutes with no count."""
    import export_tasks
    import export_worker

    from src.services.models.native_export import ConvertedModel
    from tests._fake_args import fake_job_context

    shown: list[tuple[int, str]] = []

    class Ctx(_Ctx):
        async def progress(self, *args: Any, **_k: Any) -> None:
            done, _total, _stage, counters = args
            shown.append((done, counters['step']))

    async def build_model(_job: Any, _models_dir: Path, **kw: Any) -> Any:
        on_engine = kw['build_engines'].keywords['on_engine']
        await kw['on_stage']('building')
        await on_engine(engine_build.EngineStarted(1, 2, 'fp16'))
        await on_engine(engine_build.EngineStarted(2, 2, 'fp32'))
        return export_worker.BuiltModel(
            1, ConvertedModel('yolo26', ('car',), 64, 'detect'), engine_build.EngineBuild()
        )

    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(export_tasks, 'build_model', build_model)
    monkeypatch.setattr(export_tasks, '_sweep_staged_uploads', nothing)
    monkeypatch.setattr(export_tasks, '_set_model_facts', nothing)
    asyncio.run(export_tasks.export_model(fake_job_context(Ctx())))

    assert shown[-2:] == [
        (40, 'Building TensorRT engine 1 of 2 (FP16) on the frame engine card'),
        (65, 'Building TensorRT engine 2 of 2 (FP32) on the frame engine card'),
    ]


def test_the_promote_job_builds_with_this_builder() -> None:
    """``export/promote_tasks.py`` registers the handler at import (it needs the worker's Celery app), so the
    wiring is read from its text."""
    promote_tasks = (REPO / 'export' / 'promote_tasks.py').read_text()
    assert 'from src.services.models.engine_card import engine_builder' in promote_tasks
    assert 'make_promote_handler(convert_native, engine_builder)' in promote_tasks


def test_the_promote_handler_builds_with_the_builder_of_its_own_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.training import promote_handler
    from tests._fake_args import fake_job_context

    ran: list[Any] = []

    async def run_promote(_ctx: Any, _convert: Any, builder: Any) -> dict[str, Any]:
        ran.append(builder)
        return {}

    monkeypatch.setattr(promote_handler, 'run_promote', run_promote)
    ctx = fake_job_context(_Ctx())
    handler = promote_handler.make_promote_handler(
        cast('Any', None), cast('Any', lambda job: ('builder of', job))
    )

    async def run() -> None:
        await handler(ctx)

    asyncio.run(run())

    assert ran == [('builder of', ctx)]
