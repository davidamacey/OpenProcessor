"""The capture: a fake engine, a fake app with two routes, a Celery-style task, a greenlet-spawned statement."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from asgi_correlation_id import CorrelationIdMiddleware
from celery.signals import task_postrun, task_prerun
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import StaticPool
from sqlalchemy.util import greenlet_spawn

from scripts.bench.sqlaudit import capture_plugin as cap
from src.core.request_path import current_scope
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from sqlalchemy.engine import Engine


REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def engine() -> Engine:
    return create_engine(
        'sqlite://', poolclass=StaticPool, connect_args={'check_same_thread': False}
    )


@pytest.fixture
def recorder(engine: Engine) -> Iterator[cap.Recorder]:
    rec = cap.Recorder()
    event.listen(engine, 'before_execute', rec.before_execute)
    event.listen(engine, 'before_cursor_execute', rec.before_cursor_execute)
    task_prerun.connect(rec.task_prerun, dispatch_uid='test.pre', weak=False)
    task_postrun.connect(rec.task_postrun, dispatch_uid='test.post', weak=False)
    yield rec
    task_prerun.disconnect(dispatch_uid='test.pre')
    task_postrun.disconnect(dispatch_uid='test.post')


class FakeTask:
    name = 'src.tasks.demo.do_work'


def run(engine: Engine, sql: str, params: dict[str, Any] | None = None) -> None:
    with engine.connect() as conn:
        conn.execute(text(sql), params or {})


def rows_by_entry(rec: cap.Recorder) -> dict[tuple[str, str], dict[str, Any]]:
    return {(r['entry'], r['text']): r for r in rec.document()['statements']}


def make_app(engine: Engine) -> FastAPI:
    app = FastAPI()

    @app.middleware('http')
    async def scope_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # what http_duration_middleware does, plus a statement before routing (the auth preamble)
        current_scope.set(request.scope)
        await greenlet_spawn(run, engine, 'SELECT 1 AS preamble')
        return await call_next(request)

    @app.get('/items/{item_id}')
    async def item(item_id: int) -> dict[str, int]:
        await greenlet_spawn(run, engine, 'SELECT :i AS item', {'i': item_id})
        return {'id': item_id}

    @app.get('/other')
    async def other() -> dict[str, bool]:
        await greenlet_spawn(run, engine, 'SELECT 2 AS other')
        await greenlet_spawn(run, engine, 'SELECT 2 AS other')
        return {}

    app.add_middleware(CorrelationIdMiddleware)
    return app


def test_requests_are_attributed_to_their_route_template_preamble_included(
    engine: Engine, recorder: cap.Recorder
) -> None:
    client = TestClient(make_app(engine))
    client.get('/items/5')
    client.get('/items/6')
    client.get('/other')
    rows = rows_by_entry(recorder)
    assert rows[('GET /items/{item_id}', 'SELECT ? AS item')]['calls'] == 2
    assert rows[('GET /items/{item_id}', 'SELECT ? AS item')]['requests'] == 2
    assert rows[('GET /items/{item_id}', 'SELECT ? AS item')]['calls_per_request'] == 1
    # the statement that ran before routing is given the route the request matched
    assert rows[('GET /items/{item_id}', 'SELECT ? AS preamble')]['calls'] == 2
    assert rows[('GET /other', 'SELECT ? AS preamble')]['calls'] == 1
    assert rows[('GET /other', 'SELECT ? AS other')]['calls_per_request'] == 2


def test_a_greenlet_spawned_statement_sees_the_callers_context(
    engine: Engine, recorder: cap.Recorder
) -> None:
    async def caller() -> None:
        cap.current_task.set('task:demo.greenlet')
        await greenlet_spawn(run, engine, 'SELECT 3 AS g')

    asyncio.run(caller())
    assert ('task:demo.greenlet', 'SELECT ? AS g') in rows_by_entry(recorder)


def test_a_celery_task_labels_its_statements_and_the_label_ends_with_the_task(
    engine: Engine, recorder: cap.Recorder
) -> None:
    fake_task = FakeTask()
    task_prerun.send(sender=fake_task, task_id='1', task=fake_task)
    run(engine, 'SELECT 4 AS inside')
    task_postrun.send(sender=fake_task, task_id='1', task=fake_task)
    run(engine, 'SELECT 4 AS inside')
    rows = rows_by_entry(recorder)
    assert rows[('task:src.tasks.demo.do_work', 'SELECT ? AS inside')]['calls'] == 1
    assert rows[('background', 'SELECT ? AS inside')]['calls'] == 1


def test_a_multi_row_insert_is_one_logical_statement(
    engine: Engine, recorder: cap.Recorder
) -> None:
    run(engine, 'CREATE TABLE t (a INTEGER)')
    with engine.begin() as conn:
        conn.execute(text('INSERT INTO t (a) VALUES (:a)'), [{'a': i} for i in range(5)])
    rows = rows_by_entry(recorder)
    insert = rows[('background', 'INSERT INTO t (a) VALUES (?)')]
    assert insert['calls'] == 1
    assert insert['cursor_executions'] >= 1


def test_the_node_id_of_the_running_test_is_recorded(
    engine: Engine, recorder: cap.Recorder
) -> None:
    run(engine, 'SELECT 5 AS n')
    (row,) = (r for r in recorder.document()['statements'] if r['text'] == 'SELECT ? AS n')
    assert row['tests'] == [
        f'{Path(__file__).relative_to(REPO)}::test_the_node_id_of_the_running_test_is_recorded'
    ]


def test_an_unwritable_output_fails_the_session(tmp_path: Path) -> None:
    blocker = tmp_path / 'file'
    blocker.write_text('x')
    session = SimpleNamespace(
        config=SimpleNamespace(
            getoption=lambda _name: str(blocker / 'out.json'), stash={cap._RECORDER: cap.Recorder()}
        )
    )
    with pytest.raises(pytest.UsageError, match='cannot be written'):
        cap.pytest_sessionfinish(fake_as(pytest.Session, session))


def test_the_plugin_is_wired_end_to_end_under_pytest(tmp_path: Path) -> None:
    test_file = tmp_path / 'test_probe.py'
    test_file.write_text(
        textwrap.dedent(
            """
            from sqlalchemy import create_engine, text

            def test_probe():
                with create_engine('sqlite://').connect() as conn:
                    conn.execute(text('SELECT 9 AS probe'))
            """
        )
    )
    out = tmp_path / 'capture.json'
    (tmp_path / 'pytest.ini').write_text('[pytest]\n')
    done = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            '-q',
            '-p',
            'scripts.bench.sqlaudit.capture_plugin',
            '--sqlaudit-out',
            str(out),
            '-c',
            str(tmp_path / 'pytest.ini'),
            '--rootdir',
            str(tmp_path),
            '-p',
            'no:cacheprovider',
            str(test_file),
        ],
        cwd=tmp_path,
        env={'PYTHONPATH': str(REPO), 'PATH': '/usr/bin', 'OP_SKIP_SETTINGS': '1'},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    document = json.loads(out.read_text())
    assert document['schema'] == 1
    probe = [r for r in document['statements'] if r['text'] == 'SELECT ? AS probe']
    assert probe
    assert probe[0]['entry'] == 'background'
    assert probe[0]['tests'] == ['test_probe.py::test_probe']
