"""``What is this?``: the look-up of one photo (chapter 10, lane L-J2).

The offline tests give the policy's resolver seam a private, a CGNAT, a public or a loopback answer and a recording
transport as the model endpoint: a picture reaches it only when the endpoint is on this host. The ``db`` tests
(pending the wave run; need PostgreSQL 18) cover the photo a person cannot see, what the database holds after a
look-up and the reaper's clear of the result.
"""

from __future__ import annotations

import base64
import io
import json
import types
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from PIL import Image

import src.services.labeling.vlm_url_policy as policy
from src.core.exceptions import RequestRejectedError
from src.domain import job_states
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_labeler_lookup import LOOKUP_QUESTION, LOOKUP_SYSTEM
from src.services.library import lookup, settings


JPEG = b'\xff\xd8\xff\xe0 the preview \xff\xd9'
CANARY = 'Canarius ferox'
IMAGE_ID = 'a' * 32
PROJECT = uuid.uuid4()
WORDS = lookup.served('en')


class Endpoint:
    """A recording model endpoint: the labeler over it, every request body it was sent."""

    def __init__(self, base_url: str, reply: str | None = None) -> None:
        self.seen: list[dict[str, Any]] = []
        content = reply or json.dumps({'name': 'Red fox', 'scientific_name': CANARY, 'sure': True})

        def handler(request: httpx.Request) -> httpx.Response:
            self.seen.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})

        self.labeler = VlmLabeler(
            base_url=base_url,
            model='m',
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            requests_per_second=1000.0,
            usage_source=None,
        )


@pytest.fixture
def dns(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    monkeypatch.setattr(policy, '_resolve', lambda host: list(table.get(host, [])))
    monkeypatch.setattr(policy, '_docker_gateway_addresses', lambda: frozenset({'172.17.0.1'}))
    policy.reset_policy_caches()
    return table


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The look-up jobs ``start_lookup`` queued."""
    queued: list[dict[str, Any]] = []

    async def start_job(_session: Any, kind: str, project: Any, **kwargs: Any) -> Any:
        queued.append({'kind': kind, 'project': project, **kwargs})
        return types.SimpleNamespace(job=types.SimpleNamespace(id=uuid.uuid4()))

    async def visible(*_a: Any) -> int:
        return 1

    async def words(*_a: Any) -> Any:
        return WORDS

    monkeypatch.setattr(lookup.jobs_service, 'start_job', start_job)
    monkeypatch.setattr(lookup, '_require_visible', visible)
    monkeypatch.setattr(lookup, '_served_words', words)
    return queued


def _use(monkeypatch: pytest.MonkeyPatch, endpoint: Endpoint | None) -> None:
    async def active() -> VlmLabeler | None:
        return None if endpoint is None else endpoint.labeler

    monkeypatch.setattr(settings, 'active_labeler', active)
    monkeypatch.setattr(lookup, '_model_label', lambda: None if endpoint is None else 'Qwen/Test')


def _job(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A job context of a look-up of ``IMAGE_ID`` whose project binding and preview are stand-ins."""

    @asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    async def preview(*_a: Any) -> bytes:
        return JPEG

    async def visible(*_a: Any) -> int:
        return 1

    monkeypatch.setattr(lookup, 'bound_job_project', bound)
    monkeypatch.setattr(lookup, 'async_session_factory', lambda: lambda: Session())
    monkeypatch.setattr(lookup, '_preview_jpeg', preview)
    monkeypatch.setattr(lookup, '_require_visible', visible)
    return types.SimpleNamespace(job_id=uuid.uuid4(), params={'image_id': IMAGE_ID})


# --- a picture goes only to this host ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('url', ['http://127.0.0.1:8000/v1', 'http://localhost:8000/v1'])
async def test_the_request_holds_one_picture_and_the_fixed_question_only(
    url: str, dns: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    dns['localhost'] = ['127.0.0.1']
    endpoint = Endpoint(url)
    _use(monkeypatch, endpoint)

    result = await lookup.run_lookup_job(_job(monkeypatch))  # type: ignore[arg-type]

    assert result == {'answer': f'Red fox ({CANARY})', 'model_label': 'Qwen/Test'}
    [body] = endpoint.seen
    system, user = body['messages']
    assert system == {'role': 'system', 'content': LOOKUP_SYSTEM}
    assert [p['type'] for p in user['content']] == ['text', 'image_url']
    assert user['content'][0]['text'] == LOOKUP_QUESTION
    assert user['content'][1]['image_url']['url'].endswith(base64.b64encode(JPEG).decode())
    assert len(body['messages']) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('size', 'sent'), [((1600, 1200), (1024, 768)), ((900, 1200), (768, 1024))]
)
async def test_the_picture_sent_is_a_jpeg_of_at_most_1024_px_on_its_long_side(
    size: tuple[int, int],
    sent: tuple[int, int],
    dns: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The largest stored rendition (1600 px) is shrunk in memory to what the research measured."""
    buf = io.BytesIO()
    Image.new('RGB', size, (200, 80, 40)).save(buf, 'JPEG')
    stored = buf.getvalue()
    real_preview = lookup._preview_jpeg
    dns['localhost'] = ['127.0.0.1']
    endpoint = Endpoint('http://localhost:8000/v1')
    _use(monkeypatch, endpoint)
    job = _job(monkeypatch)

    async def photo(*_a: Any) -> Any:
        return types.SimpleNamespace()

    async def key(*_a: Any) -> str:
        return 'k'

    monkeypatch.setattr(lookup, '_preview_jpeg', real_preview)
    monkeypatch.setattr(lookup, 'find_photo', photo)
    monkeypatch.setattr(lookup, 'derived_photo', lambda found: found)
    monkeypatch.setattr(lookup, 'rendition_store_key', key)
    monkeypatch.setattr(lookup, 'derived_bytes', lambda _key: stored)

    await lookup.run_lookup_job(job)  # type: ignore[arg-type]

    [body] = endpoint.seen
    url = body['messages'][1]['content'][1]['image_url']['url']
    assert url.startswith('data:image/jpeg;base64,')
    with Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))) as picture:
        assert picture.format == 'JPEG'
        assert picture.size == sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'url',
    [
        'http://192.168.1.20:8000/v1',
        'http://100.64.0.5:8000/v1',
        'http://10.1.2.3:8000/v1',
        'http://8.8.8.8:8000/v1',
        'http://vlm.example.com:8000/v1',
        'http://nas:8000/v1',
    ],
)
async def test_another_machine_gets_no_picture_and_the_route_answers_409(
    url: str,
    dns: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    started: list[dict[str, Any]],
) -> None:
    dns['vlm.example.com'] = ['93.184.216.34']
    dns['nas'] = ['192.168.1.20']
    endpoint = Endpoint(url)
    _use(monkeypatch, endpoint)

    with pytest.raises(RequestRejectedError) as refused:
        await lookup.start_lookup(None, PROJECT, IMAGE_ID)  # type: ignore[arg-type]
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'vlm_external_not_acknowledged'
    assert refused.value.detail['message'] == WORDS['refused']
    assert await settings_available(endpoint) is False

    assert await lookup.run_lookup_job(_job(monkeypatch)) == {  # type: ignore[arg-type]
        'answer': None,
        'model_label': None,
    }
    assert endpoint.seen == []
    assert started == []


async def settings_available(endpoint: Endpoint) -> bool:
    from src.services.library import settings

    return await settings.labeler_on_this_host(endpoint.labeler)


@pytest.mark.asyncio
async def test_a_service_of_this_stack_is_on_this_host(
    dns: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]
) -> None:
    dns['vlm'] = ['172.20.0.9']
    _use(monkeypatch, Endpoint('http://vlm:8000/v1'))

    ref = await lookup.start_lookup(None, PROJECT, IMAGE_ID)  # type: ignore[arg-type]

    assert (ref.kind, ref.label) == ('library_lookup', WORDS['job_label'])
    assert started[0]['params'] == {'image_id': IMAGE_ID}


@pytest.mark.asyncio
async def test_no_active_endpoint_is_refused_with_the_served_sentence(
    monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]
) -> None:
    _use(monkeypatch, None)

    with pytest.raises(RequestRejectedError) as refused:
        await lookup.start_lookup(None, PROJECT, IMAGE_ID)  # type: ignore[arg-type]
    assert refused.value.detail['error'] == 'vlm_not_configured'
    assert refused.value.detail['message'] == WORDS['unavailable']
    assert started == []


# --- the answer is shown and gone ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_log_line_holds_the_answer(
    dns: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    caplog.set_level('DEBUG')
    _use(monkeypatch, Endpoint('http://127.0.0.1:8000/v1'))

    await lookup.run_lookup_job(_job(monkeypatch))  # type: ignore[arg-type]

    shown = capsys.readouterr()
    logged = caplog.text + shown.out + shown.err
    assert 'library_lookup' in logged
    assert CANARY not in logged
    assert 'Red fox' not in logged


@pytest.mark.asyncio
async def test_a_failure_after_the_model_answered_carries_no_part_of_the_answer(
    dns: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, Endpoint('http://127.0.0.1:8000/v1'))
    ctx = _job(monkeypatch)

    def failing(_ctx: Any, _outcome: str) -> None:
        raise RuntimeError('the log line failed')

    monkeypatch.setattr(lookup, '_log', failing)
    with pytest.raises(RuntimeError) as failure:
        await lookup.run_lookup_job(ctx)  # type: ignore[arg-type]
    assert CANARY not in str(failure.value)
    assert 'Red fox' not in str(failure.value)


@pytest.mark.asyncio
async def test_a_reply_that_is_not_an_object_is_a_label_with_no_answer(
    dns: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, Endpoint('http://127.0.0.1:8000/v1', reply='[1, 2]'))

    result = await lookup.run_lookup_job(_job(monkeypatch))  # type: ignore[arg-type]

    assert result == {'answer': None, 'model_label': 'Qwen/Test'}


def _row(status: str, result: Any = None, error_code: str | None = None) -> Any:
    return types.SimpleNamespace(status=status, result=result, error_code=error_code)


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        (_row(job_states.QUEUED), ('running', None, None)),
        (_row(job_states.RUNNING), ('running', None, None)),
        (
            _row(job_states.COMPLETED, {'answer': 'Red fox', 'model_label': 'Q'}),
            ('done', 'Red fox', 'Q'),
        ),
        (
            _row(job_states.COMPLETED, {'answer': None, 'model_label': None}),
            ('unavailable', None, None),
        ),
        (
            _row(job_states.COMPLETED, {'answer': None, 'model_label': 'Q'}),
            ('failed', None, 'Q'),
        ),
        (_row(job_states.COMPLETED, None), ('failed', None, None)),
        (_row(job_states.FAILED, None, 'queue_wait_exceeded'), ('failed', None, None)),
        (_row(job_states.CANCELLED), ('failed', None, None)),
    ],
)
def test_the_state_of_a_job_row(row: Any, expected: tuple[str, str | None, str | None]) -> None:
    assert lookup._state_of(row) == expected


def test_the_served_sentences_say_often_wrong_and_not_saved() -> None:
    assert 'often wrong' in WORDS['caveat']
    assert 'not saved' in WORDS['caveat']
    assert WORDS['busy'].lower().startswith('busy')


# --- database tier (pending the wave run) --------------------------------------------------------------

db_tier = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


def _tier(test: Any) -> Any:
    for mark in db_tier:
        test = mark(test)
    return test


@_tier
async def test_a_photo_the_person_cannot_see_is_404_and_a_visible_one_is_queued(
    pg: Any, world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _exclusion_worlds import _sql, create_person_rule
    from _memories_world import bound

    from src.db.session import async_session_factory

    dns_loopback = Endpoint('http://127.0.0.1:8000/v1')
    _use(monkeypatch, dns_loopback)
    ids, keys = world['ids'], world['keys']
    _sql(pg, 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', keys[5])
    await create_person_rule(world, 'hide', 'ana')  # Ana is on the first two photos

    async def start(key: int) -> Any:
        async with bound(world), async_session_factory()() as session:
            return await lookup.start_lookup(session, world['project'], ids[key])

    for hidden in (keys[0], keys[1], keys[5]):
        with pytest.raises(RequestRejectedError) as refused:
            await start(hidden)
        assert refused.value.status_code == 404, hidden
    with pytest.raises(RequestRejectedError) as unknown:
        async with bound(world), async_session_factory()() as session:
            await lookup.start_lookup(session, world['project'], 'f' * 32)
    assert unknown.value.status_code == 404

    ref = await start(keys[6])
    assert ref.kind == 'library_lookup'
    with pytest.raises(RequestRejectedError) as again:
        await start(keys[6])
    assert (again.value.status_code, again.value.detail['error']) == (409, 'job_busy')
    assert again.value.detail['active_job_id'] == ref.id
    assert dns_loopback.seen == []


@_tier
async def test_the_answer_is_in_the_job_row_for_the_hour_and_nowhere_else(
    pg: Any,
    world: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys
    from pathlib import Path

    import psycopg
    from psycopg.types.json import Jsonb

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
    from _memories_world import bound
    from test_identity_text_canary import tables_holding

    from src.db.session import async_session_factory

    caplog.set_level('DEBUG')
    _use(monkeypatch, Endpoint('http://127.0.0.1:8000/v1'))
    project, image_id = world['project'], world['ids'][world['keys'][6]]

    @asynccontextmanager
    async def bind(_ctx: Any) -> Any:
        async with bound(world):
            yield project

    async def preview(*_a: Any) -> bytes:
        return JPEG

    monkeypatch.setattr(lookup, 'bound_job_project', bind)
    monkeypatch.setattr(lookup, '_preview_jpeg', preview)
    async with bound(world), async_session_factory()() as session:
        ref = await lookup.start_lookup(session, project, image_id)
    result = await lookup.run_lookup_job(
        types.SimpleNamespace(job_id=uuid.UUID(ref.id), params={'image_id': image_id})  # type: ignore[arg-type]
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('SET session_replication_role = replica')  # the runtime's own terminal write
        conn.execute(
            "UPDATE jobs SET status = 'completed', result = %s, finished_at = now() WHERE id = %s",
            (Jsonb(result), ref.id),
        )
        conn.execute('RESET session_replication_role')
        held = tables_holding(conn, CANARY.upper())
    assert held == {'public.jobs'}, (
        held
    )  # not a claim, a search copy, an event payload or a sidecar
    shown = capsys.readouterr()
    assert CANARY not in caplog.text + shown.out + shown.err

    async with bound(world), async_session_factory()() as session:
        answer = await lookup.lookup_answer(session, project, image_id, ref.id)
    assert (answer.state, answer.answer) == ('done', f'Red fox ({CANARY})')
    assert answer.caveat == WORDS['caveat']
    assert answer.model_label == 'Qwen/Test'
    async with bound(world), async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as other:
            await lookup.lookup_answer(session, project, 'e' * 32, ref.id)
    assert other.value.status_code == 404  # a job of another photo is no answer for this one


@pytest.mark.db
def test_the_reaper_clears_the_result_after_the_hour_and_keeps_the_row(
    pg: Any, pg_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt

    from fixtures.job_rows import insert_row, sql
    from fixtures.reaper_support import Broker, environment, reaper
    from psycopg.types.json import Jsonb

    from src.services.jobs.reaper import ReapReport

    env = next(environment(pg, monkeypatch))
    now = dt.datetime.now(dt.UTC)
    result = Jsonb({'answer': CANARY, 'model_label': 'Q'})
    old = insert_row(
        env,
        None,
        'completed',
        'library_lookup',
        result=result,
        finished_at=now - dt.timedelta(hours=2),
    )
    fresh = insert_row(
        env,
        None,
        'completed',
        'library_lookup',
        result=result,
        finished_at=now - dt.timedelta(minutes=10),
    )
    other = insert_row(
        env, None, 'completed', 'noop', result=result, finished_at=now - dt.timedelta(hours=2)
    )

    reaper(Broker()).rule_f(ReapReport())

    cleared = {i: r is None for i, r in sql(env, 'SELECT id, result FROM jobs')}
    assert cleared == {old: True, fresh: False, other: False}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('url', 'expected'),
    [
        ('http://127.0.0.1:8000/v1', True),
        ('http://vlm:8000/v1', True),
        ('http://192.168.1.20:8000/v1', False),
        ('http://100.64.0.5:8000/v1', False),
        ('http://8.8.8.8:8000/v1', False),
    ],
)
async def test_lookup_available_follows_the_locality_of_the_active_endpoint(
    url: str,
    expected: bool,
    dns: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    bound_library: Any,
) -> None:
    from src.services.library import settings

    dns['vlm'] = ['172.20.0.9']
    endpoint = Endpoint(url)

    async def active() -> VlmLabeler:
        return endpoint.labeler

    monkeypatch.setattr(settings, 'active_labeler', active)
    assert await settings.lookup_available() is expected


@pytest.mark.asyncio
async def test_lookup_available_is_false_with_no_endpoint_or_no_project(
    monkeypatch: pytest.MonkeyPatch, bound_library: Any
) -> None:
    from src.services.library import settings

    async def none() -> None:
        return None

    monkeypatch.setattr(settings, 'active_labeler', none)
    assert await settings.lookup_available() is False


def test_the_two_routes_are_registered_beside_the_photo_routes() -> None:
    from src.routers.curation import library_understand
    from src.schemas.curation.config_common import JobRefWire
    from src.schemas.curation.library_understand import LookUpAnswer

    found = {
        (method, getattr(route, 'path', '')): route
        for route in library_understand.router.routes
        for method in getattr(route, 'methods', ())
    }
    start = found[('POST', '/library/photos/{image_id}/lookup')]
    read = found[('GET', '/library/photos/{image_id}/lookup/{job_id}')]
    assert start.response_model is JobRefWire  # type: ignore[attr-defined]
    assert read.response_model is LookUpAnswer  # type: ignore[attr-defined]
    assert start.endpoint.__name__ == 'start_photo_lookup'  # type: ignore[attr-defined]
    assert read.endpoint.__name__ == 'get_photo_lookup'  # type: ignore[attr-defined]


# --- the result is kept an hour at most ------------------------------------------------------------------


def test_the_short_lived_kinds_and_their_age() -> None:
    import datetime as dt

    from src.config import retention

    assert retention.SHORT_RESULT_KINDS == ('library_lookup',)
    assert dt.timedelta(hours=1) == retention.SHORT_RESULT_MAX_AGE


def test_the_clear_binds_the_kinds_the_terminal_states_the_age_and_the_batch() -> None:
    import datetime as dt

    from src.db.repos import jobs_reaper

    seen: list[tuple[str, dict[str, Any]]] = []

    class Session:
        def execute(self, statement: Any, params: dict[str, Any]) -> Any:
            seen.append((str(statement), params))
            return types.SimpleNamespace(rowcount=3)

    session: Any = Session()
    cleared = jobs_reaper.clear_short_lived_results(
        session, ('library_lookup',), dt.timedelta(hours=1), batch=50
    )

    assert cleared == 3
    [(statement, params)] = seen
    assert 'SET result = NULL' in statement
    assert 'result IS NOT NULL' in statement
    assert params == {
        'kinds': ['library_lookup'],
        'terminal': sorted(job_states.TERMINAL),
        'age': dt.timedelta(hours=1),
        'batch': 50,
    }


def test_rule_f_clears_the_short_lived_results(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config import retention
    from src.db.repos import events as events_repo, jobs_reaper
    from src.services.jobs.reaper import Reaper, ReapReport

    asked: list[tuple[Any, ...]] = []

    def clear(_session: Any, kinds: Any, age: Any, **_k: Any) -> int:
        asked.append((tuple(kinds), age))
        return 2

    monkeypatch.setattr(jobs_reaper, 'clear_short_lived_results', clear)
    monkeypatch.setattr(jobs_reaper, 'delete_old_terminal_jobs', lambda *_a, **_k: 0)
    monkeypatch.setattr(jobs_reaper, 'delete_stale_workers', lambda *_a, **_k: 0)
    monkeypatch.setattr(jobs_reaper, 'delete_stale_gpu_devices', lambda *_a, **_k: 0)
    monkeypatch.setattr(events_repo, 'delete_older_than', lambda *_a, **_k: 0)
    reaper = Reaper()
    monkeypatch.setattr(reaper, '_in_tx', lambda _reason, work: work(None))
    report = ReapReport()

    reaper.rule_f(report)

    assert asked == [(retention.SHORT_RESULT_KINDS, retention.SHORT_RESULT_MAX_AGE)]
    assert report.deleted['results_cleared'] == 2


@pytest.mark.asyncio
async def test_active_labeler_here_pairs_the_labeler_with_its_locality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labeler = Endpoint('http://vlm.invalid/v1').labeler

    async def none() -> None:
        return None

    async def active() -> VlmLabeler:
        return labeler

    async def on_host(_labeler: VlmLabeler) -> bool:
        return True

    monkeypatch.setattr(settings, 'active_labeler', none)
    assert await settings.active_labeler_here() == (None, False)
    monkeypatch.setattr(settings, 'active_labeler', active)
    monkeypatch.setattr(settings, 'labeler_on_this_host', on_host)
    assert await settings.active_labeler_here() == (labeler, True)
