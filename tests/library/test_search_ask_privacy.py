"""Nothing private leaves with a typed question: no model is asked, whatever the ``questions`` setting says.

Offline: a recording model endpoint is the active one (``hosted_text_only`` would let text go to it) and the job
reads the question against a stand-in library (``_ask_world``); no request reaches the endpoint and no log line
holds the question. The ``db`` test (pending the wave run; needs PostgreSQL 18) reads a question naming a person
of a real library: the name is in the job row only, and the endpoint records nothing.
"""

from __future__ import annotations

import json
import types
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from _ask_world import CANARY_PERSON, job, stand_in_library

from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.library import ask, settings
from tests._fake_args import fake_job_context


class Endpoint:
    """A recording model endpoint outside this host, made the active one."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.seen.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}}]})

        self.labeler = VlmLabeler(
            base_url='http://api.example.org/v1',
            model='m',
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            requests_per_second=1000.0,
            usage_source=None,
        )


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Endpoint:
    recording = Endpoint()

    async def active() -> VlmLabeler:
        return recording.labeler

    async def here() -> tuple[VlmLabeler, bool]:
        return recording.labeler, False

    monkeypatch.setattr(settings, 'active_labeler', active)
    monkeypatch.setattr(settings, 'active_labeler_here', here)
    return recording


@pytest.mark.asyncio
@pytest.mark.parametrize('setting', ['off', 'local', 'hosted_text_only'])
async def test_no_question_reaches_a_model_whatever_the_setting(
    setting: str, endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = stand_in_library(monkeypatch)
    library['questions'] = setting
    result = await ask.run_ask_job(
        job(f'photos of {CANARY_PERSON} in Florence with "EXIT" on them')
    )
    assert endpoint.seen == []
    assert result['state'] == ('off' if setting == 'off' else 'done')


@pytest.mark.asyncio
async def test_no_log_line_holds_the_question(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stand_in_library(monkeypatch)
    caplog.set_level('DEBUG')
    await ask.run_ask_job(job(f'photos of {CANARY_PERSON} with "zebracanary"'))
    shown = capsys.readouterr()
    logged = caplog.text + shown.out + shown.err
    assert 'library_search_ask' in logged
    assert CANARY_PERSON not in logged
    assert 'zebracanary' not in logged


db_tier = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


def _tier(test: Any) -> Any:
    for mark in db_tier:
        test = mark(test)
    return test


@_tier
async def test_a_question_naming_a_person_of_the_library_is_in_the_job_row_only(
    pg: Any,
    world: dict[str, Any],
    endpoint: Endpoint,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys
    from pathlib import Path

    import psycopg
    from psycopg.types.json import Jsonb

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
    from _exclusion_worlds import _listed
    from _memories_world import bound
    from test_plate_text_canary import tables_holding

    from src.db.session import async_session_factory, project_tx
    from src.schemas.curation.library_create import LibrarySettingsPatch
    from src.schemas.curation.library_understand import AskRequest

    caplog.set_level('DEBUG')
    _listed(world)
    project = world['project']
    canary = 'zebracanary'

    @asynccontextmanager
    async def bind(_ctx: Any) -> Any:
        async with bound(world):
            yield project

    monkeypatch.setattr(ask, 'bound_job_project', bind)
    async with bound(world), async_session_factory()() as session:
        async with project_tx(session, project):
            revision = (await settings.read_values(session, project)).revision
        await settings.patch_settings(
            session,
            project,
            LibrarySettingsPatch(questions='hosted_text_only', expected_revision=revision),
        )
    question = f'show me Ana with "{canary}" written on it'
    async with bound(world), async_session_factory()() as session:
        ref = await ask.start_ask(session, project, AskRequest(question=question))
    result = await ask.run_ask_job(
        fake_job_context(
            types.SimpleNamespace(job_id=uuid.UUID(ref.id), params={'question': question})
        )
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('SET session_replication_role = replica')  # the runtime's own terminal write
        conn.execute(
            "UPDATE jobs SET status = 'completed', result = %s, finished_at = now() WHERE id = %s",
            (Jsonb(result), ref.id),
        )
        conn.execute('RESET session_replication_role')
        held = tables_holding(conn, canary.upper())
    assert held == {'public.jobs'}, held
    assert endpoint.seen == []
    shown = capsys.readouterr()
    assert canary not in caplog.text + shown.out + shown.err

    async with bound(world), async_session_factory()() as session:
        answer = await ask.ask_answer(session, project, ref.id)
    assert answer.state == 'done'
    assert answer.model_label is None
    assert answer.understood is not None
    assert {c.kind for c in answer.understood.chips} == {'person', 'text'}
    assert answer.understood.filter.person == [world['ana']]
    assert answer.understood.filter.text == f'"{canary}"'
