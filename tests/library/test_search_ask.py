"""A question in the person's own words (``POST {L}/search/ask`` and its read), read by rules with no model.

Offline: the job body over a stand-in project binding, session and parse of the library's names
(``_ask_world``), the typed read of each job state, and the routes. The ``db`` test (pending the wave run;
needs PostgreSQL 18) reads a question against a real library through its job row. The privacy rule has its
own file, ``test_search_ask_privacy.py``.
"""

from __future__ import annotations

import types
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from _ask_world import CANARY_PERSON, PROJECT, job, stand_in_library

from src.config import retention
from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.domain import job_states, query_sentence as qs
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import LibraryFilter
from src.schemas.curation.library_understand import AskAnswer, AskRequest
from src.services.library import ask, settings
from tests._fake_args import fake_job_context, fake_session


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return stand_in_library(monkeypatch)


def terms(served: dict[str, Any]) -> dict[str, Any]:
    """The terms a served filter sets (its defaults left out)."""
    return LibraryFilter(**served).model_dump(exclude_none=True, exclude_defaults=True)


async def answer_of(question: str) -> dict[str, Any]:
    result = await ask.run_ask_job(job(question))
    assert result['state'] == 'done'
    return dict(result['understood'])


# --- reading a question ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_question_becomes_the_chips_and_the_filter_of_the_search(
    library: dict[str, Any],
) -> None:
    question = (
        'can you show me my favorite pictures of snow in Florence with the text "open" on them'
    )
    got = await answer_of(question)

    chips = {c['kind']: c for c in got['chips']}
    assert set(chips) == {'favourite', 'text', 'place', 'keyword'}
    assert chips['favourite']['label'] == 'Favorites'
    assert chips['text']['label'] == 'Text "open"'
    assert chips['keyword']['applied'] is False  # offered, as in a sentence
    assert all(c['source'] == 'parser' for c in got['chips'])
    assert terms(got['filter']) == {
        'favourite': True,
        'text': '"open"',
        'place': ['locality:3176959'],
    }
    assert got['sentence'] == question
    # what the meaning search ranks by: the question without its frame words and without the applied chips
    assert got['query'] == 'snow'
    assert library['parsed'] == ['can you show me my pictures of snow in Florence']


@pytest.mark.asyncio
async def test_two_quoted_phrases_must_both_be_read_and_colours_are_any_of(
    library: dict[str, Any],
) -> None:
    got = await answer_of('blue photos and green pictures with "open" and "late"')
    assert got['filter']['text'] == '"open" "late"'
    assert got['filter']['colour'] == ['blue', 'green']
    assert [c['label'] for c in got['chips'] if c['kind'] == 'colour'] == ['Blue', 'Green']


@pytest.mark.asyncio
async def test_videos_alone_filter_and_videos_or_screenshots_stay_words(
    library: dict[str, Any],
) -> None:
    got = await answer_of('show only videos from Florence')
    assert terms(got['filter']) == {'media_kind': 'video', 'place': ['locality:3176959']}
    either = await answer_of('show only videos or only screenshots from Florence')
    assert terms(either['filter']) == {'place': ['locality:3176959']}
    assert either['query'] == 'videos screenshots'


@pytest.mark.asyncio
async def test_a_question_with_nothing_the_library_knows_is_searched_by_its_words(
    library: dict[str, Any],
) -> None:
    got = await answer_of('can you find the pictures where I am eating a mango')
    assert got['chips'] == []
    assert got['unsure'] is True
    assert got['query'] == 'eating mango'
    assert terms(got['filter']) == {}


@pytest.mark.asyncio
async def test_a_question_of_only_its_own_chips_parses_an_empty_rest(
    library: dict[str, Any],
) -> None:
    got = await answer_of('favourites')
    assert [c['kind'] for c in got['chips']] == ['favourite']
    assert got['query'] is None
    assert library['parsed'] == ['']


@pytest.mark.asyncio
async def test_every_chip_holds_words_of_the_question(library: dict[str, Any]) -> None:
    """Grounded: a chip's words are in the question, its text term is a quoted phrase of the question and a
    favourite needs a favourite word (the questions row's own check)."""
    question = (
        f'show my loved photos of {CANARY_PERSON} in Florence with "EXIT" written on it, no dog'
    )
    got = await answer_of(question)
    folded = qs.fold(question)
    for chip in got['chips']:
        assert {t.word for t in qs.split(chip['typed'])} <= {t.word for t in qs.split(question)}, (
            chip
        )
        text = chip['filter'].get('text')
        if text:
            assert qs.fold(text.strip('"')) in folded
    assert any(c['kind'] == 'favourite' for c in got['chips'])


# --- the setting ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_with_the_setting_off_nothing_is_read_and_the_answer_is_off(
    library: dict[str, Any],
) -> None:
    library['questions'] = 'off'
    assert await ask.run_ask_job(job('photos of snow')) == {'state': 'off'}
    assert library['parsed'] == []


# --- starting and reading ------------------------------------------------------------------------------


def row(
    status: str, result: Any = None, error_code: str | None = None, kind: str = ask.JOB_KIND
) -> Any:
    return types.SimpleNamespace(kind=kind, status=status, result=result, error_code=error_code)


def test_each_job_state_reads_as_its_answer_state() -> None:
    understood = {
        'sentence': 'snow',
        'chips': [],
        'words': 'snow',
        'query': 'snow',
        'filter': {},
        'unsure': True,
        'note': None,
        'language': 'en',
    }
    assert ask._state_of(row(job_states.QUEUED))[0] == 'running'
    assert ask._state_of(row(job_states.RUNNING))[0] == 'running'
    assert ask._state_of(row(job_states.COMPLETED, {'state': 'off'})) == ('off', None)
    state, got = ask._state_of(
        row(job_states.COMPLETED, {'state': 'done', 'understood': understood})
    )
    assert state == 'done'
    assert got is not None
    assert got.query == 'snow'
    # the reaper cleared the result after the hour
    assert ask._state_of(row(job_states.COMPLETED, None)) == ('failed', None)
    assert ask._state_of(row(job_states.FAILED))[0] == 'failed'


@pytest.mark.asyncio
async def test_the_read_says_why_a_question_failed_and_404s_another_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found: dict[str, Any] = {}

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    class Session:
        async def run_sync(self, _fn: Any) -> Any:
            return found['row']

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield None

    monkeypatch.setattr(ask, '_values', values)
    monkeypatch.setattr(ask, 'project_tx', tx)
    job_id = str(uuid.uuid4())
    found['row'] = row(job_states.FAILED, error_code=ask.QUEUE_WAIT_EXCEEDED)
    busy = await ask.ask_answer(fake_session(Session()), PROJECT, job_id)
    assert busy == AskAnswer(
        state='failed', understood=None, note=ask.served('en')['busy'], model_label=None
    )
    found['row'] = row(job_states.COMPLETED, {'state': 'off'})
    off = await ask.ask_answer(fake_session(Session()), PROJECT, job_id)
    assert (off.state, off.note) == ('off', ask.served('en')['off'])
    found['row'] = row(job_states.COMPLETED, kind='library_lookup')
    with pytest.raises(Exception, match='no question'):
        await ask.ask_answer(fake_session(Session()), PROJECT, job_id)
    with pytest.raises(Exception, match='no job'):
        await ask.ask_answer(fake_session(Session()), PROJECT, 'not-a-uuid')


@pytest.mark.asyncio
async def test_start_queues_the_question_as_typed_on_its_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queued: list[dict[str, Any]] = []

    async def start_job(_session: Any, kind: str, project: Any, **kwargs: Any) -> Any:
        queued.append({'kind': kind, 'project': project, **kwargs})
        return types.SimpleNamespace(job=types.SimpleNamespace(id=uuid.uuid4()))

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(ask.jobs_service, 'start_job', start_job)
    monkeypatch.setattr(ask, '_values', values)
    ref = await ask.start_ask(fake_session(), PROJECT, AskRequest(question='snow in Florence'))
    assert isinstance(ref, JobRefWire)
    assert (ref.kind, ref.label) == (ask.JOB_KIND, ask.served('en')['job_label'])
    [one] = queued
    assert (one['kind'], one['project'], one['params']) == (
        'library_search_ask',
        PROJECT,
        {'question': 'snow in Florence'},
    )


def test_the_kind_runs_on_the_interactive_queue_and_its_result_is_cleared_within_the_hour() -> None:
    kind = KINDS['library_search_ask']
    assert kind.queue == TaskQueues.INTERACTIVE
    assert (kind.soft_limit_s, kind.hard_limit_s, kind.max_queue_wait_s) == (30, 45, 60)
    assert 'library_search_ask' in retention.SHORT_RESULT_KINDS


def test_the_routes_are_served() -> None:
    paths = {(m, getattr(r, 'path', '')) for r in router.routes for m in getattr(r, 'methods', ())}
    prefix = '/library/search/ask'
    assert ('POST', prefix) in paths
    assert ('GET', prefix + '/{job_id}') in paths


# --- a real library -----------------------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_question_is_read_against_a_real_library_through_its_job_row(
    pg: Any, world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eight-photo library of the exclusion tests (June 2019, the people Ana and Bo)."""
    import psycopg
    from _exclusion_worlds import _listed
    from _memories_world import bound
    from psycopg.types.json import Jsonb

    from src.db.session import async_session_factory, project_tx
    from src.schemas.curation.library_create import LibrarySettingsPatch

    _listed(world)
    project = world['project']

    @asynccontextmanager
    async def bind(_ctx: Any) -> Any:
        async with bound(world):
            yield project

    monkeypatch.setattr(ask, 'bound_job_project', bind)

    async def run(question: str) -> AskAnswer:
        async with bound(world), async_session_factory()() as session:
            ref = await ask.start_ask(session, project, AskRequest(question=question))
        result = await ask.run_ask_job(
            fake_job_context(
                types.SimpleNamespace(job_id=uuid.UUID(ref.id), params={'question': question})
            )
        )
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'SET session_replication_role = replica'
            )  # the runtime's own terminal write
            conn.execute(
                "UPDATE jobs SET status = 'completed', result = %s, finished_at = now() "
                'WHERE id = %s',
                (Jsonb(result), ref.id),
            )
            conn.execute('RESET session_replication_role')
        async with bound(world), async_session_factory()() as session:
            return await ask.ask_answer(session, project, ref.id)

    question = 'can you show me my favorite photos of Ana from June 2019'
    off = await run(question)
    assert (off.state, off.understood) == ('off', None)  # the default setting reads nothing

    async with bound(world), async_session_factory()() as session:
        async with project_tx(session, project):
            revision = (await settings.read_values(session, project)).revision
        await settings.patch_settings(
            session, project, LibrarySettingsPatch(questions='local', expected_revision=revision)
        )
    answer = await run(question)
    assert answer.state == 'done'
    assert answer.model_label is None
    assert answer.understood is not None
    assert [c.kind for c in answer.understood.chips] == ['favourite', 'person', 'date']
    assert answer.understood.filter == LibraryFilter(
        favourite=True, person=[world['ana']], taken_from='2019-06-01', taken_to='2019-06-30'
    )
    assert answer.understood.query is None
