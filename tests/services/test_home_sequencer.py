"""The home GPU sequencer (``tiny`` and ``small``): one heavy user of the card at a time, no Docker socket.

Offline part: the claim actions of ``src/services/models/idle_unload.py`` against a fake frame engine, the two hold
sources the claim and the reaper read, and the gate of the claim helpers. The ``db`` part (pending the wave run:
needs PostgreSQL 18) runs a person's pause and resume and the sequencer's hold against the real statements, and the
tick under the ``GPU_ARBITER`` advisory lock.
"""

from __future__ import annotations

import inspect
import uuid
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from fixtures.job_rows import deployment_session, insert_row, make_project, sql
from fixtures.reaper_support import Broker, environment, reaper, status
from sqlalchemy.orm import Session

from src.clients.engine_control import CardClaimedError
from src.config.advisory_locks import GPU_ARBITER
from src.config.footprint import sequencer_enabled
from src.db.engine import get_sync_engine
from src.db.repos import gpu_arbiter as arbiter_repo, jobs as jobs_repo, jobs_reaper
from src.db.session import async_session_factory
from src.domain import gpu_arbiter_state as state
from src.services.jobs import blockers, queue_controls as person
from src.services.models import card_claim, idle_unload as rules
from src.services.models.model_control import ModelControlService
from src.services.periodic import model_idle_unload
from src.services.periodic.runner import run_periodic
from src.tasks.runtime import gpu_claim
from tests._fake_args import fake_as


DETECTOR = 'yolov11_small_trt_end2end'
FACES = 'arcface_w600k_r50'
OCR = 'paddleocr_rec_trt_uint8'
PROMOTED = 'cropwright_vehicles_v3'
PRELOAD = (DETECTOR, FACES)


class FakeModelServer:
    def __init__(self, ready: set[str]) -> None:
        self.ready = set(ready)
        self.unloaded: list[str] = []
        self.loaded: list[str] = []
        self.refuse_unload: set[str] = set()
        self.refuse_load: set[str] = set()
        self.moving: set[str] = set()
        self.claimed_after: int | None = None
        self.clock = 0.0
        self.load_s = 0.0

    async def ready_models(self) -> frozenset[str]:
        return frozenset(self.ready)

    async def on_card(self) -> frozenset[str]:
        return frozenset(self.ready | self.moving)

    async def model_use(self, name: str) -> rules.ModelUse:
        return rules.ModelUse(0, 0)

    async def unload(self, name: str) -> None:
        if name in self.refuse_unload:
            raise rules.ModelUnloadError('refused')
        self.ready.discard(name)
        self.unloaded.append(name)

    async def load(self, name: str) -> None:
        if self.claimed_after is not None and len(self.loaded) >= self.claimed_after:
            raise CardClaimedError(name)
        if name in self.refuse_load:
            raise rules.ModelLoadError('refused')
        self.ready.add(name)
        self.loaded.append(name)
        self.clock += self.load_s


# --- the claim actions ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_claim_unloads_every_base_model_even_a_preloaded_one_and_confirms() -> None:
    frame_engine = FakeModelServer({DETECTOR, FACES, OCR})

    report = await rules.serve_claims(frame_engine, claimed=True, put_back=PRELOAD, off=())

    assert sorted(frame_engine.unloaded) == sorted({DETECTOR, FACES, OCR})
    assert report.confirmed
    assert set(report.off) == {DETECTOR, FACES, OCR}


@pytest.mark.asyncio
async def test_a_claim_takes_a_promoted_model_too_and_only_the_start_list_comes_back() -> None:
    """Every model loads again on its next use, so the claim gets the whole card; a model outside the start list
    is left to that call."""
    frame_engine = FakeModelServer({DETECTOR, PROMOTED})

    claimed = await rules.serve_claims(frame_engine, claimed=True, put_back=PRELOAD, off=())

    assert sorted(frame_engine.unloaded) == sorted({DETECTOR, PROMOTED})
    assert claimed.confirmed

    released = await rules.serve_claims(
        frame_engine, claimed=False, put_back=PRELOAD, off=claimed.off
    )

    assert frame_engine.loaded == [DETECTOR]
    assert released.off == ()


@pytest.mark.asyncio
async def test_a_model_the_claim_needs_stays_on_the_card() -> None:
    frame_engine = FakeModelServer({DETECTOR, OCR})

    await rules.serve_claims(
        frame_engine, claimed=True, put_back=PRELOAD, off=(), needed=frozenset({DETECTOR})
    )

    assert frame_engine.unloaded == [OCR]


@pytest.mark.asyncio
async def test_a_failed_unload_confirms_nothing_and_the_other_models_are_still_unloaded() -> None:
    frame_engine = FakeModelServer({DETECTOR, FACES, OCR})
    frame_engine.refuse_unload = {FACES}

    report = await rules.serve_claims(frame_engine, claimed=True, put_back=PRELOAD, off=())

    assert not report.confirmed
    assert set(report.failures) == {FACES}
    assert sorted(frame_engine.unloaded) == sorted({DETECTOR, OCR})
    assert FACES not in report.off


@pytest.mark.asyncio
async def test_a_second_pass_during_the_claim_unloads_what_came_back_and_keeps_the_record() -> None:
    frame_engine = FakeModelServer({OCR})  # a search call loaded the text model again on demand
    report = await rules.serve_claims(frame_engine, claimed=True, put_back=PRELOAD, off=(DETECTOR,))

    assert frame_engine.unloaded == [OCR]
    assert set(report.off) == {DETECTOR, OCR}


@pytest.mark.asyncio
async def test_when_the_claims_end_the_preload_list_is_loaded_again_and_the_record_clears() -> None:
    frame_engine = FakeModelServer(set())

    report = await rules.serve_claims(
        frame_engine, claimed=False, put_back=PRELOAD, off=(DETECTOR, FACES, OCR)
    )

    assert sorted(frame_engine.loaded) == sorted(
        PRELOAD
    )  # the model that was not preloaded comes back on demand
    assert report.off == ()
    assert report.confirmed


@pytest.mark.asyncio
async def test_a_reload_that_fails_keeps_that_model_on_the_record_for_the_next_pass() -> None:
    frame_engine = FakeModelServer(set())
    frame_engine.refuse_load = {FACES}

    report = await rules.serve_claims(
        frame_engine, claimed=False, put_back=PRELOAD, off=(DETECTOR, FACES)
    )

    assert frame_engine.loaded == [DETECTOR]
    assert report.off == (FACES,)
    assert set(report.failures) == {FACES}


@pytest.mark.asyncio
async def test_a_model_that_is_ready_again_is_not_loaded_a_second_time() -> None:
    frame_engine = FakeModelServer({DETECTOR})

    report = await rules.serve_claims(
        frame_engine, claimed=False, put_back=PRELOAD, off=(DETECTOR,)
    )

    assert frame_engine.loaded == []
    assert report.off == ()


@pytest.mark.asyncio
async def test_without_a_record_the_release_asks_nothing_of_frame_engine() -> None:
    frame_engine = FakeModelServer(set())

    report = await rules.serve_claims(frame_engine, claimed=False, put_back=PRELOAD, off=())

    assert frame_engine.loaded == []
    assert report.off == ()


@pytest.mark.asyncio
async def test_the_models_come_back_in_the_order_they_are_named() -> None:
    """rr18: restored by name, the detector came last, and an ingest batch waited for the text tower first."""
    frame_engine = FakeModelServer(set())

    await rules.serve_claims(
        frame_engine, claimed=False, put_back=(DETECTOR, OCR, FACES), off=(FACES, OCR, DETECTOR)
    )

    assert frame_engine.loaded == [DETECTOR, OCR, FACES]


@pytest.mark.asyncio
async def test_a_slow_restore_stops_in_time_and_records_what_is_left() -> None:
    """rr18: the pass ran into the task's time limit, so its outcome was never recorded."""
    frame_engine = FakeModelServer(set())
    frame_engine.load_s = rules.RESTORE_BUDGET_S + 1

    first = await rules.serve_claims(
        frame_engine,
        claimed=False,
        put_back=PRELOAD,
        off=(DETECTOR, FACES),
        clock=lambda: frame_engine.clock,
    )
    assert (first.loaded, first.off, first.failures) == ([DETECTOR], (FACES,), {})

    second = await rules.serve_claims(
        frame_engine,
        claimed=False,
        put_back=PRELOAD,
        off=first.off,
        clock=lambda: frame_engine.clock,
    )
    assert (second.loaded, second.off) == ([FACES], ())


@pytest.mark.asyncio
async def test_putting_a_model_back_never_unloads_one_a_call_loaded_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """rr18: the restore unloaded the detector an ingest batch had just loaded, and loaded it again."""
    calls: list[tuple[str, str]] = []

    class Engine:
        def __init__(self, _url: str | None = None) -> None: ...

        async def is_ready(self, _name: str) -> bool:
            return True

        async def load(self, name: str) -> None:
            calls.append(('load', name))

        async def unload(self, name: str) -> None:
            calls.append(('unload', name))

    monkeypatch.setattr('src.clients.engine_control.EngineControl', Engine)
    monkeypatch.setattr('src.services.models.model_control.EngineControl', Engine)

    await model_idle_unload._ModelServer().load(DETECTOR)

    assert calls == []


@pytest.mark.asyncio
async def test_a_model_still_loading_leaves_the_claim_unconfirmed_until_it_is_off_the_card() -> (
    None
):
    """A pass that saw only READY models told the job the card was free while a load went on."""
    frame_engine = FakeModelServer({DETECTOR})
    frame_engine.moving = {FACES}

    first = await rules.serve_claims(frame_engine, claimed=True, put_back=PRELOAD, off=())

    assert not first.confirmed
    assert first.failures == {}

    frame_engine.moving, frame_engine.ready = set(), {FACES}
    second = await rules.serve_claims(frame_engine, claimed=True, put_back=PRELOAD, off=first.off)

    assert second.confirmed
    assert set(second.off) == {DETECTOR, FACES}


@pytest.mark.asyncio
async def test_a_claim_made_while_models_come_back_stops_the_rest_without_a_failure() -> None:
    frame_engine = FakeModelServer(set())
    frame_engine.claimed_after = 1

    report = await rules.serve_claims(
        frame_engine, claimed=False, put_back=PRELOAD, off=(DETECTOR, FACES)
    )

    assert (report.loaded, report.off, report.failures) == ([DETECTOR], (FACES,), {})


@pytest.mark.asyncio
async def test_the_models_on_the_card_are_the_ready_ones_and_those_on_their_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = {'a': 'READY', 'b': 'LOADING', 'c': 'UNLOADING', 'd': 'UNAVAILABLE'}

    async def index(_self: object) -> list[dict[str, str]]:
        return [{'name': n, 'state': s} for n, s in states.items()]

    monkeypatch.setattr(ModelControlService, 'get_repository_index', index)
    server = model_idle_unload._ModelServer()

    assert await server.on_card() == {'a', 'b', 'c'}
    assert await server.ready_models() == {'a'}


# --- the two hold sources -----------------------------------------------------------------------


@pytest.fixture
def holds(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    world = SimpleNamespace(person=False, document=None)
    monkeypatch.setattr(blockers.queue_controls, 'is_paused', lambda _s, _q: world.person)
    monkeypatch.setattr(blockers.arbiter_repo, 'read_value', lambda _s: world.document)
    return world


def _job(kind: str = 'library_places', queue: str = 'library') -> Any:
    return SimpleNamespace(kind=kind, queue=queue)


_NO_SESSION = fake_as(Session, None)  # the hold rules read the module's fakes, never the session


def _sequencer(*queues: str) -> dict[str, Any]:
    return {state.SEQUENCER: state.SequencerRecord(held_queues=queues).to_json()}


def test_a_queue_is_held_by_a_person_or_by_the_sequencer(holds: SimpleNamespace) -> None:
    assert not blockers.queue_is_held(_NO_SESSION, _job())
    holds.person = True
    assert blockers.queue_is_held(_NO_SESSION, _job())
    holds.person, holds.document = False, _sequencer('library')
    assert blockers.queue_is_held(_NO_SESSION, _job())
    assert not blockers.queue_is_held(_NO_SESSION, _job(queue='media_render'))


def test_an_erasure_runs_whoever_holds_the_queue(holds: SimpleNamespace) -> None:
    holds.person, holds.document = True, _sequencer('library')
    assert not blockers.queue_is_held(_NO_SESSION, _job('library_erasure'))


def test_every_statement_that_reads_a_hold_reads_both_sources() -> None:
    from src.db.repos import queue_controls

    statements = {
        'claim': str(jobs_repo._CLAIM),
        'claim refusal': str(jobs_repo._REFUSAL),
        'rule c': str(jobs_reaper._SELECT_UNDISPATCHED),
        'rule d': str(jobs_reaper._FAIL_QUEUE_WAIT),
    }
    for name, text in statements.items():
        assert 'FROM queue_controls q' in text, name
        assert f"d.key = '{state.KEY}'" in text, name
        assert f"'{{{state.SEQUENCER},{state.HELD_QUEUES}}}'" in text, name
        assert '@> to_jsonb(jobs.queue)' in text, name
    # a person's resume and pause touch only their own row
    assert 'deployment_settings' not in inspect.getsource(queue_controls.resume)
    assert 'deployment_settings' not in inspect.getsource(queue_controls.pause)


# --- who serves the claims -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ('footprint', 'expected'), [('tiny', True), ('small', True), ('standard', False)]
)
def test_the_sequencer_serves_the_home_footprints(
    monkeypatch: pytest.MonkeyPatch, footprint: str, expected: bool
) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', footprint)
    assert sequencer_enabled() is expected


def test_a_home_footprint_without_arbiter_services_still_claims_its_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_GPU_ARBITER_CONTAINERS', '')
    monkeypatch.setenv('OP_FOOTPRINT', 'standard')
    assert not gpu_claim.claims_served()
    monkeypatch.setenv('OP_FOOTPRINT', 'tiny')
    assert gpu_claim.claims_served()


# --- on a database (pending the wave run) --------------------------------------------------------

db = pytest.mark.db
LIBRARY = 'library'


@pytest.fixture
def env(pg, pg_env, wakes, monkeypatch):
    yield from environment(pg, monkeypatch)
    sql(pg, 'DELETE FROM queue_controls')
    sql(pg, 'DELETE FROM deployment_settings WHERE key = %s', state.KEY)


def sequencer_holds(env, *queues: str) -> None:
    with deployment_session(get_sync_engine()) as session:
        arbiter_repo.set_section(
            session, state.SEQUENCER, state.SequencerRecord(held_queues=queues).to_json()
        )


def sequencer_releases(env) -> None:
    with deployment_session(get_sync_engine()) as session:
        arbiter_repo.drop_section(session, state.SEQUENCER)


def try_claim(env, project: uuid.UUID, job: uuid.UUID) -> object:
    from fixtures.job_rows import project_session

    with project_session(get_sync_engine(), project) as session:
        return jobs_repo.claim(session, job, 'owner', 60)


async def call(fn, *args):
    async with async_session_factory()() as session:
        return await fn(session, *args)


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_persons_resume_leaves_the_sequencers_hold_standing(env) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'queued', kind='library_places', queue=LIBRARY)
    sequencer_holds(env, LIBRARY)
    await call(person.pause_queue, project, LIBRARY)
    await call(person.resume_queue, project, LIBRARY)

    refused = try_claim(env, project, job)

    assert getattr(refused, 'reason', None) == 'queue_paused'
    assert sql(env, "SELECT paused_at IS NULL FROM queue_controls WHERE queue = 'library'") == [
        (True,)
    ]
    assert state.sequencer_holds(
        sql(env, 'SELECT value FROM deployment_settings WHERE key = %s', state.KEY)[0][0], LIBRARY
    )


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_sequencers_release_leaves_a_persons_pause_standing(env) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'queued', kind='library_places', queue=LIBRARY)
    await call(person.pause_queue, project, LIBRARY)
    sequencer_holds(env, LIBRARY)
    sequencer_releases(env)

    refused = try_claim(env, project, job)

    assert getattr(refused, 'reason', None) == 'queue_paused'
    await call(person.resume_queue, project, LIBRARY)
    assert isinstance(try_claim(env, project, job), jobs_repo.Claimed)


@db
def test_the_reaper_sends_nothing_into_a_queue_the_sequencer_holds(env) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'queued', kind='library_places', queue=LIBRARY)
    broker = Broker()
    sequencer_holds(env, LIBRARY)

    reaper(broker).tick()
    assert broker.sent == []
    assert status(env, job) == 'queued'

    sequencer_releases(env)
    reaper(broker).tick()
    assert [j for _k, j in broker.sent] == [job]


@db
def test_a_job_that_waited_out_the_hold_is_not_failed_for_it(env) -> None:
    import datetime as dt

    project = make_project(env)
    long_ago = dt.datetime.now(dt.UTC) - dt.timedelta(days=2)
    job = insert_row(
        env, project, 'queued', kind='library_places', queue=LIBRARY, queued_at=long_ago,
        max_queue_wait=dt.timedelta(hours=1),
    )  # fmt: skip
    sequencer_holds(env, LIBRARY)

    report = reaper(Broker()).tick()

    assert report.queue_wait_failed == 0
    assert status(env, job) == 'queued'


class Tick:
    """The periodic tick on a real database with a fake frame engine and a claim held by a probe job."""

    frame_engine: FakeModelServer


@pytest.fixture
def world(env, monkeypatch):
    for table in ('gpu_reservations', 'gpu_devices'):
        sql(env, f'DELETE FROM {table}')
    monkeypatch.setenv('OP_FOOTPRINT', 'tiny')
    monkeypatch.setenv('OP_MODEL_PRELOAD', ','.join(sorted(PRELOAD)))
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    frame_engine = FakeModelServer({DETECTOR, FACES, OCR})
    monkeypatch.setattr(model_idle_unload, '_ModelServer', lambda: frame_engine)
    Tick.frame_engine = frame_engine
    return env, make_project(env)


def claim_card(pg, project) -> uuid.UUID:
    job = insert_row(pg, project, 'running', 'probe', params=psycopg.types.json.Jsonb({'gpu': '0'}))
    gpu_uuid = f'GPU-{uuid.uuid4().hex[:8]}'
    sql(
        pg,
        'INSERT INTO gpu_devices (gpu_uuid, host, nvml_index, name, compute_capability, '
        'memory_total_mib, hw_jpeg_decoder, driver_version, cuda_version) '
        "VALUES (%s, 'h', 0, 'RTX', '8.6', 4096, false, '580', '13.0')",
        gpu_uuid,
    )
    sql(pg, 'INSERT INTO gpu_reservations (gpu_uuid, holder_job_id) VALUES (%s, %s)', gpu_uuid, job)
    return job


def document(pg) -> dict[str, Any]:
    rows = sql(pg, 'SELECT value FROM deployment_settings WHERE key = %s', state.KEY)
    return rows[0][0] if rows else {}


def tick() -> dict[str, Any]:
    ran = run_periodic('model_idle_unload', model_idle_unload.tick())
    assert ran is not None
    return ran


@db
def test_the_sequencer_takes_the_gpu_arbiter_lock_and_a_busy_lock_acts_on_nothing(world) -> None:
    pg, project = world
    claim_card(pg, project)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as holder:
        holder.execute('SELECT pg_advisory_lock(%s, 0)', (GPU_ARBITER,))
        result = tick()
        holder.execute('SELECT pg_advisory_unlock(%s, 0)', (GPU_ARBITER,))

    assert result['sequencer'] == {'skipped': 'busy'}
    assert Tick.frame_engine.unloaded == []
    assert document(pg) == {}


@db
def test_a_claim_holds_the_queues_unloads_the_base_models_and_confirms_the_job(world) -> None:
    pg, project = world
    job = claim_card(pg, project)

    result = tick()

    assert sorted(Tick.frame_engine.unloaded) == sorted({DETECTOR, FACES, OCR})
    assert result['sequencer']['claims'] == 1
    stored = document(pg)
    assert stored[state.ARBITER]['acknowledged'] == [str(job)]
    assert stored[state.SEQUENCER]['held_queues'] == list(state.SEQUENCER_QUEUES)
    assert state.is_paused(stored)  # the VLM workers idle on the claim as they do on the arbiter's


@db
def test_when_the_job_ends_the_preload_list_is_loaded_the_hold_released_and_the_waits_restart(
    world,
) -> None:
    pg, project = world
    claim_card(pg, project)
    waiting = insert_row(pg, project, 'queued', kind='library_places', queue=LIBRARY)
    tick()
    sql(pg, "UPDATE jobs SET status = 'completed', finished_at = now() WHERE kind = 'probe'")

    result = tick()

    assert sorted(Tick.frame_engine.loaded) == sorted(PRELOAD)
    assert result['sequencer']['claims'] == 0
    assert document(pg) == {}
    assert status(pg, waiting) == 'queued'
    assert sql(pg, 'SELECT last_dispatched_at IS NULL FROM jobs WHERE id = %s', waiting) == [
        (True,)
    ]


@db
def test_a_person_pause_and_a_sequencer_hold_end_separately_through_a_whole_claim(world) -> None:
    pg, project = world
    claim_card(pg, project)
    sql(
        pg,
        "INSERT INTO queue_controls (queue, paused_at, paused_by) VALUES ('library', now(), 'api')",
    )
    tick()
    sql(pg, "UPDATE jobs SET status = 'completed', finished_at = now() WHERE kind = 'probe'")
    tick()

    assert sql(pg, "SELECT paused_by FROM queue_controls WHERE queue = 'library'") == [('api',)]
    assert not state.sequencer_holds(document(pg), 'library')


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_background_work_loads_nothing_from_the_reservation_until_its_job_ends(world) -> None:
    pg, project = world
    await card_claim.may_load(DETECTOR)
    claim_card(pg, project)

    with pytest.raises(CardClaimedError):
        await card_claim.may_load(DETECTOR)

    sql(pg, "UPDATE jobs SET status = 'completed', finished_at = now() WHERE kind = 'probe'")
    await card_claim.may_load(DETECTOR)
