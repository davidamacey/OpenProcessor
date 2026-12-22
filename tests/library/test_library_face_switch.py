"""Face recognition per library: the switch, what it turns off, and the purge of what it found.

Offline: the two switches meet in one function; the people routes answer ``faces_off`` while it is off
(and only the routes that need recognition); a full grouping run and the assignment never start for a
library whose switch is off; the purge is refused while on, with a wrong count, and starts one job of
subject ``faces_all`` for this project only. The ``db`` cases (pending the wave run) read the real
settings row and run the erasure of one library beside another.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from _route_helpers import api_routes
from _switch_sets import faces_switch
from fixtures import counters

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_people_reads as reads
from src.domain import people_words as words
from src.main import app
from src.schemas.curation.library_people import ForgetRequest
from src.services.library import settings
from src.services.library.people import chain, face_purge, face_switch
from src.services.periodic import library_person_assign as assign_tick
from src.services.system_capabilities import PlateTextStatus
from tests._fake_args import fake_job_context, fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.db.repos.settings import SettingsRow
    from src.services.curation.dataset_import.job import IngestRuntime
    from src.services.periodic.runner import TickProject

PROJECT = uuid.UUID(int=11)
BASE = '/curation/projects/{project}/library/people'
OFF = settings.LibraryValues(faces_enabled=False)
ON = settings.LibraryValues()


@asynccontextmanager
async def _no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _session_factory() -> Any:
    return lambda: _Session()


def _values(monkeypatch: pytest.MonkeyPatch, module: Any, values: settings.LibraryValues) -> None:
    async def read(_session: Any, _project: Any) -> settings.LibraryValues:
        return values

    monkeypatch.setattr(module, 'project_tx', _no_tx)
    monkeypatch.setattr(module, 'async_session_factory', _session_factory)
    monkeypatch.setattr(settings, 'read_values', read)


# --- the two switches meet in one function ------------------------------------------------------


@pytest.mark.parametrize(
    ('deployment', 'library', 'expected'),
    [('true', True, True), ('true', False, False), ('false', True, False), ('false', False, False)],
)
def test_the_deployment_switch_off_wins_over_a_library_that_is_on(
    monkeypatch: pytest.MonkeyPatch, deployment: str, library: bool, expected: bool
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', deployment)
    assert face_switch.faces_on(settings.LibraryValues(faces_enabled=library)) is expected


def test_the_sentence_says_which_switch_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    assert face_switch.off_sentence(ON) is None
    assert face_switch.off_sentence(OFF) == words.FACES_OFF_LIBRARY
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert face_switch.off_sentence(ON) == words.FACES_OFF_DEPLOYMENT


@pytest.mark.asyncio
async def test_the_guard_answers_409_faces_off_with_the_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    _values(monkeypatch, face_switch, OFF)
    with pytest.raises(RequestRejectedError) as raised:
        await face_switch.require_faces_on(fake_session(object()), PROJECT)
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'faces_off'
    assert raised.value.detail['message'] == words.FACES_OFF_LIBRARY
    _values(monkeypatch, face_switch, ON)
    await face_switch.require_faces_on(fake_session(object()), PROJECT)


def _guarded(path: str, method: str) -> bool:
    (route,) = [
        r
        for r in api_routes(app)
        if r.path == path and method in (r.original_route.methods or set())
    ]
    return any(d.call.__name__ == '_require_faces_on' for d in route.dependant.dependencies)


@pytest.mark.parametrize(
    ('path', 'method', 'guarded'),
    [
        (BASE, 'GET', True),
        (f'{BASE}/review_counts', 'GET', True),
        (f'{BASE}/{{person_id}}', 'GET', True),
        (f'{BASE}/{{person_id}}', 'PATCH', True),
        (f'{BASE}/merge', 'POST', True),
        (f'{BASE}/{{person_id}}/faces/confirm', 'POST', True),
        (f'{BASE}/grouping/runs', 'POST', True),
        (f'{BASE}/grouping/status', 'GET', False),
        (f'{BASE}/{{person_id}}/forget', 'POST', False),
        (f'{BASE}/purge', 'POST', False),
    ],
)
def test_the_routes_that_need_recognition_answer_faces_off_and_the_rest_do_not(
    path: str, method: str, guarded: bool
) -> None:
    assert _guarded(path, method) is guarded


# --- nothing starts for a library whose switch is off ---------------------------------------------


def test_a_full_run_never_starts_while_the_switch_is_off() -> None:
    off = chain.GroupingState(faces=True, last_full_run_mark=None, unheld_since=0, faces_on=False)
    assert chain.reason(off) is None
    grown = chain.GroupingState(True, 5, chain.REGROUP_UNHELD_FACES, faces_on=False)
    assert chain.reason(grown) is None
    assert chain.reason(chain.GroupingState(True, None, 0)) == 'first'


@pytest.mark.asyncio
async def test_the_state_of_a_library_that_is_off_reads_no_faces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    _values(monkeypatch, chain, OFF)

    async def never(*_a: Any, **_k: Any) -> None:
        raise AssertionError('the faces of a library that is off are not read')

    monkeypatch.setattr(chain.person_faces, 'last_full_run', never)
    state = await chain.read_state(PROJECT, count_growth=True)
    assert state.faces_on is False
    assert chain.reason(state) is None


@pytest.mark.asyncio
async def test_no_photo_waits_for_faces_in_a_library_that_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    _values(monkeypatch, assign_tick, OFF)

    async def pending(*_a: Any, **_k: Any) -> list[int]:
        return [1]

    monkeypatch.setattr(assign_tick.person_faces, 'pending_photos', pending)
    project = SimpleNamespace(id=PROJECT)
    assert await assign_tick.has_pending(cast('TickProject', project)) is False
    _values(monkeypatch, assign_tick, ON)
    assert await assign_tick.has_pending(cast('TickProject', project)) is True


# --- the purge ------------------------------------------------------------------------------------


@pytest.fixture
def jobs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    started: list[tuple[Any, ...]] = []

    async def start(_session: Any, kind: str, project: Any, **kwargs: Any) -> Any:
        started.append((kind, project, kwargs))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=77)))

    async def held(_session: Any, _project: Any) -> reads.FacesHeld:
        return reads.FacesHeld(faces=40, photos=31)

    monkeypatch.setattr(face_purge, 'start_job', start)
    monkeypatch.setattr(reads, 'faces_held', held)
    return started


async def _purge(
    values: settings.LibraryValues, monkeypatch: pytest.MonkeyPatch, **body: Any
) -> Any:
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    _values(monkeypatch, face_purge, values)
    return await face_purge.purge_faces(PROJECT, ForgetRequest(**body))


@pytest.mark.asyncio
async def test_a_purge_is_refused_while_face_recognition_is_on(
    monkeypatch: pytest.MonkeyPatch, jobs: list[tuple[Any, ...]]
) -> None:
    for body in ({'dry_run': True}, {'confirm_count': 40}):
        with pytest.raises(RequestRejectedError) as raised:
            await _purge(ON, monkeypatch, **body)
        assert (raised.value.status_code, raised.value.detail['error']) == (409, 'faces_on')
        assert raised.value.detail['message'] == words.PURGE_WHILE_ON
    assert jobs == []


@pytest.mark.asyncio
async def test_a_dry_run_serves_the_count_and_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, jobs: list[tuple[Any, ...]]
) -> None:
    got = await _purge(OFF, monkeypatch, dry_run=True)
    assert (got.dry_run, got.n_faces, got.n_photos, got.job_id) == (True, 40, 31, None)
    assert jobs == []


@pytest.mark.asyncio
async def test_a_purge_with_the_wrong_count_is_409_and_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, jobs: list[tuple[Any, ...]]
) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        await _purge(OFF, monkeypatch, confirm_count=39)
    assert (raised.value.status_code, raised.value.detail['error']) == (409, 'confirm_mismatch')
    assert raised.value.detail['message'] == words.purge_count_changed(40, 39)
    assert jobs == []


@pytest.mark.asyncio
async def test_a_confirmed_purge_starts_one_faces_all_job_for_this_project(
    monkeypatch: pytest.MonkeyPatch, jobs: list[tuple[Any, ...]]
) -> None:
    got = await _purge(OFF, monkeypatch, confirm_count=40)
    assert got.job_id == str(uuid.UUID(int=77))
    assert jobs == [
        (
            'library_erasure',
            PROJECT,
            {'params': {'subject': 'faces_all', 'while_faces_off': True}, 'requested_by': 'api'},
        )
    ]


# --- one library beside another (pending the wave run) -----------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'erasure'))


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_purge_removes_the_faces_of_this_library_only(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import create_autospec

    from test_erasure_person import TIMEOUT_S, _job, _rows, _world

    from src.clients.photo_path import PhotoPathClient
    from src.services.erasure import files, purges

    # the purge removes the face crops through the front, as test_erasure_person's ``front`` fixture fakes it
    front = create_autospec(PhotoPathClient, instance=True)
    front.forget_derived.return_value = 1
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: front)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    mine = _world(pg, 'switch-mine')
    other = _world(pg, 'switch-other')

    def count(project: uuid.UUID) -> tuple[int, int]:
        ((faces, people),) = _rows(
            pg,
            'SELECT (SELECT count(*) FROM faces WHERE project_id = %s), '
            "(SELECT count(*) FROM entity_state WHERE project_id = %s AND kind = 'person')",
            project,
            project,
        )
        return faces, people

    def run(call: Any) -> Any:
        async def bounded() -> Any:
            async with asyncio.timeout(TIMEOUT_S):
                return await call

        return asyncio.run(bounded())

    started: list[Any] = []

    async def start(_session: Any, _kind: str, project: Any, **_kw: Any) -> Any:
        started.append(project)
        return SimpleNamespace(job=SimpleNamespace(id=_job(pg, project)))

    monkeypatch.setattr(face_purge, 'start_job', start)
    with pytest.raises(RequestRejectedError) as on:
        run(face_purge.purge_faces(mine.project, ForgetRequest(dry_run=True)))
    assert on.value.detail['error'] == 'faces_on'

    switched = _rows(
        pg,
        'INSERT INTO project_settings (project_id, updated_by, library) VALUES (%s, %s, %s::jsonb) '
        'ON CONFLICT (project_id) DO UPDATE SET library = EXCLUDED.library RETURNING project_id',
        mine.project,
        'test',
        '{"faces_enabled": false}',
    )
    assert switched == [(mine.project,)]
    counters.settings_written(pg, mine.project)
    before, others = count(mine.project), count(other.project)
    dry = run(face_purge.purge_faces(mine.project, ForgetRequest(dry_run=True)))
    assert dry.n_faces == before[0] > 0
    done = run(face_purge.purge_faces(mine.project, ForgetRequest(confirm_count=dry.n_faces)))
    assert started == [mine.project]
    run(purges.erase_all_faces(uuid.UUID(done.job_id), mine.project))
    assert count(mine.project) == (0, 0)
    assert count(other.project) == others


# --- the ingest of a library whose switch is off ---------------------------------------------------


def _off_service(tmp_path: Any) -> Any:
    import dataclasses

    from curation.engine_fakes import engine_service

    svc, *_ = engine_service(tmp_path, kind='library')
    svc.recipe = dataclasses.replace(svc.recipe, library_values=OFF)
    return svc


def test_the_plan_of_a_library_that_is_off_has_no_face_branch_while_another_library_keeps_it(
    tmp_path: Any,
) -> None:
    from curation.engine_fakes import engine_service

    from src.services.curation import ingest_gpu_decode

    other, *_ = engine_service(tmp_path, kind='library')
    plan = ingest_gpu_decode.ingest_engine_plan(_off_service(tmp_path), library=True)
    assert plan.branches == ('detect', 'embed_frame', 'embed_crops', 'ocr', 'signals')
    assert plan.faces is None
    assert 'faces' in ingest_gpu_decode.ingest_engine_plan(other, library=True).branches


@pytest.mark.asyncio
async def test_a_library_that_is_off_loads_no_face_model(tmp_path: Any, bound_library: Any) -> None:
    from curation.engine_fakes import engine_service

    from src.config.faces import FRAME_ENGINE_FACE_MODELS
    from src.services.curation import ingest_gpu_decode

    ingest_gpu_decode._READY.clear()
    svc, model_server, _engine, _sizes = engine_service(tmp_path)
    svc.recipe = _off_service(tmp_path).recipe
    assert await ingest_gpu_decode.engine_ready(svc) is True
    assert not FRAME_ENGINE_FACE_MODELS & set(model_server.loaded)
    ingest_gpu_decode._READY.clear()


@pytest.mark.asyncio
async def test_a_photo_of_a_library_that_is_off_is_stored_with_faces_skipped(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, library_record: Any
) -> None:
    import dataclasses

    from test_library_ingest import _run, _stage

    from src.config.project_context import bind_project
    from src.services.curation.ingest_gpu_decode import EngineStaged

    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    svc, calls = _stage(tmp_path, monkeypatch)
    svc.recipe = _off_service(tmp_path).recipe
    with bind_project(dataclasses.replace(library_record, lock_key=7)):
        staged = await _run(svc)
    assert isinstance(staged, EngineStaged)
    lib = staged.frame.library
    assert lib is not None
    assert (lib.faces_status, lib.faces) == ('skipped', None)
    assert lib.text is not None
    assert not calls.plans[0].runs('faces')


def test_a_library_recipe_runs_no_faces_for_a_library_that_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curation.ingest_fakes import bound_recipe

    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    on = bound_recipe(kind='library')
    assert on.runs('faces')
    assert on.runs_faces()
    off = dataclasses.replace(on, library_values=OFF)
    assert off.runs('faces')  # the choice is unchanged: the library switch is the second key
    assert not off.runs_faces()
    assert off.library_values == OFF


class _NoSession:
    """A session context that opens nothing: the stand-in of ``processing_store.read`` ignores it."""

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _stored_with(values: settings.LibraryValues, kind: Any) -> Any:
    """What ``processing_store.read`` answers for a project that never stored a choice."""
    from src.domain.processing_choice import stored_choice
    from src.services.curation.processing_store import StoredProcessing

    faces = None if kind == 'workspace' else values.faces_enabled
    row = SimpleNamespace(library={'faces_enabled': values.faces_enabled}, processing=None)
    return StoredProcessing(
        stored_choice(kind, None, allowed=faces_switch(True), on=faces_switch(faces)),
        1,
        cast('SettingsRow | None', row),
    )


@pytest.mark.asyncio
async def test_the_ingest_service_of_a_library_carries_that_librarys_settings(
    monkeypatch: pytest.MonkeyPatch, library_record: Any
) -> None:
    import src.main as main_module
    from src.app import resources
    from src.config.project_context import bind_project
    from src.services.curation import ingest_library_settings, ingest_service_factory as factory

    profile = SimpleNamespace(detector_model='det')
    seen: list[uuid.UUID] = []

    async def profiles() -> Any:
        return SimpleNamespace(detectors=[profile])

    async def policy() -> Any:
        from src.services.curation.ingest_policy import IngestPolicy

        return IngestPolicy()

    async def read(_session: Any, project: uuid.UUID, kind: Any) -> Any:
        seen.append(project)
        return _stored_with(OFF, kind)

    class Registry:
        async def snapshot(self) -> Any:
            return SimpleNamespace(classes=[])

    monkeypatch.setattr(resources, 'get_async_model_pool', object)
    monkeypatch.setattr(resources, 'get_frame_engine_pool', lambda: None)
    monkeypatch.setattr(main_module.app.state, 'pe_encoder', object(), raising=False)
    monkeypatch.setattr(factory, 'refreshed_ingest_profiles', profiles)
    monkeypatch.setattr(factory, 'get_ingest_policy', policy)
    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', read)
    monkeypatch.setattr(ingest_library_settings, 'async_session_factory', lambda: _NoSession)
    monkeypatch.setattr(factory, 'CurationIngestService', lambda **kw: SimpleNamespace(**kw))
    import dataclasses

    with bind_project(dataclasses.replace(library_record, id=PROJECT)):
        service = await factory.get_ingest_service(Registry())
    assert service.recipe.library_values == OFF
    assert seen == [PROJECT]


# --- every ingest path of a library reads the library's switch -----------------------------------------


class _Closable:
    async def close(self) -> None:
        return None


def _patch_worker_ingest(monkeypatch: pytest.MonkeyPatch, values: Any) -> list[uuid.UUID]:
    """The heavy parts of ``WorkerIngest.service`` (pools, profiles, registry) stand-ins; the service
    class records what it was built with. Returns the projects whose settings were read."""
    from src.clients import frame_engine, pe_encoder
    from src.services import serving_router
    from src.services.classes import registry
    from src.services.curation import (
        ingest as ingest_module,
        ingest_detector,
        ingest_library_settings,
        ingest_policy_store,
    )

    seen: list[uuid.UUID] = []

    async def open_pool(**_kw: Any) -> _Closable:
        return _Closable()

    async def sync_router(_pool: Any) -> None:
        return None

    async def profiles() -> Any:
        return SimpleNamespace(detectors=[SimpleNamespace(detector_model='det')])

    async def policy() -> Any:
        from src.services.curation.ingest_policy import IngestPolicy

        return IngestPolicy()

    async def read(_session: Any, project: uuid.UUID, kind: Any) -> Any:
        seen.append(project)
        return _stored_with(values, kind)

    class Registry:
        async def snapshot(self) -> Any:
            return SimpleNamespace(classes=[])

    monkeypatch.setattr(serving_router, 'open_routed_pool', open_pool)
    monkeypatch.setattr(serving_router, 'sync_router', sync_router)
    monkeypatch.setattr(frame_engine, 'open_pool', open_pool)
    monkeypatch.setattr(pe_encoder, 'PEEncoder', lambda **_kw: object())
    monkeypatch.setattr(registry, 'get_class_registry', Registry)
    monkeypatch.setattr(ingest_detector, 'refreshed_ingest_profiles', profiles)
    monkeypatch.setattr(ingest_policy_store, 'get_ingest_policy', policy)
    monkeypatch.setattr(ingest_module, 'CurationIngestService', lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', read)
    monkeypatch.setattr(ingest_library_settings, 'async_session_factory', lambda: _NoSession)
    return seen


@pytest.mark.asyncio
async def test_the_worker_ingest_of_a_library_reads_that_librarys_switch(
    monkeypatch: pytest.MonkeyPatch, library_record: Any
) -> None:
    import dataclasses

    from src.config.project_context import bind_project
    from src.tasks.jobs_a_support import WorkerIngest

    seen = _patch_worker_ingest(monkeypatch, OFF)
    worker = WorkerIngest()
    try:
        with bind_project(dataclasses.replace(library_record, id=PROJECT)):
            service = await worker.service()
    finally:
        await worker.aclose()
    assert service.recipe.library_values == OFF
    assert seen == [PROJECT]


@pytest.mark.asyncio
async def test_the_worker_ingest_of_a_workspace_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, workspace_record: Any
) -> None:
    from src.config.project_context import bind_project
    from src.tasks.jobs_a_support import WorkerIngest

    seen = _patch_worker_ingest(monkeypatch, OFF)
    worker = WorkerIngest()
    try:
        with bind_project(dataclasses.replace(workspace_record, id=PROJECT)):
            service = await worker.service()
    finally:
        await worker.aclose()
    assert service.recipe.route == 'curation_ingest'
    assert (
        service.recipe.library_values == settings.LibraryValues()
    )  # a workspace has no library settings
    assert seen == [PROJECT]  # only its processing choice is read


@pytest.mark.asyncio
async def test_the_dataset_import_of_a_library_reads_that_librarys_switch(
    monkeypatch: pytest.MonkeyPatch, library_record: Any
) -> None:
    import dataclasses

    from src.config.project_context import bind_project
    from src.services.curation.dataset_import import job as import_job

    seen = _patch_worker_ingest(monkeypatch, OFF)
    monkeypatch.setattr(import_job, 'get_class_registry', lambda: _snapshot_registry())
    runtime = SimpleNamespace(pool=object(), engine=object(), pe_encoder=object())
    with bind_project(dataclasses.replace(library_record, id=PROJECT)):
        service = await import_job._import_service(
            cast('IngestRuntime', runtime), need_detector=True
        )
    assert service.recipe.library_values == OFF
    assert seen == [PROJECT]


def _snapshot_registry() -> Any:
    class Registry:
        async def snapshot(self) -> Any:
            return SimpleNamespace(classes=[])

    return Registry()


@pytest.mark.asyncio
async def test_the_dataset_import_of_a_workspace_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, workspace_record: Any
) -> None:
    from src.config.project_context import bind_project
    from src.services.curation.dataset_import import job as import_job

    seen = _patch_worker_ingest(monkeypatch, OFF)
    monkeypatch.setattr(import_job, 'get_class_registry', lambda: _snapshot_registry())
    runtime = SimpleNamespace(pool=object(), engine=object(), pe_encoder=object())
    with bind_project(dataclasses.replace(workspace_record, id=PROJECT)):
        service = await import_job._import_service(
            cast('IngestRuntime', runtime), need_detector=True
        )
    assert service.recipe.route == 'curation_ingest'
    assert service.recipe.library_values == settings.LibraryValues()
    assert seen == [PROJECT]  # only its processing choice is read


# --- the people stage and the assignment job obey the switch ---------------------------------------------


def _stage_session() -> Any:
    async def run_sync(_fn: Any) -> bool:
        return False  # the stage's queue is not held

    return SimpleNamespace(run_sync=run_sync)


@pytest.mark.asyncio
async def test_run_for_missing_on_the_people_stage_is_refused_while_faces_are_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library import stage_runs

    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    _values(monkeypatch, face_switch, OFF)
    monkeypatch.setattr(stage_runs, 'project_tx', _no_tx)
    started: list[str] = []

    async def start(_session: Any, kind: str, *_a: Any, **_k: Any) -> Any:
        started.append(kind)
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=5)))

    monkeypatch.setattr(stage_runs, 'start_job', start)
    with pytest.raises(RequestRejectedError) as refused:
        await stage_runs.run_stage(_stage_session(), PROJECT, 'people')
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'faces_off'
    assert refused.value.detail['message'] == words.FACES_OFF_LIBRARY
    assert started == []  # nothing was started
    # another stage does not read the face switch
    await stage_runs.run_stage(_stage_session(), PROJECT, 'places')
    assert started == ['library_places']


@pytest.mark.asyncio
async def test_the_assign_job_of_a_library_that_is_off_places_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.face_identity import assignment

    monkeypatch.setenv('OP_FACES_ENABLED', 'true')

    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    async def read(_project: Any) -> settings.LibraryValues:
        return OFF

    async def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('the pending photos of a library that is off are not read')

    monkeypatch.setattr(assignment, 'bound_job_project', bound)
    monkeypatch.setattr(face_switch, 'library_values', read)
    monkeypatch.setattr(assignment.repo, 'pending_photos', never)
    ctx = SimpleNamespace(cancelled=lambda: False, session=never)
    totals = await assignment.run_assign_job(fake_job_context(ctx))
    assert totals == {'photos': 0, 'faces': 0, 'accepted': 0, 'questioned': 0, 'skipped': 0}


# --- a purge never races a switch turned back on ---------------------------------------------------------


def _purge_fakes(monkeypatch: pytest.MonkeyPatch, *, chunks: int) -> list[str]:
    """``erase_all_faces`` with its database steps replaced: ``chunks`` face chunks, then one person
    chunk, then the audit row; the list records the order they ran in."""
    from src.services.erasure import files, purges, runner

    ran: list[str] = []
    left = {'face': chunks, 'person': 1}

    async def project_of(_project: Any) -> Any:
        return SimpleNamespace(id=PROJECT)

    async def open_row(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(state='running')

    async def chunk(kind: str, _project: Any, row: Any) -> tuple[Any, bool]:
        ran.append(kind)
        left[kind] -= 1
        return row, left[kind] > 0

    async def face(project: Any, row: Any) -> tuple[Any, bool]:
        return await chunk('face', project, row)

    async def person(project: Any, row: Any) -> tuple[Any, bool]:
        return await chunk('person', project, row)

    async def remove(_project: Any, row: Any) -> Any:
        return row

    async def hints(_project: Any, row: Any) -> tuple[Any, bool]:
        return row, False  # the phone hints the purge removes last: none left

    async def finish(*_a: Any) -> None:
        ran.append('finish')

    async def totals(*_a: Any) -> dict[str, Any]:
        return {'faces': 1}

    monkeypatch.setattr(runner, 'project_of', project_of)
    monkeypatch.setattr(runner, 'open_row', open_row)
    monkeypatch.setattr(runner, 'finish', finish)
    monkeypatch.setattr(files, 'remove_pending', remove)
    monkeypatch.setattr(purges, '_face_chunk', face)
    monkeypatch.setattr(purges, '_person_chunk', person)
    monkeypatch.setattr(purges, '_face_hint_chunk', hints)
    monkeypatch.setattr(purges, '_totals', totals)
    return ran


@pytest.mark.asyncio
async def test_a_purge_with_a_guard_stops_at_its_start_when_faces_are_on_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.erasure import purges

    ran = _purge_fakes(monkeypatch, chunks=3)

    async def back_on(_project: Any) -> bool:
        return True

    result = await purges.erase_all_faces(uuid.UUID(int=1), PROJECT, stop_if=back_on)
    assert ran == []  # not one face was removed, and no audit row says the purge is done
    assert result['stopped'] == 'faces_on'


@pytest.mark.asyncio
async def test_a_purge_with_a_guard_stops_between_its_slices_when_faces_come_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.erasure import purges

    ran = _purge_fakes(monkeypatch, chunks=3)
    asked: list[int] = []

    async def back_on_after_one(_project: Any) -> bool:
        asked.append(1)
        return len(ran) >= 1

    result = await purges.erase_all_faces(uuid.UUID(int=1), PROJECT, stop_if=back_on_after_one)
    assert ran == ['face']  # the slice in hand finished, the next did not start
    assert result['stopped'] == 'faces_on'
    assert 'finish' not in ran


@pytest.mark.asyncio
async def test_a_purge_without_a_guard_runs_every_slice_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.erasure import purges

    ran = _purge_fakes(monkeypatch, chunks=3)
    result = await purges.erase_all_faces(uuid.UUID(int=1), PROJECT)
    assert ran == ['face', 'face', 'face', 'person', 'finish']
    assert 'stopped' not in result


@pytest.mark.asyncio
async def test_the_library_purge_job_carries_the_guard_and_the_deployment_purge_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.erasure import purges, runner

    seen: list[Any] = []

    async def erase(
        _job: Any, _project: Any, *, stop_if: Any = None, progress: Any = None
    ) -> dict[str, Any]:
        seen.append(stop_if)
        return {}

    monkeypatch.setattr(purges, 'erase_all_faces', erase)
    for params in (
        {'subject': 'faces_all', 'while_faces_off': True},
        {'subject': 'faces_all'},
    ):
        ctx = SimpleNamespace(
            project_id=PROJECT, job_id=uuid.UUID(int=2), params=params, progress=AsyncMock()
        )
        await runner.run(fake_job_context(ctx))
    assert seen == [purges.library_faces_on, None]


@pytest.mark.asyncio
async def test_the_guard_reads_the_librarys_switch_and_the_deployments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.erasure import purges

    async def read(_project: Any) -> settings.LibraryValues:
        return ON

    monkeypatch.setattr(face_switch, 'library_values', read)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    assert await purges.library_faces_on(PROJECT) is True
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert await purges.library_faces_on(PROJECT) is False


class _ReachedError(Exception):
    """The settings write began: nothing refused it."""


def _settings_write(monkeypatch: pytest.MonkeyPatch, *, purging: bool) -> None:
    async def get(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(library={'faces_enabled': False})

    async def running(_session: Any, _project: Any) -> bool:
        return purging

    async def put(*_a: Any, **_k: Any) -> Any:
        raise _ReachedError

    async def plates() -> PlateTextStatus:
        return PlateTextStatus(True, None, '', 'pair')

    monkeypatch.setattr(settings, 'plate_text_status', plates)
    monkeypatch.setattr(settings, 'project_tx', _no_tx)
    monkeypatch.setattr(settings.repo, 'get_settings', get)
    monkeypatch.setattr(settings.erasure_purges, 'faces_purge_running', running)
    monkeypatch.setattr(settings.repo, 'put_settings', put)


@pytest.mark.asyncio
async def test_faces_cannot_be_turned_on_while_a_purge_of_this_library_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.schemas.curation.library_create import LibrarySettingsPatch

    _settings_write(monkeypatch, purging=True)
    patch = LibrarySettingsPatch.model_validate({'expected_revision': 1, 'faces_enabled': True})
    with pytest.raises(RequestRejectedError) as refused:
        await settings.patch_settings(fake_session(), PROJECT, patch)
    assert refused.value.status_code == 409
    assert refused.value.detail['message'] == words.PURGE_RUNNING
    other = LibrarySettingsPatch.model_validate({'expected_revision': 1, 'quarantine_days': 9})
    with pytest.raises(_ReachedError):  # a patch that leaves the switch alone is not held up
        await settings.patch_settings(fake_session(), PROJECT, other)


@pytest.mark.asyncio
async def test_faces_can_be_turned_on_when_no_purge_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.schemas.curation.library_create import LibrarySettingsPatch

    _settings_write(monkeypatch, purging=False)
    patch = LibrarySettingsPatch.model_validate({'expected_revision': 1, 'faces_enabled': True})
    with pytest.raises(_ReachedError):
        await settings.patch_settings(fake_session(), PROJECT, patch)
