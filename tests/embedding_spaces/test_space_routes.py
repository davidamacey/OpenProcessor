"""The embedding space routes against a real PostgreSQL: register, build, run status, isolation."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from fixtures.job_rows import make_project, seed_default_spaces, sql

from src.config.curation_accessors import base_curation_config
from src.config.project_context import set_bound_project
from src.config.projects import ProjectRecord, resources_for_new
from src.core.db_session import install_database_error_handlers
from src.db.repos import embedding_spaces as repo
from src.routers.curation._project_deps import install_project_exception_handlers
from tests.embedding_spaces._seed import shipped_engines


pytestmark = [
    pytest.mark.db,
    pytest.mark.asyncio,
    pytest.mark.usefixtures('bound_async_engine', 'api_async_engine'),
]

REGISTER = {'model_key': 'mobileclip2_s2', 'model_version': 2, 'target': 'item'}


class FakeCapacity:
    def __init__(self, docs: int = 1000) -> None:
        self.docs = docs

    async def doc_count(self, _target) -> int:
        return self.docs


def record_for(project: uuid.UUID, slug: str) -> ProjectRecord:
    now = dt.datetime.now(dt.UTC).isoformat()
    record = ProjectRecord(
        slug=slug,
        display_name=slug,
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(slug, base_curation_config()),
    )
    return dataclasses.replace(record, id=project)


class FakeCountIndex:
    """Answers the exists count of every space with 42."""

    async def count_with_vector(self, _space) -> int:
        return 42


@pytest.fixture
def capacity() -> FakeCapacity:
    return FakeCapacity()


@pytest.fixture
def app(pg, pg_env, catalog, capacity, producer, wakes, monkeypatch):
    from src.routers import curation as curation_package
    from src.routers.curation._project_deps import bind_path_project
    from src.routers.curation.embedding_spaces import _capacity, _index

    monkeypatch.setattr(repo, 'ready_engine_contracts', lambda _session: shipped_engines())
    records: dict[str, ProjectRecord] = {}
    application = FastAPI()

    async def bind(project: str) -> None:
        set_bound_project(records[project])

    application.dependency_overrides[bind_path_project] = bind
    application.dependency_overrides[_capacity] = lambda: capacity
    application.dependency_overrides[_index] = FakeCountIndex
    application.include_router(
        curation_package.router,
        prefix='/curation/projects/{project}',
        dependencies=[Depends(bind_path_project)],
    )
    install_database_error_handlers(application)
    install_project_exception_handlers(application)
    application.state.records = records
    return application


@pytest_asyncio.fixture
async def client(app):
    from src.db.engine import dispose_engines

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as http:
        yield http
    await dispose_engines()


def project(app, pg, name: str) -> str:
    slug = f'{name}{uuid.uuid4().hex[:6]}'
    app.state.records[slug] = record_for(make_project(pg, slug), slug)
    return slug


def jobs_of(pg, slug: str) -> int:
    return sql(
        pg,
        'SELECT count(*) FROM jobs j JOIN projects p ON p.id = j.project_id '
        "WHERE p.slug = %s AND j.kind = 'embedding_reindex'",
        slug,
    )[0][0]


def space_statuses(pg, slug: str) -> list[str]:
    rows = sql(
        pg,
        'SELECT s.status FROM embedding_spaces s JOIN projects p ON p.id = s.project_id '
        'WHERE p.slug = %s',
        slug,
    )
    return [r[0] for r in rows]


def url(slug: str, tail: str) -> str:
    return f'/curation/projects/{slug}/embedding{tail}'


async def test_register_starts_a_build_with_a_run_and_an_estimate(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    r = await client.post(url(alpha, '/spaces'), json=REGISTER)
    assert r.status_code == 202, r.text
    body = r.json()
    assert body['space_key'] == 'mobileclip2_s2_v2'
    assert body['bytes_estimate'] > 0
    run = await client.get(url(alpha, f'/reindex-runs/{body["run_id"]}'))
    assert run.status_code == 200
    assert run.json()['job_id'] == body['job_id']
    assert run.json()['job_status'] == 'queued'
    listed = (await client.get(url(alpha, '/spaces'))).json()['spaces']
    assert [(s['space_key'], s['status'], s['role']) for s in listed] == [
        ('mobileclip2_s2_v2', 'pending', 'candidate')
    ]


async def test_a_second_register_for_one_space_is_409(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    assert (await client.post(url(alpha, '/spaces'), json=REGISTER)).status_code == 202
    again = await client.post(url(alpha, '/spaces'), json=REGISTER)
    assert again.status_code == 409
    assert again.json()['detail']['error'] == 'embedding_space_exists'


async def test_a_second_build_while_one_is_active_is_job_busy(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    assert (await client.post(url(alpha, '/spaces'), json=REGISTER)).status_code == 202
    again = await client.post(
        url(alpha, '/spaces/mobileclip2_s2_v2/build?target=item'), json={'mode': 'build'}
    )
    assert again.status_code == 409
    assert again.json()['detail']['error'] == 'job_busy'


async def test_a_repeat_with_the_same_idempotency_key_answers_the_first_job(
    app, pg, client
) -> None:
    alpha = project(app, pg, 'alpha')
    headers = {'Idempotency-Key': 'register-key-0001'}
    first = await client.post(url(alpha, '/spaces'), json=REGISTER, headers=headers)
    repeat = await client.post(url(alpha, '/spaces'), json=REGISTER, headers=headers)
    assert (first.status_code, repeat.status_code) == (202, 202)
    assert repeat.json()['job_id'] == first.json()['job_id']
    assert jobs_of(pg, alpha) == 1


async def test_a_subject_count_that_cannot_be_read_refuses_and_leaves_no_space(
    app, pg, client, capacity
) -> None:
    async def unreadable(_target) -> int:
        raise RuntimeError('summary unavailable')

    alpha = project(app, pg, 'alpha')
    capacity.doc_count = unreadable
    r = await client.post(url(alpha, '/spaces'), json=REGISTER)
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'embedding_capacity_unknown'
    assert space_statuses(pg, alpha) == ['retired']
    assert jobs_of(pg, alpha) == 0


async def test_another_projects_spaces_and_runs_are_not_reachable(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    beta = project(app, pg, 'beta')
    started = (await client.post(url(alpha, '/spaces'), json=REGISTER)).json()
    assert (await client.get(url(beta, '/spaces'))).json() == {'spaces': []}
    run = await client.get(url(beta, f'/reindex-runs/{started["run_id"]}'))
    assert run.status_code == 404
    promote = await client.post(url(beta, '/spaces/mobileclip2_s2_v2/promote?target=item'), json={})
    assert promote.status_code == 404
    assert promote.json()['detail']['error'] == 'embedding_space_not_found'


async def test_build_and_retire_of_another_projects_space_are_404(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    beta = project(app, pg, 'beta')
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    build = await client.post(url(beta, '/spaces/mobileclip2_s2_v2/build?target=item'), json={})
    retire = await client.post(url(beta, '/spaces/mobileclip2_s2_v2/retire?target=item'))
    assert (build.status_code, retire.status_code) == (404, 404)
    assert build.json()['detail']['error'] == 'embedding_space_not_found'
    assert retire.json()['detail']['error'] == 'embedding_space_not_found'


def _run_of(pg, slug: str) -> str:
    return str(
        sql(
            pg,
            'SELECT r.id FROM embedding_reindex_runs r JOIN projects p ON p.id = r.project_id '
            'WHERE p.slug = %s',
            slug,
        )[0][0]
    )


def _set_space_status(pg, slug: str, status: str) -> None:
    sql(
        pg,
        'UPDATE embedding_spaces SET status = %s WHERE project_id = (SELECT id FROM projects WHERE slug = %s)',
        status,
        slug,
    )


async def test_cancel_without_abandon_leaves_the_space_building(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    _set_space_status(pg, alpha, 'building')
    r = await client.post(url(alpha, f'/reindex-runs/{_run_of(pg, alpha)}/cancel'))
    assert r.status_code == 200, r.text
    assert (r.json()['job_status'], r.json()['abandoned'], r.json()['clear_job_id']) == (
        'cancelled',
        False,
        None,
    )
    assert space_statuses(pg, alpha) == ['building']


async def test_cancel_with_abandon_fails_the_space_and_queues_a_clear_run(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    _set_space_status(pg, alpha, 'building')
    r = await client.post(url(alpha, f'/reindex-runs/{_run_of(pg, alpha)}/cancel?abandon=true'))
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['job_status'], body['space_status'], body['abandoned']) == (
        'cancelled',
        'failed',
        True,
    )
    assert body['clear_job_id'] is not None
    assert space_statuses(pg, alpha) == ['failed']
    assert jobs_of(pg, alpha) == 2


async def test_abandon_of_a_space_that_is_not_building_is_409_and_cancels_nothing(
    app, pg, client
) -> None:
    alpha = project(app, pg, 'alpha')
    await client.post(url(alpha, '/spaces'), json=REGISTER)  # still pending
    r = await client.post(url(alpha, f'/reindex-runs/{_run_of(pg, alpha)}/cancel?abandon=true'))
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'embedding_space_state'
    assert (await client.get(url(alpha, f'/reindex-runs/{_run_of(pg, alpha)}'))).json()[
        'job_status'
    ] == 'queued'


async def test_cancel_of_another_projects_run_is_404(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    beta = project(app, pg, 'beta')
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    r = await client.post(url(beta, f'/reindex-runs/{_run_of(pg, alpha)}/cancel'))
    assert r.status_code == 404
    assert r.json()['detail']['error'] == 'embedding_run_not_found'


async def test_docs_with_vector_comes_from_the_index_for_spaces_that_have_a_field(
    app, pg, client
) -> None:
    alpha = project(app, pg, 'alpha')
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    pending = (await client.get(url(alpha, '/spaces'))).json()['spaces'][0]
    assert (pending['status'], pending['docs_with_vector']) == ('pending', None)
    assert pending['docs_with_vector_note'] == 'Not built yet'
    _set_space_status(pg, alpha, 'building')
    building = (await client.get(url(alpha, '/spaces'))).json()['spaces'][0]
    assert (building['status'], building['docs_with_vector']) == ('building', 42)
    assert building['docs_with_vector_note'] is None


async def test_the_list_names_the_latest_run_of_a_space_started_elsewhere(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    started = (await client.post(url(alpha, '/spaces'), json=REGISTER)).json()
    listed = (await client.get(url(alpha, '/spaces'))).json()['spaces'][0]
    run = (await client.get(url(alpha, f'/reindex-runs/{started["run_id"]}'))).json()
    assert listed['run_id'] == started['run_id']
    assert (listed['run_mode'], listed['run_status']) == (run['mode'], run['job_status'])


async def test_a_space_that_was_never_built_has_no_run_in_the_list(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    seed_default_spaces(pg, app.state.records[alpha].id)
    spaces = (await client.get(url(alpha, '/spaces'))).json()['spaces']
    assert spaces
    assert {(s['run_id'], s['run_status']) for s in spaces} == {(None, None)}


def _space_id(pg, slug: str, key: str, target: str = 'item') -> str:
    return str(
        sql(
            pg,
            'SELECT s.id FROM embedding_spaces s JOIN projects p ON p.id = s.project_id '
            'WHERE p.slug = %s AND s.space_key = %s AND s.target = %s',
            slug,
            key,
            target,
        )[0][0]
    )


async def test_evaluations_list_the_runs_and_mark_the_one_against_the_primary(
    app, pg, client
) -> None:
    alpha = project(app, pg, 'alpha')
    pid = app.state.records[alpha].id
    seed_default_spaces(pg, pid)
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    path = url(alpha, '/spaces/mobileclip2_s2_v2/evaluations?target=item')
    empty = (await client.get(path)).json()
    assert (empty['evaluations'], empty['evaluated_against_primary']) == ([], False)
    primary = empty['primary_space_key']
    assert primary
    sql(
        pg,
        'INSERT INTO embedding_evaluation_runs (project_id, baseline_space_id, candidate_space_id, '
        "protocol, sample_spec, metrics, verdict, created_by) VALUES (%s, %s, %s, 'label_consistency_v1', "
        '%s::jsonb, %s::jsonb, %s, %s)',
        pid,
        _space_id(pg, alpha, primary),
        _space_id(pg, alpha, 'mobileclip2_s2_v2'),
        '{"seed": 7, "n": 2000}',
        '{"recall_at_10": {"baseline": 0.71, "candidate": 0.78}}',
        'better',
        'api',
    )
    body = (await client.get(path)).json()
    assert body['evaluated_against_primary'] is True
    [only] = body['evaluations']
    assert (only['baseline_space_key'], only['candidate_space_key']) == (
        primary,
        'mobileclip2_s2_v2',
    )
    assert (only['verdict'], only['counts_for_promote']) == ('better', True)
    assert only['metrics']['recall_at_10']['candidate'] == 0.78
    assert only['sample_spec'] == {'seed': 7, 'n': 2000}


async def test_another_projects_space_evaluations_are_404(app, pg, client) -> None:
    alpha = project(app, pg, 'alpha')
    beta = project(app, pg, 'beta')
    await client.post(url(alpha, '/spaces'), json=REGISTER)
    r = await client.get(url(beta, '/spaces/mobileclip2_s2_v2/evaluations?target=item'))
    assert r.status_code == 404
    assert r.json()['detail']['error'] == 'embedding_space_not_found'
