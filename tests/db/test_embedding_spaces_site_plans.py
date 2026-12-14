"""The embedding model, space and evaluation statements of the registry.

Each statement is captured from the function that sends it (``_site_plan.captured`` and ``captured_sync``) and
explained as the application role (``_app_plan.app_explain``) against the library of 100,000 photos beside its
neighbour. The registry tables hold a handful of rows per project; what the plan must not do is read another
project's rows or a table the statement does not name.
"""

from __future__ import annotations

import uuid

import pytest
from _research_seed import make_model_version, make_space
from _site_plan import LIBRARY_SEED, app_engine, captured, captured_sync, check, library

from src.db.repos import embedding_spaces
from src.domain.embedding_spaces import Role, Status, Target, VectorIndexSpec


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


@pytest.fixture(scope='module')
def registry(library):
    conn, project = library
    version = make_model_version(conn, key=f'plan_{uuid.uuid4().hex[:6]}', version=1)
    space = make_space(
        conn, project, version, f'plan_{uuid.uuid4().hex[:6]}', role='candidate', status='building'
    )
    baseline = conn.execute(
        "SELECT id FROM embedding_spaces WHERE project_id = %s AND space_key = 'plan_space'",
        (project,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO embedding_evaluation_runs (project_id, baseline_space_id, candidate_space_id, protocol, '
        "sample_spec, metrics, verdict, created_by) SELECT %s, %s, %s, 'query_set_v1', '{}', '{}', 'tie', 'test'",
        (project, baseline, space),
    )
    model_key = conn.execute(
        'SELECT model_key FROM embedding_model_versions WHERE id = %s', (version,)
    ).fetchone()[0]
    return conn, project, version, space, model_key, baseline


def test_the_model_versions_are_read_by_key_listed_and_moved_by_the_primary_key(
    registry, app_engine
) -> None:
    conn, _project, version, _space, model_key, _b = registry
    for call in (
        lambda s: embedding_spaces.get_model_version(s, model_key, 1),
        lambda s: embedding_spaces.list_model_versions(s),
        lambda s: embedding_spaces.set_model_version_status(s, version, 'deprecated'),
    ):
        st = captured_sync(app_engine, call, None)
        check(conn, st, None, count=1)


def test_the_installed_engines_are_read_once_by_name(registry, app_engine) -> None:
    conn, _project, *_ = registry
    st = captured_sync(app_engine, lambda s: embedding_spaces.ready_engine_contracts(s), None)
    check(conn, st, None, count=1)


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_space_reads_are_by_the_project_and_the_key(registry) -> None:
    conn, project, _version, space, _key, baseline = registry
    for call in (
        lambda s: embedding_spaces.get_space(s, project, Target.ITEM, 'nothing'),
        lambda s: embedding_spaces.count_live_spaces(s, project, Target.ITEM),
        lambda s: embedding_spaces.has_evaluation(s, project, baseline, space),
        lambda s: embedding_spaces.list_evaluations(s, project, space),
    ):
        st = await captured(call, project)
        check(conn, st, project, count=1)


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_space_writes_are_by_the_primary_key(registry) -> None:
    conn, project, _version, space, _key, _b = registry
    for call in (
        lambda s: embedding_spaces.move_status(s, space, expected=Status.BUILDING, to=Status.READY),
        lambda s: embedding_spaces.set_role(s, space, expected_revision=1, role=Role.OPTIONAL),
        lambda s: embedding_spaces.set_vector_index(s, project, space, VectorIndexSpec()),
        lambda s: embedding_spaces.bump_config_epoch(s, project),
    ):
        st = await captured(call, project)
        check(conn, st, project, count=1)


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_new_space_reads_the_lock_key_and_the_legacy_field_then_inserts(registry) -> None:
    conn, project, version, _space, _key, _b = registry
    new = embedding_spaces.NewSpace(
        project,
        f'new_{uuid.uuid4().hex[:6]}',
        version,
        Target.ITEM,
        1024,
        Role.CANDIDATE,
        Status.PENDING,
        VectorIndexSpec(),
        'test',
    )
    st = await captured(lambda s: embedding_spaces.add_space(s, new), project)
    assert len(st) >= 3
    check(conn, st[:2], project)
