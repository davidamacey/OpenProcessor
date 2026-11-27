"""Registering, building, flipping and retiring spaces against a real PostgreSQL."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest
from fixtures.job_rows import deployment_session
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.db.repos import embedding_spaces as repo
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces import spaces
from src.services.embedding_spaces.flip import promote
from src.services.training.builtin_engines import seed_builtin_engines
from tests.embedding_spaces._seed import make_project, shipped_engines


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

ENGINES = shipped_engines()
# MobileCLIP version 1 is retired (its image model took float input); the shipped one is version 2.
CATALOG_VERSION = {'mobileclip2_s2': 2, 'pe_core_l14_336': 1}


async def _noop_mapping(_space: object) -> None:
    return None


async def _register(session, project, key='mobileclip2_s2', target=Target.ITEM, **kw):
    return await spaces.register_space(
        session,
        project,
        model_key=key,
        version=CATALOG_VERSION[key],
        target=target,
        created_by='test',
        ready_engines=ENGINES,
        **kw,
    )


async def _ready(session, project, key='mobileclip2_s2', target=Target.ITEM):
    row = await _register(session, project, key, target)
    await spaces.begin_build(
        session, project, target=target, key=row.space_key, prepare=_noop_mapping
    )
    return await spaces.mark_ready(session, project, target=target, key=row.space_key)


async def _default_primary(session, project, target=Target.ITEM):
    """The project create's default spaces: ``pe_core_l14_336`` v1, primary and ready."""
    async with project_tx(session, project):
        version = await session.run_sync(lambda s: repo.get_model_version(s, 'pe_core_l14_336', 1))
        rows = spaces.default_space_rows(project, frame=version, crop=version, created_by='test')
        await repo.add_spaces(session, rows)


async def test_the_default_spaces_name_distinct_vector_fields(pg_env, catalog) -> None:
    """The first primary item and box spaces keep the 0.6.0 names the cluster tables carry; a
    frame space is named by its table (it once shared the item name, told apart by a search index)."""
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        async with project_tx(session, project):
            rows = {r.target: r for r in await repo.list_spaces(session, project)}
    assert rows[Target.ITEM].vector_field == 'pe_embedding'
    assert rows[Target.BOX].vector_field == 'region_box_embeddings.embedding'
    assert rows[Target.FRAME].vector_field == rows[Target.FRAME].vector_table


async def test_register_and_read_back(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        row = await _register(session, project)
        assert (row.space_key, row.status, row.role) == (
            'mobileclip2_s2_v2',
            Status.PENDING,
            Role.CANDIDATE,
        )
        assert re.fullmatch(r'vec\.v\d+_i_mobileclip2_s2_v2', row.vector_table)
        assert row.vector_index == VectorIndexSpec()
        listed = await spaces.list_project_spaces(session, project)
    assert [r.space_key for r in listed] == ['mobileclip2_s2_v2']


async def _add_second_primary(session, project) -> None:
    async with project_tx(session, project):
        version = await session.run_sync(lambda s: repo.get_model_version(s, 'mobileclip2_s2', 2))
        row = replace(
            spaces.default_space_rows(project, frame=version, crop=version, created_by='test')[0],
            space_key='alt_v1',
        )
        await repo.add_space(session, row)


async def test_a_second_primary_for_one_target_is_a_unique_violation(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        with pytest.raises(IntegrityError, match='uq_embedding_spaces_one_primary'):
            await _add_second_primary(session, project)


async def test_promote_of_a_building_space_answers_409(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        row = await _register(session, project)
        await spaces.begin_build(
            session, project, target=Target.ITEM, key=row.space_key, prepare=_noop_mapping
        )
        with pytest.raises(EmbeddingSpaceError) as err:
            await promote(session, project, target=Target.ITEM, key=row.space_key)
    assert (err.value.code, err.value.status) == ('embedding_space_not_ready', 409)


async def test_promote_needs_an_evaluation_unless_forced_and_bumps_the_epoch(
    pg_env, catalog
) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        row = await _ready(session, project)
        async with project_tx(session, project):
            before = await session.scalar(
                text('SELECT config_epoch FROM projects WHERE id = :p'), {'p': project}
            )
        with pytest.raises(EmbeddingSpaceError) as err:
            await promote(session, project, target=Target.ITEM, key=row.space_key)
        assert err.value.code == 'embedding_evaluation_missing'
        result = await promote(session, project, target=Target.ITEM, key=row.space_key, force=True)
        assert result.primary.role is Role.PRIMARY
        assert result.previous is not None
        assert (result.previous.space_key, result.previous.role) == (
            'pe_core_l14_336_v1',
            Role.OPTIONAL,
        )
        assert result.config_epoch == before + 1
        async with project_tx(session, project):
            primary = await repo.get_primary_space(session, project, Target.ITEM)
        assert primary is not None
        assert primary.space_key == 'mobileclip2_s2_v2'


async def test_an_evaluation_run_lets_the_flip_through_without_force(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        row = await _ready(session, project)
        async with project_tx(session, project):
            old = await repo.get_primary_space(session, project, Target.ITEM)
            assert old is not None
            await session.execute(
                text(
                    'INSERT INTO embedding_evaluation_runs (project_id, baseline_space_id, '
                    'candidate_space_id, protocol, sample_spec, metrics, verdict, created_by) '
                    "VALUES (:p, :b, :c, 'query_set_v1', '{}', '{}', 'better', 'test')"
                ),
                {'p': project, 'b': old.id, 'c': row.id},
            )
        result = await promote(session, project, target=Target.ITEM, key=row.space_key)
    assert result.primary.space_key == row.space_key


async def test_at_most_three_live_spaces_per_target(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _register(session, project, 'mobileclip2_s2')
        await _register(session, project, 'pe_core_l14_336')
        # the catalog has two models, so the third live item space is written directly
        async with project_tx(session, project):
            version = await session.run_sync(
                lambda s: repo.get_model_version(s, 'mobileclip2_s2', 2)
            )
            assert version is not None
            await repo.add_space(
                session,
                repo.NewSpace(
                    project_id=project,
                    space_key='extra_v1',
                    model_version_id=version.id,
                    target=Target.ITEM,
                    dim=512,
                    role=Role.OPTIONAL,
                    status=Status.PENDING,
                    vector_index=VectorIndexSpec(),
                    created_by='test',
                ),
            )
        with pytest.raises(EmbeddingSpaceError) as err:
            await _register(session, project, 'mobileclip2_s2', dim=None, role=Role.OPTIONAL)
    assert err.value.code == 'embedding_space_limit'


async def test_a_model_without_a_ready_engine_cannot_back_a_space(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        with pytest.raises(EmbeddingSpaceError) as err:
            await spaces.register_space(
                session,
                project,
                model_key='mobileclip2_s2',
                version=2,
                target=Target.ITEM,
                created_by='test',
                ready_engines={},
            )
    assert err.value.code == 'embedding_model_unavailable'


async def test_register_sees_the_seeded_engines_from_inside_a_project(pg, pg_env, catalog) -> None:
    """The engine inventory is deployment-wide: the builtin rows have no project, so a read inside
    the project's own transaction finds none and called every installed engine "not installed"."""
    with deployment_session(pg.engine('app')) as session:
        seed_builtin_engines(session)
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        row = await spaces.register_space(
            session,
            project,
            model_key='mobileclip2_s2',
            version=2,
            target=Target.ITEM,
            created_by='test',
        )
    assert row.space_key == 'mobileclip2_s2_v2'


async def test_the_primary_cannot_be_retired_and_an_optional_one_can(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _default_primary(session, project)
        with pytest.raises(EmbeddingSpaceError) as err:
            await spaces.retire_space(
                session, project, target=Target.ITEM, key='pe_core_l14_336_v1'
            )
        assert err.value.code == 'embedding_space_primary'
        row = await _ready(session, project)
        moved = await spaces.retire_space(session, project, target=Target.ITEM, key=row.space_key)
        assert moved.status is Status.RETIRING
        done = await spaces.finish_retire(session, project, target=Target.ITEM, key=row.space_key)
        assert done.status is Status.RETIRED
        assert done.retired_at is not None


async def test_begin_build_prepares_the_table_and_a_refusal_keeps_the_space_pending(
    pg_env, catalog
) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    seen: list[str] = []

    async def record(space) -> None:
        seen.append(space.vector_table)

    async def refuse(_space) -> None:
        raise RuntimeError('table refused')

    async with async_session_factory()() as session:
        row = await _register(session, project, target=Target.BOX)
        with pytest.raises(RuntimeError, match='refused'):
            await spaces.begin_build(
                session, project, target=Target.BOX, key=row.space_key, prepare=refuse
            )
        still = await spaces.list_project_spaces(session, project, Target.BOX)
        assert still[0].status is Status.PENDING
        await spaces.begin_build(
            session, project, target=Target.BOX, key=row.space_key, prepare=record
        )
    assert seen == [row.vector_table]
