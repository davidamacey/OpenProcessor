"""The encoder switch on a real PostgreSQL: three builds of one key start together under the
``uq_jobs_one_active`` index, and the three spaces flip in one transaction with one epoch bump.

Owed to the chapter's test wave (needs the database tier).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fixtures.job_rows import make_project as make_job_project, sql
from sqlalchemy import text

from src.core.exceptions import RequestRejectedError
from src.db.repos import embedding_spaces as repo
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces import spaces
from src.services.embedding_spaces.flip import promote_all
from src.services.jobs.service import start_job
from tests.embedding_spaces._seed import make_project, shipped_engines


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

KIND = 'embedding_reindex'
ENGINES = shipped_engines()
TARGETS = (Target.FRAME, Target.ITEM, Target.BOX)
KEY = 'mobileclip2_s2_v2'


async def _noop_mapping(_space: object) -> None:
    return None


async def _pe_primaries(session: Any, project: uuid.UUID) -> None:
    async with project_tx(session, project):
        version = await session.run_sync(lambda s: repo.get_model_version(s, 'pe_core_l14_336', 1))
        await repo.add_spaces(
            session, spaces.default_space_rows(project, frame=version, crop=version, created_by='t')
        )


async def _ready(session: Any, project: uuid.UUID, target: Target) -> None:
    row = await spaces.register_space(
        session,
        project,
        model_key='mobileclip2_s2',
        version=2,
        target=target,
        created_by='test',
        ready_engines=ENGINES,
    )
    await spaces.begin_build(
        session, project, target=target, key=row.space_key, prepare=_noop_mapping
    )
    await spaces.mark_ready(session, project, target=target, key=row.space_key)


async def _epoch(session: Any, project: uuid.UUID) -> int:
    async with project_tx(session, project):
        return int(
            await session.scalar(
                text('SELECT config_epoch FROM projects WHERE id = :p'), {'p': project}
            )
        )


async def _primaries(session: Any, project: uuid.UUID) -> dict[Target, str]:
    async with project_tx(session, project):
        return {
            t: (await repo.get_primary_space(session, project, t)).space_key  # type: ignore[union-attr]
            for t in TARGETS
        }


def _params(target: Target) -> dict[str, Any]:
    return {
        'space_key': KEY,
        'target': target.value,
        'mode': 'build',
        'batch_size': 64,
        'switch': True,
    }


async def test_three_builds_of_one_library_start_together_and_a_fourth_for_a_target_is_busy(
    pg, job_env, producer, wakes
) -> None:
    """Proves the index: three jobs of one space key coexist when the scope names the target. That
    ``start._start`` passes such a scope is proved by ``test_switch.py`` (the scopes it passes)."""
    project = make_job_project(pg)

    async def start(target: Target) -> Any:
        async with async_session_factory()() as session:
            return await start_job(
                session, KIND, project, params=_params(target), scope=f'{target.value}:{KEY}'
            )

    started = [await start(t) for t in TARGETS]
    assert all(r.created for r in started)
    assert sorted(
        r[0] for r in sql(pg, 'SELECT scope FROM jobs WHERE project_id = %s', project)
    ) == sorted(f'{t.value}:{KEY}' for t in TARGETS)
    with pytest.raises(RequestRejectedError) as busy:
        await start(Target.ITEM)
    assert busy.value.detail['error'] == 'job_busy'


async def test_the_three_spaces_flip_in_one_transaction_with_one_epoch_bump(
    pg_env, catalog
) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _pe_primaries(session, project)
        for target in TARGETS:
            await _ready(session, project, target)
        before = await _epoch(session, project)
        flipped = await promote_all(session, project, [(t, KEY) for t in TARGETS], force=True)
        assert {r.config_epoch for r in flipped} == {before + 1}
        assert await _epoch(session, project) == before + 1
        assert await _primaries(session, project) == dict.fromkeys(TARGETS, KEY)
        assert all(r.previous is not None and r.previous.role is Role.OPTIONAL for r in flipped)


async def test_a_space_that_is_not_ready_rolls_the_whole_flip_back(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _pe_primaries(session, project)
        for target in (Target.FRAME, Target.ITEM):
            await _ready(session, project, target)
        await spaces.register_space(
            session,
            project,
            model_key='mobileclip2_s2',
            version=2,
            target=Target.BOX,
            created_by='test',
            ready_engines=ENGINES,
        )  # pending: never built
        before = await _epoch(session, project)
        with pytest.raises(EmbeddingSpaceError) as err:
            await promote_all(session, project, [(t, KEY) for t in TARGETS], force=True)
        assert err.value.code == 'embedding_space_not_ready'
        assert await _epoch(session, project) == before
        assert set((await _primaries(session, project)).values()) == {'pe_core_l14_336_v1'}


async def test_two_finishers_flip_once_and_the_other_changes_nothing(pg_env, catalog) -> None:
    """Races the flip itself (``promote_all`` with ``retire_previous``, which is all
    ``promote_when_built`` does between its read and its clear queue): one wins, the old three are
    retiring once, and the loser rolls back. ``test_switch.py`` proves ``promote_when_built`` queues
    clears only for a win."""
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _pe_primaries(session, project)
        for target in TARGETS:
            await _ready(session, project, target)
        before = await _epoch(session, project)

    outcomes: list[object] = []

    async def finisher() -> None:
        async with async_session_factory()() as session:
            try:
                outcomes.append(
                    await promote_all(
                        session,
                        project,
                        [(t, KEY) for t in TARGETS],
                        force=True,
                        retire_previous=True,
                    )
                )
            except EmbeddingSpaceError as exc:
                outcomes.append(exc)

    async with asyncio.TaskGroup() as group:
        group.create_task(finisher())
        group.create_task(finisher())

    wins = [o for o in outcomes if isinstance(o, list)]
    losses = [o for o in outcomes if isinstance(o, EmbeddingSpaceError)]
    assert (len(wins), len(losses)) == (1, 1)
    assert losses[0].code in {'embedding_space_already_primary', 'embedding_space_changed'}
    async with async_session_factory()() as session:
        assert await _epoch(session, project) == before + 1
        assert await _primaries(session, project) == dict.fromkeys(TARGETS, KEY)
        old = [s for (_t, k), s in (await _rows(session, project)).items() if k != KEY]
        assert [(s.role, s.status) for s in old] == [(Role.OPTIONAL, Status.RETIRING)] * 3


async def _rows(session: Any, project: uuid.UUID) -> dict[tuple[Target, str], repo.SpaceRow]:
    async with project_tx(session, project):
        return {(s.target, s.space_key): s for s in await repo.list_spaces(session, project)}


async def test_pe_mobileclip_pe_round_trip(pg_env, catalog) -> None:
    """The switch there and back: the same rows come back as fresh builds, one epoch bump per
    flip, never more than three live spaces of a target, and the old table is empty before the
    rebuild."""
    project, _ = make_project(pg_env.conninfo('super'))
    emptied: list[str] = []

    async def empty(row: repo.SpaceRow) -> None:
        emptied.append(row.vector_table)

    async with async_session_factory()() as session:
        await _pe_primaries(session, project)
        old = await _rows(session, project)
        for target in TARGETS:
            await _ready(session, project, target)
        before = await _epoch(session, project)

        there = await promote_all(
            session, project, [(t, KEY) for t in TARGETS], force=True, retire_previous=True
        )
        assert {r.config_epoch for r in there} == {before + 1}
        assert all(r.previous is not None and r.previous.status is Status.RETIRING for r in there)
        for target in TARGETS:
            await spaces.finish_retire(session, project, target=target, key='pe_core_l14_336_v1')

        pe_key = 'pe_core_l14_336_v1'
        for target in TARGETS:
            revived = await spaces.revive_space(
                session, project, target=target, key=pe_key, empty=empty
            )
            assert (revived.status, revived.role, revived.retired_at) == (
                Status.PENDING,
                Role.CANDIDATE,
                None,
            )
            assert revived.id == old[(target, pe_key)].id
            assert revived.vector_table == old[(target, pe_key)].vector_table
            await spaces.begin_build(
                session, project, target=target, key=pe_key, prepare=_noop_mapping
            )
            await spaces.mark_ready(session, project, target=target, key=pe_key)
            async with project_tx(session, project):
                assert await repo.count_live_spaces(session, project, target) <= 3
        assert sorted(emptied) == sorted(old[(t, pe_key)].vector_table for t in TARGETS)

        back = await promote_all(
            session, project, [(t, pe_key) for t in TARGETS], force=True, retire_previous=True
        )
        assert {r.config_epoch for r in back} == {before + 2}
        assert await _epoch(session, project) == before + 2
        assert await _primaries(session, project) == dict.fromkeys(TARGETS, pe_key)


async def test_a_flip_that_fails_leaves_the_old_primaries_ready_not_retiring(
    pg_env, catalog
) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _pe_primaries(session, project)
        for target in (Target.FRAME, Target.ITEM):
            await _ready(session, project, target)
        await spaces.register_space(
            session,
            project,
            model_key='mobileclip2_s2',
            version=2,
            target=Target.BOX,
            created_by='test',
            ready_engines=ENGINES,
        )  # pending: never built, so the third flip is refused
        with pytest.raises(EmbeddingSpaceError):
            await promote_all(
                session, project, [(t, KEY) for t in TARGETS], force=True, retire_previous=True
            )
        rows = await _rows(session, project)
        old = [s for (t, k), s in rows.items() if k == 'pe_core_l14_336_v1']
        assert {(s.role, s.status) for s in old} == {(Role.PRIMARY, Status.READY)}


async def _retired_pe_frame(session: Any, project: uuid.UUID) -> None:
    await _pe_primaries(session, project)
    await _ready(session, project, Target.FRAME)
    await promote_all(session, project, [(Target.FRAME, KEY)], force=True, retire_previous=True)
    await spaces.finish_retire(session, project, target=Target.FRAME, key='pe_core_l14_336_v1')


async def test_two_revivers_one_wins(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _retired_pe_frame(session, project)

    outcomes: list[object] = []

    async def reviver() -> None:
        async with async_session_factory()() as session:
            try:
                outcomes.append(
                    await spaces.revive_space(
                        session,
                        project,
                        target=Target.FRAME,
                        key='pe_core_l14_336_v1',
                        empty=_noop_mapping,
                    )
                )
            except EmbeddingSpaceError as exc:
                outcomes.append(exc)

    async with asyncio.TaskGroup() as group:
        group.create_task(reviver())
        group.create_task(reviver())

    wins = [o for o in outcomes if isinstance(o, repo.SpaceRow)]
    losses = [o for o in outcomes if isinstance(o, EmbeddingSpaceError)]
    assert (len(wins), len(losses)) == (1, 1)
    assert losses[0].code == 'embedding_space_state'


async def test_revive_refused_at_the_live_limit(pg_env, catalog) -> None:
    project, _ = make_project(pg_env.conninfo('super'))
    async with async_session_factory()() as session:
        await _pe_primaries(session, project)
        await spaces.register_space(
            session,
            project,
            model_key='mobileclip2_s2',
            version=2,
            target=Target.ITEM,
            created_by='test',
            ready_engines=ENGINES,
        )
        await spaces.retire_space(session, project, target=Target.ITEM, key=KEY)  # pending: at once
        # the catalog has no third item model, so the two extra live item spaces are written directly
        # (as test_spaces.test_at_most_three_live_spaces_per_target does)
        async with project_tx(session, project):
            version = await session.run_sync(
                lambda s: repo.get_model_version(s, 'pe_core_l14_336', 1)
            )
            assert version is not None
            for extra in ('extra_a_v1', 'extra_b_v1'):
                await repo.add_space(
                    session,
                    repo.NewSpace(
                        project_id=project,
                        space_key=extra,
                        model_version_id=version.id,
                        target=Target.ITEM,
                        dim=1024,
                        role=Role.OPTIONAL,
                        status=Status.PENDING,
                        vector_index=VectorIndexSpec(),
                        created_by='test',
                    ),
                )
        with pytest.raises(EmbeddingSpaceError) as err:
            await spaces.revive_space(
                session, project, target=Target.ITEM, key=KEY, empty=_noop_mapping
            )
        assert err.value.code == 'embedding_space_limit'
