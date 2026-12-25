"""The former names of renamed classes against a real PostgreSQL (pending the wave run): what a rename,
a clone and a project delete leave, and the plans of its statements."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _research_seed import make_project
from _site_plan import captured, check

from src.db.repos import class_former_names, classes as repo
from src.db.repos.fold_load import load_registry
from src.db.session import async_session_factory, deployment_tx, project_tx


PK = 'pk_project_class_former_names'
pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


def _new_project(pg: Any) -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return make_project(conn, f'p{uuid.uuid4().hex[:8]}')


@pytest.fixture
def project(pg, pg_env) -> uuid.UUID:
    return _new_project(pg)


async def _in_tx(project: uuid.UUID, fn: Any) -> Any:
    async with async_session_factory()() as session, project_tx(session, project):
        return await fn(session)


async def _add(project: uuid.UUID, name: str) -> int:
    return (await _in_tx(project, lambda s: repo.add_class(s, project, name))).class_id


async def _rename(project: uuid.UUID, class_id: int, name: str) -> None:
    await _in_tx(project, lambda s: repo.update_class(s, project, class_id, name=name))


async def _former(project: uuid.UUID, class_id: int) -> list[str]:
    found = await _in_tx(project, lambda s: class_former_names.former_names(s, project))
    return [f.name for f in found.get(class_id, [])]


async def test_a_rename_records_the_old_name_and_a_spelling_change_records_nothing(project) -> None:
    car = await _add(project, 'Car')
    await _rename(project, car, 'car')
    assert await _former(project, car) == []
    await _rename(project, car, 'Automobile')
    assert await _former(project, car) == ['car']


async def test_a_chain_of_renames_keeps_every_name_and_the_current_one_is_never_former(
    project,
) -> None:
    car = await _add(project, 'a')
    await _rename(project, car, 'b')
    await _rename(project, car, 'c')
    assert await _former(project, car) == ['a', 'b']
    await _rename(project, car, 'a')
    assert await _former(project, car) == ['b', 'c']


async def test_read_registry_and_load_registry_carry_the_former_names(project) -> None:
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    rows = await _in_tx(project, lambda s: repo.read_registry(s, project))
    [row] = rows.classes
    assert (row.name, row.former_names) == ('automobile', ('car',))
    registry = await _in_tx(project, lambda s: load_registry(s, project))
    assert [c.former_keys for c in registry.classes] == [('car',)]
    ref = registry.resolve('car', car)
    assert ref is not None
    assert (ref.class_id, ref.name) == (car, 'automobile')


async def test_ensure_class_answers_the_renamed_class_for_a_bare_label_and_else_creates(
    project,
) -> None:
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    row, created = await _in_tx(
        project, lambda s: repo.ensure_class(s, project, 'car', accept_former=True)
    )
    assert (row.class_id, row.name, row.former_names, created) == (
        car,
        'automobile',
        ('car',),
        False,
    )
    got = await _in_tx(project, lambda s: repo.get_class(s, project, car))
    assert got is not None
    assert got.former_names == ('car',)
    new, created = await _in_tx(project, lambda s: repo.ensure_class(s, project, 'car'))
    assert (new.class_id != car, created) == (True, True)


async def test_a_rolled_back_rename_records_nothing(project) -> None:
    car = await _add(project, 'car')

    async def rename_then_fail(s: Any) -> None:
        await repo.update_class(s, project, car, name='automobile')
        raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        await _in_tx(project, rename_then_fail)
    assert await _former(project, car) == []


async def test_another_project_sees_no_former_name(pg, project) -> None:
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    other = _new_project(pg)
    found = await _in_tx(other, lambda s: class_former_names.former_names(s, project))
    assert found == {}


async def test_copy_registry_copies_the_former_names_over_the_targets(pg, project) -> None:
    target = _new_project(pg)
    stale = await _add(target, 'stale')
    await _rename(target, stale, 'staler')
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    async with async_session_factory()() as s, deployment_tx(s, 'test copy'):
        await repo.copy_registry(s, project, target)
    assert await _former(target, car) == ['car']
    assert await _former(project, car) == ['car']


async def test_deleting_the_project_deletes_its_former_names(pg, project) -> None:
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM projects WHERE id = %s', (project,))
        left = conn.execute(
            'SELECT count(*) FROM project_class_former_names WHERE project_id = %s', (project,)
        ).fetchone()
    assert left == (0,)


async def test_delete_for_project_leaves_the_classes(project) -> None:
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    await _in_tx(project, lambda s: class_former_names.delete_for_project(s, project))
    assert await _former(project, car) == []
    assert (await _in_tx(project, lambda s: repo.get_class(s, project, car))) is not None


async def test_the_former_names_of_a_project_are_read_by_the_primary_key(pg, project) -> None:
    car = await _add(project, 'car')
    await _rename(project, car, 'automobile')
    st = await captured(lambda s: class_former_names.former_names(s, project), project)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        check(conn, st, project, indexes=(PK,), count=1, small=True)


async def test_a_recorded_rename_deletes_and_inserts_by_the_primary_key(pg, project) -> None:
    car = await _add(project, 'car')
    st = await captured(
        lambda s: class_former_names.record_rename(
            s, project, car, old_name='car', old_slug='car', new_slug='automobile'
        ),
        project,
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        check(conn, st, project, indexes=(PK,), count=2, small=True)


async def test_the_copy_reads_the_source_by_the_primary_key(pg, project) -> None:
    target = _new_project(pg)
    await _add(target, 'car')
    st = await captured(lambda s: class_former_names.copy(s, project, target), None)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        check(conn, st, None, indexes=(PK,), count=1, small=True)
