"""The freeze pulls the near-duplicates of a held-out item into the holdout with it."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest

from src.services.near_duplicates import holdout
from src.services.near_duplicates.build import full_build

from .engine import Library, basis, make_env, make_library, near


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound')]

GROUPS = {'i1': 0, 'i2': 0, 'i3': 0, 'i4': 1, 'i5': 1, 'i6': 2}
"""Which direction each item (and its photo) stands in: i1, i2, i3 are crops of one vehicle seen in
three frames, i4 and i5 are near-duplicates of each other, i6 is alone."""


def _vectors(dim: int) -> dict[str, list[float]]:
    d = basis(3, dim)
    return {
        name: d[g].tolist() if name == 'i6' else near(d[g], seed)
        for seed, (name, g) in enumerate(GROUPS.items(), 1)
    }


async def _built(pg, project) -> tuple[Any, Library]:
    """Photos p1..p6 and one item i1..i6 on each; the image level is built first (the item level
    groups inside its leak groups)."""
    lib = await make_library(pg, project)
    lib.add_photos({f'p{n}': v for n, v in enumerate(_vectors(lib.frame.dim).values(), 1)})
    items = _vectors(lib.item.dim)
    lib.add_items({name: (f'p{n}', v, 'car') for n, (name, v) in enumerate(items.items(), 1)})
    await full_build(await make_env(pg, lib))
    env = await make_env(pg, lib, level='item')
    await full_build(env)
    return env, lib


async def test_a_near_duplicate_of_a_selected_item_is_held_out_and_counted(pg, project) -> None:
    env, lib = await _built(pg, project)
    async with env.scope() as session:
        closure = await holdout.leak_closure(session, project, {lib.crop_wire('i1')})

    assert closure.moved_ids == tuple(sorted(lib.crop_wire(n) for n in ('i2', 'i3')))
    assert {m.anchor_item_id for m in closure.moves} == {lib.items['i1']}
    # the other pair has no selected member: unchanged
    assert not {lib.crop_wire(n) for n in ('i4', 'i5', 'i6')} & set(closure.moved_ids)


async def test_the_moves_and_the_freeze_record_are_written(pg, project) -> None:
    env, lib = await _built(pg, project)
    async with env.scope() as session:
        closure = await holdout.leak_closure(session, project, {lib.crop_wire('i1')})
        freeze_id = _make_freeze(pg, project)
        await holdout.record_closure(session, project, freeze_id, closure)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_id, anchor_item_id, freeze_id, run_id FROM holdout_near_dup_moves '
            'WHERE project_id = %s ORDER BY item_id',
            (project,),
        ).fetchall()
        freeze = conn.execute(
            'SELECT moved_by_near_dup, near_dup_item_run_id, near_dup_image_run_id '
            'FROM holdout_freezes WHERE id = %s',
            (freeze_id,),
        ).fetchone()
    assert [(r[0], r[1]) for r in rows] == [
        (lib.items['i2'], lib.items['i1']),
        (lib.items['i3'], lib.items['i1']),
    ]
    assert {r[2] for r in rows} == {freeze_id}
    assert freeze is not None
    assert freeze[0] == 2
    assert freeze[1] == closure.item_run_id


async def test_an_item_without_a_near_duplicate_moves_nothing(pg, project) -> None:
    env, lib = await _built(pg, project)
    async with env.scope() as session:
        closure = await holdout.leak_closure(session, project, {lib.crop_wire('i6')})
    assert closure.moves == ()


async def test_a_project_without_an_item_run_moves_nothing(project, pg_registry) -> None:
    from .conftest import scope_for

    async with scope_for(project)() as session:
        closure = await holdout.leak_closure(session, project, {uuid.uuid4().hex})
    assert closure.moves == ()
    assert closure.item_run_id is None


def _make_freeze(pg, project):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO holdout_freezes (project_id, is_current, source, item_count, frozen_by) '
            "VALUES (%s, true, 'manual', 3, 'test') RETURNING id",
            (project,),
        ).fetchone()
    assert row is not None
    return row[0]
