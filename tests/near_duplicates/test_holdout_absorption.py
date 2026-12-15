"""After a freeze, an item-level run moves the rest of a mixed leak group into the holdout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import psycopg
import pytest

from src.db.repos import near_dup as repo
from src.services.near_duplicates.build import full_build

from .test_holdout_near_duplicates import _built, _make_freeze


if TYPE_CHECKING:
    from .engine import Library


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound')]


async def _rebuild_after_freeze(pg, project, held: str):
    env, lib = await _built(pg, project)
    _make_freeze(pg, project)
    lib.hold_out(held)
    summary = await full_build(env)
    return env, lib, summary


def _rows(pg, project):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        moves = conn.execute(
            'SELECT item_id, anchor_item_id, run_id FROM holdout_near_dup_moves '
            'WHERE project_id = %s ORDER BY item_id',
            (project,),
        ).fetchall()
        counted = conn.execute(
            "SELECT count(*) FROM events WHERE type = 'holdout.near_dup_absorbed' "
            'AND project_id = %s',
            (project,),
        ).fetchone()
    assert counted is not None
    return moves, counted[0]


def _held(pg, project, lib: Library) -> set[str]:
    """The names of the items whose state row says held out."""
    by_key = {key: name for name, key in lib.items.items()}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s AND holdout', (project,)
        ).fetchall()
    return {by_key[r[0]] for r in rows}


def _frozen_claims(pg, project, lib: Library) -> dict[str, tuple[str, str]]:
    """Per crop name: the (operation writer, operation status) of its ``holdout_frozen`` claim."""
    by_crop = {crop: name for name, crop in lib.crops.items()}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT c.subject_crop_id, o.created_by, o.status FROM claims c '
            'JOIN label_operations o ON o.id = c.op_id '
            "WHERE c.project_id = %s AND c.kind = 'holdout_frozen' AND o.kind = 'holdout_freeze'",
            (project,),
        ).fetchall()
    return {by_crop[r[0]]: (r[1], r[2]) for r in rows}


async def test_a_mixed_leak_group_is_absorbed_into_the_holdout(pg, project) -> None:
    env, lib, summary = await _rebuild_after_freeze(pg, project, held='i1')

    assert summary.holdout_absorbed == 2
    assert _held(pg, project, lib) == {'i1', 'i2', 'i3'}
    assert _frozen_claims(pg, project, lib) == {
        'i2': ('human:holdout_absorb', 'written'),
        'i3': ('human:holdout_absorb', 'written'),
    }
    moves, events = _rows(pg, project)
    assert [(m[0], m[1]) for m in moves] == [
        (lib.items['i2'], lib.items['i1']),
        (lib.items['i3'], lib.items['i1']),
    ]
    assert {m[2] for m in moves} == {summary.run_id}
    assert events == 1
    async with env.scope() as session:
        run = await repo.get_run(session, summary.run_id)
    assert run is not None
    assert run.holdout_absorbed == 2


async def test_a_run_with_no_mixed_group_moves_nothing(pg, project) -> None:
    _, lib, summary = await _rebuild_after_freeze(pg, project, held='i6')

    assert summary.holdout_absorbed == 0
    assert _held(pg, project, lib) == {'i6'}
    assert _frozen_claims(pg, project, lib) == {}
    assert _rows(pg, project) == ([], 0)


async def test_a_project_without_a_freeze_absorbs_nothing(pg, project) -> None:
    env, lib = await _built(pg, project)
    lib.hold_out('i1')
    summary = await full_build(env)
    assert summary is not None
    assert summary.holdout_absorbed == 0
    assert _held(pg, project, lib) == {'i1'}
    assert _frozen_claims(pg, project, lib) == {}


async def test_a_second_run_absorbs_nothing_new(pg, project) -> None:
    env, lib, first = await _rebuild_after_freeze(pg, project, held='i1')
    assert first.holdout_absorbed == 2

    second = await full_build(env)

    assert second is not None
    assert second.holdout_absorbed == 0
    assert set(_frozen_claims(pg, project, lib)) == {'i2', 'i3'}
