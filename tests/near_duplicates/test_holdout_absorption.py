"""After a freeze, an item-level run moves the rest of a mixed leak group into the holdout."""

from __future__ import annotations

import psycopg
import pytest

from src.db.repos import near_dup as repo
from src.services.near_duplicates.build import full_build

from .test_holdout_near_duplicates import ITEMS, _built, _make_freeze


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound')]


async def _rebuild_after_freeze(pg, project, held: str):
    env, lib, client = await _built(pg, project)
    _make_freeze(pg, project)
    client.docs[ITEMS][lib.crop_wire(held)]['test_holdout'] = True
    summary = await full_build(env)
    return env, lib, client, summary


def _rows(pg, project):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        moves = conn.execute(
            'SELECT item_id, anchor_item_id, run_id FROM holdout_near_dup_moves '
            'WHERE project_id = %s ORDER BY item_id',
            (project,),
        ).fetchall()
        events = conn.execute(  # type: ignore[index]
            "SELECT count(*) FROM events WHERE type = 'holdout.near_dup_absorbed' "
            'AND project_id = %s',
            (project,),
        ).fetchone()[0]
    return moves, events


async def test_a_mixed_leak_group_is_absorbed_into_the_holdout(pg, project) -> None:
    env, lib, client, summary = await _rebuild_after_freeze(pg, project, held='i1')

    assert summary.holdout_absorbed == 2
    assert client.docs[ITEMS][lib.crop_wire('i2')]['test_holdout'] is True
    assert client.docs[ITEMS][lib.crop_wire('i3')]['test_holdout'] is True
    assert 'test_holdout' not in client.docs[ITEMS][lib.crop_wire('i4')]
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
    _, lib, client, summary = await _rebuild_after_freeze(pg, project, held='i6')

    assert summary.holdout_absorbed == 0
    flagged = {c for c, d in client.docs[ITEMS].items() if d.get('test_holdout')}
    assert flagged == {lib.crop_wire('i6')}
    assert _rows(pg, project) == ([], 0)


async def test_a_project_without_a_freeze_absorbs_nothing(pg, project) -> None:
    env, lib, client = await _built(pg, project)
    client.docs[ITEMS][lib.crop_wire('i1')]['test_holdout'] = True
    summary = await full_build(env)
    assert summary is not None
    assert summary.holdout_absorbed == 0
