"""An item the record deletes leaves its near-duplicate groups (ruling 10, lane S5).

``near_dup_members.member_id`` is a bare key with no foreign key, so nothing cascades. The attach
step that deletes a vanished item marks it pending as ``deleted``; the next rescore drops the
member and regroups what it left.
"""

from __future__ import annotations

import psycopg
import pytest

from src.services.near_duplicates.rescore import rescore
from src.services.record.attach import _delete_vanished

from .test_holdout_near_duplicates import _built


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound')]


def _members(pg, project, level: str) -> set[int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return {
            r[0]
            for r in conn.execute(
                'SELECT m.member_id FROM near_dup_members m JOIN near_dup_runs r ON r.id = m.run_id '
                "WHERE r.project_id = %s AND r.level = %s AND r.status = 'current'",
                (project, level),
            )
        }


def _pending(pg, project) -> list[tuple[int, str]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT member_id, reason FROM near_dup_pending WHERE project_id = %s '
            "AND level = 'item' ORDER BY member_id",
            (project,),
        ).fetchall()


def _lock_key(pg, project) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return row[0]


async def test_a_deleted_item_is_dropped_from_its_group_by_the_next_rescore(pg, project) -> None:
    env, lib, _ = await _built(pg, project)
    gone, partner = lib.items['i5'], lib.items['i4']  # i4 and i5 are a near-duplicate pair
    assert {gone, partner} <= _members(pg, project, 'item')

    async with env.scope() as session:
        await _delete_vanished(session, project, _lock_key(pg, project), [gone])

    assert _pending(pg, project) == [(gone, 'deleted')]
    outcome = await rescore(env)

    assert outcome.summary is not None
    members = _members(pg, project, 'item')
    assert gone not in members
    assert partner not in members  # a group of one is no group
    assert {lib.items['i1'], lib.items['i2'], lib.items['i3']} <= members  # the other group stays
    assert _pending(pg, project) == []
