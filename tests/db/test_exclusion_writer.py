"""The writer of ``photo_exclusions`` against a real PostgreSQL (pending the wave run).

A rule deleted while a person's first decision under it is being written: the writer holds the rule
row ``FOR KEY SHARE`` from the moment it resolves the rule, so it either commits first (and the
cascade removes its row) or waits for the delete and finds the rule gone. It never fails on the
foreign key. A library's writer neither sees nor writes another library's decisions.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _library_gf_seed import builder_for, library_photos, library_project
from sqlalchemy import text

from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ExclusionDecision
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 30
WAIT_TRIES = 200
WAIT_STEP_S = 0.05


def _rule(pg: Any, project: uuid.UUID) -> tuple[uuid.UUID, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
            "VALUES (%s, 'text', '{\"text\": \"x\"}'::jsonb, 'hide', 1) RETURNING rule_id, rule_key",
            (project,),
        ).fetchone()
    assert row is not None
    return row[0], row[1]


def _rows(pg: Any, project: uuid.UUID) -> list[Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT photo_key, rule_key, decision FROM photo_exclusions WHERE project_id = %s '
            'ORDER BY 1, 2',
            (project,),
        ).fetchall()


def _decide(project: uuid.UUID, photo: int, rule_id: uuid.UUID) -> Any:
    return human.run_gallery_act(
        project,
        kind='annotate',
        params={},
        photo_keys=[photo],
        build_for=builder_for(ClaimKind.EXCLUSION_FORCED, ExclusionDecision(rule_id=rule_id)),
    )


async def _until_waiting(pg: Any) -> None:
    """Bounded: until a backend of the database waits for a lock on ``exclusion_rules``."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for _ in range(WAIT_TRIES):
            row = conn.execute(
                "SELECT count(*) FROM pg_locks WHERE NOT granted AND locktype IN ('tuple', "
                "'transactionid')"
            ).fetchone()
            if row is not None and row[0] > 0:
                return
            await asyncio.sleep(WAIT_STEP_S)
    pytest.fail('the decision writer never waited for the rule delete')


async def test_a_first_decision_written_while_its_rule_is_deleted_waits_and_writes_nothing(
    pg: Any,
) -> None:
    project = library_project(pg, 'excl-race')
    rule_id, rule_key = _rule(pg, project)
    (photo,) = await library_photos(project, 1)
    with psycopg.connect(pg.conninfo('super')) as deleting:
        deleting.execute('DELETE FROM exclusion_rules WHERE rule_key = %s', (rule_key,))
        writer = asyncio.create_task(_decide(project, photo, rule_id))
        await _until_waiting(pg)
        deleting.commit()
    await asyncio.wait_for(writer, TIMEOUT_S)
    assert _rows(pg, project) == []


async def test_a_decision_committed_before_the_delete_goes_with_the_rule(pg: Any) -> None:
    project = library_project(pg, 'excl-race-first')
    rule_id, _ = _rule(pg, project)
    (photo,) = await library_photos(project, 1)
    await asyncio.wait_for(_decide(project, photo, rule_id), TIMEOUT_S)
    assert len(_rows(pg, project)) == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM exclusion_rules WHERE rule_id = %s', (rule_id,))
    assert _rows(pg, project) == []


async def test_a_librarys_writer_neither_sees_nor_writes_another_librarys_decisions(
    pg: Any,
) -> None:
    mine, theirs = library_project(pg, 'excl-rls-a'), library_project(pg, 'excl-rls-b')
    their_rule, _ = _rule(pg, theirs)
    (their_photo,) = await library_photos(theirs, 1)
    (my_photo,) = await library_photos(mine, 1)
    await asyncio.wait_for(_decide(theirs, their_photo, their_rule), TIMEOUT_S)
    await asyncio.wait_for(_decide(mine, my_photo, their_rule), TIMEOUT_S)
    assert _rows(pg, mine) == []
    assert len(_rows(pg, theirs)) == 1
    async with async_session_factory()() as session, project_tx(session, mine):
        seen = (await session.execute(text('SELECT count(*) FROM photo_exclusions'))).scalar_one()
    assert seen == 0
