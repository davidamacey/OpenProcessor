"""Chapter 5's folds against a real PostgreSQL (pending the wave run).

An exclusion decision, a stack pick, a memory's state and cover, and a memory's timeline are claims whose
outputs (``photo_exclusions``, ``photo_state.stack_pick_group``, ``entity_state``, ``memory_timelines``) are
written in the transaction of the claim: an undo reaches each of them, and a refold from the claims alone
gives the same rows. The two reads the folds added use their indexes.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import psycopg
import pytest
from _library_gf_seed import builder_for, library_photos, library_project
from _storage_seed import analyser

from src.db.repos.gallery_state import create_machine_entity, store_entity_states
from src.db.repos.library_advanced_state import load_generator_covers, load_rule_keys
from src.db.repos.photo_state import store_photo_states
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders_entity, claim_builders_library_advanced as adv
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import ExclusionDecision, StackPickSet
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60


def _one(pg: Any, sql: str, *args: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, args).fetchone()


def _all(pg: Any, sql: str, *args: Any) -> list[Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, args).fetchall()


def _plan(conn: Any, statement: str, params: tuple[Any, ...]) -> str:
    row = conn.execute(f'EXPLAIN (FORMAT JSON) {statement}', params).fetchone()
    assert row is not None
    return json.dumps(row[0])


def _rule(pg: Any, project: uuid.UUID) -> tuple[uuid.UUID, int]:
    row = _one(
        pg,
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, 'text', '{}'::jsonb, 'hide', 1) RETURNING rule_id, rule_key",
        project,
    )
    return row[0], row[1]


def _exclusions(pg: Any, photo_key: int) -> list[Any]:
    return _all(
        pg,
        'SELECT rule_key, decision FROM photo_exclusions WHERE photo_key = %s ORDER BY rule_key',
        photo_key,
    )


def _refold_photos(project: uuid.UUID, keys: list[int]) -> None:
    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await store_photo_states(session, project, keys)

    asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def _act(project: uuid.UUID, keys: list[int], kind: ClaimKind, payload: Any) -> Any:
    return asyncio.run(
        asyncio.wait_for(
            human.run_gallery_act(
                project,
                kind='annotate',
                params={},
                photo_keys=keys,
                build_for=builder_for(kind, payload),
            ),
            TIMEOUT_S,
        )
    )


def _undo(project: uuid.UUID, op_id: uuid.UUID) -> None:
    asyncio.run(asyncio.wait_for(human.undo_gallery_operation(project, op_id), TIMEOUT_S))


def test_an_exclusion_decision_is_folded_undone_and_rebuilt_to_the_same_rows(pg) -> None:
    project = library_project(pg, 'excl-fold')
    rule_id, rule_key = _rule(pg, project)
    (photo,) = asyncio.run(library_photos(project, 1))
    forced = _act(project, [photo], ClaimKind.EXCLUSION_FORCED, ExclusionDecision(rule_id=rule_id))
    assert _exclusions(pg, photo) == [(rule_key, 'forced')]
    released = _act(
        project, [photo], ClaimKind.EXCLUSION_RELEASED, ExclusionDecision(rule_id=rule_id)
    )
    assert _exclusions(pg, photo) == [(rule_key, 'released')]
    _refold_photos(project, [photo])
    assert _exclusions(pg, photo) == [(rule_key, 'released')]
    _undo(project, released.op_id)
    assert _exclusions(pg, photo) == [(rule_key, 'forced')]
    _undo(project, forced.op_id)
    assert _exclusions(pg, photo) == []


def test_a_rule_deleted_and_made_again_with_its_rule_id_resolves_on_the_next_fold(pg) -> None:
    project = library_project(pg, 'excl-rule-back')
    rule_id, _ = _rule(pg, project)
    (photo,) = asyncio.run(library_photos(project, 1))
    _act(project, [photo], ClaimKind.EXCLUSION_FORCED, ExclusionDecision(rule_id=rule_id))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM exclusion_rules WHERE rule_id = %s', (rule_id,))
    assert _exclusions(pg, photo) == []
    _refold_photos(project, [photo])
    assert _exclusions(pg, photo) == []
    again = _one(
        pg,
        'INSERT INTO exclusion_rules (project_id, rule_id, subject_kind, subject, level, revision) '
        "VALUES (%s, %s, 'text', '{}'::jsonb, 'hide', 1) RETURNING rule_key",
        project,
        rule_id,
    )
    _refold_photos(project, [photo])
    assert _exclusions(pg, photo) == [(again[0], 'forced')]


def test_a_stack_pick_follows_its_claims_and_an_undo(pg) -> None:
    project = library_project(pg, 'stack-pick')
    (photo,) = asyncio.run(library_photos(project, 1))
    group_a, group_b = uuid.uuid4(), uuid.uuid4()
    sql = 'SELECT stack_pick_group FROM photo_state WHERE photo_key = %s'
    first = _act(project, [photo], ClaimKind.STACK_PICK_SET, StackPickSet(group_id=group_a))
    assert _one(pg, sql, photo) == (group_a,)
    second = _act(project, [photo], ClaimKind.STACK_PICK_SET, StackPickSet(group_id=group_b))
    assert _one(pg, sql, photo) == (group_b,)
    _undo(project, second.op_id)
    assert _one(pg, sql, photo) == (group_a,)
    _undo(project, first.op_id)
    assert _one(pg, sql, photo) == (None,)


def _memory(pg: Any, project: uuid.UUID, cover_photo: int) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        generator = analyser(conn, kind='memories', name='memory_generator')

    async def make() -> int:
        async with async_session_factory()() as session, project_tx(session, project):
            ref = await create_machine_entity(
                session, project, 'memory', 'Lisbon', {'analyser_id': generator}
            )
            return ref.entity_key

    key = asyncio.run(asyncio.wait_for(make(), TIMEOUT_S))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
            "position, role, reasons) VALUES (%s, %s, %s, 0, 0, 'cover', '{}'::jsonb)",
            (key, project, cover_photo),
        )
    return key


def _entity_act(project: uuid.UUID, entity_key: int, draft_for: Any) -> Any:
    async def build(_session: Any, op_id: str) -> Any:
        return lambda _seen: [draft_for(op_id)]

    return asyncio.run(
        asyncio.wait_for(
            human.run_gallery_one(
                project,
                kind='annotate',
                params={},
                subjects=human.GallerySubjects(entity_keys=(entity_key,)),
                build_for=build,
            ),
            TIMEOUT_S,
        )
    )


def _refold_entity(project: uuid.UUID, key: int) -> None:
    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await store_entity_states(session, project, [key])

    asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def test_a_machine_memory_keeps_its_state_and_cover_over_a_person_claim_and_its_withdraw(
    pg,
) -> None:
    project = library_project(pg, 'memory-base')
    cover, other = asyncio.run(library_photos(project, 2))
    memory = _memory(pg, project, cover)
    sql = 'SELECT state, cover_photo_key FROM entity_state WHERE entity_key = %s'
    _refold_entity(project, memory)
    assert _one(pg, sql, memory) == ('suggested', cover)
    saved = _entity_act(
        project, memory, lambda op: adv.memory_state_set(memory, state='saved', op_id=op)
    )
    assert _one(pg, sql, memory) == ('saved', cover)
    _refold_entity(project, memory)
    assert _one(pg, sql, memory) == ('saved', cover)
    _undo(project, saved.op_id)
    assert _one(pg, sql, memory) == ('suggested', cover)

    def picked(op: str) -> Any:
        return claim_builders_entity.entity_cover_set(
            memory, photo_key=other, photo_id='ab' * 16, op_id=op
        )

    chosen = _entity_act(project, memory, picked)
    assert _one(pg, sql, memory) == ('suggested', other)
    _undo(project, chosen.op_id)
    assert _one(pg, sql, memory) == ('suggested', cover)


def test_a_memory_timeline_reaches_its_table_with_a_revision_and_goes_with_an_undo(pg) -> None:
    project = library_project(pg, 'memory-timeline')
    (cover,) = asyncio.run(library_photos(project, 1))
    memory = _memory(pg, project, cover)
    sql = 'SELECT timeline, revision FROM memory_timelines WHERE entity_key = %s'
    first = _entity_act(
        project,
        memory,
        lambda op: adv.memory_timeline_set(memory, timeline={'shots': [1]}, op_id=op),
    )
    assert _one(pg, sql, memory) == ({'shots': [1]}, 1)
    second = _entity_act(
        project,
        memory,
        lambda op: adv.memory_timeline_set(memory, timeline={'shots': [2, 1]}, op_id=op),
    )
    assert _one(pg, sql, memory) == ({'shots': [2, 1]}, 2)
    _undo(project, second.op_id)
    assert _one(pg, sql, memory) == ({'shots': [1]}, 3)
    _undo(project, first.op_id)
    assert _one(pg, sql, memory) is None


def test_the_rule_and_cover_reads_use_their_indexes(pg) -> None:
    project = library_project(pg, 'folds-plan')
    rule_id, _ = _rule(pg, project)
    (cover,) = asyncio.run(library_photos(project, 1))
    memory = _memory(pg, project, cover)

    async def keys() -> tuple[dict[uuid.UUID, int], dict[int, int]]:
        async with async_session_factory()() as session, project_tx(session, project):
            return (
                await load_rule_keys(session, project, [rule_id]),
                await load_generator_covers(session, [memory]),
            )

    rules, covers = asyncio.run(asyncio.wait_for(keys(), TIMEOUT_S))
    assert set(rules) == {rule_id}
    assert covers == {memory: cover}
    with psycopg.connect(pg.conninfo('super')) as conn:
        conn.execute('SET LOCAL enable_seqscan = off')
        rule_plan = _plan(
            conn,
            'SELECT rule_id, rule_key FROM exclusion_rules WHERE project_id = %s AND rule_id = ANY(%s)',
            (project, [rule_id]),
        )
        cover_plan = _plan(
            conn,
            'SELECT entity_key, min(photo_key) FROM memory_member_details '
            "WHERE entity_key = ANY(%s) AND role = 'cover' GROUP BY entity_key",
            ([memory],),
        )
    assert 'uq_exclusion_rules_rule_id' in rule_plan
    assert 'memory_member_details_pkey' in cover_plan
    assert 'Seq Scan' not in rule_plan + cover_plan
