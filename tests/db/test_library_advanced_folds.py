"""Chapter 5's folds against a real PostgreSQL (pending the wave run).

An exclusion decision, a stack pick, a memory's state and cover, and a memory's timeline are claims whose
outputs (``photo_exclusions``, ``photo_state.stack_pick_group``, ``entity_state``, ``memory_timelines``) are
written in the transaction of the claim: an undo reaches each of them, and a refold from the claims alone
gives the same rows. The two reads the folds added use their indexes.
"""

from __future__ import annotations

import asyncio
import json
import random
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _library_gf_seed import builder_for, library_photos, library_project
from _storage_seed import analyser

from src.db.repos.claims import load_entity_claims
from src.db.repos.gallery_state import create_machine_entity, store_entity_states, store_memberships
from src.db.repos.library_advanced_state import (
    load_generator_covers,
    load_rule_keys,
    store_memory_timelines,
)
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
    row = app_explain(conn, f'EXPLAIN (FORMAT JSON) {statement}', params).fetchone()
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
    assert 'pk_memory_member_details' in cover_plan
    assert 'Seq Scan' not in rule_plan + cover_plan


MEMORY_CLAIMS = 1_000
MEMORY_PHOTOS = 12
GENERATED = 6
"""Photos the generator's edges hold; a person adds and removes the others and these."""


def _member_act(project: uuid.UUID, memory: int, photo: int, draft_for: Any) -> Any:
    async def build(_session: Any, op_id: str) -> Any:
        return lambda _seen: [draft_for(op_id)]

    return asyncio.run(
        asyncio.wait_for(
            human.run_gallery_act(
                project,
                kind='annotate',
                params={},
                photo_keys=[photo],
                entity_keys=[memory],
                build_for=build,
            ),
            TIMEOUT_S,
        )
    )


def _memory_rows(pg: Any, memory: int) -> dict[str, Any]:
    return {
        'state': _all(
            pg,
            'SELECT name, state, cover_photo_key, member_count FROM entity_state WHERE entity_key = %s',
            memory,
        ),
        'members': _all(
            pg,
            'SELECT subject_key, source, position FROM membership_state WHERE entity_key = %s '
            'ORDER BY subject_key',
            memory,
        ),
        'timeline': _all(
            pg, 'SELECT timeline, revision FROM memory_timelines WHERE entity_key = %s', memory
        ),
    }


def test_a_thousand_random_memory_claims_rebuild_to_the_same_rows(pg) -> None:
    """A save, a title, a timeline, an added and a removed photo, a tenth of the operations undone: the
    entity state, the memberships and the timeline dropped and refolded from the claims and the
    generator's edges alone are the rows the writers left."""
    rng = random.Random(20261124)
    project = library_project(pg, 'memory-rebuild')
    photos = asyncio.run(library_photos(project, MEMORY_PHOTOS))
    memory = _memory(pg, project, photos[0])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        generator = analyser(conn, kind='memories', name='memory_generator')
        for photo in photos[:GENERATED]:
            conn.execute(
                'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                "analyser_id) VALUES (%s, %s, 'photo', %s, %s)",
                (memory, project, photo, generator),
            )

    async def refold_members() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await store_memberships(session, project, [(memory, p) for p in photos])

    asyncio.run(asyncio.wait_for(refold_members(), TIMEOUT_S))
    for i in range(MEMORY_CLAIMS):
        photo = rng.choice(photos)
        choice = rng.choice(('state', 'name', 'timeline', 'added', 'removed'))
        if choice == 'state':
            state = rng.choice(('suggested', 'saved', 'dismissed'))
            done = _entity_act(
                project, memory, lambda op, s=state: adv.memory_state_set(memory, state=s, op_id=op)
            )
        elif choice == 'name':
            done = _entity_act(
                project,
                memory,
                lambda op, n=f'name {i}': claim_builders_entity.entity_named(
                    memory, name=n, op_id=op
                ),
            )
        elif choice == 'timeline':
            done = _entity_act(
                project,
                memory,
                lambda op, n=i: adv.memory_timeline_set(memory, timeline={'n': n}, op_id=op),
            )
        elif choice == 'added':
            done = _member_act(
                project,
                memory,
                photo,
                lambda op, p=photo: claim_builders_entity.member_added(
                    memory, photo_key=p, photo_id='ab' * 16, op_id=op
                ),
            )
        else:
            done = _member_act(
                project,
                memory,
                photo,
                lambda op, p=photo: claim_builders_entity.member_removed(
                    memory, photo_key=p, photo_id='ab' * 16, op_id=op
                ),
            )
        if rng.random() < 0.1:
            _undo(project, done.op_id)

    before = _memory_rows(pg, memory)
    assert before['members'], 'the walk left the memory some photos'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM memory_timelines WHERE entity_key = %s', (memory,))
        conn.execute('DELETE FROM membership_state WHERE entity_key = %s', (memory,))
        conn.execute(
            "UPDATE entity_state SET name = NULL, state = 'suggested', cover_photo_key = NULL, "
            'member_count = 0 WHERE entity_key = %s',
            (memory,),
        )
    asyncio.run(asyncio.wait_for(refold_members(), TIMEOUT_S))
    _refold_entity(project, memory)
    assert _memory_rows(pg, memory) == before


def test_the_timeline_writer_of_one_library_writes_nothing_for_another_librarys_memory(pg) -> None:
    """Row-level security: the claims of a memory are invisible under another project's scope, so the
    writer called there has nothing to fold and leaves the first library's timeline as it is."""
    mine = library_project(pg, 'timeline-rls-a')
    theirs = library_project(pg, 'timeline-rls-b')
    (cover,) = asyncio.run(library_photos(mine, 1))
    memory = _memory(pg, mine, cover)
    _entity_act(
        mine, memory, lambda op: adv.memory_timeline_set(memory, timeline={'shots': [1]}, op_id=op)
    )
    sql = 'SELECT timeline, revision FROM memory_timelines WHERE entity_key = %s'
    assert _one(pg, sql, memory) == ({'shots': [1]}, 1)

    async def write_from_theirs() -> tuple[dict[int, list[Any]], int]:
        async with async_session_factory()() as session, project_tx(session, theirs):
            seen = await load_entity_claims(session, [memory])
            return seen, await store_memory_timelines(session, theirs, seen)

    seen, written = asyncio.run(asyncio.wait_for(write_from_theirs(), TIMEOUT_S))
    assert not any(seen.values())
    assert written == 0
    assert _one(pg, sql, memory) == ({'shots': [1]}, 1)
    assert _one(pg, 'SELECT count(*) FROM memory_timelines WHERE project_id = %s', theirs) == (0,)
