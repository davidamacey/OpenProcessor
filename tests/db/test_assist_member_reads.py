"""What an assist target and the auto-label loop read from the record (pending the wave run: needs
PostgreSQL 18).

A small project pins the answers of ``member_reads`` (a filter's members and an explicit list, with the
holdout and the set-aside items counted apart) and of ``loop_partition_reads`` (a pinned partition's
roots, their members with the lock rule's state, and the cluster each item is in). The statements'
plans are in ``tests/db/test_loop_partition_plans.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project as new_project_row, seed_items
from _research_seed import add_cluster, add_membership, make_identity, make_partition, primary_field

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import to_wire
from src.services.curation.assist.member_reads import crop_members, filter_members
from src.services.curation.assist_loop.partition import (
    NoServingPartitionError,
    PartitionReader,
    PartitionScope,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

CASES = (
    'plain_a',
    'plain_b',
    'person',
    'import',
    'validated',
    'held',
    'shelved',
    'review',
    'other',
    'solo',
)


class World:
    """Ten items: two clusters of the pinned partition (``a``: the first eight, ``b``: ``other``,
    ``solo``), one ``review`` member, and the states the lock rule tells apart."""

    def __init__(self) -> None:
        self.project = uuid.UUID(int=0)
        self.wire: dict[str, str] = {}
        self.key: dict[str, int] = {}
        self.partition = uuid.UUID(int=0)
        self.uid_a = uuid.UUID(int=0)
        self.uid_b = uuid.UUID(int=0)


@pytest.fixture
def world(pg: PgDatabase) -> Iterator[World]:
    w = World()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        w.project = new_project_row(conn)
        seed_items(conn, w.project, len(CASES))
        rows = conn.execute(
            'SELECT item_key, crop_id FROM item_state WHERE project_id = %s ORDER BY item_key',
            (w.project,),
        ).fetchall()
        conn.execute(
            "UPDATE item_state SET class_source = 'item_proposal', class_validated = false, "
            'holdout = false, excluded = false, class_id = NULL WHERE project_id = %s',
            (w.project,),
        )
        for case, (key, crop) in zip(CASES, rows, strict=True):
            w.key[case], w.wire[case] = key, to_wire(crop)

        def state(case: str, **columns: Any) -> None:
            sets = ', '.join(f'{c} = %s' for c in columns)
            conn.execute(
                f'UPDATE item_state SET {sets} WHERE item_key = %s',
                (*columns.values(), w.key[case]),
            )

        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)', (w.project,)
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "VALUES (%s, 1, 'Widget', 'widget')",
            (w.project,),
        )
        klass = (1,)
        state('person', class_source='human', class_id=klass[0])
        state('import', class_source='external_label', class_validated=True, class_id=klass[0])
        state('validated', class_source='vlm', class_validated=True, class_id=klass[0])
        state('held', holdout=True)
        state('shelved', excluded=True)
        w.partition = make_partition(conn, w.project, status='ready')
        w.uid_a, w.uid_b = make_identity(conn, w.project), make_identity(conn, w.project)
        add_cluster(conn, w.partition, w.uid_a, display_no=3)
        add_cluster(conn, w.partition, w.uid_b, display_no=7)
        for case in CASES:
            if case in ('other', 'solo'):
                add_membership(conn, w.partition, w.key[case], w.uid_b)
            elif case == 'review':
                conn.execute(
                    'INSERT INTO cluster_memberships (partition_id, subject_key, cluster_uid, '
                    "state) VALUES (%s, %s, %s, 'review')",
                    (w.partition, w.key[case], w.uid_a),
                )
            else:
                add_membership(conn, w.partition, w.key[case], w.uid_a)
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, pending_partition_id, updated_by) VALUES (%s, 'item', 'class', "
            "%s, %s, %s, 'test')",
            (w.project, primary_field(conn, w.project), w.partition, w.partition),
        )
        slug = conn.execute('SELECT slug FROM projects WHERE id = %s', (w.project,)).fetchone()
        assert slug is not None
    record = replace(new_project_record(slug[0], base_curation_config()), id=w.project)
    with bind_project(record):
        yield w


@asynccontextmanager
async def _sessions(w: World) -> AsyncIterator[Any]:
    async with async_session_factory()() as session, project_tx(session, w.project) as scoped:
        yield scoped


def _reader(w: World) -> PartitionReader:
    return PartitionReader(lambda: _sessions(w), project=w.project, partition_id=w.partition)


@pytest.mark.asyncio
async def test_a_filter_names_its_visible_members_and_counts_the_holdout_and_the_shelved(
    world: World,
) -> None:
    found = await filter_members(ItemFilter(cluster_uids=[world.uid_a]))

    assert found.ids == sorted(
        world.wire[c] for c in ('plain_a', 'plain_b', 'person', 'import', 'validated', 'review')
    )
    assert (found.holdout, found.excluded) == (1, 1)
    assert found.named == len(found.ids) + 2


@pytest.mark.asyncio
async def test_explicit_ids_keep_the_callers_order_and_count_what_is_left_out(
    world: World,
) -> None:
    asked = [
        world.wire['solo'],
        world.wire['held'],
        world.wire['plain_a'],
        uuid.uuid4().hex,
        'not-an-id',
        world.wire['shelved'],
    ]

    found = await crop_members(asked)

    assert found.ids == [world.wire['solo'], world.wire['plain_a']]
    assert (found.holdout, found.excluded, found.not_found) == (1, 1, 2)
    assert found.keys == {
        world.wire['solo']: world.key['solo'],
        world.wire['plain_a']: world.key['plain_a'],
    }


@pytest.mark.asyncio
async def test_the_survey_counts_members_and_the_eligible_ones_of_each_root(world: World) -> None:
    survey = await _reader(world).survey(PartitionScope(cluster_uids=None, min_root_size=1))

    # a: 7 assigned (the review member is in no root); eligible: not validated, not a person's,
    # not held out, not set aside
    assert [(s.key, s.members, s.eligible) for s in survey] == [('r3', 7, 2), ('r7', 2, 2)]
    named = await _reader(world).survey(
        PartitionScope(cluster_uids=[str(world.uid_b), str(uuid.uuid4())], min_root_size=1)
    )
    assert [s.key for s in named] == ['r7']
    big = await _reader(world).survey(PartitionScope(cluster_uids=None, min_root_size=3))
    assert [s.key for s in big] == ['r3']


@pytest.mark.asyncio
async def test_a_snapshot_gives_each_member_the_state_the_lock_rule_gives(world: World) -> None:
    (root,) = await _reader(world).snapshots(
        PartitionScope(cluster_uids=[str(world.uid_a)], min_root_size=1)
    )

    states = {m.crop_id: m.state for m in root.members}
    assert states == {
        world.wire['plain_a']: 'eligible',
        world.wire['plain_b']: 'eligible',
        world.wire['person']: 'locked',
        world.wire['import']: 'locked',
        world.wire['validated']: 'locked',
        world.wire['held']: 'holdout',
        world.wire['shelved']: 'excluded',
    }
    assert [m.crop_id for m in root.members] == sorted(states)
    truth = {m.crop_id for m in root.members if m.truth}
    assert truth == {world.wire['person'], world.wire['import']}, (
        'a class an automated writer validated is locked but is not evidence'
    )
    person = next(m for m in root.members if m.crop_id == world.wire['person'])
    assert person.class_name == 'Widget'


@pytest.mark.asyncio
async def test_root_of_names_the_cluster_of_the_pinned_partition_and_skips_review_members(
    world: World,
) -> None:
    got = await _reader(world).root_of(
        [
            world.wire['plain_a'],
            world.wire['solo'],
            world.wire['review'],
            uuid.uuid4().hex,
        ]
    )

    assert got == {world.wire['plain_a']: 'r3', world.wire['solo']: 'r7'}


@pytest.mark.asyncio
async def test_a_reader_bound_to_another_partition_finds_none_of_the_items(world: World) -> None:
    stranger = PartitionReader(
        lambda: _sessions(world), project=world.project, partition_id=uuid.uuid4()
    )

    assert await stranger.survey(PartitionScope(cluster_uids=None, min_root_size=1)) == []
    assert await stranger.root_of([world.wire['plain_a']]) == {}


@pytest.mark.asyncio
async def test_a_project_pins_the_partition_it_serves(world: World) -> None:
    reader = PartitionReader(lambda: _sessions(world), project=world.project)

    assert await reader.pin() == world.partition


@pytest.mark.asyncio
async def test_a_project_serving_no_partition_cannot_pin(world: World) -> None:
    other = uuid.uuid4()

    @asynccontextmanager
    async def sessions() -> AsyncIterator[Any]:
        async with async_session_factory()() as session, project_tx(session, other) as scoped:
            yield scoped

    with pytest.raises(NoServingPartitionError):
        await PartitionReader(sessions, project=other).pin()
