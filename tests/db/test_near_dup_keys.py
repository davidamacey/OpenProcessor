"""The near-duplicate reads by integer key hold no sequential scan of a large table (15a 2.3, lane S5).

Pass rules, each on the ``EXPLAIN`` of the statement the repository sends (``_vector_world``'s plan
runner, the planner set as ``test_vector_search.py`` sets it):

* the group page and the members of one group read ``near_dup_groups`` by ``ix_near_dup_groups_run``
  and ``near_dup_members`` by ``ix_near_dup_members_group`` (the keys of the current run);
* the export's dedup seats turn wire ids into photo keys through ``uq_photos_image_id``;
* the vector reads by key (``read_vectors_by_keys``, ``read_items_of_photos``, ``read_items_by_keys``)
  and the batched kNN by key (``knn_by_keys``, item target) never scan the vector table; the items
  by key also walk ``item_state`` by its primary key;
* the member keys turn into wire ids by the photo and item primary keys (``member_wire_ids``), and
  the core level's keys and image ids by ``uq_image_contents_image`` and the content primary key
  (``core_keys``, ``core_image_ids``);
* a group member's facts read ``item_state`` and ``photos`` by their primary keys
  (``member_facts``), and the count of members with no vector probes the vector table by its
  primary key (``count_without_vector``);
* the three verdict reads (the page, the find by verdict id, the live verdicts of a pair) walk
  ``ix_claims_dup_verdict`` and never scan ``claims``.

The gate runs these at the chapter's size on the ten-million seed (lane GS); here the seed is
``_vector_world``'s two thousand items.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _vector_world import _no_scan_of, _plan_run

from src.db.repos import duplicate_verdicts, near_dup as repo, near_dup_export
from src.db.repos.vector_search import knn_by_keys
from src.db.repos.vector_stream import (
    read_items_by_keys,
    read_items_of_photos,
    read_vectors_by_keys,
)
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'bound_async_engine')]

GROUPS = 400
CORE_IMAGES = 2000
VERDICTS = 300


def _seed_run(pg: PgDatabase, project: uuid.UUID) -> tuple[uuid.UUID, uuid.UUID]:
    """A current image run over the world's photos: groups of two consecutive photo keys."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        run_id = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            "algorithm_version) VALUES (%s, 'image', 'full', 'current', '{}'::jsonb, 'frame', 'v1') "
            'RETURNING id',
            (project,),
        ).fetchone()
        assert run_id is not None
        run_id = run_id[0]
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, 2 * GROUPS),
            )
        ]
        lineage = None
        for first, second in zip(keys[::2], keys[1::2], strict=True):
            row = conn.execute(
                'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
                "member_count, min_edge_cosine, min_cosine_to_rep) VALUES (%s, 'dedup', "
                'gen_random_uuid(), %s, 2, 0.99, 0.99) RETURNING id, lineage_id',
                (run_id, first),
            ).fetchone()
            assert row is not None
            group_id, lineage = row
            conn.execute(
                'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, '
                "is_representative, cosine_to_rep) VALUES (%s, 'dedup', %s, %s, true, 1.0), "
                "(%s, 'dedup', %s, %s, false, 0.99)",
                (run_id, first, group_id, run_id, second, group_id),
            )
        for table in ('near_dup_runs', 'near_dup_groups', 'near_dup_members', 'photos'):
            conn.execute(f'ANALYZE {table}')
    assert lineage is not None
    return run_id, lineage


def _seed_verdicts(pg: PgDatabase, project: uuid.UUID) -> tuple[uuid.UUID, str, str]:
    """``VERDICTS`` live image verdicts on pairs of the world's photos; the last one's id and pair."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        images = [
            to_wire(r[0])
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, 2 * VERDICTS),
            )
        ]
        verdict_id = uuid.uuid4()
        pair = ('', '')
        for first, second in zip(images[::2], images[1::2], strict=True):
            verdict_id, pair = uuid.uuid4(), (first, second)
            payload = {'id': str(verdict_id), 'level': 'image', 'decision': 'same'}
            conn.execute(
                'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, '
                "subject_crop_id, subject_pair_id, payload) VALUES (%s, 'human', 'api', "
                "'duplicate_verdict', 'pair', %s, %s, %s::jsonb)",
                (project, uuid.UUID(first), uuid.UUID(second), json.dumps(payload)),
            )
        conn.execute('ANALYZE claims')
    return verdict_id, *pair


def test_the_group_page_and_a_groups_members_use_their_indexes(
    pg: PgDatabase, search_world: World
) -> None:
    run_id, lineage = _seed_run(pg, search_world.project)

    async def call(session: Any) -> Any:
        page = await repo.page_groups(
            session, run_id, purpose='dedup', min_size=2, has_holdout=None, after=None, limit=50
        )
        group = await repo.group_with_members(session, run_id, lineage, 'dedup')
        return page, group

    (page, group), plans = _plan_run(pg, call)
    assert len(page) == 50
    assert group is not None
    assert len(group[1]) == 2
    assert any('ix_near_dup_groups_run' in p for p in plans), plans
    assert any('ix_near_dup_members_group' in p for p in plans), plans
    for table in ('near_dup_groups', 'near_dup_members'):
        _no_scan_of(plans, f'public.{table}')


def test_the_export_seats_turn_wire_ids_into_keys_by_the_photo_index(
    pg: PgDatabase, search_world: World
) -> None:
    run_id, _ = _seed_run(pg, search_world.project)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        images = [
            to_wire(r[0])
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 40',
                (search_world.project,),
            )
        ]

    seats, plans = _plan_run(pg, lambda s: near_dup_export.dedup_seats(s, run_id, images))
    assert set(seats) == set(images)
    assert any('uq_photos_image_id' in p for p in plans), plans
    for table in ('photos', 'near_dup_members'):
        _no_scan_of(plans, f'public.{table}')


def test_the_vector_reads_by_key_never_scan_the_vector_table(
    pg: PgDatabase, search_world: World
) -> None:
    table, dim = search_world.item_space.vector_table, search_world.dim
    keys = list(range(1, 200))

    async def call(session: Any) -> Any:
        vectors = await read_vectors_by_keys(
            session, search_world.project, table=table, dim=dim, keys=keys
        )
        items = await read_items_of_photos(
            session, search_world.project, table=table, dim=dim, photo_keys=keys
        )
        return vectors, items

    (vectors, items), plans = _plan_run(pg, call)
    assert vectors
    assert items
    _no_scan_of(plans, table)


def test_the_items_by_key_walk_item_state_and_the_vector_table_by_their_primary_keys(
    pg: PgDatabase, search_world: World
) -> None:
    table, dim = search_world.item_space.vector_table, search_world.dim
    keys = list(range(1, 200))

    items, plans = _plan_run(
        pg,
        lambda s: read_items_by_keys(s, search_world.project, table=table, dim=dim, item_keys=keys),
    )
    assert items
    assert [i.item_key for i in items] == sorted(i.item_key for i in items)
    for scanned in (table, 'public.item_state'):
        _no_scan_of(plans, scanned)


def test_the_member_wire_ids_read_the_photo_and_item_primary_keys(
    pg: PgDatabase, search_world: World
) -> None:
    keys = list(range(1, 200))

    async def call(session: Any) -> Any:
        photos = await repo.member_wire_ids(session, search_world.project, 'image', keys)
        items = await repo.member_wire_ids(session, search_world.project, 'item', keys)
        return photos, items

    (photos, items), plans = _plan_run(pg, call)
    assert photos
    assert items
    assert len(plans) == 2, plans
    assert 'photos_pkey' in plans[0], plans[0]
    assert 'items_pkey' in plans[1], plans[1]
    for scanned in ('public.photos', 'public.items'):
        _no_scan_of(plans, scanned)


def test_the_member_facts_read_items_and_photos_by_their_keys(
    pg: PgDatabase, search_world: World
) -> None:
    keys = list(range(1, 200))

    async def call(session: Any) -> Any:
        items = await repo.member_facts(session, search_world.project, 'item', keys)
        photos = await repo.member_facts(session, search_world.project, 'image', keys)
        return items, photos

    (items, photos), plans = _plan_run(pg, call)
    assert items
    assert photos
    assert len(plans) == 2, plans
    assert 'item_state_pkey' in plans[0], plans[0]
    assert 'photos_pkey' in plans[1], plans[1]
    for scanned in ('public.item_state', 'public.photos'):
        _no_scan_of(plans, scanned)


def test_the_count_without_vector_probes_the_vector_table_by_its_primary_key(
    pg: PgDatabase, search_world: World
) -> None:
    """The world has no frame space: the photo count probes the item vector table, which is the
    same plan shape (the project's photos, each probed on a vector primary key)."""
    table = search_world.item_space.vector_table

    async def call(session: Any) -> Any:
        items = await repo.count_without_vector(
            session, search_world.project, 'item', table, cap=100_000
        )
        photos = await repo.count_without_vector(
            session, search_world.project, 'image', table, cap=100_000
        )
        return items, photos

    (items, photos), plans = _plan_run(pg, call)
    assert (items, photos) >= (0, 0)
    assert len(plans) == 2, plans
    for scanned in (table, 'public.item_state', 'public.photos'):
        _no_scan_of(plans, scanned)


def _seed_core_images(pg: PgDatabase) -> tuple[list[str], list[int]]:
    """``CORE_IMAGES`` content rows of the core global index (no project) under a private prefix."""
    prefix = f'plan-{uuid.uuid4().hex[:8]}-'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'INSERT INTO image_contents (project_id, imohash, image_id, image_path, size_bytes) '
            "SELECT NULL, md5(%s || g::text), %s || g::text, '/up/' || g::text, 1 "
            'FROM generate_series(1, %s) g RETURNING image_id, id',
            (prefix, prefix, CORE_IMAGES),
        ).fetchall()
        conn.execute('ANALYZE image_contents')
    return [r[0] for r in rows][:100], [r[1] for r in rows][:100]


def test_the_core_keys_walk_the_image_unique_index_and_the_content_primary_key(
    pg: PgDatabase,
) -> None:
    image_ids, keys = _seed_core_images(pg)

    async def call(session: Any) -> Any:
        by_image = await repo.core_keys(session, image_ids)
        by_key = await repo.core_image_ids(session, keys)
        return by_image, by_key

    (by_image, by_key), plans = _plan_run(pg, call)
    assert sorted(by_image.values()) == sorted(keys)
    assert sorted(by_key.values()) == sorted(image_ids)
    assert len(plans) == 2, plans
    assert 'uq_image_contents_image' in plans[0], plans[0]
    assert 'image_contents_pkey' in plans[1], plans[1]
    _no_scan_of(plans, 'public.image_contents')


def test_the_batched_item_knn_by_key_never_scans_the_vector_table(
    pg: PgDatabase, search_world: World
) -> None:
    table = search_world.item_space.vector_table
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_key, photo_key FROM item_state WHERE project_id = %s '
            'ORDER BY item_key LIMIT 40',
            (search_world.project,),
        ).fetchall()
    keys, scope = [r[0] for r in rows], [r[1] for r in rows]

    neighbours, plans = _plan_run(
        pg,
        lambda s: knn_by_keys(
            s, search_world.project, table=table, keys=keys, k=5, target=Target.ITEM, scope=scope
        ),
        settings=('enable_seqscan = off', 'enable_sort = off'),
    )
    assert neighbours
    _no_scan_of(plans, table)


def test_the_verdict_reads_walk_the_verdict_index(pg: PgDatabase, search_world: World) -> None:
    project = search_world.project
    verdict_id, first, second = _seed_verdicts(pg, project)

    async def call(session: Any) -> Any:
        page = await duplicate_verdicts.page_verdicts(session, project, level='image', limit=50)
        found = await duplicate_verdicts.find_verdict(session, project, verdict_id)
        pair = await duplicate_verdicts.verdicts_of_pair(
            session, project, level='image', first=first, second=second
        )
        return page, found, pair

    (page, found, pair), plans = _plan_run(pg, call)
    assert len(page) == 50
    assert found is not None
    assert found.verdict_id == verdict_id
    assert [v.verdict_id for v in pair] == [verdict_id]
    verdict_plans = [p for p in plans if 'claims' in p]
    assert len(verdict_plans) == 3, plans
    for plan in verdict_plans:
        assert 'ix_claims_dup_verdict' in plan, plan
    _no_scan_of(plans, 'public.claims')
