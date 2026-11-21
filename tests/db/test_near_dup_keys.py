"""The near-duplicate reads by integer key hold no sequential scan of a large table (15a 2.3, lane S5).

Pass rules, each on the ``EXPLAIN`` of the statement the repository sends (``_vector_world``'s plan
runner, the planner left as it is):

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
``_vector_world``'s hundred thousand items.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _research_seed import make_profile
from _vector_world import _no_scan_of, _plan_run

from src.db.repos import duplicate_verdicts, near_dup as repo, near_dup_export
from src.db.repos.vector_search import knn_by_keys
from src.db.repos.vector_stream import (
    client_side,
    items_by_keys_sql,
    items_of_photos_sql,
    read_items_by_keys,
    read_items_of_photos,
    read_vectors_by_keys,
    vectors_by_keys_sql,
)
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

GROUPS = 10_000
OLDER_GROUPS = 90_000
CORE_IMAGES = 2000
VERDICTS = 300
FILLER_CLAIMS = 100_000


def _seed_run(pg: PgDatabase, project: uuid.UUID) -> tuple[uuid.UUID, uuid.UUID]:
    """A current image run over the world's photos (the project's earlier runs are dropped first): groups
    of two consecutive photo keys."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM near_dup_runs WHERE project_id = %s', (project,))
        profile = make_profile(conn, project, 'near_dup_profile')
        row = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
            "'image', 'full', 'current', '{}'::jsonb, 'frame', 'v1', %s, %s, now()) "
            'RETURNING id',
            (project, *profile),
        ).fetchone()
        assert row is not None
        run_id = row[0]
        conn.execute(
            'WITH ks AS (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS r FROM photos '
            'WHERE project_id = %(project)s ORDER BY photo_key LIMIT %(n)s), '
            'g AS (INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
            "member_count, min_edge_cosine, min_cosine_to_rep) SELECT %(run)s, 'dedup', "
            'gen_random_uuid(), a.photo_key, 2, 0.99, 0.99 FROM ks a WHERE a.r %% 2 = 1 '
            'RETURNING id, representative_id) '
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
            "cosine_to_rep) SELECT %(run)s, 'dedup', g.representative_id, g.id, true, 1.0 FROM g "
            "UNION ALL SELECT %(run)s, 'dedup', b.photo_key, g.id, false, 0.99 FROM g "
            'JOIN ks a ON a.photo_key = g.representative_id JOIN ks b ON b.r = a.r + 1',
            {'project': project, 'n': 2 * GROUPS, 'run': run_id},
        )
        lineage = conn.execute(
            'SELECT lineage_id FROM near_dup_groups WHERE run_id = %s ORDER BY id DESC LIMIT 1',
            (run_id,),
        ).fetchone()
        # earlier runs of the project, so the current run is a tenth of the group table
        older = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
            "'image', 'full', 'superseded', '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
            (project, *profile),
        ).fetchone()
        assert older is not None
        conn.execute(
            'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
            "member_count, min_edge_cosine, min_cosine_to_rep) SELECT %s, 'dedup', "
            'gen_random_uuid(), photo_key, 2, 0.99, 0.99 FROM photos WHERE project_id = %s '
            'ORDER BY photo_key LIMIT %s',
            (older[0], project, OLDER_GROUPS),
        )
        for table in ('near_dup_runs', 'near_dup_groups', 'near_dup_members'):
            conn.execute(f'ANALYZE {table}')
    assert lineage is not None
    return run_id, lineage[0]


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
        # the project's other claims, which its verdict index leaves out and a scan of the project
        # or of the claim key must read through
        conn.execute(
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
            "subject_crop_id, subject_bbox, subject_frame) SELECT %s, 'human', 'api', 'class_set', "
            "'item', (SELECT min(photo_key) FROM photos WHERE project_id = %s), "
            "gen_random_uuid(), '{0.1,0.1,0.5,0.5}'::real[], 1 FROM generate_series(1, %s)",
            (project, project, FILLER_CLAIMS),
        )
        conn.execute('ANALYZE claims')
    return verdict_id, *pair


def test_the_group_page_reads_the_run_index_with_no_sort(
    pg: PgDatabase, search_world: World
) -> None:
    run_id, _ = _seed_run(pg, search_world.project)

    async def call(session: Any) -> Any:
        return await repo.page_groups(
            session, run_id, purpose='dedup', min_size=2, has_holdout=None, after=None, limit=50
        )

    page, plans = _plan_run(pg, call)
    assert len(page) == 50
    assert any('ix_near_dup_groups_run' in p for p in plans), plans
    assert not any('Sort' in p for p in plans), plans
    _no_scan_of(plans, 'public.near_dup_groups')


def test_a_deep_group_page_starts_its_index_range_at_the_cursor(
    pg: PgDatabase, search_world: World
) -> None:
    """``after`` is the ``(size, lineage)`` of the page's last row: the index condition holds
    ``member_count <= size`` (the OR of the keyset is not one), so the range starts at the cursor."""
    run_id, _ = _seed_run(pg, search_world.project)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        lineage = conn.execute(
            'SELECT lineage_id FROM near_dup_groups WHERE run_id = %s ORDER BY member_count DESC, '
            'lineage_id OFFSET 49 LIMIT 1',
            (run_id,),
        ).fetchone()
    assert lineage is not None

    async def call(session: Any) -> Any:
        return await repo.page_groups(
            session, run_id, purpose='dedup', min_size=2, has_holdout=None,
            after=(2, lineage[0]), limit=50,
        )  # fmt: skip

    page, plans = _plan_run(pg, call)
    assert len(page) == 50
    assert all(g.lineage_id > lineage[0] for g in page)
    assert any('ix_near_dup_groups_run' in p for p in plans), plans
    assert any('member_count <= 2' in p for p in plans), plans
    assert not any('Sort' in p for p in plans), plans


def test_a_groups_members_use_their_indexes(pg: PgDatabase, search_world: World) -> None:
    run_id, lineage = _seed_run(pg, search_world.project)

    async def call(session: Any) -> Any:
        return await repo.group_with_members(session, run_id, lineage, 'dedup')

    group, plans = _plan_run(pg, call)
    assert group is not None
    assert len(group[1]) == 2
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


def _world_keys(pg: PgDatabase, project: uuid.UUID) -> tuple[list[int], list[int]]:
    """The item keys and photo keys of the world's first 199 items (the keys are global
    identities, so they never start at 1)."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_key, photo_key FROM item_state WHERE project_id = %s '
            'ORDER BY item_key LIMIT 199',
            (project,),
        ).fetchall()
    return [r[0] for r in rows], sorted({r[1] for r in rows})


def _copy_plan(pg: PgDatabase, sql: str, bound: dict[str, Any]) -> str:
    """The plan of the SELECT a binary COPY wraps (a COPY has no plan of its own)."""
    statement, values = client_side(sql[len('COPY (') : sql.rindex(') TO STDOUT')], bound)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return '\n'.join(r[0] for r in conn.execute(f'EXPLAIN {statement}', values).fetchall())


def _read_as_project(project: uuid.UUID, call: Any) -> Any:
    async def run() -> Any:
        async with async_session_factory()() as session, project_tx(session, project):
            return await call(session)

    return asyncio.run(run())


def test_the_vector_reads_by_key_never_scan_the_vector_table(
    pg: PgDatabase, search_world: World
) -> None:
    table, dim = search_world.item_space.vector_table, search_world.dim
    item_keys, photo_keys = _world_keys(pg, search_world.project)

    async def call(session: Any) -> Any:
        vectors = await read_vectors_by_keys(
            session, search_world.project, table=table, dim=dim, keys=item_keys
        )
        items = await read_items_of_photos(
            session, search_world.project, table=table, dim=dim, photo_keys=photo_keys
        )
        return vectors, items

    vectors, items = _read_as_project(search_world.project, call)
    assert vectors
    assert items
    for sql in (vectors_by_keys_sql(table), items_of_photos_sql(table)):
        bound = {'stream_project': search_world.project, 'stream_keys': item_keys}
        _no_scan_of([_copy_plan(pg, sql, bound)], table)


def test_the_items_by_key_walk_item_state_and_the_vector_table_by_their_primary_keys(
    pg: PgDatabase, search_world: World
) -> None:
    table, dim = search_world.item_space.vector_table, search_world.dim
    item_keys, _ = _world_keys(pg, search_world.project)

    items = _read_as_project(
        search_world.project,
        lambda s: read_items_by_keys(
            s, search_world.project, table=table, dim=dim, item_keys=item_keys
        ),
    )
    assert items
    assert [i.item_key for i in items] == sorted(i.item_key for i in items)
    plan = _copy_plan(
        pg,
        items_by_keys_sql(table),
        {'stream_project': search_world.project, 'stream_keys': item_keys},
    )
    assert 'pk_item_state' in plan, plan
    for scanned in (table, 'public.item_state'):
        _no_scan_of([plan], scanned)


def test_the_member_wire_ids_read_the_photo_and_item_primary_keys(
    pg: PgDatabase, search_world: World
) -> None:
    item_keys, photo_keys = _world_keys(pg, search_world.project)

    async def call(session: Any) -> Any:
        photos = await repo.member_wire_ids(session, search_world.project, 'image', photo_keys)
        items = await repo.member_wire_ids(session, search_world.project, 'item', item_keys)
        return photos, items

    (photos, items), plans = _plan_run(pg, call)
    assert photos
    assert items
    assert len(plans) == 2, plans
    assert 'pk_photos' in plans[0], plans[0]
    assert 'pk_items' in plans[1], plans[1]
    for scanned in ('public.photos', 'public.items'):
        _no_scan_of(plans, scanned)


def test_the_member_facts_read_items_and_photos_by_their_keys(
    pg: PgDatabase, search_world: World
) -> None:
    item_keys, photo_keys = _world_keys(pg, search_world.project)

    async def call(session: Any) -> Any:
        items = await repo.member_facts(session, search_world.project, 'item', item_keys)
        photos = await repo.member_facts(session, search_world.project, 'image', photo_keys)
        return items, photos

    (items, photos), plans = _plan_run(pg, call)
    assert items
    assert photos
    assert len(plans) == 2, plans
    assert 'pk_item_state' in plans[0], plans[0]
    assert 'pk_photos' in plans[1], plans[1]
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
    assert 'pk_image_contents' in plans[1], plans[1]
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
