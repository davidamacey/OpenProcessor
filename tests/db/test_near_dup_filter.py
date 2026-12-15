"""The near-duplicate family of the item filter, the photo list's view and the card's groups, against
rows (15a 2.3, lane S5).

* ``near_dup_group`` keeps the items of a group (their own key at the item level, their photo's at
  the image level) and the photos of an image-level group;
* ``hide_near_duplicates`` hides only the non-representative dedup members of the current item run;
  the ``near_dup`` view of the photo list is the member test of the current image run;
* a superseded run, a leak group and another project's run never change an answer;
* the card's groups are one statement for the whole page;
* every statement reads the current run by ``uq_near_dup_runs_current`` and the members by
  ``pk_near_dup_members`` or ``ix_near_dup_members_group``, and holds no sequential scan of the
  member table. The rows tests read a small project of their own; the plan tests read the current runs
  of ``_vector_world``'s hundred thousand items (a pair group each), the planner left as it is.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import seed_items
from _research_seed import make_profile, make_project
from _site_plan import run_pg
from _vector_world import (
    WORLD_TABLES,
    _no_scan_of,
    new_project,
    search_world_seed,
    sync_spaces_catalog,
)
from fixtures.seed_cache import Seed
from sqlalchemy import text

from src.db.queries.item_filter import FilterScope, item_filter_sql, near_dups
from src.db.repos import near_dup as repo, photo_reads
from src.domain.item_filter import ItemFilter


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

    from src.domain.image_query import NearDupFilter

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return search_world_seed(conn)


PG_SEED = Seed(_seed, defer_foreign_keys=WORLD_TABLES)


OTHER_ITEMS = 40
PROJECT_ITEMS = 100
PAGE = 60
RUN_HISTORY = 5000


@dataclass
class Seeded:
    project: uuid.UUID
    photos: list[int]
    items: list[int]
    image_group: uuid.UUID
    leak_group: uuid.UUID
    item_group: uuid.UUID
    old_group: uuid.UUID
    other_project: uuid.UUID
    other_group: uuid.UUID
    other_items: list[int]
    item_of_photo: dict[int, int]

    def items_on(self, photos: list[int]) -> list[int]:
        return sorted(self.item_of_photo[p] for p in photos)


def _run(conn: psycopg.Connection[Any], project: uuid.UUID, level: str, status: str) -> uuid.UUID:
    profile = make_profile(conn, project, 'near_dup_profile')
    row = conn.execute(
        'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
        'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES '
        '(%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, '
        "CASE WHEN %s = 'building' THEN NULL ELSE now() END) RETURNING id",
        (project, level, 'full', status, '{}', 'frame', 'v1', *profile, status),
    ).fetchone()
    assert row is not None
    return row[0]


def _group(
    conn: psycopg.Connection[Any],
    run: uuid.UUID,
    members: list[int],
    purpose: str = 'dedup',
) -> uuid.UUID:
    """A group of ``members`` (the first is the representative); its lineage id."""
    row = conn.execute(
        'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
        'member_count, min_edge_cosine, min_cosine_to_rep) '
        'VALUES (%s, %s, gen_random_uuid(), %s, %s, 0.99, 0.99) RETURNING id, lineage_id',
        (run, purpose, members[0], len(members)),
    ).fetchone()
    assert row is not None
    group_id, lineage = row
    for position, member in enumerate(members):
        conn.execute(
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, '
            'is_representative, cosine_to_rep) VALUES (%s, %s, %s, %s, %s, 0.99)',
            (run, purpose, member, group_id, position == 0),
        )
    return lineage


def _keys(conn: psycopg.Connection[Any], table: str, column: str, project: uuid.UUID) -> list[int]:
    return [
        r[0]
        for r in conn.execute(
            f'SELECT {column} FROM {table} WHERE project_id = %s ORDER BY {column}',
            (project,),
        )
    ]


@pytest.fixture
def seeded(pg: PgDatabase) -> Seeded:
    """Project P (``PROJECT_ITEMS`` items, its own for each test): an image run (dedup group of photos
    0-2, leak group of photos 3-4), an item run (dedup group of items 10-12), a superseded image run
    (photos 20-21); project Q: its own item run over its own items."""
    sync_spaces_catalog(pg)
    project = new_project()
    other = new_project()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        seed_items(conn, project, PROJECT_ITEMS)
        seed_items(conn, other, OTHER_ITEMS)
        photos = _keys(conn, 'photos', 'photo_key', project)
        items = _keys(conn, 'items', 'item_key', project)
        other_items = _keys(conn, 'items', 'item_key', other)
        item_of_photo = {
            r[0]: r[1]
            for r in conn.execute(
                'SELECT photo_key, item_key FROM items WHERE project_id = %s', (project,)
            )
        }
        image_run = _run(conn, project, 'image', 'current')
        image_group = _group(conn, image_run, photos[0:3])
        leak_group = _group(conn, image_run, photos[3:5], 'leak')
        item_run = _run(conn, project, 'item', 'current')
        item_group = _group(conn, item_run, items[10:13])
        old_run = _run(conn, project, 'image', 'superseded')
        old_group = _group(conn, old_run, photos[20:22])
        other_run = _run(conn, other, 'item', 'current')
        other_group = _group(conn, other_run, other_items[0:2])
        for table in ('near_dup_runs', 'near_dup_groups', 'near_dup_members'):
            conn.execute(f'ANALYZE {table}')
    return Seeded(
        project, photos, items, image_group, leak_group, item_group, old_group,
        other, other_group, other_items, item_of_photo,
    )  # fmt: skip


def _items_statement(
    project: uuid.UUID, where: str, params: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    statement = text(
        f'SELECT s.item_key FROM item_state s WHERE s.project_id = :project AND {where} '
        'ORDER BY s.item_key'
    )
    return statement, {'project': project, **params}


def _item_keys(
    pg: PgDatabase, project: uuid.UUID, f: ItemFilter, *, named: uuid.UUID | None = None
) -> tuple[list[int], list[str]]:
    """``named`` is the project the filter's scope names; it defaults to the session's project."""
    sql = item_filter_sql(f, FilterScope(project_id=named or project))
    rows, plans = run_pg(pg, lambda s: s.execute(*_items_statement(project, sql.where, sql.params)))
    return [r.item_key for r in rows.all()], plans


def _photo_keys(
    pg: PgDatabase,
    project: uuid.UUID,
    where: str,
    params: dict[str, Any],
    *,
    page: int | None = None,
) -> Any:
    """The photos that pass ``where``; ``page`` reads one page of that many, as the photo list does
    (``LIMIT`` after the order), not the whole project."""
    statement = text(
        f'SELECT p.photo_key FROM photos p WHERE p.project_id = :project AND {where} '
        f'ORDER BY p.photo_key{" LIMIT :page" if page else ""}'
    )
    rows, plans = run_pg(
        pg, lambda s: s.execute(statement, {'project': project, 'page': page, **params})
    )
    return [r.photo_key for r in rows.all()], plans


def _hidden_items(pg: PgDatabase, project: uuid.UUID) -> tuple[list[int], list[str]]:
    rows, plans = run_pg(
        pg,
        lambda s: s.execute(*_items_statement(project, f'NOT ({near_dups.hidden_clause()})', {})),
    )
    return [r.item_key for r in rows.all()], plans


def test_hiding_removes_the_non_representatives_of_the_current_item_run_only(
    pg: PgDatabase, seeded: Seeded
) -> None:
    hidden, _ = _hidden_items(pg, seeded.project)
    assert hidden == seeded.items[11:13]
    shown, _ = run_pg(
        pg, lambda s: s.execute(*_items_statement(seeded.project, near_dups.hidden_clause(), {}))
    )
    shown_keys = [r.item_key for r in shown.all()]
    assert seeded.items[10] in shown_keys
    assert not set(seeded.items[11:13]) & set(shown_keys)
    assert len(shown_keys) == len(seeded.items) - 2


def test_a_project_never_hides_by_another_projects_run(pg: PgDatabase, seeded: Seeded) -> None:
    other_hidden, _ = _hidden_items(pg, seeded.other_project)
    assert other_hidden == seeded.other_items[1:2]
    assert not set(other_hidden) & set(seeded.items)


def test_an_item_of_a_project_with_no_run_is_never_hidden_even_by_foreign_members(
    pg: PgDatabase, seeded: Seeded
) -> None:
    """Project P's current item run lists a key of Q's item as a follower (data no writer makes):
    Q has no run of its own at that level here, so its item stays."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        quiet = new_project()
        seed_items(conn, quiet, 5)
        quiet_items = _keys(conn, 'items', 'item_key', quiet)
        run = conn.execute(
            'SELECT id FROM near_dup_runs WHERE project_id = %s AND level = %s '
            "AND status = 'current'",
            (seeded.project, 'item'),
        ).fetchone()
        assert run is not None
        group = conn.execute(
            'SELECT id FROM near_dup_groups WHERE run_id = %s', (run[0],)
        ).fetchone()
        assert group is not None
        conn.execute(
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, '
            "is_representative, cosine_to_rep) VALUES (%s, 'dedup', %s, %s, false, 0.9)",
            (run[0], quiet_items[0], group[0]),
        )
    hidden, _ = _hidden_items(pg, quiet)
    assert hidden == []


def test_a_group_filter_keeps_the_items_of_the_group_at_either_level(
    pg: PgDatabase, seeded: Seeded
) -> None:
    on_photos, _ = _item_keys(pg, seeded.project, ItemFilter(near_dup_group=seeded.image_group))
    assert on_photos == seeded.items_on(seeded.photos[0:3])  # one item per photo
    on_items, _ = _item_keys(pg, seeded.project, ItemFilter(near_dup_group=seeded.item_group))
    assert on_items == seeded.items[10:13]
    leak, _ = _item_keys(pg, seeded.project, ItemFilter(near_dup_group=seeded.leak_group))
    assert leak == seeded.items_on(seeded.photos[3:5])


def test_a_group_of_a_superseded_run_or_another_project_matches_nothing(
    pg: PgDatabase, seeded: Seeded
) -> None:
    old, _ = _item_keys(pg, seeded.project, ItemFilter(near_dup_group=seeded.old_group))
    assert old == []
    foreign, _ = _item_keys(pg, seeded.project, ItemFilter(near_dup_group=seeded.other_group))
    assert foreign == []
    assert (
        _item_keys(pg, seeded.other_project, ItemFilter(near_dup_group=seeded.image_group))[0] == []
    )


def test_the_photo_list_asks_a_group_of_its_own_photos_without_needing_items(
    pg: PgDatabase, seeded: Seeded
) -> None:
    translated = photo_reads.translate_filter(
        ItemFilter(near_dup_group=seeded.image_group),
        FilterScope(project_id=seeded.project),
        key='p.photo_key',
        photo='p',
    )
    assert translated.items == ''
    photos, _ = _photo_keys(pg, seeded.project, ' AND '.join(translated.photo), translated.params)
    assert photos == seeded.photos[0:3]


def test_the_group_names_its_bound_project_beside_row_level_security(
    pg: PgDatabase, seeded: Seeded
) -> None:
    """Under project P's own session (so its groups are visible), a filter whose scope names
    project Q matches nothing: the predicate is the bound project, not only the policy."""
    for group in (seeded.image_group, seeded.item_group, seeded.leak_group):
        wrong, _ = _item_keys(
            pg,
            seeded.project,
            ItemFilter(near_dup_group=group),
            named=seeded.other_project,
        )
        assert wrong == []
    translated = photo_reads.translate_filter(
        ItemFilter(near_dup_group=seeded.image_group),
        FilterScope(project_id=seeded.other_project),
        key='p.photo_key',
        photo='p',
    )
    photos, _ = _photo_keys(pg, seeded.project, ' AND '.join(translated.photo), translated.params)
    assert photos == []
    right, _ = _item_keys(pg, seeded.project, ItemFilter(near_dup_group=seeded.image_group))
    assert right == seeded.items_on(seeded.photos[0:3])


@pytest.mark.parametrize(
    ('view', 'expected'),
    [
        ('member', lambda s: [s.photos[1], s.photos[2]]),
        ('representative', lambda s: [s.photos[0]]),
    ],
)
def test_the_member_and_representative_views_follow_the_current_dedup_run(
    pg: PgDatabase, seeded: Seeded, view: NearDupFilter, expected: Any
) -> None:
    clause = near_dups.view_clause(view, key='p.photo_key', project='p.project_id')
    photos, _ = _photo_keys(pg, seeded.project, clause, {})
    assert photos == expected(seeded)


def test_the_none_and_collapsed_views_keep_the_ungrouped_and_the_leak_members(
    pg: PgDatabase, seeded: Seeded
) -> None:
    grouped = set(seeded.photos[0:3])
    none = near_dups.view_clause('none', key='p.photo_key', project='p.project_id')
    kept, _ = _photo_keys(pg, seeded.project, none, {})
    assert set(kept) == set(seeded.photos) - grouped
    assert seeded.photos[3] in kept  # a leak group is no duplicate group
    assert seeded.photos[20] in kept  # a superseded run groups nothing
    collapsed = near_dups.view_clause('collapsed', key='p.photo_key', project='p.project_id')
    one_per_group, _ = _photo_keys(pg, seeded.project, collapsed, {})
    assert set(one_per_group) == set(seeded.photos) - set(seeded.photos[1:3])


def test_the_cards_groups_are_one_read_with_the_dedup_and_the_leak_group_apart(
    pg: PgDatabase, seeded: Seeded
) -> None:
    keys = [*seeded.photos[0:6], seeded.photos[20]]
    found, plans = run_pg(pg, lambda s: repo.photo_groups(s, seeded.project, keys))
    assert len(plans) == 1, plans
    assert set(found) == set(seeded.photos[0:5])
    assert found[seeded.photos[0]]['dedup'] == repo.PhotoGroup(seeded.image_group, 3, True)
    assert found[seeded.photos[2]]['dedup'] == repo.PhotoGroup(seeded.image_group, 3, False)
    assert found[seeded.photos[4]] == {'leak': repo.PhotoGroup(seeded.leak_group, 2, False)}


def test_the_items_groups_are_one_read_of_the_current_item_run_by_their_keys(
    pg: PgDatabase, seeded: Seeded
) -> None:
    keys = [*seeded.items[8:15], *seeded.other_items]
    found, plans = run_pg(pg, lambda s: repo.item_groups(s, seeded.project, keys))
    assert len(plans) == 1, plans
    assert set(found) == set(seeded.items[10:13])
    assert found[seeded.items[10]] == repo.PhotoGroup(seeded.item_group, 3, True)
    assert found[seeded.items[12]] == repo.PhotoGroup(seeded.item_group, 3, False)
    other, _ = run_pg(pg, lambda s: repo.item_groups(s, seeded.other_project, seeded.items))
    assert other == {}


def test_the_cards_groups_of_another_project_are_never_read(pg: PgDatabase, seeded: Seeded) -> None:
    found, _ = run_pg(pg, lambda s: repo.photo_groups(s, seeded.other_project, seeded.photos))
    assert found == {}


# ---- plans: the current runs of the hundred thousand items, a pair group each ------------------------


@dataclass
class Sized:
    project: uuid.UUID
    photos: list[int]
    items: list[int]
    image_group: uuid.UUID


def _pair_groups(
    conn: psycopg.Connection[Any], run: uuid.UUID, table: str, key: str, project: uuid.UUID
) -> None:
    """A dedup group of every two consecutive ``key``s of the project's ``table`` rows, in ``run``."""
    conn.execute('DROP TABLE IF EXISTS bulk_pairs')
    conn.execute(
        'CREATE TEMP TABLE bulk_pairs AS SELECT key, min(key) OVER (PARTITION BY pair) AS rep, '
        'count(*) OVER (PARTITION BY pair) AS n FROM (SELECT '
        f'{key} AS key, (row_number() OVER (ORDER BY {key}) + 1) / 2 AS pair '  # nosec B608  fixed names
        f'FROM {table} WHERE project_id = %s) k',
        (project,),
    )
    conn.execute(
        'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, member_count, '
        "min_edge_cosine, min_cosine_to_rep) SELECT %s, 'dedup', gen_random_uuid(), rep, max(n), "
        '0.99, 0.99 FROM bulk_pairs GROUP BY rep',
        (run,),
    )
    conn.execute(
        'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
        "cosine_to_rep) SELECT %s, 'dedup', b.key, g.id, b.key = b.rep, 0.99 FROM bulk_pairs b "
        'JOIN near_dup_groups g ON g.run_id = %s AND g.representative_id = b.rep',
        (run, run),
    )
    conn.execute('DROP TABLE bulk_pairs')


@pytest.fixture(scope='module')
def sized(pg: PgDatabase, search_world: World) -> Sized:
    """The current image run and item run of the world's project, a pair group over every photo and
    every item; no test changes them."""
    project = search_world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        image_run = _run(conn, project, 'image', 'current')
        _pair_groups(conn, image_run, 'photos', 'photo_key', project)
        _pair_groups(
            conn, _run(conn, project, 'item', 'current'), 'item_state', 'item_key', project
        )
        # the history a library keeps: superseded runs far outnumber the current ones (another project's, so
        # the project under test keeps its own row counts)
        history_project = make_project(conn, f'history-{uuid.uuid4().hex[:8]}')
        profile = make_profile(conn, history_project, 'near_dup_profile')
        conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            'algorithm_version, profile_config_id, profile_revision, finished_at) '
            "SELECT %s, 'image', 'full', 'superseded', '{}'::jsonb, 'frame', 'v1', %s, %s, now() "
            'FROM generate_series(1, %s)',
            (history_project, *profile, RUN_HISTORY),
        )
        for table in ('near_dup_runs', 'near_dup_groups', 'near_dup_members'):
            conn.execute(f'ANALYZE {table}')
        group = conn.execute(
            'SELECT lineage_id FROM near_dup_groups WHERE run_id = %s ORDER BY representative_id LIMIT 1',
            (image_run,),
        ).fetchone()
        assert group is not None
        photos = _keys(conn, 'photos', 'photo_key', project)[:PAGE]
        items = _keys(conn, 'items', 'item_key', project)[:PAGE]
    return Sized(project, photos, items, group[0])


def _reads_the_run_and_members_by_key(plans: list[str]) -> None:
    assert any('uq_near_dup_runs_current' in p for p in plans), plans
    assert any('pk_near_dup_members' in p for p in plans), plans
    _no_scan_of(plans, 'public.near_dup_members')


def test_the_items_groups_read_the_run_and_members_by_their_keys(
    pg: PgDatabase, sized: Sized
) -> None:
    _, plans = run_pg(pg, lambda s: repo.item_groups(s, sized.project, sized.items))
    _reads_the_run_and_members_by_key(plans)


def test_the_hide_and_the_member_views_read_the_run_and_members_by_their_keys(
    pg: PgDatabase, sized: Sized
) -> None:
    _, hide_plans = _hidden_items(pg, sized.project)
    view = near_dups.view_clause('collapsed', key='p.photo_key', project='p.project_id')
    _, view_plans = _photo_keys(pg, sized.project, view, {}, page=PAGE)
    for plans in (hide_plans, view_plans):
        _reads_the_run_and_members_by_key(plans)


def test_a_group_filter_reads_the_group_by_its_lineage_and_its_members_by_the_group_index(
    pg: PgDatabase, sized: Sized
) -> None:
    _, plans = _item_keys(pg, sized.project, ItemFilter(near_dup_group=sized.image_group))
    assert any('ix_near_dup_groups_lineage' in p for p in plans), plans
    assert any('ix_near_dup_members_group' in p for p in plans), plans
    for table in ('near_dup_groups', 'near_dup_members'):
        _no_scan_of(plans, f'public.{table}')


def test_the_cards_groups_read_the_run_and_members_by_their_keys(
    pg: PgDatabase, sized: Sized
) -> None:
    _, plans = run_pg(pg, lambda s: repo.photo_groups(s, sized.project, sized.photos))
    _reads_the_run_and_members_by_key(plans)
