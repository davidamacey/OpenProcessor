"""The VLM work list on the record: its statements and what they pick (pending the wave run: needs PostgreSQL 18).

Plans at library size: a project of 100,000 items with a vector for four in five, a VLM opinion on a
tenth of them and another project's rows beside (``_vector_world.search_world``, the planner left at its
defaults, so a real sequential scan shows). Pass rule per statement: ``pending_ids``, ``crop_sources``
and the label batch's ``sendable_crop_ids`` hold no ``Seq Scan`` on ``item_state``, ``items``,
``photos``, ``class_opinions`` or the vector table, and the anti-join of ``pending_ids`` names the
``class_opinions`` primary key. ``crops_since`` reads a table of a few rows per hour (primary-key
prefix ``project_id``) and has no plan test. A second, small project pins what the statement picks.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import new_project as new_project_row, seed_items
from _vector_world import (
    WORLD_TABLES,
    World,
    _bare,
    _plan_run,
    _Session,
    search_world_seed,
    world_from_handle,
)
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter import FilterScope, FilterSql, item_filter_sql
from src.db.repos import photo_reads, vlm_work
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

CUTOFF = datetime.now(UTC) - timedelta(hours=24)
BIG_TABLES = ('item_state', 'items', 'photos', 'class_opinions')


def _seed(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """A VLM opinion on a tenth of the project's items: one in two of them matched, the rest empty."""
    handle = search_world_seed(conn)
    project = uuid.UUID(handle['project'])
    analyser = seed.analyser(conn, 'vlm', 'plan-vlm')
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        "class_name, empty_reason, created_at) SELECT item_key, project_id, 'vlm', %s, "
        "CASE WHEN item_key %% 20 = 0 THEN 'matched' ELSE 'empty' END, "
        "CASE WHEN item_key %% 20 = 0 THEN 'car' END, "
        "CASE WHEN item_key %% 20 <> 0 THEN 'no_answer' END, now() "
        'FROM item_state WHERE project_id = %s AND item_key %% 10 = 0',
        (analyser, project),
    )
    # the storage key the file routes read (a root of the storage layout)
    conn.execute(
        "UPDATE photos SET storage_key = 'source/source_root/' || photo_key || '.jpg' "
        'WHERE project_id = %s',
        (project,),
    )
    conn.execute('ANALYZE class_opinions')
    return handle


PG_SEED = Seed(_seed, defer_foreign_keys=(*WORLD_TABLES, 'class_opinions'))


@pytest.fixture(scope='module')
def opinions(pg: PgDatabase) -> World:
    return world_from_handle(seed_handle(pg, PG_SEED))


def _no_scan_of(plans: list[str], table: str) -> None:
    """No sequential scan of ``table`` (a bare name, or ``schema.name`` for a vector table)."""
    bare = table.rsplit('.', maxsplit=1)[-1]
    for plan in plans:
        assert f'Seq Scan on {bare}' not in plan, plan


class _Mapped:
    """The ``mappings()`` the one-statement crop read calls, over the plan session's rows."""

    def __init__(self, rows: Any) -> None:
        self._rows = rows

    def mappings(self) -> list[dict[str, Any]]:
        return list(self._rows._rows)


class _MappingSession(_Session):
    async def execute(self, statement: Any, params: Any = None) -> Any:
        return _Mapped((await super().execute(statement, params))._rows)


def _scope(world: World) -> FilterScope:
    return FilterScope(
        item_vector_table=world.item_space.vector_table, item_space_id=world.item_space.id
    )


def test_pending_ids_reads_the_state_in_key_order_and_anti_joins_the_opinion_key(
    pg: PgDatabase, opinions: World
) -> None:
    embedded = item_filter_sql(ItemFilter(embedding_state=['embedded']), _scope(opinions))

    async def run(session: Any) -> Any:
        return await vlm_work.pending_ids(
            session,
            opinions.project,
            after=0,
            limit=64,
            busy=[uuid.uuid4().hex for _ in range(30)],
            scope=FilterSql('', {}),
            embedded=embedded,
            classifier_sources=['det_model'],
            skip_conf=0.8,
            retry_cutoff=CUTOFF,
        )

    ids, plans = _plan_run(pg, run)
    assert len(ids) == 64
    plan = plans[-1]
    for table in BIG_TABLES:
        _no_scan_of(plans, table)
    _no_scan_of(plans, opinions.item_space.vector_table)
    assert 'pk_class_opinions' in plan, plan
    assert f'on {_bare(opinions.item_space.vector_table)}' in plan, plan


def test_the_label_batch_selection_turns_ids_into_keys_then_reads_the_state_by_key(
    pg: PgDatabase, opinions: World
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        wanted = [
            to_wire(r[0])
            for r in conn.execute(
                'SELECT crop_id FROM items WHERE project_id = %s ORDER BY item_key LIMIT 64',
                (opinions.project,),
            )
        ]

    async def run(session: Any) -> Any:
        return await vlm_work.sendable_crop_ids(session, opinions.project, wanted)

    found, plans = _plan_run(pg, run)
    assert len(found) == 64
    for table in ('item_state', 'items', 'photos'):
        _no_scan_of(plans, table)
    assert 'uq_items_crop_id' in plans[0], plans[0]


def test_crop_sources_reads_many_crops_by_their_unique_id(pg: PgDatabase, opinions: World) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        wanted = [
            to_wire(r[0])
            for r in conn.execute(
                'SELECT crop_id FROM items WHERE project_id = %s ORDER BY item_key LIMIT 64',
                (opinions.project,),
            )
        ]

    async def run(session: Any) -> Any:
        return await photo_reads.crop_sources(session, opinions.project, wanted)

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        session = _MappingSession(conn)
        found = asyncio.run(run(session))
        plans = session.plans
    assert len(found) == 64
    assert len(plans) == 1
    for table in ('item_state', 'items', 'photos'):
        _no_scan_of(plans, table)
    assert 'uq_items_crop_id' in plans[0], plans[0]


# --- what the statement picks ------------------------------------------------------------------


def test_the_work_list_picks_what_may_be_asked_and_nothing_a_person_or_a_result_settled(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project_row(conn)
        seed_items(conn, project, 15)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        analyser = seed.analyser(conn, 'vlm', 'pick-vlm')
        # a plain, unlocked, unasked item: the baseline every other row departs from
        conn.execute(
            "UPDATE item_state SET class_source = 'item_proposal', class_validated = false, "
            'excluded = false, holdout = false, class_confidence = NULL WHERE project_id = %s',
            (project,),
        )
        (plain, asked, empty_new, empty_old, target, propagated, person, validated, gone, held,
         confident, busy, kept_box, empty_target_new, no_source) = keys  # fmt: skip

        def state(key: int, **columns: Any) -> None:
            sets = ', '.join(f'{c} = %s' for c in columns)
            conn.execute(
                f'UPDATE item_state SET {sets} WHERE item_key = %s',
                (*columns.values(), key),
            )

        def opinion(key: int, outcome: str, age_h: float) -> None:
            conn.execute(
                'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
                "class_name, empty_reason, created_at) VALUES (%s, %s, 'vlm', %s, %s, %s, %s, "
                "now() - %s * interval '1 hour')",
                (
                    key, project, analyser, outcome,
                    'car' if outcome == 'matched' else None,
                    'no_answer' if outcome == 'empty' else None,
                    age_h,
                ),
            )  # fmt: skip

        opinion(asked, 'matched', 1)
        opinion(empty_new, 'empty', 1)
        opinion(empty_old, 'empty', 48)
        opinion(target, 'empty', 48)
        opinion(empty_target_new, 'empty', 1)
        state(target, class_source='open_vocab_target')
        state(empty_target_new, class_source='open_vocab_target')
        state(propagated, class_source='assist_propagated')
        state(person, class_source='human', class_validated=True)
        state(validated, class_validated=True)
        state(gone, excluded=True)
        state(held, holdout=True)
        state(confident, class_source='det_model', class_confidence=0.95)
        # a person's box does not lock the class
        state(kept_box, geometry_source='human')
        # nothing decided this item's class: no source is not a lock
        state(no_source, class_source=None)
        wire = {
            r[0]: to_wire(r[1])
            for r in conn.execute(
                'SELECT item_key, crop_id FROM item_state WHERE project_id = %s', (project,)
            )
        }

    async def run(session: Any) -> Any:
        return await vlm_work.pending_ids(
            session,
            project,
            after=0,
            limit=100,
            busy=[wire[busy]],
            scope=FilterSql('', {}),
            embedded=FilterSql('', {}),
            classifier_sources=['det_model'],
            skip_conf=0.8,
            retry_cutoff=CUTOFF,
        )

    picked, _plans = _plan_run(pg, run)
    # an old empty answer is asked again; an open-vocabulary target is asked once, empty or not
    assert [c.crop_id for c in picked] == [wire[k] for k in (plain, empty_old, kept_box, no_source)]
    assert [c.item_key for c in picked] == [plain, empty_old, kept_box, no_source]


def test_the_oracle_read_pages_by_item_key_and_probes_both_opinions_by_key(
    pg: PgDatabase, opinions: World
) -> None:
    async def run(session: Any) -> Any:
        return await vlm_work.oracle_rows(session, opinions.project, after=0, limit=500)

    _rows, plans = _plan_run(pg, run)
    for table in ('item_state', 'class_opinions'):
        _no_scan_of(plans, table)


# --- the auto-label run's page and count (lane S8a-ii) -----------------------------------------


def _sweep(**over: Any) -> FilterSql:
    args: dict[str, Any] = {
        'classifier_sources': ['det_model'],
        'skip_conf': 0.8,
        'combined_cutoff': CUTOFF,
        'retry_cutoff': CUTOFF,
        **over,
    }
    return vlm_work.sweep_sql(**args)


def test_the_autolabel_page_walks_the_state_key_and_holds_no_scan_of_the_big_tables(
    pg: PgDatabase, opinions: World
) -> None:
    embedded = item_filter_sql(ItemFilter(embedding_state=['embedded']), _scope(opinions))
    where = vlm_work.all_of(embedded, _sweep())

    async def run(session: Any) -> Any:
        return await vlm_work.autolabel_page(
            session, opinions.project, where=where, after_key=0, limit=64
        )

    rows, plans = _plan_run(pg, run)
    assert len(rows) == 64
    assert [k for k, _ in rows] == sorted(k for k, _ in rows)
    plan = plans[-1]
    for table in BIG_TABLES:
        _no_scan_of(plans, table)
    _no_scan_of(plans, opinions.item_space.vector_table)
    # the empty-answer probe is the sweep's own fragment; the combined-call probe is the other pk read
    assert vlm_work.recent_empty_sql() in _sweep().where
    assert 'pk_class_opinions' in plan, plan  # the combined-call and empty-answer probes
    assert f'on {_bare(opinions.item_space.vector_table)}' in plan, plan


def test_the_autolabel_page_after_a_key_keeps_walking_the_primary_key(
    pg: PgDatabase, opinions: World
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key '
            'OFFSET 50000 LIMIT 1',
            (opinions.project,),
        ).fetchone()
        assert found is not None
        after = found[0]
    embedded = item_filter_sql(ItemFilter(embedding_state=['embedded']), _scope(opinions))
    where = vlm_work.all_of(embedded, _sweep())

    async def run(session: Any) -> Any:
        return await vlm_work.autolabel_page(
            session, opinions.project, where=where, after_key=after, limit=64
        )

    rows, plans = _plan_run(pg, run)
    assert len(rows) == 64
    assert all(k > after for k, _ in rows)
    for table in BIG_TABLES:
        _no_scan_of(plans, table)


def _autolabel_world(conn: Any) -> tuple[uuid.UUID, dict[str, int], dict[int, str]]:
    """A small project: one item per case of the lock rule and of the sweep's skip rules."""
    project = new_project_row(conn)
    seed_items(conn, project, 15)
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key', (project,)
        )
    ]
    conn.execute(
        "UPDATE item_state SET class_source = 'item_proposal', class_validated = false, "
        'excluded = false, holdout = false, class_confidence = NULL WHERE project_id = %s',
        (project,),
    )
    names = [
        'plain',
        'person',
        'imported',
        'carried',
        'held',
        'shelved',
        'validated',
        'unmatched',
        'propagated',
        'confident',
        'combined_new',
        'combined_old',
        'empty_new',
        'empty_old',
        'import_guess',
    ]
    key = dict(zip(names, keys, strict=True))
    analyser = seed.analyser(conn, 'vlm', f'sweep-vlm-{uuid.uuid4().hex[:6]}')

    def state(name: str, **columns: Any) -> None:
        sets = ', '.join(f'{c} = %s' for c in columns)
        conn.execute(
            f'UPDATE item_state SET {sets} WHERE item_key = %s', (*columns.values(), key[name])
        )

    def opinion(name: str, outcome: str, age_h: float, via: str | None = None) -> None:
        conn.execute(
            'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
            "class_name, empty_reason, via, created_at) VALUES (%s, %s, 'vlm', %s, %s, %s, %s, %s, "
            "now() - %s * interval '1 hour')",
            (
                key[name], project, analyser, outcome,
                'car' if outcome == 'matched' else None,
                'no_answer' if outcome == 'empty' else None,
                via, age_h,
            ),
        )  # fmt: skip

    state('person', class_source='human', class_validated=True)
    state('imported', class_source='external_label', class_validated=True)
    # a class a combine carried from a person of the source project is a human class
    state('carried', class_source='human')
    state('held', holdout=True)
    state('shelved', excluded=True)
    state('validated', class_validated=True)
    state('unmatched', class_source='vlm_unmatched')
    state('propagated', class_source='assist_propagated')
    state('confident', class_source='det_model', class_confidence=0.95)
    # an import's suggestion locks nothing
    state('import_guess', class_source='external_label')
    opinion('combined_new', 'matched', 1, via='combined')
    opinion('combined_old', 'matched', 48, via='combined')
    opinion('empty_new', 'empty', 1)
    opinion('empty_old', 'empty', 48)
    wire = {
        r[0]: to_wire(r[1])
        for r in conn.execute(
            'SELECT item_key, crop_id FROM item_state WHERE project_id = %s', (project,)
        )
    }
    return project, key, wire


def test_the_autolabel_page_picks_what_may_be_asked_and_never_what_a_person_decided(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, key, wire = _autolabel_world(conn)

    async def run(session: Any) -> Any:
        return await vlm_work.autolabel_page(
            session, project, where=_sweep(), after_key=0, limit=100
        )

    picked, _plans = _plan_run(pg, run)
    # a person's class, an import's validated class, a class a combine carried, a holdout item and
    # a shelved one are never sent; the sweep also leaves out what it already settled
    assert [crop for _, crop in picked] == [
        wire[key[n]] for n in ('plain', 'combined_old', 'empty_old', 'import_guess')
    ]


def test_a_cluster_run_asks_everything_eligible_but_still_never_a_locked_item(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, key, wire = _autolabel_world(conn)

    async def run(session: Any) -> Any:
        return await vlm_work.autolabel_page(
            session, project, where=FilterSql('', {}), after_key=0, limit=100
        )

    picked, _plans = _plan_run(pg, run)
    asked = {crop for _, crop in picked}
    locked = {'person', 'imported', 'carried', 'held', 'shelved', 'validated'}
    assert asked == {wire[key[n]] for n in key if n not in locked}


def test_each_selected_item_is_met_once_while_the_runs_own_writes_move_updated_at(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, key, _wire = _autolabel_world(conn)

    def write(item_key: int) -> None:
        """What a run's answer does to an item: a class, a source and a newer update time."""
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                "UPDATE item_state SET class_source = 'vlm', updated_at = now() + interval '1 day' "
                'WHERE item_key = %s',
                (item_key,),
            )

    async def walk(session: Any) -> list[int]:
        seen: list[int] = []
        after = 0
        while page := await vlm_work.autolabel_page(
            session, project, where=FilterSql('', {}), after_key=after, limit=2
        ):
            for item_key, _crop in page:
                seen.append(item_key)
                write(item_key)
            after = page[-1][0]
        return seen

    seen, _plans = _plan_run(pg, walk)
    eligible = [
        key[n]
        for n in key
        if n not in {'person', 'imported', 'carried', 'held', 'shelved', 'validated'}
    ]
    assert seen == sorted(eligible)


def test_the_autolabel_count_and_the_unvalidated_count_read_the_same_fragments(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, key, _wire = _autolabel_world(conn)

    async def run(session: Any) -> Any:
        return (
            await vlm_work.autolabel_count(session, project, where=_sweep()),
            await vlm_work.autolabel_count(
                session, project, where=FilterSql('', {}), eligible=False
            ),
        )

    (selected, unvalidated), _plans = _plan_run(pg, run)
    assert selected == 4
    # not validated: everything but the person's, the import's and the validated item
    assert unvalidated == len(key) - 3
