"""A person's box edits against a real PostgreSQL (pending the wave run: needs PostgreSQL 18).

The behaviour tests write through the services the routes call (``write_one``) on a project with
one detected item and one machine box, folded: a stale ``expected_region_revision`` is refused under
the item lock and leaves no operation row behind; a box the person deletes loses its vector row; a
box that exists only through a claim has no vector subject. The plan tests (rule 9 of the lane
rules) read the two statements this lane added and the statements of the edit's own path (the item
lock, the revision read, the claim append) and hold no sequential scan of ``items``, ``item_state``,
``box_state`` or ``claims``, on a project at the size a library holds (``_plan_seed``, ``ANALYZE``
run, no planner option set).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import APP_ROLE, app_explain
from _plan_seed import boxes, claims, detections_and_results, library, neighbour
from _records_world import project_lock_key
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle

from src.core.exceptions import RequestRejectedError
from src.db import vector_ddl
from src.db.repos.box_vector_sync import (
    boxes_without_current_vector_sql,
    drop_vectors_of_dropped_boxes_sql,
)
from src.db.repos.embedding_spaces import SpaceRow, get_primary_space
from src.db.repos.reindex_reads import EMBEDDED_BOX_STATES
from src.db.session import async_session_factory, project_tx
from src.db.vector_ddl import qualified_of
from src.domain.embedding_spaces import Target
from src.services.curation import region_box_refresh as refresh
from src.services.curation.region_box_edits import patch_builder, put_builder
from src.services.curation.region_writes import write_one
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

SCRATCH = 'public.zz_box_vectors'
BOX = '{0.2,0.2,0.4,0.4}'


class Edited:
    def __init__(self, pg: Any, project: uuid.UUID, item: int, box_key: int) -> None:
        self.pg = pg
        self.project = project
        self.item = item
        self.box_key = box_key
        self.crop = seed.wire(project, 'i0').hex

    def one(self, sql: str, *params: Any) -> Any:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(sql, params).fetchone()
        return None if row is None else row[0]

    def revision(self) -> int:
        return self.one('SELECT region_revision FROM item_state WHERE item_key = %s', self.item)

    def boxes(self) -> int:
        return self.one('SELECT count(*) FROM box_state WHERE item_key = %s', self.item)

    def operations(self) -> int:
        return self.one('SELECT count(*) FROM label_operations WHERE project_id = %s', self.project)

    def vectors(self) -> int:
        return self.one(f'SELECT count(*) FROM {SCRATCH}')

    def stored_vectors(self) -> int:
        """Rows of the project's own box vector table for its box."""
        return self.one(f'SELECT count(*) FROM {self.table} WHERE subject_key = %s', self.box_key)

    def store_vector(self, input_rev: int) -> None:
        """A vector in the project's box vector table, computed from ``input_rev`` of its item."""
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                f'INSERT INTO {self.table} (subject_key, project_id, input_rev, embedding) '
                'VALUES (%s, %s, %s, CAST(CAST(array(SELECT 0.5::real FROM generate_series(1, '
                f'{self.dim})) AS vector({self.dim})) AS halfvec({self.dim})))',
                (self.box_key, self.project, input_rev),
            )

    table: str = ''
    dim: int = 0


def _fold(project: uuid.UUID, keys: list[int]) -> None:
    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await apply(
                session, project, item_keys=keys, context=await fold_context(session, project)
            )

    asyncio.run(run())


@pytest.fixture
def edited(pg_env: Any, world: uuid.UUID) -> Edited:
    """One detected item with a machine box ``b1`` (accepted) that has a vector row, folded."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            f'CREATE TABLE IF NOT EXISTS {SCRATCH} (subject_key bigint PRIMARY KEY, '
            'project_id uuid NOT NULL, input_rev integer NOT NULL, embedding real[])'
        )
        conn.execute(f'TRUNCATE {SCRATCH}')
        det = seed.analyser(conn, name='primary')
        photo = seed.photo(conn, world, 'p0')
        item = seed.item(conn, world, photo, 'i0')
        seed.detection(conn, world, photo, item, det)
        row = conn.execute(
            'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, '
            "bbox, state) VALUES (%s, %s, 'b1', %s, 1, %s::real[], 'accepted') RETURNING box_key",
            (world, item, det, BOX),
        ).fetchone()
        assert row is not None
        box_key = row[0]
        conn.execute(
            f'INSERT INTO {SCRATCH} VALUES (%s, %s, 0, %s::real[])', (box_key, world, '{1,2}')
        )
    _fold(world, [item])
    edited = Edited(pg_env, world, item, box_key)
    space = asyncio.run(_box_space(world))
    edited.table = qualified_of(project_lock_key(pg_env, world), space)
    edited.dim = space.dim
    return edited


async def _box_space(project: uuid.UUID) -> SpaceRow:
    async with async_session_factory()() as session, project_tx(session, project):
        space = await get_primary_space(session, project, Target.BOX)
    assert space is not None, 'the project has a primary box space'
    return space


def _delete_every_box(edited: Edited, expected: int | None = None) -> Any:
    return asyncio.run(
        write_one(
            edited.crop,
            kind='region_edit',
            writer='human:set_crop_regions',
            params={},
            make=lambda op_id: put_builder(
                [], frame='source', whole_set_status=None, expected_revision=expected, op_id=op_id
            ),
        )
    )


def test_a_deleted_box_keeps_no_vector_row(edited: Edited, monkeypatch: pytest.MonkeyPatch) -> None:
    """The refresh the edit's route runs deletes the vector row of a box the edit dropped, in the
    project's own box vector table (it fails when a deleted box keeps its row)."""
    monkeypatch.setattr(refresh, 'app_embed_route', lambda: None)
    edited.store_vector(edited.revision())
    assert (edited.boxes(), edited.stored_vectors()) == (1, 1)
    _delete_every_box(edited)
    assert edited.boxes() == 0
    assert edited.stored_vectors() == 0


def test_a_box_with_a_current_vector_is_not_embedded_again(
    edited: Edited, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refresh reads "missing" from the vector table: a box whose vector was computed at its
    item's revision is not pending, a box whose vector is of another revision is."""
    monkeypatch.setattr(refresh, 'app_embed_route', lambda: None)
    edited.store_vector(edited.revision())
    assert asyncio.run(refresh.refresh_box_embeddings([edited.crop])) == {
        'embedded': 0,
        'pending': 0,
    }
    with psycopg.connect(edited.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(f'UPDATE {edited.table} SET input_rev = input_rev + 1')
    assert asyncio.run(refresh.refresh_box_embeddings([edited.crop])) == {
        'embedded': 0,
        'pending': 1,
    }


def test_a_rejected_box_loses_its_vector(edited: Edited, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(refresh, 'app_embed_route', lambda: None)
    edited.store_vector(edited.revision())
    assert edited.stored_vectors() == 1
    asyncio.run(
        write_one(
            edited.crop,
            kind='region_edit',
            writer='human:patch_crop_region_box',
            params={},
            make=lambda op_id: patch_builder(
                'b1', state='rejected', text=None, expected_revision=None, op_id=op_id
            ),
        )
    )
    assert edited.stored_vectors() == 0, 'a rejected box carries no vector'


def test_a_stale_revision_is_refused_under_the_lock_and_leaves_no_operation(
    edited: Edited,
) -> None:
    revision = edited.revision()
    _delete_every_box(edited)  # the first editor wins: the revision grows
    assert edited.revision() > revision
    operations = edited.operations()
    with pytest.raises(RequestRejectedError) as refused:
        _delete_every_box(edited, expected=revision)  # the second still holds the old one
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'region_conflict'
    assert refused.value.detail['current_region_revision'] == edited.revision()
    assert edited.operations() == operations, 'a refusal rolls its operation row back'


def test_a_box_drawn_by_the_person_has_no_vector_subject(edited: Edited) -> None:
    asyncio.run(
        write_one(
            edited.crop,
            kind='region_edit',
            writer='human:set_crop_regions',
            params={},
            make=lambda op_id: put_builder(
                [{'box_id': 'b1'}, {'bbox_norm': (0.5, 0.5, 0.7, 0.7)}],
                frame='source',
                whole_set_status=None,
                expected_revision=None,
                op_id=op_id,
            ),
        )
    )
    assert edited.boxes() == 2
    keyed = edited.one(
        'SELECT count(*) FROM box_state WHERE item_key = %s AND box_key IS NOT NULL', edited.item
    )
    assert keyed == 1, 'only the machine box has an identity row to key a vector on'


# --- plans -------------------------------------------------------------------------------------


def _plan(conn: Any, sql: str, params: dict[str, Any]) -> str:
    named = sql
    for name in params:
        named = named.replace(f':{name}', f'%({name})s')
    named = named.replace('CAST(%(items)s AS bigint[])', '%(items)s::bigint[]')
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + named, params).fetchall())


PLAN_SCRATCH = 'public.zz_plan_box_vectors'


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'edp-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = detections_and_results(conn, project)
    boxes(conn, project, det)
    claims(conn, project)
    other = neighbour(conn, results=True)
    boxes(conn, other, det)
    claims(conn, other)
    conn.execute(
        f'CREATE TABLE {PLAN_SCRATCH} (subject_key bigint PRIMARY KEY, '
        'project_id uuid NOT NULL, input_rev integer NOT NULL, embedding real[])'
    )
    # secured and granted as ``vector_ddl.create_statements`` makes a space's table
    conn.execute(f'ALTER TABLE {PLAN_SCRATCH} ENABLE ROW LEVEL SECURITY')
    conn.execute(f'ALTER TABLE {PLAN_SCRATCH} FORCE ROW LEVEL SECURITY')
    conn.execute(
        f'CREATE POLICY p_vec_project ON {PLAN_SCRATCH} FOR ALL '
        f'USING ({vector_ddl._POLICY}) WITH CHECK ({vector_ddl._POLICY})'
    )
    conn.execute(f'GRANT SELECT, INSERT, DELETE ON {PLAN_SCRATCH} TO {APP_ROLE}')
    conn.execute(
        f"INSERT INTO {PLAN_SCRATCH} SELECT box_key, project_id, 0, '{{1,2}}'::real[] "
        'FROM box_state WHERE box_key % 5 <> 0'
    )
    conn.execute('ANALYZE')
    found = conn.execute(
        'SELECT item_key, photo_key, crop_id FROM items WHERE project_id = %s '
        'ORDER BY item_key OFFSET 50000 LIMIT 1',
        (project,),
    ).fetchone()
    assert found is not None
    return {
        'project': str(project),
        'item_key': found[0],
        'photo_key': found[1],
        'crop_id': str(found[2]),
    }


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'detections',
        'item_region_results',
        'region_boxes',
        'box_state',
        'claims',
    ),
)


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project, item key, photo key)`` of a project at the size a library holds: a box
    on every item with a vector row for four boxes in five, a claim on every photo, another project's
    rows beside it; analysed, no planner option set."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield (
            conn,
            uuid.UUID(handle['project']),
            handle['item_key'],
            handle['photo_key'],
            uuid.UUID(handle['crop_id']),
        )


def test_the_missing_vector_read_uses_the_item_and_primary_key_indexes(planner) -> None:
    conn, project, item_key, _photo, _crop = planner
    plan = _plan(
        conn,
        boxes_without_current_vector_sql(PLAN_SCRATCH),
        {'project': project, 'items': [item_key], 'states': list(EMBEDDED_BOX_STATES)},
    )
    assert 'uq_box_state_item_box' in plan, plan
    assert 'zz_plan_box_vectors_pkey' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_drop_of_dropped_boxes_reaches_boxes_by_item_and_vectors_by_key(planner) -> None:
    conn, _project, item_key, _photo, _crop = planner
    plan = _plan(
        conn,
        drop_vectors_of_dropped_boxes_sql(PLAN_SCRATCH),
        {'items': [item_key], 'states': list(EMBEDDED_BOX_STATES)},
    )
    assert 'uq_region_boxes_item_box' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_edit_s_own_reads_hold_no_scan_of_items_or_claims(planner) -> None:
    conn, project, item_key, photo_key, crop = planner
    for sql in (
        'SELECT item_key FROM items WHERE project_id = %(p)s AND crop_id = ANY(%(k)s::uuid[])',
        'SELECT item_key FROM items WHERE item_key = ANY(%(i)s::bigint[]) ORDER BY item_key FOR UPDATE',
        'SELECT region_revision FROM item_state WHERE item_key = ANY(%(i)s::bigint[])',
        'SELECT claim_id FROM claims WHERE photo_key = ANY(%(ph)s::bigint[]) ORDER BY claim_id',
    ):
        plan = '\n'.join(
            r[0]
            for r in app_explain(
                conn,
                'EXPLAIN ' + sql,
                {'p': project, 'k': [crop], 'i': [item_key], 'ph': [photo_key]},
            ).fetchall()
        )
        assert 'Seq Scan' not in plan, f'{sql}\n{plan}'
