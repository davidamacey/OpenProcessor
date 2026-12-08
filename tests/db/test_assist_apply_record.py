"""The explicit apply of an assist proposal is a person's action: claims of one recorded label
operation (pending the wave run: needs PostgreSQL 18).

A project with a registry (car, truck) and four detected items. Item 0 carries a person's label, item 1 a
VLM opinion, items 2 and 3 nothing. The apply writes ``class_set`` claims for the items whose class is not
locked, under one operation, and the label wins over every opinion in the fold; undo of the operation
restores what the fold held before.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo, wire

from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.services.curation.assist.apply import WRITER, apply_class
from src.services.curation.label_ops import undo
from src.services.curation.label_ops.record import builder_for, write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.vlm_rows import opinion_row
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.services.record.human import HUMAN_LABEL_WRITER


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

CAR = (0, 'car')
TRUCK = (1, 'truck')


class Seeded:
    def __init__(self, pg: PgDatabase, project: uuid.UUID, keys: list[int]) -> None:
        self.pg, self.project, self.keys = pg, project, keys
        self.crops = [wire(project, f'i{n}').hex for n in range(len(keys))]

    def class_of(self, n: int) -> dict[str, Any]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT class_id, class_validated, class_source, class_op_id FROM item_state '
                'WHERE item_key = %s',
                (self.keys[n],),
            ).fetchone()
        assert row is not None
        return dict(
            zip(('class_id', 'class_validated', 'class_source', 'class_op_id'), row, strict=True)
        )

    def rows(self, sql: str, *params: Any) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            return conn.execute(sql, params).fetchall()


@pytest.fixture
def seeded(pg_env: PgDatabase, world: uuid.UUID) -> Seeded:
    project = world
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)', (project,)
        )
        for class_id, name in (CAR, TRUCK):
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                'VALUES (%s, %s, %s, %s)',
                (project, class_id, name, name),
            )
        det = analyser(conn, name='primary')
        vlm = analyser(conn, kind='vlm', name='assist-apply-vlm')
        keys = []
        for n in range(4):
            ph = photo(conn, project, f'p{n}')
            it = item(conn, project, ph, f'i{n}')
            detection(conn, project, ph, it, det)
            keys.append(it)

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            row = opinion_row(
                outcome='matched', class_name='truck', class_id_hint=1, confidence_cat='high'
            )
            await apply(
                session,
                project,
                results=[
                    ResultWrite(
                        'class_opinions', [{'item_key': keys[1], 'analyser_id': vlm, **row}]
                    )
                ],
                item_keys=keys,
                context=await fold_context(session, project),
            )

    asyncio.run(fold())
    seeded = Seeded(pg_env, project, keys)
    spec = {
        'kind': 'label',
        'class_id': 1,
        'class_name': 'truck',
        'label_source': 'human',
        'writer': HUMAN_LABEL_WRITER,
    }
    op = NewLabelOp(
        kind='label', writer=HUMAN_LABEL_WRITER, class_name='truck', class_id=1,
        label_source='human', target='crop_ids', selected=1,
    )  # fmt: skip
    asyncio.run(write_recorded(seeded.crops[:1], op=op, build_for=builder_for(spec), job_id=None))
    return seeded


def test_the_apply_labels_the_open_items_under_one_operation_and_leaves_the_locked(
    seeded: Seeded,
) -> None:
    result = asyncio.run(apply_class(seeded.crops, class_id=0, class_name='car', write=True))

    assert result.eligible == seeded.crops[1:]
    assert result.skipped_locked == 1
    assert result.updated_ids == seeded.crops[1:]
    assert result.op_id is not None
    claims = seeded.rows(
        'SELECT kind, actor_kind, count(*) FROM claims WHERE op_id = %s GROUP BY 1, 2', result.op_id
    )
    assert claims == [('class_set', 'human', 3)]
    (operation,) = seeded.rows(
        'SELECT kind, created_by FROM label_operations WHERE id = %s', result.op_id
    )
    assert operation == ('label', WRITER)
    assert seeded.class_of(0)['class_id'] == 1, "a person's earlier label is left alone"
    for n in (1, 2, 3):
        state = seeded.class_of(n)
        assert (state['class_id'], state['class_validated']) == (0, True)
        assert str(state['class_op_id']) == result.op_id


def test_the_label_wins_over_the_vlm_opinion_and_the_undo_restores_the_opinion(
    seeded: Seeded,
) -> None:
    assert seeded.class_of(1)['class_id'] == 1, 'the opinion serves truck before the apply'

    result = asyncio.run(apply_class(seeded.crops, class_id=0, class_name='car', write=True))
    assert seeded.class_of(1)['class_id'] == 0

    assert result.op_id is not None
    undone = asyncio.run(undo.restore_op(result.op_id))
    assert undone is not None
    assert (undone['restored'], undone['kept_changed']) == (3, 0)
    assert seeded.class_of(1)['class_id'] == 1
    assert seeded.class_of(2)['class_id'] is None


def test_a_dry_run_counts_and_writes_nothing(seeded: Seeded) -> None:
    result = asyncio.run(apply_class(seeded.crops, class_id=0, class_name='car', write=False))

    assert (len(result.eligible), result.skipped_locked, result.updated_ids, result.op_id) == (
        3,
        1,
        [],
        None,
    )
    assert seeded.rows(
        'SELECT count(*) FROM claims WHERE kind = %s AND project_id = %s',
        'class_set',
        seeded.project,
    ) == [(1,)]
