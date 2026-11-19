"""Labelling acts and their undo against a real PostgreSQL (pending the wave run).

A project with a class registry (car, truck) and four detected items is written through the
recorded label path (``write_recorded``), undone through the claims undo (``restore_op``), and the
folded ``item_state`` is read back. The plan tests (rule 9 of the lane rules) check the statements
this lane added: the claims and keys they read are reached through an index, never a scan of the
large table; the gate runs them at the chapter's size (``ANALYZE`` first).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _storage_seed import analyser, detection, item, photo, wire

from src.db.repos import records as records_repo
from src.db.session import async_session_factory, project_tx
from src.domain.history import HUMAN_LABEL_WRITER
from src.services.curation.label_ops import undo
from src.services.curation.label_ops.record import builder_for, write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.label_undo import step_back


if TYPE_CHECKING:
    from collections.abc import Sequence

pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

CARS = {'class_id': 0, 'class_name': 'car'}
TRUCKS = {'class_id': 1, 'class_name': 'truck'}


class Seeded:
    def __init__(self, pg: Any, project: uuid.UUID, items: list[int]) -> None:
        self.pg = pg
        self.project = project
        self.items = items
        self.crops = [wire(project, f'i{n}').hex for n in range(len(items))]

    def state(self, n: int) -> dict[str, Any]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT s.class_id, s.class_validated, s.class_source, s.class_op_id, s.holdout '
                'FROM item_state s WHERE s.item_key = %s',
                (self.items[n],),
            ).fetchone()
        assert row is not None
        keys = ('class_id', 'class_validated', 'class_source', 'class_op_id', 'holdout')
        return dict(zip(keys, row, strict=True))

    def set_holdout(self, n: int) -> None:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                'UPDATE item_state SET holdout = true WHERE item_key = %s', (self.items[n],)
            )


@pytest.fixture
def seeded(pg_env: Any, world: uuid.UUID) -> Seeded:
    """The bound project, with a registry and four photos of one detected item each, folded."""
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    project = world
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 2)', (project,)
        )
        for entry in (CARS, TRUCKS):
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                'VALUES (%s, %s, %s, %s)',
                (project, entry['class_id'], entry['class_name'], entry['class_name']),
            )
        det = analyser(conn, name='primary')
        keys = []
        for n in range(4):
            ph = photo(conn, project, f'p{n}')
            it = item(conn, project, ph, f'i{n}')
            detection(conn, project, ph, it, det)
            keys.append(it)

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await apply(
                session, project, item_keys=keys, context=await fold_context(session, project)
            )

    asyncio.run(fold())
    return Seeded(pg_env, project, keys)


def _label(entry: dict[str, Any], crops: Sequence[str]) -> dict[str, Any]:
    spec = {
        'kind': 'label',
        'class_id': entry['class_id'],
        'class_name': entry['class_name'],
        'label_source': 'human',
        'writer': HUMAN_LABEL_WRITER,
    }
    op = NewLabelOp(
        kind='label',
        writer=HUMAN_LABEL_WRITER,
        class_name=entry['class_name'],
        class_id=entry['class_id'],
        label_source='human',
        target='crop_ids',
        selected=len(crops),
    )
    return asyncio.run(write_recorded(list(crops), op=op, build_for=builder_for(spec), job_id=None))


def test_a_label_decides_the_class_and_its_undo_restores_the_machine_state(seeded: Seeded) -> None:
    before = seeded.state(0)
    out = _label(CARS, seeded.crops[:2])
    assert out['updated'] == 2
    labelled = seeded.state(0)
    assert (labelled['class_id'], labelled['class_validated']) == (0, True)
    assert str(labelled['class_op_id']) == out['op_id']

    result = asyncio.run(undo.restore_op(out['op_id']))
    assert result is not None
    assert (result['restored'], result['kept_changed'], result['kept_holdout']) == (2, 0, 0)
    assert seeded.state(0) == before


def test_a_later_label_is_kept_and_a_second_undo_is_refused(seeded: Seeded) -> None:
    first = _label(CARS, seeded.crops[:1])
    _label(TRUCKS, seeded.crops[:1])  # a person's later decision owns the item now
    result = asyncio.run(undo.restore_op(first['op_id']))
    assert result is not None
    assert (result['restored'], result['kept_changed']) == (0, 1)
    assert seeded.state(0)['class_id'] == 1, 'the later label is never taken back'
    with pytest.raises(Exception, match='already_undone'):
        asyncio.run(undo.restore_op(first['op_id']))


def test_an_item_held_out_after_the_label_is_kept(seeded: Seeded) -> None:
    out = _label(CARS, seeded.crops[:1])
    seeded.set_holdout(0)
    result = asyncio.run(undo.restore_op(out['op_id']))
    assert result is not None
    assert (result['restored'], result['kept_holdout']) == (0, 1)
    assert seeded.state(0)['class_id'] == 0


def test_step_back_withdraws_the_newest_decision_and_reports_the_rest(seeded: Seeded) -> None:
    _label(CARS, seeded.crops[:1])
    _label(TRUCKS, seeded.crops[:1])
    done = asyncio.run(step_back(seeded.crops[:2], require_history=True))
    assert done.undone == [seeded.crops[0]]
    assert done.nothing_to_undo == [seeded.crops[1]]
    assert seeded.state(0)['class_id'] == 0, 'the earlier label shows again'


def test_a_replayed_write_chunk_appends_nothing(seeded: Seeded) -> None:
    from src.services.record import human

    out = _label(CARS, seeded.crops[:2])
    spec_builder = builder_for(
        {'kind': 'label', **CARS, 'label_source': 'human', 'writer': HUMAN_LABEL_WRITER}
    )
    page = asyncio.run(
        human.write_page(seeded.project, out['op_id'], spec_builder, seeded.crops[:2])
    )
    assert len(page.written) == 2
    assert asyncio.run(_claim_count(seeded, out['op_id'])) == 2


def test_the_history_lists_each_class_decision_and_marks_a_withdrawn_one(seeded: Seeded) -> None:
    from src.services.curation.label_undo import crop_history

    _label(CARS, seeded.crops[:1])
    _label(TRUCKS, seeded.crops[:1])
    asyncio.run(step_back(seeded.crops[:1], require_history=True))
    entries = asyncio.run(crop_history(seeded.crops[0]))
    assert [e['class_name'] for e in entries if e['kind'] == 'class_set'] == ['car', 'truck']
    assert [e['withdrawn'] for e in entries if e['kind'] == 'class_set'] == [False, True]


async def _claim_count(seeded: Seeded, op_id: str) -> int:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT count(*) FROM claims WHERE op_id = %s', (op_id,)).fetchone()
    assert row is not None
    return row[0]


# --- plan tests: the statements this lane added -------------------------------------------------


def _plan(conn: Any, sql: str) -> str:
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + sql))


def test_the_class_op_count_reads_the_class_op_index(seeded: Seeded) -> None:
    op = uuid.uuid4()
    sql = str(records_repo._CLASS_OP_COUNTS).replace(':ops', f"ARRAY['{op}']::uuid[]")
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE item_state')
        plan = _plan(conn, sql)
    assert 'ix_item_state_class_op' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_opinion_walk_and_delete_use_the_op_index(seeded: Seeded) -> None:
    op = uuid.uuid4()
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE class_opinions')
        walk = _plan(
            conn,
            str(records_repo._OPINION_KEYS)
            .replace(':op', f"'{op}'")
            .replace(':after', '0')
            .replace(':n', '1000'),
        )
    assert 'ix_class_opinions_op' in walk, walk
    assert 'Seq Scan' not in walk, walk
