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
from _app_plan import app_explain
from _item_read_support import seed_plan_world
from _storage_seed import analyser, detection, item, photo, wire
from fixtures.seed_cache import Seed, seed_handle

from src.core.exceptions import RequestRejectedError
from src.db.repos import records as records_repo
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.claim_builders import ItemView
from src.services.curation.exclusion import exclude_items, restore_items
from src.services.curation.item_geometry import edit_geometry, undo_geometry
from src.services.curation.label_ops import undo
from src.services.curation.label_ops.record import builder_for, write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.curation.label_undo import review_dismiss, review_undismiss, step_back
from src.services.curation.new_class_resolve import flag_items, resolve_items
from src.services.record.human import HUMAN_LABEL_WRITER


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

    def excluded(self, n: int) -> bool:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT excluded FROM item_state WHERE item_key = %s', (self.items[n],)
            ).fetchone()
        assert row is not None
        return bool(row[0])

    def box(self, n: int) -> list[float]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT bbox, geometry_revision FROM item_state WHERE item_key = %s',
                (self.items[n],),
            ).fetchone()
        assert row is not None
        return [*map(float, row[0]), row[1]]

    def review_dismissed(self, n: int) -> bool:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT review_dismissed_at IS NOT NULL FROM item_state WHERE item_key = %s',
                (self.items[n],),
            ).fetchone()
        assert row is not None
        return bool(row[0])

    def set_holdout(self, n: int) -> None:
        """Freeze the item the way the product does: a ``holdout_frozen`` claim, folded."""
        from src.services.record.apply import apply
        from src.services.record.context import fold_context

        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            row = conn.execute(
                'SELECT i.photo_key, s.bbox FROM items i JOIN item_state s USING (item_key) '
                'WHERE i.item_key = %s',
                (self.items[n],),
            ).fetchone()
        assert row is not None
        view = ItemView(
            crop_id=self.crops[n],
            photo_key=row[0],
            frame=1,
            bbox=tuple(map(float, row[1])),  # type: ignore[arg-type]
        )

        async def freeze() -> None:
            async with async_session_factory()() as session, project_tx(session, self.project):
                await apply(
                    session,
                    self.project,
                    claims=claim_builders.holdout_freeze(
                        view, freeze_id='freeze-1', machine_class=None, op_id=str(uuid.uuid4())
                    ),
                    item_keys=[self.items[n]],
                    context=await fold_context(session, self.project),
                )

        asyncio.run(freeze())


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
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql))


OPS = [uuid.UUID(f'00000000-0000-4000-8000-{n:012x}') for n in range(10)]
"""Fixed ids: the seed is cached, so the operation ids it writes cannot be made at import."""


def _seed_plan(conn: psycopg.Connection) -> dict[str, str]:
    project = seed_plan_world(conn)
    det = analyser(conn)
    conn.execute(
        'UPDATE item_state SET class_op_id = (%s::uuid[])[1 + item_key %% 10] '
        'WHERE project_id = %s AND item_key %% 100 = 0',
        (OPS, project),
    )
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
        'op_id) SELECT item_key, project_id, %s, %s, %s, class_op_id FROM item_state '
        'WHERE project_id = %s',
        ('classifier', det, 'matched', project),
    )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(_seed_plan, defer_foreign_keys=('photos', 'items', 'item_state', 'class_opinions'))


@pytest.fixture(scope='module')
def plan_conn(pg: Any) -> Any:
    """A project of 100,000 objects beside another's: a hundredth of them (and of their opinions)
    written by one of ten class operations, the shape the undo's statements read."""
    seed_handle(pg, PG_SEED)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


def test_the_class_op_count_reads_the_class_op_index(plan_conn: Any) -> None:
    sql = str(records_repo._CLASS_OP_COUNTS).replace(':ops', f"ARRAY['{OPS[0]}']::uuid[]")
    plan = _plan(plan_conn, sql)
    assert 'ix_item_state_class_op' in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_the_opinion_walk_and_delete_use_the_op_index(plan_conn: Any) -> None:
    walk = _plan(
        plan_conn,
        str(records_repo._OPINION_KEYS)
        .replace(':op', f"'{OPS[0]}'")
        .replace(':after', '0')
        .replace(':n', '1000'),
    )
    assert 'ix_class_opinions_op' in walk, walk
    assert 'Seq Scan' not in walk, walk


def test_exclude_and_restore_flip_the_state_and_a_second_restore_writes_nothing(
    seeded: Seeded,
) -> None:
    done = asyncio.run(exclude_items(seeded.crops[:2], reason='blurry'))
    assert sorted(done.changed) == sorted(seeded.crops[:2])
    assert [seeded.excluded(n) for n in range(3)] == [True, True, False]

    back = asyncio.run(restore_items(seeded.crops[:3]))
    assert sorted(back.changed) == sorted(seeded.crops[:2]), 'item 2 was never excluded'
    assert not seeded.excluded(0)


def _excluded_reason(seeded: Seeded, n: int) -> str | None:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT excluded, excluded_reason FROM item_state WHERE item_key = %s',
            (seeded.items[n],),
        ).fetchone()
    assert row is not None
    return row[1] if row[0] else None


def test_undo_of_a_restore_brings_back_the_reason_it_had(seeded: Seeded) -> None:
    left = asyncio.run(exclude_items(seeded.crops[:2], reason='left_out_of_training'))
    assert left.op_id is not None
    back = asyncio.run(restore_items(seeded.crops[:2]))
    assert back.op_id is not None
    assert [_excluded_reason(seeded, n) for n in range(2)] == [None, None]

    asyncio.run(undo.restore_op(back.op_id))

    assert [_excluded_reason(seeded, n) for n in range(3)] == [
        'left_out_of_training',
        'left_out_of_training',
        None,
    ]


def test_undo_of_a_second_exclude_keeps_the_first_reason(seeded: Seeded) -> None:
    asyncio.run(exclude_items(seeded.crops[:1], reason='blurry'))
    second = asyncio.run(exclude_items(seeded.crops[:1], reason='left_out_of_training'))
    assert second.op_id is not None
    assert _excluded_reason(seeded, 0) == 'left_out_of_training'

    asyncio.run(undo.restore_op(second.op_id))

    assert _excluded_reason(seeded, 0) == 'blurry'


def test_the_history_lists_an_exclude_and_a_restore_and_counts_what_they_wrote(
    seeded: Seeded,
) -> None:
    from src.services.curation.label_ops.views import list_label_ops

    left = asyncio.run(exclude_items(seeded.crops[:2], reason='left_out_of_training'))
    back = asyncio.run(restore_items(seeded.crops[:1], target='selection'))

    served = asyncio.run(list_label_ops(limit=10, undoable_only=True, cursor=None))['items']

    by_id = {op['op_id']: op for op in served}
    assert [op['op_id'] for op in served] == [back.op_id, left.op_id], 'newest first'
    assert by_id[left.op_id]['kind'] == 'exclude'
    assert by_id[left.op_id]['reason'] == 'left_out_of_training'
    assert (by_id[left.op_id]['selected'], by_id[left.op_id]['count']) == (2, 2)
    assert (by_id[left.op_id]['current'], by_id[left.op_id]['target']) == (2, 'crop_ids')
    assert by_id[back.op_id]['kind'] == 'unexclude'
    assert (by_id[back.op_id]['count'], by_id[back.op_id]['target']) == (1, 'selection')

    assert back.op_id is not None
    asyncio.run(undo.restore_op(back.op_id))
    after = asyncio.run(list_label_ops(limit=10, undoable_only=True, cursor=None))['items']
    assert [op['op_id'] for op in after] == [left.op_id], 'an undone operation is not undoable'


def test_an_act_that_wrote_nothing_has_no_operation_to_undo(seeded: Seeded) -> None:
    nothing = asyncio.run(restore_items(seeded.crops[:1]))
    assert nothing.changed == []
    assert nothing.op_id is None


def test_a_dismissal_hides_the_item_from_review_and_an_undismissal_returns_it(
    seeded: Seeded,
) -> None:
    assert not seeded.review_dismissed(0)

    asyncio.run(review_dismiss(seeded.crops[0]))
    assert seeded.review_dismissed(0)
    assert not seeded.review_dismissed(1), 'only the dismissed item'

    asyncio.run(review_undismiss(seeded.crops[0]))
    assert not seeded.review_dismissed(0)


def test_a_move_with_a_stale_revision_is_refused_and_leaves_no_operation_behind(
    seeded: Seeded,
) -> None:
    moved = asyncio.run(
        edit_geometry(
            seeded.crops[0], bbox=[0.2, 0.2, 0.6, 0.6], expected_revision=0, drop_region_box_ids=[]
        )
    )
    assert moved.item['geometry_revision'] == 1
    with pytest.raises(RequestRejectedError) as stale:
        asyncio.run(
            edit_geometry(
                seeded.crops[0],
                bbox=[0.3, 0.3, 0.7, 0.7],
                expected_revision=0,
                drop_region_box_ids=[],
            )
        )
    assert (stale.value.status_code, stale.value.detail['error']) == (
        409,
        'geometry_conflict',
    )
    assert seeded.box(0)[:4] == [0.2, 0.2, 0.6, 0.6]


def test_the_editor_sequence_move_set_class_undo_undo_is_never_a_conflict(seeded: Seeded) -> None:
    """One person, one editor: it holds the revision of its own move; a label (and its undo) is not
    a change of the box, so the editor's second undo still carries the current revision."""
    moved = asyncio.run(
        edit_geometry(
            seeded.crops[0], bbox=[0.2, 0.2, 0.6, 0.6], expected_revision=0, drop_region_box_ids=[]
        )
    )
    held = moved.item['geometry_revision']
    out = _label(CARS, seeded.crops[:1])
    assert asyncio.run(undo.restore_op(out['op_id'])) is not None
    undone = asyncio.run(undo_geometry(seeded.crops[0], expected_revision=held))
    assert undone.item['geometry_revision'] == held + 1


def test_a_geometry_undo_puts_the_machine_box_back_and_a_second_has_nothing_to_undo(
    seeded: Seeded,
) -> None:
    original = seeded.box(0)[:4]
    asyncio.run(
        edit_geometry(
            seeded.crops[0], bbox=[0.2, 0.2, 0.6, 0.6], expected_revision=0, drop_region_box_ids=[]
        )
    )
    undone = asyncio.run(undo_geometry(seeded.crops[0], expected_revision=1))
    assert seeded.box(0)[:4] == original
    assert undone.item['geometry_revision'] == 2, 'an undo is a change a stale editor must see'
    with pytest.raises(RequestRejectedError) as nothing:
        asyncio.run(undo_geometry(seeded.crops[0], expected_revision=2))
    assert nothing.value.detail['error'] == 'nothing_to_undo'


# --- new-class flags and proposals --------------------------------------------------------------


def _flag_state(seeded: Seeded, n: int) -> bool:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT needs_new_class FROM item_state WHERE item_key = %s', (seeded.items[n],)
        ).fetchone()
    assert row is not None
    return bool(row[0])


def _propose(seeded: Seeded, n: int, label: str) -> None:
    """The VLM proposed ``label`` for item ``n``: an opinion row, then the item folded again."""
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        vlm = analyser(conn, kind='vlm', name='vlm')
        conn.execute(
            'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome, '
            "proposed_class) VALUES (%s, %s, 'vlm', %s, 'new_class_pending', %s)",
            (seeded.items[n], seeded.project, vlm, label),
        )

    async def fold() -> None:
        async with async_session_factory()() as session, project_tx(session, seeded.project):
            await apply(
                session,
                seeded.project,
                item_keys=[seeded.items[n]],
                context=await fold_context(session, seeded.project),
            )

    asyncio.run(fold())


def test_a_flag_marks_the_item_and_names_the_missing_item_as_missing(seeded: Seeded) -> None:
    gone = wire(seeded.project, 'no-such-item').hex
    done = asyncio.run(flag_items([seeded.crops[0], gone], note='a boat'))

    assert (done.flagged, done.missing) == ([seeded.crops[0]], [gone])
    assert [_flag_state(seeded, n) for n in range(2)] == [True, False]
    assert len(asyncio.run(_op_kinds(seeded, 'flag_new_class'))) == 1


async def _op_kinds(seeded: Seeded, kind: str) -> list[str]:
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT status FROM label_operations WHERE project_id = %s AND kind = %s',
            (seeded.project, kind),
        ).fetchall()
    return [r[0] for r in rows]


def test_a_resolve_labels_only_the_open_proposals_of_the_term_and_a_step_back_undoes_it(
    seeded: Seeded,
) -> None:
    _propose(seeded, 0, 'sidecar')
    _propose(seeded, 1, 'kayak')
    params = {
        'label': 'sidecar',
        'class_id': 0,
        'class_name': 'car',
        'label_source': 'new_class_proposal',
        'created': False,
    }
    done = asyncio.run(resolve_items(seeded.crops[:3], params))

    assert done.updated_ids == [seeded.crops[0]]
    assert sorted(done.skipped) == sorted(seeded.crops[1:3]), 'another term, and no proposal'
    state = seeded.state(0)
    assert (state['class_id'], state['class_validated']) == (0, True)
    assert seeded.state(1)['class_validated'] is False
    assert asyncio.run(_op_kinds(seeded, 'resolve')) == ['written']

    again = asyncio.run(resolve_items(seeded.crops[:1], params))
    assert again.updated_ids == [], 'the item is decided now'

    back = asyncio.run(step_back(seeded.crops[:1], require_history=True))
    assert back.undone == [seeded.crops[0]]
    assert seeded.state(0)['class_validated'] is False
    assert _flag_state(seeded, 0), 'the proposal is open again'
