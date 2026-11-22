"""Undo of an operation of machine opinion rows (a loop's propagation) tells a person's later
decision from an item it restores (pending the wave run: needs PostgreSQL 18).

The propagation writes ``assist_propagated`` opinion rows under one operation. A person who labels
one of those items afterwards owns its class: the undo still withdraws the opinion, but counts the
item ``kept_changed``, not ``restored``, so a loop's rollback reports what it really gave back.
"""

from __future__ import annotations

import asyncio

import psycopg
import pytest
import test_label_writes as labels
from _research_seed import make_job
from test_label_writes import CARS, TRUCKS, Seeded, _label

from src.services.curation.assist_loop.propagate import _write_recorded
from src.services.curation.class_label import ItemLabel
from src.services.curation.label_ops import undo


pytest_plugins = ['_records_world']
seeded = labels.seeded
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _propagate(seeded: Seeded, n: int) -> str:
    label = ItemLabel.propagated(
        class_id=TRUCKS['class_id'],
        class_name=TRUCKS['class_name'],
        run_id='loop-1',
        writer='assist_loop:loop-1',
    )
    with psycopg.connect(seeded.pg.conninfo('super'), autocommit=True) as conn:
        job = make_job(conn, seeded.project)
    written = asyncio.run(_write_recorded(seeded.crops[:n], label, job))
    assert written.op_id is not None
    assert len(written.updated_ids) == n
    return written.op_id


def test_a_dry_run_and_the_undo_count_a_person_decided_item_as_kept_changed(
    seeded: Seeded,
) -> None:
    op_id = _propagate(seeded, 3)
    _label(CARS, seeded.crops[:1])  # a person decides item 0 after the loop

    dry = asyncio.run(undo.undo_dry_run(op_id))
    assert (dry['restored'], dry['kept_changed']) == (2, 1)

    result = asyncio.run(undo.restore_op(op_id))
    assert result is not None
    assert (result['restored'], result['kept_changed']) == (2, 1)
    assert seeded.state(0)['class_id'] == CARS['class_id'], "the person's class stands"
    assert seeded.state(0)['class_source'] == 'human'
    for n in (1, 2):
        assert seeded.state(n)['class_source'] != 'assist_propagated'


def test_without_a_later_decision_every_item_is_restored(seeded: Seeded) -> None:
    op_id = _propagate(seeded, 3)
    result = asyncio.run(undo.restore_op(op_id))
    assert result is not None
    assert (result['restored'], result['kept_changed']) == (3, 0)
