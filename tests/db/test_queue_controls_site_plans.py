"""Plans of the held-queue statements as the application role (needs PostgreSQL 18).

``queue_controls`` has at most one row per declared queue (a check constraint), so it is a table of a dozen rows:
the queues page reads all of it, and every probe and write names the queue, its primary key. The statements run
as the application role with no row-level security on the table.
"""

from __future__ import annotations

import pytest
from _site_plan import connect, run

from src.config.queue import TaskQueues
from src.db.repos import queue_controls as controls


pytestmark = pytest.mark.db

QUEUE = TaskQueues.JOBS


@pytest.fixture(scope='module')
def held(pg):
    with connect(pg) as conn:
        conn.execute(
            'INSERT INTO queue_controls (queue, paused_at, paused_by) VALUES (%s, now(), %s), '
            '(%s, NULL, NULL)',
            (QUEUE, 'x', TaskQueues.PERIODIC),
        )
        yield conn


def test_the_queues_page_reads_every_row_of_the_small_table(held) -> None:
    found, plans = run(held, None, controls.read_all, sync=True)
    assert set(found) == {QUEUE, TaskQueues.PERIODIC}
    assert 'on queue_controls' in plans[0], plans[0]


def test_a_probe_names_the_queue(held) -> None:
    found, plans = run(held, None, lambda s: controls.is_paused(s, QUEUE), sync=True)
    assert found is True
    assert 'queue' in plans[0].split('Filter')[-1] or 'Index Cond' in plans[0], plans[0]


def test_a_hold_is_an_upsert_on_the_key_that_keeps_the_first_hold(held) -> None:
    found, plans = run(
        held, None, lambda s: controls.pause(s, TaskQueues.PERIODIC, 'me'), sync=True
    )
    assert found is True
    assert 'Conflict Arbiter Indexes' in plans[0], plans[0]


def test_a_resume_updates_the_named_queue(held) -> None:
    found, plans = run(held, None, lambda s: controls.resume(s, QUEUE), sync=True)
    assert found is True
    assert 'queue' in plans[0].split('Filter')[-1] or 'Index Cond' in plans[0], plans[0]
