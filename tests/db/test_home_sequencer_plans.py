"""Plans of the statements that read the home sequencer's hold (pending the wave run: needs PostgreSQL 18).

The worker's claim, its refusal reason and the reaper's rules c and d each read the sequencer's hold from the one
``deployment_settings`` row of ``vlm_paused_for_training`` beside a person's ``queue_controls`` row. The table holds a
handful of rows, so a planner left to itself reads it with a sequential scan; the test turns that off to show that
every statement has the primary key to use, and runs them as the application role under row-level security
(``_app_plan``). A second test runs the hold's predicate as that role.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain, as_app

from src.db.repos import jobs, jobs_reaper
from src.domain import gpu_arbiter_state as state


pytestmark = pytest.mark.db

EXEMPT = ['library_erasure']


def _bound(statement: Any) -> str:
    """``:name`` parameters as psycopg's ``%(name)s``."""
    return re.sub(r':(\w+)', r'%(\1)s', str(statement))


@pytest.fixture
def conn(pg: Any):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        connection.execute('DELETE FROM deployment_settings WHERE key = %s', (state.KEY,))
        yield connection
        connection.execute('DELETE FROM deployment_settings WHERE key = %s', (state.KEY,))


def _plan(conn: Any, statement: str, params: dict[str, Any]) -> str:
    conn.execute('SET enable_seqscan = off')
    rows = app_explain(conn, f'EXPLAIN (COSTS OFF) {_bound(statement)}', params).fetchall()
    return '\n'.join(r[0] for r in rows)


CASES = {
    'claim': (
        str(jobs._CLAIM),
        {'id': uuid.uuid4(), 'owner': 'o', 'ttl': 60, 'exempt': EXEMPT},
    ),
    'claim refusal': (str(jobs._REFUSAL), {'id': uuid.uuid4(), 'exempt': EXEMPT}),
    'rule c': (
        str(jobs_reaper._SELECT_UNDISPATCHED),
        {'after': 30.0, 'batch': 50, 'exempt': EXEMPT},
    ),
    'rule d': (
        str(jobs_reaper._FAIL_QUEUE_WAIT),
        {'batch': 50, 'exempt': EXEMPT},
    ),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_the_hold_is_read_by_the_primary_key_of_the_settings_row(conn: Any, name: str) -> None:
    statement, params = CASES[name]
    plan = _plan(conn, statement, params)
    assert 'pk_deployment_settings' in plan, plan
    assert 'queue_controls' in plan, plan


def test_the_hold_predicate_is_true_only_for_a_queue_the_sequencer_names(conn: Any) -> None:
    held = {state.SEQUENCER: state.SequencerRecord(held_queues=('library',)).to_json()}
    probe = _bound(
        "SELECT NOT (EXISTS (SELECT 1 FROM deployment_settings d WHERE d.key = 'vlm_paused_for_training' "
        "AND (d.value #> '{sequencer,held_queues}') @> to_jsonb(CAST(%(queue)s AS text))))"
    )
    # the predicate of the four statements, run alone as the application role
    for queue, document, expected in (
        ('library', None, True),
        ('library', held, False),
        ('media_analyse', held, True),
        ('library', {state.ARBITER: {'claims': []}}, True),
    ):
        conn.execute('DELETE FROM deployment_settings WHERE key = %s', (state.KEY,))
        if document is not None:
            conn.execute(
                'INSERT INTO deployment_settings (key, value, updated_by) VALUES (%s, %s::jsonb, %s)',
                (state.KEY, json.dumps(document), 'test'),
            )
        with as_app(conn) as app:
            assert app.execute(probe.replace('%(queue)s', '%s'), (queue,)).fetchone() == (expected,)
