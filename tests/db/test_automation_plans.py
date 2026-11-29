"""Plans of the statements of rules with actions (lane L-RU; pending the wave run: needs PostgreSQL 18).

The ``planner`` frame of ``test_library9_plans.py``, for this lane's statements only: a project beside a neighbour
that holds as many rows, each table loaded by a ``@seeded`` function (one ``generate_series`` statement per table,
with the foreign-key triggers off), every table analysed, the planner on its defaults. Every plan runs as the
application role (``_app_plan.app_explain``: under row-level security, as the product runs a statement).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project


pytestmark = pytest.mark.db

SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'ru-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'ru-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for _table, loader in SEEDED:
            loader(conn, project, 0)
            loader(conn, other, 1_000_000)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({table for table, _ in SEEDED}))
        yield conn, {'p': project}


PHOTOS = 100_000


@seeded('photo_state')
def _photo_state(conn: Any, project: uuid.UUID, base: int) -> None:
    """100,000 photos in the default list (the shape of the library frame's photo state)."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, favourite, hidden, archived, '
        "revision, updated_at) SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '3 minutes', "
        "'exif', false, false, false, 1, now() FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PHOTOS},
    )


@seeded('photos')
def _photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """The catalogue rows of the same photos, stored by ingest groups of 100 (one transaction id each, as
    ``added_xid``), so the rules' walk has the shape of a real library."""
    conn.execute(
        'INSERT INTO photos (photo_key, project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, added_xid) OVERRIDING SYSTEM VALUE SELECT %(base)s + g, %(p)s, '
        "gen_random_uuid(), decode(repeat('00', 16), 'hex'), 'p/' || g, 10, 640, 480, 1, 'gpu', 'test', "
        '(10000 + %(base)s + g / 100)::text::xid8 FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PHOTOS},
    )


# --- lane L-RU: rules with actions (statements A1, A2, A3 and the runs list) --------------------

AUTOMATION_RULE = uuid.UUID('3d5f7a91-4b6c-4e80-9a2e-6c8d0f1b3a45')
AUTOMATION_ROWS = 100_000


@seeded('automation_runs')
def _automation_runs(conn: Any, project: uuid.UUID, base: int) -> None:
    """Half the photos acted on by one action of one rule (the "acted once" rows of a busy rule)."""
    conn.execute(
        'INSERT INTO automation_runs (project_id, rule_id, action_id, action, photo_key, op_id) '
        "SELECT %(p)s, %(rule)s, 'act-1', 'set_favourite', %(base)s + g, gen_random_uuid() "
        'FROM generate_series(2, %(n)s, 2) g',
        {'p': project, 'rule': AUTOMATION_RULE, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('automation_cursors')
def _automation_cursors(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO automation_cursors (rule_id, project_id, rule_revision, after_xid, after_key) '
        'VALUES (%(rule)s, %(p)s, 1, (10500 + %(after)s)::text::xid8, %(after)s)',
        {'rule': uuid.uuid4() if base else AUTOMATION_RULE, 'p': project, 'after': base + 50_000},
    )


@seeded('analysis_ledger')
def _text_ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """The text reader has settled every photo but one in ten."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'text_reader', 1, CASE WHEN g %% 10 = 0 THEN 'pending' ELSE 'done' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('claims')
def _confirmed_faces(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_face_id, subject_entity_key, added_xid) SELECT %(p)s, 'human', 'human', 'face_confirmed', "
        "'face', %(base)s + g, gen_random_uuid(), %(base)s + 1, (20000 + %(base)s + g / 1000)::text::xid8 "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('label_operations')
def _automation_operations(conn: Any, project: uuid.UUID, base: int) -> None:
    """The library keeps at most 6,000 operations; a rule's runs are a few of them."""
    conn.execute(
        'INSERT INTO label_operations (project_id, kind, status, params, created_by, created_at) '
        "SELECT %(p)s, CASE WHEN g %% 6 = 0 THEN 'automation_run' ELSE 'annotate' END, 'written', "
        "jsonb_build_object('rule_id', %(rule)s::text, 'action', 'archive'), 'human:library', "
        "now() - g * interval '1 minute' FROM generate_series(1, 6000) g",
        {'p': project, 'rule': str(AUTOMATION_RULE)},
    )


def _automation_params(conn: Any, project: uuid.UUID, keys: list[int]) -> dict[str, Any]:
    return {
        'project': project,
        'keys': keys,
        'lim': 1000,
        'rule': str(AUTOMATION_RULE),
        'action_id': 'act-1',
        'after_xid': '10500',
        'after_key': 50_000,
        'kind': 'text_reader',
        'n': 10_000,
    }


def _automation_plan(planner: Any, sql: Any, keys: list[int] | None = None) -> str:
    conn, params = planner
    project = params['p']
    found = app_explain(
        conn,
        'EXPLAIN ' + _psycopg(sql),
        _automation_params(conn, project, keys or list(range(50_001, 51_001))),
        project=project,
    )
    return '\n'.join(r[0] for r in found.fetchall())


def test_a1_the_candidates_probe_the_acted_rows_by_the_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    sql = repo.candidate_statement(
        ('s.project_id = :project',), trigger='text_read', action='set_favourite', entity_param=None
    )
    plan = _automation_plan(planner, sql)
    assert 'pk_automation_runs' in plan, plan
    for table in ('automation_runs', 'photo_state', 'analysis_ledger'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_a2_the_cursor_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.READ_CURSOR_SQL.text)
    assert 'pk_automation_cursors' in plan, plan


def test_a3_the_window_walks_the_photos_by_transaction_and_key_and_stops_at_its_limit(
    planner,
) -> None:
    """Audit B2: the window reads ``photos`` after the ``(added_xid, photo_key)`` cursor on
    ``ix_photos_added_xid`` in index order (no sort), below the snapshot horizon."""
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.KEYS_AFTER_SQL.text)
    assert 'ix_photos_added_xid' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Sort' not in plan, plan


def test_a3_the_window_reads_each_photos_ledger_row_by_its_primary_key(planner) -> None:
    """Audits B1 and B2: the pipeline triggers' window joins each photo's ledger row of the trigger's kind
    (missing or ``pending`` holds the cursor) by ``pk_analysis_ledger (photo_key, kind)``, never a scan of the
    ledger, while it walks ``ix_photos_added_xid``."""
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.LEDGER_AFTER_SQL.text)
    assert 'pk_analysis_ledger' in plan, plan
    assert 'ix_photos_added_xid' in plan, plan
    assert 'Limit' in plan, plan
    for table in ('analysis_ledger', 'photos'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_a3_the_confirmed_faces_walk_their_partial_index_in_order(planner) -> None:
    """Audit B2: the ``face_confirmed`` claims after the ``(added_xid, claim_id)`` cursor, on the partial
    index in its order."""
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.CONFIRMED_AFTER_SQL.text)
    assert 'ix_claims_face_confirmed' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on claims' not in plan, plan
    assert 'Sort' not in plan, plan


def test_ru_the_runs_of_a_rule_walk_the_recent_operations_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.RUNS_SQL.text)
    assert 'ix_label_operations_recent' in plan or 'ix_label_operations_project_kind' in plan, plan
    assert 'Seq Scan on label_operations' not in plan, plan
