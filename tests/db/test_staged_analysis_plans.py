"""Plans of the statements behind the staged ingest's follow-up (pending the wave run: needs PostgreSQL 18).

A library of 100,000 photos beside another project's, every photo with a ``face_detector`` and a ``text_reader``
ledger row, a few thousand of them ``pending`` (a staged backlog). Run as the application role (``_app_plan``), no
planner option set: the lookup of a chunk's ``pending`` rows reads the ledger's primary key, "does the project hold
any ``pending`` row" and the next page of ``pending`` photos read the partial index ``ix_analysis_ledger_open``
and none of them reads the ledger by a sequential scan.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, ledger, library, neighbour
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from src.db.repos import pending_analysis, rerun_reads
from src.domain.staged_analysis import STAGE_OFF_REASON


pytestmark = pytest.mark.db

CHUNK = 64
BACKLOG_EVERY = 50


class Planned:
    def __init__(self, conn: Any, project: uuid.UUID) -> None:
        self.conn, self.project = conn, project


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    from _research_seed import make_project
    from _storage_seed import analyser

    project = make_project(conn, f'sa-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = analyser(conn, 'face_detector')
    for kind in ('face_detector', 'text_reader'):
        ledger(conn, project, det, kind, open_every=1_000_000)
        conn.execute(
            "UPDATE analysis_ledger SET state = 'pending' "
            'WHERE project_id = %s AND kind = %s AND photo_key %% %s = 1',
            (project, kind, BACKLOG_EVERY),
        )
    neighbour(conn)
    analyse(conn, 'photos', 'analysis_ledger')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'analysis_ledger'))


@pytest.fixture(scope='module')
def planned(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield Planned(conn, uuid.UUID(handle['project']))


def explain(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    values = {**compiled.params, **params}
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), values).fetchall())


def photo_keys(p: Planned) -> list[int]:
    return [
        r[0]
        for r in p.conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (p.project, CHUNK),
        )
    ]


def test_the_waiting_rows_of_a_chunk_are_read_by_the_ledger_key(planned: Planned) -> None:
    plan = explain(
        planned.conn,
        pending_analysis.WAITING_AMONG,
        {
            'project': planned.project,
            'kind': 'face_detector',
            'keys': photo_keys(planned),
            'stage_off': STAGE_OFF_REASON,
        },
    )
    assert 'analysis_ledger_pkey' in plan or 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def test_whether_a_project_has_pending_rows_reads_the_open_index(planned: Planned) -> None:
    plan = explain(
        planned.conn,
        pending_analysis.HAS_PENDING,
        {'project': planned.project, 'kinds': ['face_detector', 'text_reader']},
    )
    assert 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


@pytest.mark.parametrize('kind', ['face_detector', 'text_reader'])
def test_the_next_page_of_pending_photos_reads_the_open_index(planned: Planned, kind: str) -> None:
    plan = explain(
        planned.conn,
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM analysis_ledger l '
            "JOIN photos p ON p.photo_key = l.photo_key AND p.media_kind = 'photo' "
            'WHERE l.project_id = :project AND l.kind = :kind AND l.state = ANY(:states) '
            'AND l.photo_key > :after ORDER BY l.photo_key LIMIT :n'
        ),
        {
            'project': planned.project,
            'kind': kind,
            'states': ['pending'],
            'after': 0,
            'n': 5_000,
        },
    )
    assert 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


@pytest.mark.parametrize('kind', ['face_detector', 'text_reader', 'signals'])
def test_the_next_page_of_stage_off_photos_reads_the_open_index(
    planned: Planned, kind: str
) -> None:
    plan = explain(
        planned.conn,
        rerun_reads.STAGE_OFF_PAGE,
        {
            'project': planned.project,
            'kind': kind,
            'stage_off': STAGE_OFF_REASON,
            'after': 0,
            'n': 5_000,
        },
    )
    assert 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def test_the_photos_a_pass_has_not_run_on_are_found_by_the_ledger_key_not_a_scan(
    planned: Planned,
) -> None:
    """The ``not_run`` selector of the open-vocabulary status (plan 13 card VC5): the photos in photo order and an
    anti-join on the ledger's primary key ``(photo_key, kind)``."""
    plan = explain(
        planned.conn,
        rerun_reads.NOT_RUN_PAGE,
        {
            'project': planned.project,
            'kind': 'open_vocab',
            'stage_off': STAGE_OFF_REASON,
            'after': 0,
            'n': 5_000,
        },
    )
    assert 'analysis_ledger_pkey' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan
