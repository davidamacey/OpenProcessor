"""Plans of the selectors for the analyses a photo may never have run (plan 17 section 3.5; pending the wave run: needs
PostgreSQL 18).

A library of 100,000 photos beside another project's, every photo with a ``face_detector`` ledger row ``done`` and a
``photo_signals`` row, one photo in fifty already with a ``face_expressions`` row. Run as the application role
(``_app_plan``), no planner option set: the page of photos with no row walks the photos in key order and finds each
photo's ledger rows by the primary key ``(photo_key, kind)``, the chunk's lookup reads the same key, and neither reads
the ledger or ``photo_signals`` by a sequential scan.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, ledger, library, neighbour
from sqlalchemy.dialects import postgresql

from src.db.repos import absent_analysis
from src.domain.staged_analysis import STAGE_OFF_REASON


pytestmark = pytest.mark.db

CHUNK = 64
JUDGED_EVERY = 50


class Planned:
    def __init__(self, conn: Any, project: uuid.UUID) -> None:
        self.conn, self.project = conn, project


@pytest.fixture(scope='module')
def planned(pg):
    from _research_seed import make_project
    from _storage_seed import analyser

    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'ab-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        det = analyser(conn, 'face_detector')
        ledger(conn, project, det, 'face_detector', open_every=1_000_000)
        conn.execute(
            'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, exposure) '
            'SELECT photo_key, project_id, %s, 10, 0.1 FROM photos WHERE project_id = %s',
            (analyser(conn, 'signals'), project),
        )
        conn.execute(
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT photo_key, project_id, 'face_expressions', %s, 'done' FROM photos "
            'WHERE project_id = %s AND photo_key %% %s = 0',
            (analyser(conn, 'face_expressions'), project, JUDGED_EVERY),
        )
        neighbour(conn)
        analyse(conn, 'photos', 'analysis_ledger', 'photo_signals')
        yield Planned(conn, project)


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


def test_a_statement_is_planned_for_every_kind_that_has_a_basis() -> None:
    assert set(absent_analysis.BASIS) == set(absent_analysis.PAGES) == set(absent_analysis.AMONG)


@pytest.mark.parametrize('kind', ['face_expressions', 'focus_grid'])
def test_the_page_of_photos_with_no_row_reads_the_photos_in_key_order_and_the_ledger_by_key(
    planned: Planned, kind: str
) -> None:
    plan = explain(
        planned.conn,
        absent_analysis.PAGES[kind],
        {'project': planned.project, 'kind': kind, 'after': 0, 'n': 5_000},
    )
    assert 'ix_photos_project_photo' in plan or 'photos_pkey' in plan, plan
    assert 'analysis_ledger_pkey' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan
    assert 'Seq Scan on photo_signals' not in plan, plan
    assert 'JIT' not in plan, plan


@pytest.mark.parametrize('kind', ['face_expressions', 'focus_grid'])
def test_the_lookup_of_a_chunk_reads_the_ledger_by_key(planned: Planned, kind: str) -> None:
    plan = explain(
        planned.conn,
        absent_analysis.AMONG[kind],
        {
            'project': planned.project,
            'kind': kind,
            'keys': photo_keys(planned),
            'stage_off': STAGE_OFF_REASON,
        },
    )
    assert 'analysis_ledger_pkey' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan
    assert 'Seq Scan on photo_signals' not in plan, plan
