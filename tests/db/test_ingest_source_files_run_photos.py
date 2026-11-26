"""``ingest_sources.stored_by_run_unsettled`` on PostgreSQL (pending the wave run: PostgreSQL 18).

A resumed bulk run answers a file it sent again with ``duplicate`` when the run that died stored the
photo before it could settle the queue row. The query names those photos: tagged with the run, and
named by no ``done`` row of the source. It runs only for a run that took over claimed files, once
per batch, by image id: ``uq_photos_image_id`` and ``ix_ingest_source_files_image``.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from fixtures.job_rows import insert_row, make_project, project_session

from src.db.repos import ingest_sources as repo


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

FILLER = 30_000
RUN = '01a21510-3cbe-7271-a230-85cc45d8a3f1'


def _photo(conn: psycopg.Connection, project: uuid.UUID, image: uuid.UUID, tag: str | None) -> None:
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, ingest_run_tag) '
        "VALUES (%s, %s, decode(repeat('00', 16), 'hex'), %s, 1, 1, 1, 1, 'x', 'bulk', %s)",
        (project, image, f'k/{image}', tag),
    )


@pytest.fixture
def world(pg: PgDatabase):
    """A project with one source, a job, photos (three tagged with the run and asked for, one with
    another run, a filler that the same big run also stored) and one settled file naming the second
    of the run's photos.

    The run is large on purpose: a resumed bulk run has stored thousands of photos, so the run tag
    narrows nothing and the batch's image ids are what the plan must read by. On a run of three
    photos the planner may pick ``ix_photos_run_tag`` and the plan says nothing about scale."""
    project = make_project(pg)
    job = insert_row(pg, project, 'running', kind='bulk_ingest_run', owner='w:1')
    with project_session(pg.engine('app'), project) as session:
        source = repo.insert(
            session,
            project,
            name=f's{uuid.uuid4().hex[:8]}',
            kind='folder',
            config={'path': '/x'},
            schedule={},
        ).id
        repo.enqueue(session, source, ['f1', 'f2'])
        repo.claim(session, source, job, 10)
    ours = [uuid.uuid4() for _ in range(3)]
    other = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for image in ours:
            _photo(conn, project, image, RUN)
        _photo(conn, project, other, 'another-run')
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source, ingest_run_tag) SELECT %s, gen_random_uuid(), '
            "decode(repeat('00', 16), 'hex'), 'f' || g, 1, 1, 1, 1, 'x', 'bulk', %s "
            'FROM generate_series(1, %s) g',
            (project, RUN, FILLER),
        )
        conn.execute('ANALYZE photos')
    with project_session(pg.engine('app'), project) as session:
        # the image id of a done row is the wire form the batch answer carries, as the runner writes it
        repo.mark_done(session, source, job, [('f1', ours[1].hex)])
    return project, source, ours, other


def test_it_names_the_photos_the_run_stored_and_no_row_has_settled(pg, world) -> None:
    project, source, ours, other = world
    asked = [i.hex for i in (*ours, other, uuid.uuid4())]
    with project_session(pg.engine('app'), project) as session:
        found = repo.stored_by_run_unsettled(session, source, project, RUN, asked)
    # the second is settled by f1, `other` belongs to another run, the last is no photo
    assert found == {ours[0].hex, ours[2].hex}


def test_it_asks_nothing_for_no_ids(pg, world) -> None:
    project, source, _, _ = world
    with project_session(pg.engine('app'), project) as session:
        assert repo.stored_by_run_unsettled(session, source, project, RUN, []) == set()


def test_its_plan_reads_the_photos_by_image_id_and_the_files_by_their_image_index(
    pg, world
) -> None:
    project, source, ours, _ = world
    statement = re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(repo._STORED_BY_RUN))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(
            row[0]
            for row in conn.execute(
                'EXPLAIN ' + statement,
                {'project': project, 'source': source, 'run': RUN, 'ids': [i.hex for i in ours]},
            ).fetchall()
        )
    assert 'uq_photos_image_id' in plan, plan
    assert 'ix_photos_run_tag' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
