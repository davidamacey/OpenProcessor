"""``ingest_sources.stored_by_run_unsettled`` on PostgreSQL (pending the wave run: PostgreSQL 18).

A resumed bulk run answers a file it sent again with ``duplicate`` when the run that died stored the
photo before it could settle the queue row. The query names those photos: tagged with the run, and
named by no ``done`` row of the source, each with what the store holds of it (items, how many have a
vector, how many failed in the encoder, the decode route): the runner adds those crops to its totals
because the route counts them only for the answer that stored the photo. It runs only for a run that
took over claimed files, once per batch, by image id: ``uq_photos_image_id``,
``ix_ingest_source_files_image``, ``ix_items_photo_key`` and the primary keys of the vector table and
of ``vector_gaps``.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from fixtures.job_rows import insert_row, project_session

from src.db.repos import ingest_sources as repo


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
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


def _photo_with_item(conn: psycopg.Connection, project: uuid.UUID, item_mod: int) -> uuid.UUID:
    """The image id of a photo of the project whose (only) item key is ``item_mod`` modulo 5 and that
    no earlier call took: the world gives a vector to every item but each fifth."""
    row = conn.execute(
        'SELECT p.image_id FROM photos p JOIN items i ON i.photo_key = p.photo_key '
        'WHERE p.project_id = %s AND i.item_key %% 5 = %s AND p.ingest_run_tag IS NULL '
        'ORDER BY i.item_key LIMIT 1',
        (project, item_mod),
    ).fetchone()
    assert row is not None
    return row[0]


@pytest.fixture
def world(pg: PgDatabase, scratch_world: World):
    """The project of ``scratch_world`` (a vector for every item but each fifth), with one source, a
    job and these photos tagged with the run:

    - ``ours[0]``: an embedded item and a second item with no vector and no gap (not tried),
    - ``ours[1]``: an embedded item, settled by a ``done`` file,
    - ``ours[2]``: an item with no vector and a ``failed`` gap,
    - ``ours[3]``: no item at all,
    and ``other``, a photo of another run. A filler that the same big run also stored makes the run
    large on purpose: a resumed bulk run has stored thousands of photos, so the run tag narrows
    nothing and the batch's image ids are what the plan must read by. On a run of a few photos the
    planner may pick ``ix_photos_run_tag`` and the plan says nothing about scale."""
    project = scratch_world.project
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
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        first = _photo_with_item(conn, project, 1)
        conn.execute('UPDATE photos SET ingest_run_tag = %s WHERE image_id = %s', (RUN, first))
        second = _photo_with_item(conn, project, 2)
        conn.execute('UPDATE photos SET ingest_run_tag = %s WHERE image_id = %s', (RUN, second))
        failed = _photo_with_item(conn, project, 0)
        conn.execute('UPDATE photos SET ingest_run_tag = %s WHERE image_id = %s', (RUN, failed))
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id, created_at, sort_area, sort_rank) '
            'SELECT project_id, photo_key, gen_random_uuid(), now(), 0.5, 1 FROM photos '
            'WHERE image_id = %s',
            (first,),
        )
        conn.execute(
            'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
            "SELECT %s, i.project_id, i.item_key, 'failed' FROM items i JOIN photos p "
            'ON p.photo_key = i.photo_key WHERE p.image_id = %s',
            (scratch_world.item_space.id, failed),
        )
        empty, other = uuid.uuid4(), uuid.uuid4()
        _photo(conn, project, empty, RUN)
        _photo(conn, project, other, 'another-run')
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source, ingest_run_tag) SELECT %s, gen_random_uuid(), '
            "decode(repeat('00', 16), 'hex'), 'f' || g, 1, 1, 1, 1, 'x', 'bulk', %s "
            'FROM generate_series(1, %s) g',
            (project, RUN, FILLER),
        )
        for table in ('photos', 'items', 'vector_gaps'):
            conn.execute(f'ANALYZE {table}')
    ours = [first, second, failed, empty]
    with project_session(pg.engine('app'), project) as session:
        # the image id of a done row is the wire form the batch answer carries, as the runner writes it
        repo.mark_done(session, source, job, [('f1', second.hex)])
    return project, source, ours, other, scratch_world.item_space


def _call(pg: PgDatabase, world: Any, ids: list[str]) -> dict[str, repo.StoredPhoto]:
    project, source, _, _, space = world
    with project_session(pg.engine('app'), project) as session:
        return repo.stored_by_run_unsettled(
            session, source, project, RUN, ids, vector_table=space.vector_table, space_id=space.id
        )


def test_it_names_the_photos_the_run_stored_and_no_row_has_settled(pg, world) -> None:
    _, _, ours, other, _ = world
    asked = [i.hex for i in (*ours, other, uuid.uuid4())]
    found = _call(pg, world, asked)
    # ours[1] is settled by f1, `other` belongs to another run, the last is no photo
    assert found == {
        ours[0].hex: repo.StoredPhoto(2, 1, 0, 'x'),
        ours[2].hex: repo.StoredPhoto(1, 0, 1, 'x'),
        ours[3].hex: repo.StoredPhoto(0, 0, 0, 'x'),
    }


def test_it_asks_nothing_for_no_ids(pg, world) -> None:
    assert _call(pg, world, []) == {}


def test_its_plan_reads_the_photos_by_image_id_and_the_files_by_their_image_index(
    pg, world
) -> None:
    project, source, ours, _, space = world
    statement = re.sub(
        r'(?<!:):(\w+)', r'%(\1)s', repo.stored_by_run_statement(space.vector_table).text
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # the seeded tables hold a handful of rows; the plan must show the index path it takes at size
        conn.execute('SET enable_seqscan = off')
        plan = '\n'.join(
            row[0]
            for row in app_explain(
                conn,
                'EXPLAIN ' + statement,
                {
                    'project': project,
                    'source': source,
                    'run': RUN,
                    'ids': [i.hex for i in ours],
                    'space': space.id,
                },
            ).fetchall()
        )
    assert 'uq_photos_image_id' in plan, plan
    assert 'ix_photos_run_tag' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on items' not in plan, plan
    assert 'Seq Scan on vector_gaps' not in plan, plan
    assert f'Seq Scan on {space.vector_table.split(".", 1)[1]}' not in plan, plan
