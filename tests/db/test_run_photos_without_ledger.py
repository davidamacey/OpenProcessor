"""``analysers.run_photos_without_ledger`` on PostgreSQL (pending the wave run: PostgreSQL 18).

A batch sent again after a killed request answers ``duplicate`` for the photos the request stored;
the open-vocabulary step then queues the ones of the same run that no ledger row names. The query
reads the photos by ``uq_photos_image_id`` and the ledger by its primary key (photo, kind).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _app_plan import app_explain
from fixtures.job_rows import make_project

from src.db.repos import analysers as repo
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

RUN = '01a21510-3cbe-7271-a230-85cc45d8a3f1'
FILLER = 20_000


def _photo(conn: psycopg.Connection, project: uuid.UUID, image: uuid.UUID, tag: str | None) -> None:
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, ingest_run_tag) '
        "VALUES (%s, %s, decode(repeat('00', 16), 'hex'), %s, 1, 1, 1, 1, 'x', 'bulk', %s)",
        (project, image, f'k/{image}', tag),
    )


@pytest.fixture
def world(pg: PgDatabase):
    """Photos of the run: ``queued`` (an ``open_vocab`` entry), ``wrong_kind`` (an entry of another
    kind only), ``bare`` (none); ``other`` of another run; a filler of the same big run."""
    project = make_project(pg)
    queued, wrong_kind, bare, other = (uuid.uuid4() for _ in range(4))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        _photo(conn, project, queued, RUN)
        _photo(conn, project, wrong_kind, RUN)
        _photo(conn, project, bare, RUN)
        _photo(conn, project, other, 'another-run')
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source, ingest_run_tag) SELECT %s, gen_random_uuid(), '
            "decode(repeat('00', 16), 'hex'), 'f' || g, 1, 1, 1, 1, 'x', 'bulk', %s "
            'FROM generate_series(1, %s) g',
            (project, RUN, FILLER),
        )
        analyser = conn.execute(
            "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('open_vocab', "
            "'s', '1', %s) ON CONFLICT DO NOTHING RETURNING analyser_id",
            (uuid.uuid4().hex * 2,),
        ).fetchone()
        assert analyser is not None
        for image, kind in ((queued, 'open_vocab'), (wrong_kind, 'geocoder')):
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "SELECT photo_key, project_id, %s, %s, 'pending' FROM photos WHERE image_id = %s",
                (kind, analyser[0], image),
            )
        conn.execute('ANALYZE photos')
    return project, queued, wrong_kind, bare, other


def _find(project: uuid.UUID, ids: list[str]) -> list[str]:
    async def run() -> list[str]:
        async with async_session_factory()() as session, project_tx(session, project):
            return await repo.run_photos_without_ledger(
                session, project, RUN, ids, kind='open_vocab'
            )

    return asyncio.run(run())


def test_it_names_the_runs_photos_that_have_no_entry_of_the_kind(pg, world) -> None:
    project, queued, wrong_kind, bare, other = world
    asked = [i.hex for i in (queued, wrong_kind, bare, other, uuid.uuid4())]
    # `queued` has an entry; `other` is another run's; the last is no photo
    assert sorted(_find(project, asked)) == sorted([wrong_kind.hex, bare.hex])
    assert _find(project, []) == []


def test_its_plan_reads_the_photos_by_image_id_and_the_ledger_by_its_key(pg, world) -> None:
    project, queued, wrong_kind, bare, _ = world
    statement = re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(repo._RUN_WITHOUT_LEDGER))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(
            row[0]
            for row in app_explain(
                conn,
                'EXPLAIN ' + statement,
                {
                    'project': project,
                    'run': RUN,
                    'kind': 'open_vocab',
                    'ids': [queued, wrong_kind, bare],
                },
            ).fetchall()
        )
    assert 'uq_photos_image_id' in plan, plan
    assert 'ix_photos_run_tag' not in plan, plan
    assert 'Seq Scan' not in plan, plan
