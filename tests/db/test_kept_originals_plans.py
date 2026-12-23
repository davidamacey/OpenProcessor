"""Plan of statement H4 (the health report's page of kept originals) at both ends of a library's mix.

A library imported by copy keeps every original under ``store/``; one that reads its photos where they lie
keeps few or none there. The page (``WHERE project_id AND photo_key > :after AND starts_with(storage_key,
'store/') ORDER BY photo_key LIMIT``) must be a walk of an index in key order, never a sort of the prefix's
rows, whatever share of the photos is kept: the plan is read at 4, 50 and 100 percent, each beside a neighbour
of the same mix. Every plan runs as the application role (``_app_plan.app_explain``).
"""

from __future__ import annotations

import re
import uuid

import psycopg
import pytest
from _library_seed import vacuum
from _research_seed import make_project
from _site_plan import explain

from src.db.repos.library_health import H4_UPLOADED_SQL


pytestmark = pytest.mark.db

PHOTOS = 20_000
NEIGHBOUR_PHOTOS = 180_000
SHARES = ((25, '4 percent'), (2, '50 percent'), (1, '100 percent'))
"""One photo in ``every`` is kept under ``store/``; the rest are read where they lie."""


def _load(conn: psycopg.Connection, project: uuid.UUID, n: int, every: int) -> None:
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        "decode_route, source, created_at) SELECT %(p)s, gen_random_uuid(), decode(repeat('00', 16), 'hex'), "
        "CASE WHEN g %% %(every)s = 0 THEN 'store/projects/1/originals/' || g ELSE 'source_root/k/' || g END, "
        "10, 640, 480, 1, 'gpu', 'test', now() - (%(n)s - g) * interval '2 hours' "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'n': n, 'every': every},
    )


@pytest.fixture(scope='module', params=SHARES, ids=[label for _, label in SHARES])
def kept_library(request, pg):
    """``(connection, project, every, a key in the middle of the library)``: a library of :data:`PHOTOS` photos of which one in ``every`` is kept under
    ``store/``, beside a neighbour of :data:`NEIGHBOUR_PHOTOS` with the same mix, analysed. The rows go when
    the share's tests end, so the next share is read on a table that holds only its own."""
    every, _label = request.param
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'kept-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'kept-nb-{uuid.uuid4().hex[:8]}')
        _load(conn, project, PHOTOS, every)
        _load(conn, other, NEIGHBOUR_PHOTOS, every)
        vacuum(conn, 'photos')
        middle = conn.execute(
            'SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY photo_key) FROM photos WHERE project_id = %s',
            (project,),
        ).fetchone()
        assert middle is not None
        yield conn, project, every, middle[0]
        # the database is the module's own; a DELETE runs every foreign key's trigger for each of the 200,000 rows
        conn.execute('TRUNCATE photos CASCADE')


def _page(after: int) -> str:
    return re.sub(
        r':(project|after|n)\b',
        lambda m: {'project': '%(p)s', 'after': str(after), 'n': '500'}[m.group(1)],
        H4_UPLOADED_SQL.text,
    )


@pytest.mark.parametrize('page', ['first', 'middle'])
def test_h4_the_kept_originals_page_walks_a_project_key_index_in_order(
    kept_library, page: str
) -> None:
    conn, project, every, middle = kept_library
    plan = explain(conn, _page(0 if page == 'first' else middle), {'p': project}, project=project)
    assert re.search(r'Index Scan using ix_photos_(uploaded|project_photo)', plan), plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Sort' not in plan, plan
    if every == SHARES[0][0]:
        assert 'ix_photos_uploaded' in plan, plan
