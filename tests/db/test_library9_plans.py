"""Plans of the chapter 9 statements that read an index of revision 0031 (pending the wave run: PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, each table loaded by a function registered
with ``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. Every plan runs as the application role
(``_app_plan.app_explain``: under row-level security, as the product runs a statement). The gate runs the
whole file again against a library filled by ``scripts/validation/ch2_seed_rows.py 500000`` (see the card
of the lane that owns the statement). A lane that adds a statement appends a loader for the rows it needs
and one test function that explains the statement and asserts the index it names and no sequential scan
of its table; it edits nothing above its own lines.

Statement PP1 (lane L-PP), the pinned people first, is B9's.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project


pytestmark = pytest.mark.db

PERSONS = 30_000
PINNED_EVERY = 300
"""One person in 300 is pinned: a library pins a handful of people, not a tenth of them."""
SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def explain(conn: Any, statement: str, params: dict[str, Any], *, project: uuid.UUID) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def assert_plan(conn: Any, params: dict[str, Any], statement: str, table: str, index: str) -> None:
    found = explain(conn, statement, params, project=params['p'])
    assert index in found, f'{index} is not used:\n{found}'
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


@seeded('person_details')
def _persons(conn: Any, project: uuid.UUID, base: int) -> None:
    """30,000 people with a birth date; one in 300 is pinned, the pin times spread over a year."""
    conn.execute(
        'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, pinned_at) '
        'SELECT %(base)s + g, %(p)s, 1 + mod(g, 12), 1 + mod(g, 28), '
        "CASE WHEN mod(g, %(every)s) = 0 THEN now() - g * interval '17 minutes' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PERSONS, 'every': PINNED_EVERY},
    )


STATS_PHOTOS = 20_000
"""Photos of the library the statistics read; the neighbour holds nine times as many (a library is a small part of the table)."""


@seeded('photos')
def _photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """Photos two hours apart (a library spans years, so the last 365 days are a small part), uploaded and on folders."""
    n = STATS_PHOTOS if base == 0 else 9 * STATS_PHOTOS
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        "decode_route, source, created_at) SELECT %(p)s, gen_random_uuid(), decode(repeat('00', 16), 'hex'), "
        "CASE WHEN g %% 2 = 0 THEN 'store/projects/1/originals/' || g ELSE 'source_root/k/' || g END, 10, 640, 480, "
        "1, 'gpu', 'test', now() - (%(n)s - g) * interval '2 hours' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': n},
    )


@seeded('photo_files')
def _photo_files(conn: Any, project: uuid.UUID, base: int) -> None:
    n = STATS_PHOTOS if base == 0 else 9 * STATS_PHOTOS
    conn.execute(
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
        "SELECT %(base)s + g, %(p)s, CASE WHEN g %% 2 = 0 THEN 'motion' ELSE 'raw' END, 'x/' || g, 1 "
        'FROM generate_series(1, %(n)s / 10) g',
        {'p': project, 'base': base, 'n': n},
    )


@seeded('library_videos')
def _videos(conn: Any, project: uuid.UUID, base: int) -> None:
    n = 2_000 if base == 0 else 18_000
    conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, trashed_at) '
        "SELECT %(p)s, %(base)s || '-' || g, 'v' || g || '.mp4', 1000 + g, CASE WHEN g %% 20 = 0 THEN now() END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': n},
    )


@seeded('library_statistics')
def _statistics(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        "INSERT INTO library_statistics (project_id, body) VALUES (%(p)s, '{}'::jsonb)",
        {'p': project},
    )


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for _table, loader in SEEDED:
            loader(conn, project, 0)
            loader(conn, other, 1_000_000)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({table for table, _ in SEEDED}))
        yield conn, {'p': project}


PINNED_PEOPLE = (
    'SELECT d.entity_key, d.pinned_at FROM person_details d '
    'WHERE d.project_id = %(p)s AND d.pinned_at IS NOT NULL ORDER BY d.pinned_at'
)
"""The shape of the read the people list makes for the pinned people (lane L-PP's statement names the same
predicate and order, so it reads ``ix_person_details_pinned``)."""


def test_pp1_the_pinned_people_use_the_pinned_index(planner) -> None:
    conn, params = planner
    assert_plan(conn, params, PINNED_PEOPLE, 'person_details', 'ix_person_details_pinned')


MAP_PHOTOS = 100_000


@seeded('photo_state')
def _located_photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """100,000 photos with a time every three minutes and a position on 60 percent of them (the shape of
    G0a's library: a map area is a few percent of the located photos)."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, lat, lon, '
        'location_source, favourite, hidden, archived, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '3 minutes', 'exif', "
        'CASE WHEN g %% 5 < 3 THEN 30 + (g %% 3000) / 100.0 END, '
        'CASE WHEN g %% 5 < 3 THEN -10 + (g %% 4000) / 100.0 END, '
        "CASE WHEN g %% 5 < 3 THEN 'exif' END, false, false, false, 1, now() "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': MAP_PHOTOS},
    )


def test_ft_the_list_of_a_map_area_with_a_date_range_reads_an_index(planner) -> None:
    """Lane L-FT: the timeline follows the map area and a date range (INTERFACE section 6, row E9). The
    statement is the one ``query.build`` compiles for ``geo_bbox`` with ``taken_from`` and ``taken_to``."""
    import re

    from src.db.queries.library_filter import LibraryScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    conn, params = planner
    scope = LibraryScope(project_id=params['p'], location_policy='store')
    spec = LibraryFilterSpec(
        geo_bbox=(5.0, 38.0, 12.0, 41.0), taken_from='2019-03-01', taken_to='2019-06-01'
    )
    sql, bound = query.build(scope, query.ListSpec(spec)).statement('v', None, 100)
    found = explain(conn, re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql), {**bound}, project=params['p'])
    assert 'ix_photo_state_location' in found or 'ix_photo_state_taken' in found, found
    assert 'Seq Scan on photo_state' not in found, found


def test_s1_the_snapshot_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos.library_statistics import SNAPSHOT_SQL

    conn, params = planner
    statement = SNAPSHOT_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'library_statistics', 'library_statistics_pkey')


def test_s1_the_photo_bytes_use_the_project_index_and_no_sequential_scan(planner) -> None:
    from src.db.repos.library_statistics import PHOTO_BYTES_SQL

    conn, params = planner
    statement = (
        PHOTO_BYTES_SQL.text.replace(':project', '%(p)s')
        .replace(':uploaded', "'store/%%'")
        .replace(':folders', "'source_root/%%'")
    )
    assert_plan(conn, params, statement, 'photos', 'ix_photos_')


def test_s1_the_heatmap_reads_the_last_365_days_through_an_index(planner) -> None:
    from src.db.repos.library_statistics import ADDED_DAYS_SQL

    conn, params = planner
    statement = ADDED_DAYS_SQL.text.replace(':project', '%(p)s').replace(
        ':since', "now() - interval '365 days'"
    )
    assert_plan(conn, params, statement, 'photos', 'ix_photos_')


def test_s1_the_motion_and_raw_counts_use_the_project_index(planner) -> None:
    from src.db.repos.library_statistics import FILE_ROLES_SQL

    conn, params = planner
    statement = FILE_ROLES_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'photo_files', 'ix_photo_files_project_id')


def test_s1_the_video_totals_are_an_index_only_scan_of_the_size_index(planner) -> None:
    from src.db.repos.library_statistics import VIDEOS_SQL

    conn, params = planner
    statement = VIDEOS_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'library_videos', 'ix_library_videos_size')
