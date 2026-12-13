"""Plans of the RAW+JPEG pass statements (pending the wave run: needs PostgreSQL 18).

The ``planner`` frame of ``_library9_frame`` over this module's own loaders: 100,000 photos with a time every
three minutes and a capture row each, beside a neighbour library of the same size. Every plan runs as the
application role.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _library9_frame import (
    explain,
    named as _named,
    planner_frame,
    planner_tables,
    seed_planner,
    seeded_registry,
)
from fixtures.seed_cache import Seed

from src.db.repos.library_raw_pairs import (
    CANDIDATES_PER_PHOTO,
    CANDIDATES_SQL,
    FACTS_SQL,
    RAW_KEYS_SQL,
    RAW_NAME_PATTERN,
)


pytestmark = pytest.mark.db

SEEDED, seeded = seeded_registry()
PHOTOS = 100_000


@seeded('photos')
def _photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """Photos with keys written by hand (the foreign keys are off while loading); one in four is a camera RAW."""
    conn.execute(
        'INSERT INTO photos (photo_key, project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, source_identifier) OVERRIDING SYSTEM VALUE '
        "SELECT %(base)s + g, %(p)s, gen_random_uuid(), decode(repeat('00', 16), 'hex'), 'source_root/k/' || g, "
        "10, 6000, 4000, 1, 'gpu', 'test', "
        "'card/DSC_' || g || CASE WHEN g %% 4 = 0 THEN '.ARW' ELSE '.JPG' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PHOTOS},
    )


@seeded('photo_state')
def _states(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, favourite, hidden, '
        'archived, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '3 minutes', 'exif', false, "
        'false, false, 1, now() FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PHOTOS},
    )


@seeded('photo_capture')
def _capture(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
        'camera_make, camera_model) '
        "SELECT %(base)s + g, %(p)s, 1, 'ok', TIMESTAMP '2019-01-01' + g * interval '3 minutes', 'SONY', "
        "'ILCE-' || (g %% 8) FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PHOTOS},
    )


def test_rp2_the_raw_keys_page_walks_the_added_index_by_key(planner) -> None:
    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'after': 1 << 62,
        'raw_name': RAW_NAME_PATTERN,
        'lim': 200,
    }
    found = explain(conn, _named(RAW_KEYS_SQL), named, project=params['p'])
    assert 'ix_photo_state_added' in found, found
    assert 'Seq Scan on photo_state' not in found, found
    assert 'Seq Scan on photos' not in found, found


def test_rp1_the_neighbours_of_a_page_probe_the_taken_index_of_the_second(planner) -> None:
    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'keys': list(range(40_000, 40_200)),
        'per_photo': CANDIDATES_PER_PHOTO,
    }
    found = explain(conn, _named(CANDIDATES_SQL), named, project=params['p'])
    assert 'ix_photo_state_taken' in found, found
    assert 'Seq Scan on photo_state' not in found, found


def test_rp3_the_facts_of_the_named_photos_are_primary_key_reads(planner) -> None:
    conn, params = planner
    named = {**params, 'project': params['p'], 'keys': list(range(40_000, 40_400))}
    found = explain(conn, _named(FACTS_SQL), named, project=params['p'])
    assert 'Seq Scan on photo_state' not in found, found
    assert 'Seq Scan on photos' not in found, found
    assert 'Seq Scan on photo_capture' not in found, found


def _seed(conn: Any) -> dict[str, str]:
    return seed_planner(conn, SEEDED)


PG_MODULE_OWN_SEED = Seed(_seed, defer_foreign_keys=planner_tables(SEEDED))
"""Keep last: the tables are those of every loader above."""


@pytest.fixture(scope='module')
def planner(pg_module_own: Any) -> Any:
    yield from planner_frame(pg_module_own, PG_MODULE_OWN_SEED)
