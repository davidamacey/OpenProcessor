"""Seed helpers of the copy tests: a library, workspace projects and the combine provenance between them.

Rows are written as the superuser in SQL; nothing about them is under test beyond the keys, image ids
and provenance rows the copy walk follows. The runner's own helpers (``_job``, ``_trash``, ``_rows``,
the ``front`` fixture) are reused from ``test_erasure_runner``, not copied. A test module loads this
file as a plugin (``pytest_plugins``) to get the ``front`` fixture.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
from test_erasure_runner import _job, _rows, _trash, front  # fixture re-exported


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

__all__ = [
    'add_copy',
    'combine_run',
    'front',
    'job',
    'library_world',
    'lock_key',
    'rows',
    'slug_of',
    'trash',
    'workspace',
]

job = _job
rows = _rows
trash = _trash


def workspace(pg: Any, name: str) -> uuid.UUID:
    from _config_fixtures import make_project

    return make_project(pg, f'{name}-{uuid.uuid4().hex[:6]}')


def slug_of(pg: Any, project: uuid.UUID) -> str:
    return rows(pg, 'SELECT slug FROM projects WHERE id = %s', (project,))[0][0]


def lock_key(pg: Any, project: uuid.UUID) -> int:
    return rows(pg, 'SELECT lock_key FROM projects WHERE id = %s', (project,))[0][0]


async def library_world(pg: Any, n: int) -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
    """A library with ``n`` photos: its id, the photo keys and their image ids, in key order."""
    from _library_gf_seed import library_photos, library_project

    library = library_project(pg, 'lib')
    keys = await library_photos(library, n)
    found = dict(
        rows(
            pg,
            'SELECT photo_key, image_id FROM photos WHERE project_id = %s AND photo_key = ANY(%s)',
            (library, keys),
        )
    )
    return library, keys, [found[k] for k in keys]


def combine_run(pg: Any, target: uuid.UUID) -> uuid.UUID:
    """A combine run row (the job and its run); its id is a ``combine_job_id`` a provenance row names."""
    from _research_seed import make_job

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        job_id = make_job(conn, target, 'noop')
        conn.execute(
            'INSERT INTO combine_runs (job_id, target_project_id, holdout_mode, class_mapping) '
            "VALUES (%s, %s, 'union', '{}')",
            (job_id, target),
        )
    return job_id


def add_copy(
    pg: Any,
    project: uuid.UUID,
    image_id: uuid.UUID,
    origin: tuple[str, uuid.UUID] | None,
    *,
    storage_key: str = 'k/copy.jpg',
    sha256: bytes | None = None,
    run_tag: str | None = None,
    combine_job: uuid.UUID | None = None,
    with_item: bool = True,
) -> int:
    """A photo of ``project`` with ``image_id`` and, when ``origin`` is given, a combine provenance
    row naming ``(origin slug, origin image id)``. Returns the photo key. A copy a combine run made
    has ``run_tag`` equal to its job id; ``combine_job=None`` counts as a copy too."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, content_sha256, storage_key, '
            'size_bytes, width, height, frame, decode_route, source, ingest_run_tag) '
            "VALUES (%s, %s, %s, %s, %s, 1, 1, 1, 1, 'x', 'camera', %s) RETURNING photo_key",
            (project, image_id, os.urandom(16), sha256, storage_key, run_tag),
        ).fetchone()
        assert key is not None
        if with_item:
            conn.execute(
                'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s)',
                (project, key[0], uuid.uuid4()),
            )
        if origin is not None:
            conn.execute(
                'INSERT INTO photo_provenance (photo_key, project_id, kind, combine_job_id, '
                "origin_project_slug, origin_image_id) VALUES (%s, %s, 'combine', %s, %s, %s)",
                (key[0], project, combine_job, origin[0], origin[1]),
            )
    return int(key[0])
