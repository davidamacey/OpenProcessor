"""A database of the shape the query audit of 2026-12-05 found its slow statements in (pending the wave run).

Three projects of items, the one under test BETWEEN two neighbours: ``before`` (its keys are the lower ones,
so an ascending walk of a global key reads them first) and ``after`` (its keys are the higher ones, so a
descending walk does). The plan tests of the single-project worlds passed because a walk of a global key that
filters by project looks like a project range there. Every table a statement of the audit reads is filled
for all three projects with the same kind of rows, then analysed (``VACUUM ANALYZE`` for the tables an
index-only scan reads): captures, faces, places beside a 200,000-row gazetteer, classes, and 60,000 jobs
(nearly all finished) with events that point at them. No planner option is set.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from _item_read_support import new_project, seed_items
from _plan_seed import captures
from _storage_seed import analyser


NEIGHBOUR_ROWS = 40_000
TARGET_ROWS = 8_000
GEO_PLACES = 200_000
JOBS = 60_000
EVENTS = 30_000
CLASSES = 5
COUNTRIES = "ARRAY['DE', 'FR', 'IT', 'US', 'JP']"


@dataclass(frozen=True)
class AuditWorld:
    project: uuid.UUID
    before: uuid.UUID
    after: uuid.UUID
    analyser: int

    @property
    def everyone(self) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
        return (self.before, self.project, self.after)


def _faces(conn: Any, project: uuid.UUID, det: int) -> None:
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score, '
        "side_px) SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
        'array_fill(0.5::real, ARRAY[10]), 0.9, 80 FROM photos WHERE project_id = %s ORDER BY photo_key',
        (det, project),
    )


def _photo_state(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        "SELECT photo_key, project_id, TIMESTAMP '2020-01-01' + photo_key * interval '1 minute', 1, now() "
        'FROM photos WHERE project_id = %s ORDER BY photo_key',
        (project,),
    )


def _places(conn: Any, project: uuid.UUID, det: int) -> None:
    """A place for every photo of the project: 500 distinct places (geonames ids 1000 to 1499) whose country
    and first-level code are the ones the gazetteer rows of those ids carry."""
    place = '(1000 + photo_key %% 500)'
    conn.execute(
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, country_code, '
        f'admin1) SELECT photo_key, project_id, %s, {place}, ({COUNTRIES})[{place} %% 5 + 1], '
        f"'A' || ({place} %% 20) FROM photos WHERE project_id = %s ORDER BY photo_key",
        (det, project),
    )


def _gazetteer(conn: Any) -> None:
    conn.execute(
        'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, admin1_code, admin1_name, '
        'lat, lon, population, dataset_version) '
        f"SELECT g, 'place-' || g, 'place-' || g, ({COUNTRIES})[g %% 5 + 1], 'A' || (g %% 20), "
        "'Region ' || (g %% 20), -85 + (g %% 425) * 0.4, -179.8 + ((g / 425) %% 900) * 0.4, "
        "1000 + g %% 5000, '1' FROM generate_series(1, %s) g ON CONFLICT DO NOTHING",
        (GEO_PLACES,),
    )


def _classes(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, %s) ON CONFLICT DO NOTHING',
        (project, CLASSES),
    )
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key) '
        "SELECT %s, g, 'class ' || g, 'class_' || g FROM generate_series(0, %s) g "
        'ON CONFLICT DO NOTHING',
        (project, CLASSES - 1),
    )


def _jobs_and_events(conn: Any) -> None:
    """Deployment jobs: one in 200 queued, paused or interrupted, one in 50 failed, the rest completed,
    finished one every five seconds back from now; and events, each pointing at one of the first jobs."""
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, queued_at, '
        "finished_at, pause_reason) SELECT NULL, 'audit_kind_' || (g %% 8), 'jobs', s.status, "
        "interval '1 hour', 'audit', now() - g * interval '1 second', "
        "CASE WHEN s.status IN ('completed', 'failed') THEN now() - g * interval '5 seconds' END, "
        "CASE WHEN s.status = 'paused' THEN 'queue_paused' END "
        'FROM generate_series(1, %s) g CROSS JOIN LATERAL (SELECT CASE '
        "WHEN g %% 200 = 0 THEN 'queued' WHEN g %% 200 = 1 THEN 'paused' "
        "WHEN g %% 200 = 2 THEN 'interrupted' WHEN g %% 50 = 3 THEN 'failed' "
        "ELSE 'completed' END AS status) s",
        (JOBS,),
    )
    conn.execute(
        'INSERT INTO events (project_id, job_id, type, payload) '
        "SELECT NULL, j.id, 'job.status', '{}' FROM (SELECT id FROM jobs ORDER BY id LIMIT %s) j",
        (EVENTS,),
    )


def build(conn: Any) -> AuditWorld:
    """The world, in an autocommit superuser connection."""
    before = new_project(conn)
    seed_items(conn, before, NEIGHBOUR_ROWS)
    project = new_project(conn)
    seed_items(conn, project, TARGET_ROWS)
    after = new_project(conn)
    seed_items(conn, after, NEIGHBOUR_ROWS)
    det = analyser(conn, name='audit')
    _gazetteer(conn)
    for each in (before, project, after):
        captures(conn, each, det)
        _faces(conn, each, det)
        _photo_state(conn, each)
        _places(conn, each, det)
        _classes(conn, each)
    _jobs_and_events(conn)
    for table in (
        'photo_capture',
        'photo_state',
        'faces',
        'photo_places',
        'geo_places',
        'jobs',
        'events',
    ):
        conn.execute(f'VACUUM ANALYZE {table}')
    return AuditWorld(project, before, after, det)
