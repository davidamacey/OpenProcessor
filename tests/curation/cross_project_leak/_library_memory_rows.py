"""A memory and an event of the library world: the rows the generator and the events job would have
written, so the memory and event routes of the isolation sweep answer a real row of the library.

Both hold the world's first two photos (the ones with a capture time) as machine members, and those
photos are processed (faces detected and grouped), so they pass the memories' eligibility.
"""

from __future__ import annotations

import uuid
from typing import Any


MEMORY_NAME = 'shelf-memory'
EVENT_NAME = 'shelf-event'
MEMBERS = 2
"""The photos each of the two holds: the first ones of the world, which have a capture time."""
DIGEST = 'e' * 64


def _analyser(conn: Any) -> int:
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        ('memories', 'sweep', '1', DIGEST),
    )
    row = conn.execute(
        "SELECT analyser_id FROM analysers WHERE kind = 'memories' AND name = 'sweep' "
        'AND version = %s AND config_sha256 = %s',
        ('1', DIGEST),
    ).fetchone()
    return int(row[0])


def _dated_photos(conn: Any, project: uuid.UUID) -> list[int]:
    rows = conn.execute(
        'SELECT photo_key FROM photo_state WHERE project_id = %s AND taken_local IS NOT NULL '
        'ORDER BY photo_key LIMIT %s',
        (project, MEMBERS),
    ).fetchall()
    return [int(r[0]) for r in rows]


def _processed(conn: Any, project: uuid.UUID, photos: list[int], analyser: int) -> None:
    for photo in photos:
        for kind in ('face_detector', 'face_grouping'):
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "VALUES (%s, %s, %s, %s, 'done') "
                "ON CONFLICT (photo_key, kind) DO UPDATE SET state = 'done'",
                (photo, project, kind, analyser),
            )


def _entity(
    conn: Any,
    project: uuid.UUID,
    kind: str,
    state: str,
    photos: list[int],
    analyser: int,
) -> tuple[int, uuid.UUID]:
    """An entity of ``kind`` named ``shelf-<kind>`` with the photos as machine members."""
    key, wire = conn.execute(
        'INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, %s, %s) '
        'RETURNING entity_key, entity_id',
        (project, kind, analyser),
    ).fetchone()
    name = f'shelf-{kind}'
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
        'member_count, revision, updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s, 1, now())',
        (key, project, kind, name, name, state, len(photos)),
    )
    for photo in photos:
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
            "source) VALUES (%s, %s, 'photo', %s, 'machine')",
            (key, project, photo),
        )
    return key, wire


def seed_memory_and_event(conn: Any, project: uuid.UUID) -> tuple[int, str, str]:
    """Write the world's one memory (with a chapter and its member details) and one event over the first
    two dated photos of the library, and mark those photos processed; the same two photos are featured
    today. The memory's key (a render is made of it) and the two wire ids (memory, event)."""
    analyser = _analyser(conn)
    photos = _dated_photos(conn, project)
    assert len(photos) == MEMBERS, 'the library world needs two dated photos'
    _processed(conn, project, photos, analyser)

    memory, memory_id = _entity(conn, project, 'memory', 'suggested', photos, analyser)
    conn.execute(
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        'title_source, reasons, generator_version, analyser_id) VALUES (%s, %s, %s, '
        "DATE '2019-06-01', DATE '2019-06-30', 1.0, 'template', %s::jsonb, 'sweep', %s)",
        (
            memory,
            project,
            'period',
            '{"subject": "period:month:2019-06-01", "items": []}',
            analyser,
        ),
    )
    conn.execute(
        'INSERT INTO memory_chapters (entity_key, project_id, idx, title) VALUES (%s, %s, 0, %s)',
        (memory, project, 'June 2019'),
    )
    for position, photo in enumerate(photos):
        conn.execute(
            'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
            "position, role, reasons) VALUES (%s, %s, %s, 0, %s, %s, '[]')",
            (memory, project, photo, position, 'cover' if position == 0 else 'member'),
        )

    event, event_id = _entity(conn, project, 'event', 'active', photos, analyser)
    conn.execute(
        'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
        'away_from_home, segmenter_version, analyser_id) VALUES (%s, %s, '
        "TIMESTAMP '2019-06-14 18:00', TIMESTAMP '2019-06-14 20:00', %s, false, 'sweep', %s)",
        (event, project, len(photos), analyser),
    )
    conn.execute(
        'INSERT INTO featured_log (project_id, featured_on, photo_key) '
        "SELECT %s, (now() AT TIME ZONE 'UTC')::date, k FROM unnest(%s::bigint[]) AS k",
        (project, photos),
    )
    return int(memory), str(memory_id), str(event_id)
