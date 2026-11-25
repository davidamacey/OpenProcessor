"""The create phase of the library world: one memory with two eligible photos, one music track and one
finished render with its file, so the sweep can call every memory, music and render route of ``{L}``.

The memory's photos pass the memories engine's eligibility (a dated photo whose faces are detected and
grouped); the render holds no photo (``n_photos`` 0), so it is not stale and its file route answers 200.
"""

from __future__ import annotations

from typing import Any

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.domain.storage_keys import make_key


MEMORY_PHOTOS = 2
MUSIC_NAME = 'sweep-track.mp3'
RENDER_NAME = 'sweep-render.mp4'
RENDER_BYTES = b'\x00\x00\x00\x18ftypmp42sweep'


def _analyser(conn: Any, kind: str) -> int:
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        (kind, f'sweep-{kind}', '1', 'a' * 64),
    )
    row = conn.execute('SELECT analyser_id FROM analysers WHERE name = %s', (f'sweep-{kind}',))
    return int(row.fetchone()[0])


def _memory(conn: Any, project: Any, keys: list[int]) -> tuple[int, str]:
    for kind in ('face_detector', 'face_grouping'):
        conn.execute(
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT photo_key, project_id, %s, %s, 'done' FROM photos WHERE project_id = %s "
            'ON CONFLICT DO NOTHING',
            (kind, _analyser(conn, kind), project),
        )
    generator = _analyser(conn, 'memories')
    entity_key, memory_id = conn.execute(
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'memory', %s) "
        'RETURNING entity_key, entity_id',
        (project, generator),
    ).fetchone()
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'memory', 'shelf-memory', 'suggested', 1, now())",
        (entity_key, project),
    )
    conn.execute(
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        "title_source, subtitle, reasons, generator_version, analyser_id) VALUES (%s, %s, 'period', "
        "'2019-06-01', '2019-06-08', 1.0, 'template', '8 days', '[]', 'sweep', %s)",
        (entity_key, project, generator),
    )
    conn.execute(
        'INSERT INTO memory_chapters (entity_key, project_id, idx, title) VALUES (%s, %s, 0, %s)',
        (entity_key, project, 'Chapter'),
    )
    for position, photo in enumerate(keys[:MEMORY_PHOTOS]):
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
            "VALUES (%s, %s, 'photo', %s, 'machine')",
            (entity_key, project, photo),
        )
        conn.execute(
            'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
            "position, role, reasons) VALUES (%s, %s, %s, 0, %s, 'member', '[]')",
            (entity_key, project, photo, position),
        )
    return int(entity_key), str(memory_id)


def seed_create_rows(conn: Any, project: Any, slug: str, keys: list[int]) -> dict[str, str]:
    """The memory, the track and the render of the world: their wire ids."""
    memory_key, memory_id = _memory(conn, project, keys)
    output = make_key('projects', slug, 'library', 'renders', RENDER_NAME)
    (render_id,) = conn.execute(
        'INSERT INTO renders (project_id, memory_entity_key, timeline, preset, n_photos, status, '
        "output_key, duration_s, size_bytes) VALUES (%s, %s, '{}', 'landscape_1080p', 0, 'done', %s, "
        '1.0, %s) RETURNING render_id',
        (project, memory_key, output, len(RENDER_BYTES)),
    ).fetchone()
    build_rooted_store(storage_root_paths()).write_atomic(output, RENDER_BYTES)
    (track_id,) = conn.execute(
        'INSERT INTO music_tracks (project_id, title, artist, licence, licence_url, storage_key, '
        "duration_s) VALUES (%s, 'shelf-track', 'shelf', 'own', 'https://example.org/own', %s, 30) "
        'RETURNING track_id',
        (project, make_key('projects', slug, 'library', 'music', MUSIC_NAME)),
    ).fetchone()
    return {'memory_id': memory_id, 'track_id': str(track_id), 'render_id': str(render_id)}
