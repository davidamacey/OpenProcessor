"""The create phase of the library world: one music track (with its file) and one finished render of the world's memory
(``_library_memory_rows.py``), with its file, so the sweep can call every music and render route of ``{L}``.

The render holds no photo (``n_photos`` 0), so it is not stale and its file route answers 200.
"""

from __future__ import annotations

from typing import Any

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.domain.storage_keys import make_key


MUSIC_NAME = 'sweep-track.mp3'
RENDER_NAME = 'sweep-render.mp4'
RENDER_BYTES = b'\x00\x00\x00\x18ftypmp42sweep'
MUSIC_BYTES = b'ID3\x04\x00\x00\x00\x00\x00\x00sweep'


def seed_create_rows(conn: Any, project: Any, slug: str, memory_key: int) -> dict[str, str]:
    """The track and the render of the memory ``memory_key``: their wire ids."""
    output = make_key('projects', slug, 'library', 'renders', RENDER_NAME)
    (render_id,) = conn.execute(
        'INSERT INTO renders (project_id, memory_entity_key, timeline, preset, n_photos, status, '
        "output_key, duration_s, size_bytes) VALUES (%s, %s, '{}', 'landscape_1080p', 0, 'done', %s, "
        '1.0, %s) RETURNING render_id',
        (project, memory_key, output, len(RENDER_BYTES)),
    ).fetchone()
    build_rooted_store(storage_root_paths()).write_atomic(output, RENDER_BYTES)
    track_key = make_key('projects', slug, 'library', 'music', MUSIC_NAME)
    build_rooted_store(storage_root_paths()).write_atomic(track_key, MUSIC_BYTES)
    (track_id,) = conn.execute(
        'INSERT INTO music_tracks (project_id, title, artist, licence, licence_url, storage_key, '
        "duration_s) VALUES (%s, 'shelf-track', 'shelf', 'own', 'https://example.org/own', %s, 30) "
        'RETURNING track_id',
        (project, track_key),
    ).fetchone()
    return {'track_id': str(track_id), 'render_id': str(render_id)}
