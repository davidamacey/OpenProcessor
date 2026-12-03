"""Rows and a job context for the tests of prepared video versions (remux, lifecycle, cache)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import psycopg
from fixtures.job_rows import sql

from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession


def video_photo(
    conn: Any,
    project: uuid.UUID,
    storage_key: str,
    size_bytes: int,
    taken_local: str | None = None,
) -> tuple[int, uuid.UUID]:
    """The ``photos`` row of kind ``video`` and the ``photo_state`` row a registered video has; returns
    ``(photo_key, image_id)``; ``taken_local`` is the state's capture time. ``conn`` is a superuser connection (past row-level security)."""
    row = conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, media_kind) VALUES (%s, gen_random_uuid(), '
        "decode(md5(random()::text), 'hex'), %s, %s, 1920, 1080, 1, 'video_gpu', 'test', 'video') "
        'RETURNING photo_key, image_id',
        (project, storage_key, size_bytes),
    ).fetchone()
    assert row is not None
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at, media_kind) '
        "VALUES (%s, %s, %s, 1, now(), 'video')",
        (row[0], project, taken_local),
    )
    return row[0], row[1]


def seed_video(pg: Any, project: uuid.UUID, **columns: Any) -> tuple[int, uuid.UUID]:
    """A scanned video as the library holds it: a photo of kind ``video``, its state and its
    ``library_videos`` facts; ``columns`` override the defaults of the facts. Returns
    ``(photo_key, image_id)``: the key a prepared copy is made for."""
    values: dict[str, Any] = {
        'content_key': f'ck-{uuid.uuid4().hex}',
        'path': 'source/photos/clip.mov',
        'size_bytes': 5_000_000,
        'duration_s': 60.0,
        'container': 'mov',
        'codec': 'hev1',
        'codec_string': 'hev1.1.6.L93.B0',
        'audio_codec': 'lpcm',
        'source_state': 'present',
    }
    values.update(columns)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        photo_key, image_id = video_photo(conn, project, values['path'], values['size_bytes'])
    names = ', '.join(values)
    marks = ', '.join(['%s'] * len(values))
    [(key,)] = sql(
        pg,
        f'INSERT INTO library_videos (project_id, photo_key, {names}) VALUES (%s, %s, {marks}) '
        'RETURNING video_key',
        project,
        photo_key,
        *values.values(),
    )
    del key
    return photo_key, image_id


def seed_playable(
    pg: Any,
    project: uuid.UUID,
    photo_key: int,
    *,
    mode: str = 'remux',
    state: str = 'preparing',
    job_id: uuid.UUID | None = None,
    size_bytes: int = 0,
    failure: str | None = None,
    age_s: float = 0,
    played_ago_s: float = 0,
) -> int:
    """One ``video_playables`` row created ``age_s`` seconds ago and last played ``played_ago_s`` ago."""
    [(key,)] = sql(
        pg,
        'INSERT INTO video_playables (project_id, photo_key, mode, state, job_id, bytes, failure, '
        'created_at, last_played_at) VALUES (%s, %s, %s, %s, %s, %s, %s, '
        'now() - make_interval(secs => %s), now() - make_interval(secs => %s)) RETURNING playable_key',
        project,
        photo_key,
        mode,
        state,
        job_id,
        size_bytes,
        failure,
        age_s,
        played_ago_s,
    )
    return key


def playable_row(pg: Any, playable_key: int) -> dict[str, Any] | None:
    rows = sql(
        pg,
        'SELECT state, failure, bytes, ready_s, job_id FROM video_playables WHERE playable_key = %s',
        playable_key,
    )
    if not rows:
        return None
    state, failure, size_bytes, ready_s, job_id = rows[0]
    return {
        'state': state,
        'failure': failure,
        'bytes': size_bytes,
        'ready_s': ready_s,
        'job_id': job_id,
    }


class FakeJobContext:
    """The parts of ``JobContext`` the video jobs use, over the bound test engine."""

    def __init__(
        self,
        project: uuid.UUID,
        job_id: uuid.UUID,
        params: Mapping[str, Any],
        *,
        cancelled: bool = False,
    ) -> None:
        self.project_id = project
        self.job_id = job_id
        self.params = params
        self._cancelled = cancelled

    def cancelled(self) -> bool:
        return self._cancelled

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with async_session_factory()() as session, project_tx(session, self.project_id):
            yield session
