"""Captions of a video: a ``.srt`` or ``.vtt`` beside it, and the subtitle streams inside it (chapter 14, L-VCAP).

The groups without the ``db`` mark are offline. The ``db`` group runs the link functions against a real
PostgreSQL (pending the wave run: needs PostgreSQL 18).
"""

from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.domain import accepted_formats
from src.services.curation.bulk_ingest.limits import MEMBER_EXTENSIONS
from src.services.library.metadata.bundles import (
    ROLE_BY_SUFFIX,
    MemberFile,
    link_members,
    photo_candidates,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

DIR = 'source/media/trip/'
VIDEO = f'{DIR}clip.mp4'


def test_a_srt_and_a_vtt_are_accepted_member_files_and_name_their_role() -> None:
    kinds = {r.extension: r.kind for r in accepted_formats.ROWS}
    assert kinds['.srt'] == kinds['.vtt'] == 'member'
    assert {'.srt', '.vtt'} <= set(MEMBER_EXTENSIONS)
    assert ROLE_BY_SUFFIX['.srt'] == ROLE_BY_SUFFIX['.vtt'] == 'subtitle'


def test_a_subtitle_belongs_to_the_video_of_its_stem_in_either_case() -> None:
    candidates = photo_candidates(f'{DIR}clip.srt', 'subtitle')
    assert VIDEO in candidates
    assert f'{DIR}clip.MOV' in candidates
    assert not any(c.endswith(('.jpg', '.heic')) for c in candidates), 'not a still'
    assert photo_candidates(f'{DIR}clip.vtt', 'subtitle') == candidates


def test_a_renamed_pair_finds_its_video_by_the_new_stem() -> None:
    assert f'{DIR}holiday.mp4' in photo_candidates(f'{DIR}holiday.srt', 'subtitle')
    assert VIDEO not in photo_candidates(f'{DIR}holiday.srt', 'subtitle')


class _Ctx:
    def __init__(self, project: uuid.UUID) -> None:
        self.project = project

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        from src.db.session import async_session_factory, project_tx

        async with async_session_factory()() as session, project_tx(session, self.project):
            yield session


@pytest.fixture
def project(pg: PgDatabase) -> uuid.UUID:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return make_project(conn, f'caps-{uuid.uuid4().hex[:8]}')


def _video(pg: PgDatabase, project: uuid.UUID, storage_key: str) -> int:
    from _storage_seed import wire

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            'frame, decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, '
            "'video_gpu', 'test', 'video') RETURNING photo_key",
            (project, wire(project, storage_key), bytes(16), storage_key),
        ).fetchone()
    assert row is not None
    return int(row[0])


def _files(pg: PgDatabase, project: uuid.UUID, table: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(  # a fixed table name of this test
            f'SELECT role, storage_key FROM {table} WHERE project_id = %s ORDER BY storage_key',
            (project,),
        ).fetchall()


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_sidecar_becomes_the_videos_subtitle_member_and_names_the_video_to_caption(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    photo = _video(pg, project, VIDEO)
    async with _Ctx(project).session() as session:
        done = await link_members(
            session, project, 7, [MemberFile('subtitle', f'{DIR}clip.srt', 900)]
        )
    assert done.linked == {f'{DIR}clip.srt': photo}
    assert _files(pg, project, 'photo_files') == [('subtitle', f'{DIR}clip.srt')]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_sidecar_renamed_with_its_video_links_again_under_the_new_stem(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    first = _video(pg, project, VIDEO)
    async with _Ctx(project).session() as session:
        await link_members(session, project, 7, [MemberFile('subtitle', f'{DIR}clip.srt', 900)])
    second = _video(pg, project, f'{DIR}holiday.mp4')
    async with _Ctx(project).session() as session:
        done = await link_members(
            session, project, 7, [MemberFile('subtitle', f'{DIR}holiday.srt', 900)]
        )
    assert done.linked == {f'{DIR}holiday.srt': second}
    assert first != second
    assert [r[1] for r in _files(pg, project, 'photo_files')] == [
        f'{DIR}clip.srt',
        f'{DIR}holiday.srt',
    ]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_sidecar_with_no_video_is_an_orphan_and_captions_nothing(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    async with _Ctx(project).session() as session:
        done = await link_members(session, project, 7, [MemberFile('subtitle', f'{DIR}x.vtt', 5)])
    assert done.orphaned == [f'{DIR}x.vtt']
    assert _files(pg, project, 'orphan_files') == [('subtitle', f'{DIR}x.vtt')]
