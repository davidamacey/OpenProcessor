"""A rescan keeps a person's trash decision: no automated writer clears or sets ``trashed_at`` (lane L-V4; a video's is its photo's, lane L-VI1b)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from test_video_scan import GPX, _Client, _Ctx, _entry, _read, _scan

from src.services.curation.bulk_ingest.folder_scan import MediaEntry
from src.services.library.metadata import scan


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

pytestmark = [
    pytest.mark.db,
    pytest.mark.asyncio,
    pytest.mark.usefixtures('bound_async_engine', 'keyed'),
]


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan, 'file_key', lambda path: f'source/media/{Path(path).name}')


@pytest.fixture
def project(pg: Any) -> uuid.UUID:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'keep-{uuid.uuid4().hex[:8]}')
        # a library: its photos get the ``photo_state`` row a video's kind and trash are read from
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        return project


def _trashed(pg: Any, table: str, project: uuid.UUID) -> list[Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(f'UPDATE {table} SET trashed_at = now() WHERE project_id = %s', (project,))
        return conn.execute(
            f'SELECT trashed_at IS NOT NULL FROM {table} WHERE project_id = %s', (project,)
        ).fetchall()


async def test_a_changed_video_is_read_again_and_stays_in_the_trash(
    pg: Any, project: uuid.UUID, tmp_path: Path
) -> None:
    ctx = _Ctx(project)
    client = _Client(tracks=_read().tracks)
    assert (await _scan(ctx, client, project, 'store', [_entry(tmp_path, 'clip.mp4')])).videos == 1
    assert _trashed(pg, 'photo_state', project) == [(True,)]
    bigger = _entry(tmp_path, 'clip.mp4', size=8192)
    counts = await _scan(ctx, client, project, 'store', [bigger])
    assert counts.videos == 1, 'the changed file was read again'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            'SELECT v.size_bytes, s.trashed_at IS NOT NULL FROM library_videos v '
            'JOIN photo_state s ON s.photo_key = v.photo_key WHERE v.project_id = %s',
            (project,),
        ).fetchall() == [(8192, True)]


async def test_a_gpx_file_read_again_keeps_the_trash_of_its_segments(
    pg: Any, project: uuid.UUID, tmp_path: Path
) -> None:
    gpx = tmp_path / 'day.gpx'
    gpx.write_bytes(GPX)
    ctx = _Ctx(project)
    entry = MediaEntry(gpx, gpx.stat().st_size, gpx.stat().st_mtime_ns)
    assert (await _scan(ctx, _Client(), project, 'store', [entry])).gpx_files == 1
    assert _trashed(pg, 'media_tracks', project) == [(True,)]
    again = MediaEntry(gpx, gpx.stat().st_size, gpx.stat().st_mtime_ns + 1)
    assert (await _scan(ctx, _Client(), project, 'store', [again])).gpx_files == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            'SELECT count(*), count(trashed_at) FROM media_tracks WHERE project_id = %s', (project,)
        ).fetchall() == [(1, 1)]
