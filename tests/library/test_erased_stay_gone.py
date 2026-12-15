"""An erased photo, video or GPX track does not come back from its source folder (owner ruling M13).

For each kind the file sits in a read-only source folder: the item is erased through the runner (which
records the content's SHA-256 as a tombstone), the folder is read again by the path its walk uses (the
ingest route, the metadata scan) and nothing is stored; an explicit re-add (an upload) clears the
tombstone and the same file is then stored. Database tier.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from test_video_scan import GPX, _Client, _Ctx, _entry, _read, _scan

from src.domain.content_ref import ContentRef, PhotoFile
from src.services.curation.bulk_ingest.folder_scan import MediaEntry
from src.services.erasure import files, media, runner


if TYPE_CHECKING:
    from src.services.classes.registry import ClassRegistry


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _sha(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _content(key: str) -> ContentRef:
    """What the front answers for a file: its size, imohash and SHA-256 (made from the key here)."""
    return ContentRef(size=4096, imohash=_sha(key)[:32], sha256=_sha(key))


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The Rust front: it forgets files and fingerprints a source file by its key."""
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)

    async def fingerprint(keys: list[str]) -> list[Any]:
        return [_content(k) for k in keys]

    client.fingerprint = fingerprint
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    monkeypatch.setattr(media, 'start_cache_reap', AsyncMock(return_value=True))
    return client


class _FrontClient(_Client):
    """The scan's client with the front's fingerprint."""

    async def fingerprint(self, keys: list[str]) -> list[Any]:
        return [_content(k) for k in keys]


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.library.metadata import scan

    monkeypatch.setattr(scan, 'file_key', lambda path: f'source/media/{Path(path).name}')


def _sql(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


def _erase_trash(pg: Any, project: uuid.UUID) -> None:
    job = uuid.uuid4()
    _sql(
        pg,
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
        job,
        project,
    )

    async def go() -> None:
        async with asyncio.timeout(120):
            await runner.erase_photos(
                job, project, runner.TrashedBefore(dt.datetime.now(dt.UTC)), reach_copies=True
            )

    asyncio.run(go())


def _trashed(pg: Any, table: str, project: uuid.UUID) -> None:
    _sql(pg, f'UPDATE {table} SET trashed_at = now() WHERE project_id = %s', project)


@pytest.fixture
def project(pg: Any) -> uuid.UUID:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'gone-{uuid.uuid4().hex[:8]}')
        # a library: its photos get the ``photo_state`` row the trash and the erasure read
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        return project


@pytest.mark.asyncio
@pytest.mark.usefixtures('keyed', 'front')
async def test_an_erased_video_stays_gone_after_a_rescan_until_it_is_added_again(
    pg: Any, project: uuid.UUID, tmp_path: Path
) -> None:
    from src.services.library.erased_originals import readd

    ctx, entry = _Ctx(project), _entry(tmp_path, 'clip.mp4')

    async def scan_it() -> Any:
        return await _scan(ctx, _FrontClient(tracks=_read().tracks), project, 'store', [entry])

    assert (await scan_it()).videos == 1
    _trashed(pg, 'photo_state', project)
    await asyncio.to_thread(_erase_trash, pg, project)
    assert _sql(pg, 'SELECT count(*) FROM library_videos WHERE project_id = %s', project) == [(0,)]
    assert _sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', project) == [(0,)]
    again = await scan_it()
    assert (again.videos, again.erased) == (0, 1)
    assert _sql(pg, 'SELECT count(*) FROM library_videos WHERE project_id = %s', project) == [(0,)]
    assert await readd(project, [_sha('source/media/clip.mp4')]) == 1
    assert (await scan_it()).videos == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures('keyed', 'front')
async def test_an_erased_gpx_file_stays_gone_after_a_rescan_and_an_upload_brings_it_back(
    pg: Any, project: uuid.UUID, tmp_path: Path
) -> None:
    from src.db.session import async_session_factory
    from src.services.library.metadata import tracks as tracks_service

    gpx = tmp_path / 'day.gpx'
    gpx.write_bytes(GPX)
    ctx = _Ctx(project)
    entry = MediaEntry(gpx, gpx.stat().st_size, gpx.stat().st_mtime_ns)

    async def scan_it() -> Any:
        return await _scan(ctx, _FrontClient(), project, 'store', [entry])

    assert (await scan_it()).gpx_files == 1
    _trashed(pg, 'media_tracks', project)
    await asyncio.to_thread(_erase_trash, pg, project)
    assert _sql(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', project) == [(0,)]
    again = await scan_it()
    assert (again.gpx_files, again.erased) == (0, 1)
    assert _sql(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', project) == [(0,)]
    async with async_session_factory()() as session:
        stored = await tracks_service.upload_gpx(session, project, [('day.gpx', GPX)], 'store')
    assert len(stored.tracks) == 1
    assert _sql(pg, 'SELECT count(*) FROM erased_originals WHERE project_id = %s', project) == [
        (0,)
    ]
    assert (await scan_it()).gpx_files == 1


@pytest.mark.asyncio
async def test_an_erased_source_photo_is_not_ingested_again_by_the_folder_walk(
    pg: Any, project: uuid.UUID, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _library_gf_seed import builder_for, library_photos

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.routers.curation import ingest
    from src.services.curation.upload_ingest import ingest_landed
    from src.services.record import human

    _sql(pg, "UPDATE projects SET kind = 'library' WHERE id = %s", project)
    key = 'source/photos/a.jpg'
    content = ContentRef(size=10, imohash='00' * 16, sha256=_sha(key))
    (photo,) = await library_photos(project, 1)
    _sql(
        pg,
        'UPDATE photos SET storage_key = %s, content_sha256 = decode(%s, %s), size_bytes = 10 '
        'WHERE photo_key = %s',
        key,
        content.sha256,
        'hex',
        photo,
    )
    await human.run_gallery_act(
        project,
        kind='trash',
        params={},
        photo_keys=[photo],
        build_for=builder_for(ClaimKind.TRASHED, Empty()),
    )
    await asyncio.to_thread(_erase_trash, pg, project)
    assert _sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', project) == [(0,)]

    sent: list[Any] = []

    class _Service:
        async def ingest_batch(self, found: list[Any], *_a: Any, **_k: Any) -> Any:
            sent.extend(found)
            return None

    async def fingerprints(_paths: Any) -> list[Any]:
        return [PhotoFile(key, content)]

    async def service(_registry: Any, *, stages: Any = None) -> _Service:
        return _Service()

    monkeypatch.setattr(ingest, 'is_servable_image_path', lambda _path: True)
    monkeypatch.setattr(ingest, '_fingerprints', fingerprints)
    monkeypatch.setattr(ingest, 'get_ingest_service', service)
    monkeypatch.setattr(ingest, 'current_project_id', lambda: project)
    body = ingest.IngestBatchRequest.model_validate({'items': [{'path': '/source/photos/a.jpg'}]})
    answer = await ingest.curation_ingest_batch(body, cast('ClassRegistry', None))
    assert sent == []
    assert [(r.status, r.image_path) for r in answer.results] == [
        ('duplicate', '/source/photos/a.jpg')
    ]
    assert answer.summary.duplicates == 1

    # an upload names the file on purpose: the landed ingest clears the tombstone first
    from src.services.curation import upload_ingest

    async def bound() -> uuid.UUID:
        return project

    monkeypatch.setattr(upload_ingest, 'bound_project_id', bound)
    await ingest_landed(
        cast('Any', _Service()),
        [PhotoFile(key, content)],
        image_paths=['a.jpg'],
        source='upload',
        identifiers=[None],
        run_id=None,
    )
    assert _sql(pg, 'SELECT count(*) FROM erased_originals WHERE project_id = %s', project) == [
        (0,)
    ]
    await ingest.curation_ingest_batch(body, cast('ClassRegistry', None))
    assert [f.key for f in sent] == [key, key]
