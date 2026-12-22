"""The metadata scan of a library's videos and GPX files: rows, never a photo, the track under the policy.

The first group is offline (the front's calls are fakes). The ``db`` group runs ``scan_chunk`` against a
real PostgreSQL (pending the wave run: needs PostgreSQL 18). A video is a library item: one ``photos`` row of
kind ``video`` with its facts in ``library_videos`` (``tests/library/test_video_register.py`` proves the
registration itself).
"""

from __future__ import annotations

import hashlib
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest

from src.clients.photo_path_errors import PhotoPathError
from src.db.repos import settings as settings_repo
from src.db.repos.library_videos import KnownVideo
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.content_ref import ContentRef
from src.domain.gps_track import (
    TRACKS_READER_VERSION,
    AudioStreamFacts,
    FileTracks,
    StreamFacts,
    TrackFix,
    VideoStreamFacts,
)
from src.services.curation.bulk_ingest.folder_scan import MediaEntry
from src.services.library.metadata import scan
from src.services.library.metadata.scan import VideoRead, read_videos, video_row
from tests._fake_args import present


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

    from src.domain.capture_metadata import OffsetSource

START = datetime(2023, 10, 10, 12, 0, tzinfo=UTC)
KEY = 'source/media/trip/clip.mp4'


def _fix(seconds: float, media: float | None, lat: float = 48.0, lon: float = 11.0) -> TrackFix:
    return TrackFix(
        t_utc=START + timedelta(seconds=seconds), lat=lat, lon=lon, t_media_s=media, alt_m=500.0
    )


def _streams(**kw: Any) -> StreamFacts:
    base: dict[str, Any] = {
        'duration_s': 12.5,
        'width': 3840,
        'height': 2160,
        'frame_rate': 29.97,
        'rotation_deg': 90,
        'container': 'mov',
        'start_offset_s': 0.0,
        'video': VideoStreamFacts('hvc1', 'hvc1.2.4.L153.B0', 10, 'hlg'),
        'audio': AudioStreamFacts('mp4a', 'mp4a.40.2'),
    }
    return StreamFacts(**{**base, **kw})


def _capture(
    local: str | None = '2023-10-10T14:00:02', offset: OffsetSource = 'none'
) -> CaptureMetadata:
    return CaptureMetadata(
        exif_status='ok',
        taken_local=local,
        offset_source=offset,
        time_source='container',
        location=CaptureLocation(latitude=48.123456, longitude=11.654321),
        has_location=True,
    )


def _read(fixes: list[TrackFix] | None = None, **kw: Any) -> VideoRead:
    fixes = [_fix(8, 8.0), _fix(9, 9.0)] if fixes is None else fixes
    segments = (tuple(fixes),) if fixes else ()
    return VideoRead(
        kw.pop('capture', _capture()),
        FileTracks(bool(fixes), 'GoPro HERO11', None, kw.pop('streams', _streams()), segments),
    )


class _Client:
    def __init__(self, *, captures: list[Any] | None = None, tracks: Any = None) -> None:
        self.captures = captures
        self.track = tracks
        self.capture_calls: list[list[str]] = []
        self.track_calls: list[tuple[str, int]] = []
        self.fingerprint_calls: list[list[str]] = []

    async def capture(self, keys: list[str]) -> list[Any]:
        self.capture_calls.append(list(keys))
        return self.captures if self.captures is not None else [_capture() for _ in keys]

    async def tracks(self, key: str, size: int) -> Any:
        self.track_calls.append((key, size))
        return self.track if self.track is not None else _read().tracks

    async def fingerprint(self, keys: list[str]) -> list[Any]:
        """The bytes' identity of each file: made from its key, so two files are never duplicates."""
        self.fingerprint_calls.append(list(keys))
        return [
            ContentRef(
                size=4096,
                imohash=hashlib.sha256(k.encode()).hexdigest()[:32],
                sha256=hashlib.sha256(k.encode()).hexdigest(),
            )
            for k in keys
        ]


def test_a_video_row_holds_the_storage_key_the_streams_and_the_clock() -> None:
    row = video_row(KEY, 4096, _read(), 'store')

    assert row.path == KEY
    assert row.content_key == KEY
    assert (row.codec, row.codec_string, row.audio_codec) == (
        'hvc1',
        'hvc1.2.4.L153.B0',
        'mp4a.40.2',
    )
    assert (row.bit_depth, row.transfer, row.container) == (10, 'hlg', 'mov')
    assert (row.width, row.height, row.frame_rate, row.rotation_deg) == (3840, 2160, 29.97, 90)
    assert row.start_utc == START, 'the first fix is at media time 8 s: the start is 8 s before it'
    assert row.start_utc == _fix(8, 8.0).t_utc - timedelta(seconds=8)
    assert row.end_utc == START + timedelta(seconds=12.5)
    assert row.has_track is True
    assert row.capture is not None
    assert present(row.capture)['offset_source'] == 'track_utc_delta'
    assert row.capture['location']['latitude'] == 48.123456


def test_a_video_row_keeps_where_the_presentation_starts_on_the_containers_timeline() -> None:
    late = video_row(KEY, 4096, _read(streams=_streams(start_offset_s=0.5)), 'store')
    assert late.start_offset_s == 0.5
    unread = video_row(KEY, 4096, _read(streams=_streams(start_offset_s=None)), 'store')
    assert unread.start_offset_s is None


def test_a_video_row_names_the_reader_that_made_its_track() -> None:
    assert video_row(KEY, 4096, _read(), 'store').tracks_reader == TRACKS_READER_VERSION


def _known(tracks_reader: str | None, size: int = 4096) -> KnownVideo:
    return KnownVideo(1, 2, size, datetime.now(UTC) + timedelta(seconds=5), tracks_reader)


def test_a_video_stored_by_an_older_track_reader_is_not_unchanged(tmp_path: Path) -> None:
    """A rescan after a reader change reads the file again; a file the current reader stored and
    nothing touched since is left alone, and so is a changed one's rule (size)."""
    entry = _entry(tmp_path, 'clip.mp4')

    assert scan._unchanged(entry, _known(TRACKS_READER_VERSION)) is True
    assert scan._unchanged(entry, _known(None)) is False, 'stored before readers were named'
    assert scan._unchanged(entry, _known('tracks@1')) is False
    assert scan._unchanged(entry, _known(TRACKS_READER_VERSION, size=1)) is False
    assert scan._unchanged(entry, None) is False


def test_the_policy_shapes_the_capture_of_a_video_row() -> None:
    assert present(video_row(KEY, 1, _read(), 'drop').capture)['location'] is None
    coarse = present(present(video_row(KEY, 1, _read(), 'store_coarse').capture)['location'])
    assert coarse['latitude'] == pytest.approx(48.12)


def test_a_floating_time_without_a_track_has_no_start_and_no_end() -> None:
    row = video_row(KEY, 1, _read([]), 'store')
    assert (row.start_utc, row.end_utc, row.has_track) == (None, None, False)
    assert present(row.capture)['offset_source'] == 'none'


def test_a_video_without_streams_has_null_stream_columns() -> None:
    streams = _streams(video=None, audio=None, container=None, rotation_deg=None, frame_rate=None)
    row = video_row(KEY, 1, _read(streams=streams), 'store')
    assert (row.codec, row.codec_string, row.audio_codec, row.transfer, row.rotation_deg) == (
        None,
    ) * 5


@pytest.mark.asyncio
async def test_a_failed_capture_read_is_a_failure_not_a_row() -> None:
    client = _Client(
        captures=[
            CaptureMetadata(exif_status='unknown', parser=None),
            PhotoPathError(key='b', kind='not_found', detail=''),
            _capture(),
        ]
    )
    reads = await read_videos(cast('Any', client), [('a', 1), ('b', 2), ('c', 3)])

    assert [type(r).__name__ for r in reads] == ['PhotoPathError', 'PhotoPathError', 'VideoRead']
    assert [r.kind for r in reads[:2] if isinstance(r, PhotoPathError)] == ['failed', 'not_found']
    assert client.capture_calls == [['a', 'b', 'c']], 'one capture call for the chunk'
    assert client.track_calls == [('c', 3)], 'the tracks call is made only for a video that read'


@pytest.mark.asyncio
async def test_the_scan_counts_what_registration_answered_and_refreshes_a_known_video_on_its_photo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.services.library.video.register import Registered

    sent: dict[str, Any] = {}

    async def register(_s: Any, _p: Any, _k: int, videos: list[Any], **kw: Any) -> list[Registered]:
        sent['keys'] = [v.key for v in videos]
        sent['source'] = kw['source']
        return [
            Registered('source/a.mp4', 'registered', image_id='1' * 32, photo_key=5, video_key=50),
            Registered('source/b.mp4', 'duplicate', image_id='2' * 32),
            Registered('source/c.mp4', 'refused', reason='video_unreadable'),
            Registered('source/d.mp4', 'failed', reason='not stored'),
        ]

    async def upsert(_s: Any, _p: Any, videos: list[Any]) -> dict[str, int]:
        sent['refreshed'] = [(photo_key, row.content_key) for photo_key, row in videos]
        return {row.content_key: 90 for _k, row in videos}

    async def store_files(_s: Any, _p: Any, files: list[Any], _policy: str) -> None:
        sent['tracks_of'] = [f.video_key for f in files]

    monkeypatch.setattr(scan, 'register_videos', register)
    monkeypatch.setattr(scan, 'upsert_videos', upsert)

    async def policy(*_a: Any) -> str:
        return 'store'

    monkeypatch.setattr(scan, 'store_files', store_files)
    monkeypatch.setattr(scan.settings_repo, 'location_policy_for_write', policy)
    counts = scan.ScanCounts()
    keys = ['source/a.mp4', 'source/b.mp4', 'source/c.mp4', 'source/d.mp4']
    fresh = [
        ((_entry(tmp_path, f'{k[-5]}.mp4'), k, _read()), ContentRef(4096, 'a' * 32, 'b' * 64))
        for k in keys
    ]
    old = (_entry(tmp_path, 'old.mp4'), 'source/old.mp4', _read())
    known = KnownVideo(9, 77, 4096, datetime.now(UTC), TRACKS_READER_VERSION)

    session: Any = None  # the writers are replaced, nothing reads it
    await scan._store_videos(session, uuid.uuid4(), 7, 'media_scan', [(old, known)], fresh, counts)

    assert (counts.videos, counts.duplicates, counts.unreadable, counts.failed) == (2, 1, 1, 1)
    assert sent['source'] == 'media_scan'
    assert sent['keys'] == keys
    assert sent['refreshed'] == [(77, 'source/old.mp4')], 'the changed file keeps its own photo'
    assert sorted(sent['tracks_of']) == [50, 90], (
        'a duplicate, a refusal and a failure get no track'
    )


# --- against PostgreSQL ------------------------------------------------------------------------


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
        project = make_project(conn, f'scan-{uuid.uuid4().hex[:8]}')
        # a library: its photos get the ``photo_state`` row a video's kind and trash are read from
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        return project


def _count(pg: PgDatabase, sql: str, project: uuid.UUID) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(sql, (project,)).fetchone()
    return int(row[0]) if row else 0


def _entry(tmp_path: Path, name: str, size: int = 4096) -> MediaEntry:
    path = tmp_path / name
    path.write_bytes(b'x' * size)
    stat = path.stat()
    return MediaEntry(path, stat.st_size, stat.st_mtime_ns)


async def _scan(
    ctx: _Ctx, client: _Client, project: uuid.UUID, policy: str, entries: list[MediaEntry]
) -> Any:
    async with ctx.session() as session:
        row = await settings_repo.get_settings(session, project)
        await settings_repo.put_settings(
            session,
            project,
            expected_revision=0 if row is None else row.revision,
            changes={'location_policy': policy},
        )
    return await scan.scan_chunk(
        cast('Any', ctx), cast('Any', client), project, 7, 'media_scan', entries
    )


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan, 'file_key', lambda path: f'source/media/{Path(path).name}')


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_a_video_becomes_a_photo_of_kind_video_with_its_facts_and_a_track(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    client = _Client(tracks=_read().tracks)

    counts = await _scan(
        _Ctx(project),
        client,
        project,
        'store',
        [_entry(tmp_path, 'clip.mp4')],
    )

    assert counts.videos == 1
    assert (
        _count(
            pg,
            "SELECT count(*) FROM photos WHERE project_id = %s AND media_kind = 'video' "
            "AND decode_route = 'video_gpu'",
            project,
        )
        == 1
    )
    assert _count(pg, 'SELECT count(*) FROM library_videos WHERE project_id = %s', project) == 1
    assert (
        _count(
            pg,
            'SELECT count(*) FROM library_videos v JOIN photo_state s USING (photo_key) '
            "WHERE v.project_id = %s AND s.media_kind = 'video'",
            project,
        )
        == 1
    ), 'its state folds the kind'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        video = conn.execute(
            "SELECT path, has_track, start_utc, capture->>'offset_source' FROM library_videos "
            'WHERE project_id = %s',
            (project,),
        ).fetchone()
        seqs = conn.execute(
            'SELECT p.seq, p.t_media_s, t.n_points, t.source_kind, t.video_key IS NOT NULL '
            'FROM media_track_points p JOIN media_tracks t USING (track_key) '
            'WHERE p.project_id = %s ORDER BY p.seq',
            (project,),
        ).fetchall()
    assert video == ('source/media/clip.mp4', True, START, 'track_utc_delta')
    assert [r[0] for r in seqs] == [0, 1]
    assert [r[1] for r in seqs] == [8.0, 9.0], 'a stored point keeps its media time'
    assert {(r[2], r[3], r[4]) for r in seqs} == {(2, 'video_embedded', True)}


class _PerFileClient(_Client):
    """A track of its own for each file: its first point's latitude is the file's number."""

    async def tracks(self, key: str, size: int) -> Any:
        number = int(Path(key).stem.removeprefix('clip'))
        return _read([_fix(8, 8.0, lat=40.0 + number), _fix(9, 9.0, lat=40.0 + number)]).tracks


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_a_page_of_videos_is_written_with_one_statement_per_table(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    entries = [_entry(tmp_path, f'clip{n}.mp4') for n in range(1, 7)]
    written: list[str] = []

    def capture(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        head = statement.lstrip().upper()
        if head.startswith(
            ('INSERT INTO LIBRARY_VIDEOS', 'INSERT INTO MEDIA_TRACK', 'DELETE FROM MEDIA_TRACKS')
        ):
            written.append(' '.join(head.split()[:3]))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        counts = await _scan(_Ctx(project), _PerFileClient(), project, 'store', entries)
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    assert counts.videos == 6
    assert sorted(written) == [
        'DELETE FROM MEDIA_TRACKS',
        'INSERT INTO LIBRARY_VIDEOS',
        'INSERT INTO MEDIA_TRACKS',
        'INSERT INTO MEDIA_TRACK_POINTS',
    ], 'one statement of each kind for six videos'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT v.path, count(p.seq), min(p.lat), max(p.lat) FROM library_videos v '
            'JOIN media_tracks t ON t.video_key = v.video_key '
            'JOIN media_track_points p ON p.track_key = t.track_key '
            'WHERE v.project_id = %s GROUP BY v.path ORDER BY v.path',
            (project,),
        ).fetchall()
    assert rows == [(f'source/media/clip{n}.mp4', 2, 40.0 + n, 40.0 + n) for n in range(1, 7)], (
        'each track has its own video and its own points'
    )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_an_unchanged_video_is_not_read_again_and_a_changed_one_replaces_its_track(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    client = _Client(tracks=_read().tracks)
    ctx = _Ctx(project)
    entry = _entry(tmp_path, 'clip.mp4')
    await _scan(ctx, client, project, 'store', [entry])

    again = await _scan(ctx, client, project, 'store', [entry])
    assert (again.unchanged, again.videos) == (1, 0)
    assert len(client.track_calls) == 1

    grown = MediaEntry(entry.path, entry.size + 1, entry.mtime_ns)
    redone = await _scan(ctx, client, project, 'store', [grown])
    assert redone.videos == 1
    assert _count(pg, 'SELECT count(*) FROM library_videos WHERE project_id = %s', project) == 1
    assert _count(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', project) == 1


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_a_video_stored_by_an_older_track_reader_is_read_again_and_its_track_replaced(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    ctx = _Ctx(project)
    entry = _entry(tmp_path, 'clip.mp4')
    await _scan(ctx, _Client(tracks=_read().tracks), project, 'store', [entry])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE library_videos SET tracks_reader = NULL WHERE project_id = %s', (project,)
        )
    keyed = {entry: scan.file_key(str(entry.path))}
    assert await scan._recorded(cast('Any', ctx), project, keyed) == set(), 'not held back'

    client = _Client(tracks=_read([_fix(8, 8.0)]).tracks)
    again = await _scan(ctx, client, project, 'store', [entry])

    assert (again.unchanged, again.videos) == (0, 1)
    assert len(client.track_calls) == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        stored = conn.execute(
            'SELECT v.tracks_reader, t.n_points FROM library_videos v '
            'JOIN media_tracks t USING (video_key) WHERE v.project_id = %s',
            (project,),
        ).fetchall()
    assert stored == [(TRACKS_READER_VERSION, 1)], 'the new reader replaced the old track'
    held = await _scan(ctx, client, project, 'store', [entry])
    assert (held.unchanged, held.videos) == (1, 0), 'and the file is unchanged again'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_the_media_pass_holds_back_a_stored_video_and_lets_a_new_one_through(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    ctx = _Ctx(project)
    stored = _entry(tmp_path, 'january.mp4')
    await _scan(ctx, _Client(tracks=_read().tracks), project, 'store', [stored])
    added = _entry(tmp_path, 'camera_card.mp4')  # copied in later, its time older than the scan
    grown = MediaEntry(stored.path, stored.size + 1, stored.mtime_ns)
    keyed = {e: scan.file_key(str(e.path)) for e in (stored, added, grown)}

    held = await scan._recorded(cast('Any', ctx), project, keyed)

    assert held == {stored}, 'only the file the database holds with this size and time'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_the_policy_drop_stores_the_video_and_no_track(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    client = _Client(tracks=_read().tracks)

    await _scan(
        _Ctx(project),
        client,
        project,
        'drop',
        [_entry(tmp_path, 'clip.mp4')],
    )

    assert (
        _count(
            pg, 'SELECT count(*) FROM library_videos WHERE has_track AND project_id = %s', project
        )
        == 1
    )
    assert _count(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', project) == 0


GPX = b"""<?xml version="1.0"?>
<gpx version="1.1" creator="Garmin Edge" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
<trkpt lat="0" lon="0"><time>2019-06-14T08:00:00Z</time></trkpt>
<trkpt lat="38.72" lon="-9.14"><time>2019-06-14T08:00:01Z</time></trkpt>
<trkpt lat="38.73" lon="-9.15"><time>2019-06-14T08:00:02Z</time></trkpt>
</trkseg></trk></gpx>"""


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_a_gpx_file_is_stored_once_and_its_seq_runs_from_zero_after_the_dropped_point(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    (tmp_path / 'day.gpx').write_bytes(GPX)
    stat = (tmp_path / 'day.gpx').stat()
    entry = MediaEntry(tmp_path / 'day.gpx', stat.st_size, stat.st_mtime_ns)
    ctx = _Ctx(project)

    first = await _scan(ctx, _Client(), project, 'store', [entry])
    await _scan(ctx, _Client(), project, 'store', [entry])

    assert (first.gpx_files, first.segments) == (1, 1)
    assert _count(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', project) == 1
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT p.seq, t.n_points, t.device, t.source_kind FROM media_track_points p '
            'JOIN media_tracks t USING (track_key) WHERE p.project_id = %s ORDER BY p.seq',
            (project,),
        ).fetchall()
    assert rows == [(0, 2, 'Garmin Edge', 'gpx_file'), (1, 2, 'Garmin Edge', 'gpx_file')]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine', 'keyed')
async def test_a_gpx_file_over_the_limit_or_with_an_entity_is_refused_and_stores_nothing(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path
) -> None:
    bomb = tmp_path / 'bomb.gpx'
    bomb.write_bytes(
        b'<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "aaaa">]><gpx version="1.1">&a;</gpx>'
    )
    stat = bomb.stat()
    huge = MediaEntry(tmp_path / 'huge.gpx', 20 * 1024 * 1024 + 1, 0)

    counts = await _scan(
        _Ctx(project),
        _Client(),
        project,
        'store',
        [MediaEntry(bomb, stat.st_size, stat.st_mtime_ns), huge],
    )

    assert counts.refused == 2
    assert _count(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', project) == 0
