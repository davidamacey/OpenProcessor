"""File bundles: which file belongs to which photo, the rows of members and orphans, and the re-link.

The first group is offline. The ``db`` group runs the link functions against a real PostgreSQL
(pending the wave run: needs PostgreSQL 18).
"""

from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _playables import video_photo
from _video_fakes import MOTION_FACTS
from fixtures.job_rows import insert_row

from src.db.repos.library_files import NewPhotoFile
from src.domain.capture_metadata import CaptureMetadata
from src.services.library.metadata import bundles, scan
from src.services.library.metadata.bundles import (
    MemberFile,
    adopt_clips,
    edited_candidates,
    link_members,
    motion_candidates,
    photo_candidates,
    record_photo_files,
    recorded_members,
    within_pair_window,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

PHOTO = 'source/media/trip/IMG_1234.HEIC'
SHA = 'ab' * 32


def test_the_candidates_of_a_member_are_the_stills_of_its_stem() -> None:
    assert photo_candidates('source/media/trip/IMG_1234.AAE', 'recipe')[:3] == [
        'source/media/trip/IMG_1234.jpg',
        'source/media/trip/IMG_1234.JPG',
        'source/media/trip/IMG_1234.jpeg',
    ]
    assert 'source/media/trip/IMG_1234.HEIC' in photo_candidates(
        'source/media/trip/IMG_E1234.JPG', 'edited'
    ), 'a render belongs to the original without its E'
    assert photo_candidates('source/media/trip/photo.jpg.xmp', 'sidecar') == [
        'source/media/trip/photo.jpg'
    ]
    assert 'source/media/trip/photo.png' in photo_candidates(
        'source/media/trip/photo.xmp', 'sidecar'
    )


def test_a_still_names_its_clip_and_its_render() -> None:
    assert 'source/media/trip/IMG_1234.MOV' in motion_candidates(PHOTO)
    assert 'source/media/trip/IMG_E1234.HEIC' in edited_candidates(PHOTO)


def test_a_still_with_no_camera_name_has_no_render_candidates_and_is_never_its_own_render() -> None:
    assert edited_candidates('source/media/trip/beach.jpg') == []
    assert edited_candidates('source/media/trip/IMG_E1234.HEIC') == []


def test_a_pair_is_confirmed_within_two_seconds_only() -> None:
    still = datetime(2023, 5, 1, 10, 0, 0, tzinfo=UTC)
    assert within_pair_window('2023-05-01T10:00:02', still)
    assert not within_pair_window('2023-05-01T10:00:03', still)
    assert not within_pair_window(None, still)
    assert not within_pair_window('2023-05-01T10:00:00', None)


@pytest.mark.asyncio
async def test_a_member_row_of_a_stored_original_takes_the_original_lock_in_its_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []

    async def lock(_session: Any, project_key: int, shas: list[str]) -> None:
        calls.append(('lock', (project_key, shas)))

    async def upsert(_session: Any, _project: Any, rows: list[NewPhotoFile]) -> None:
        calls.append(('upsert', [(r.storage_key, r.content_sha256) for r in rows]))

    monkeypatch.setattr(bundles, 'lock_original_hashes', lock)
    monkeypatch.setattr(bundles, 'upsert_photo_files', upsert)
    kept = f'store/projects/7/originals/ab/{SHA}'

    await record_photo_files(
        cast('Any', None),
        uuid.uuid4(),
        7,
        [NewPhotoFile(1, 'edited', kept, 5), NewPhotoFile(1, 'recipe', 'source/media/a.AAE', 5)],
    )

    assert calls == [
        ('lock', (7, [SHA])),
        ('upsert', [(kept, bytes.fromhex(SHA)), ('source/media/a.AAE', None)]),
    ], 'the lock comes first, for the stored original only, and the row carries its hash'


# --- against PostgreSQL ------------------------------------------------------------------------


class _Ctx:
    def __init__(self, project: uuid.UUID) -> None:
        self.project = project

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        from src.db.session import async_session_factory, project_tx

        async with async_session_factory()() as session, project_tx(session, self.project):
            yield session

    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return False

    def slice_due(self) -> bool:
        return False


class _Client:
    def __init__(self, taken_local: str | None = None) -> None:
        self.taken_local = taken_local

    async def capture(self, keys: list[str]) -> list[CaptureMetadata]:
        return [CaptureMetadata(exif_status='ok', taken_local=self.taken_local) for _ in keys]


@pytest.fixture
def project(pg: PgDatabase) -> uuid.UUID:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return make_project(conn, f'bundle-{uuid.uuid4().hex[:8]}')


def _photo(pg: PgDatabase, project: uuid.UUID, storage_key: str, taken: str | None) -> int:
    from _storage_seed import analyser, wire

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
            'RETURNING photo_key',
            (project, wire(project, storage_key), bytes(16), storage_key),
        ).fetchone()
        assert row is not None
        key = row[0]
        if taken is not None:
            conn.execute(
                'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local) '
                "VALUES (%s, %s, %s, 'ok', %s)",
                (key, project, analyser(conn), taken),
            )
    return int(key)


def _rows(pg: PgDatabase, sql: str, project: uuid.UUID) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, (project,)).fetchall()


_FILES = 'SELECT role, storage_key, recipe FROM photo_files WHERE project_id = %s ORDER BY role'
_ORPHANS = 'SELECT role, storage_key FROM orphan_files WHERE project_id = %s ORDER BY role'
RECIPE = {'format': 'com.apple.photo', 'version': '1.4', 'adjustments': ['Crop']}
DIR = 'source/media/trip/'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_each_member_role_is_recorded_for_its_photo(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    _photo(pg, project, PHOTO, '2023-05-01T10:00:00')
    members = [
        MemberFile(
            'motion',
            f'{DIR}IMG_1234.MOV',
            9,
            '2023-05-01T10:00:01',
            facts=MOTION_FACTS,
            tracks_reader='3',
        ),
        MemberFile('edited', f'{DIR}IMG_E1234.HEIC', 8),
        MemberFile('recipe', f'{DIR}IMG_1234.AAE', 7, recipe=RECIPE),
        MemberFile('raw', f'{DIR}IMG_1234.DNG', 6, '2023-05-01T10:00:00'),
        MemberFile('sidecar', f'{DIR}IMG_1234.xmp', 5),
    ]
    async with _Ctx(project).session() as session:
        done = await link_members(session, project, 7, members)

    assert len(done.linked) == 5
    assert done.orphaned == []
    assert done.plain == []
    rows = _rows(pg, _FILES, project)
    assert [r[0] for r in rows] == ['edited', 'motion', 'raw', 'recipe', 'sidecar']
    assert {r[0]: r[2] for r in rows}['recipe'] == RECIPE


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_member_with_no_photo_is_an_orphan_and_the_same_files_give_the_same_rows(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    members = [MemberFile('recipe', f'{DIR}IMG_0001.AAE', 7, recipe=RECIPE)]
    for _ in range(2):
        async with _Ctx(project).session() as session:
            done = await link_members(session, project, 7, members)

    assert done.orphaned == [f'{DIR}IMG_0001.AAE']
    assert _rows(pg, _ORPHANS, project) == [('recipe', f'{DIR}IMG_0001.AAE')]
    assert _rows(pg, _FILES, project) == []


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_an_orphan_is_linked_on_the_next_run_once_its_photo_exists(
    pg: PgDatabase, project: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aae = f'{DIR}IMG_0002.AAE'
    async with _Ctx(project).session() as session:
        await link_members(session, project, 7, [MemberFile('recipe', aae, 7, recipe=RECIPE)])
    assert len(_rows(pg, _ORPHANS, project)) == 1
    _photo(pg, project, f'{DIR}IMG_0002.JPG', None)
    monkeypatch.setattr(scan, '_read_recipe', lambda _key: RECIPE)
    counts = scan.ScanCounts()

    stop = await scan._relink_orphans(
        cast('Any', _Ctx(project)), cast('Any', _Client()), project, 7, counts
    )

    assert stop is None
    assert counts.linked == 1
    assert _rows(pg, _ORPHANS, project) == []
    assert [r[:2] for r in _rows(pg, _FILES, project)] == [('recipe', aae)]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_raw_with_another_capture_time_is_an_orphan_not_a_member(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    _photo(pg, project, f'{DIR}IMG_0003.JPG', '2023-05-01T10:00:00')
    async with _Ctx(project).session() as session:
        done = await link_members(
            session, project, 7, [MemberFile('raw', f'{DIR}IMG_0003.DNG', 5, '2020-01-01T00:00:00')]
        )
    assert done.orphaned == [f'{DIR}IMG_0003.DNG']


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_raw_that_is_a_photo_of_its_own_is_neither_a_member_nor_an_orphan(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    raw = f'{DIR}IMG_0007.CR2'
    still = f'{DIR}IMG_0008.JPG'
    _photo(pg, project, still, '2023-05-01T10:00:00')
    other = f'{DIR}IMG_0008.CR2'
    async with _Ctx(project).session() as session:
        await link_members(session, project, 7, [MemberFile('raw', raw, 5, '2023-05-01T10:00:00')])
    assert [r[1] for r in _rows(pg, _ORPHANS, project)] == [raw], 'seen before its photo existed'
    _photo(pg, project, raw, '2023-05-01T10:00:00')

    async with _Ctx(project).session() as session:
        done = await link_members(
            session,
            project,
            7,
            [
                MemberFile('raw', raw, 5, '2023-05-01T10:00:00'),
                MemberFile('raw', other, 6, '2023-05-01T10:00:00'),
            ],
        )

    assert done.own == [raw]
    assert done.orphaned == []
    assert list(done.linked) == [other], 'the RAW beside its still is still that photo’s member'
    assert _rows(pg, _ORPHANS, project) == [], 'the orphan row of the lone RAW went'
    assert [r[:2] for r in _rows(pg, _FILES, project)] == [('raw', other)]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_lone_raw_photo_is_a_recorded_file_and_is_not_read_again(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    raw = f'{DIR}IMG_0009.CR2'
    _photo(pg, project, raw, '2023-05-01T10:00:00')
    async with _Ctx(project).session() as session:
        known = await recorded_members(session, project, [('raw', raw, 12345)])
    assert known == {raw}


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_clip_with_another_time_is_no_live_photo_and_stays_a_video(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    _photo(pg, project, PHOTO, '2023-05-01T10:00:00')
    async with _Ctx(project).session() as session:
        done = await link_members(
            session,
            project,
            7,
            [MemberFile('motion', f'{DIR}IMG_1234.MOV', 9, '2023-05-01T11:30:00')],
        )
    assert done.plain == [f'{DIR}IMG_1234.MOV']
    assert _rows(pg, _FILES, project) == []


def _video(pg: PgDatabase, project: uuid.UUID, key: str, taken: str) -> int:
    """A registered video (a photo of kind video and its facts); returns its photo key."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        photo_key, _image_id = video_photo(conn, project, key, 9)
        conn.execute(
            'INSERT INTO library_videos (project_id, content_key, path, size_bytes, capture, photo_key, '
            'tracks_reader, container, codec, codec_string, bit_depth, transfer, width, height, '
            'rotation_deg, frame_rate, duration_s) '
            'VALUES (%s, %s, %s, 9, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)',
            (
                project, key, key, f'{{"taken_local": "{taken}"}}', photo_key, '3',
                MOTION_FACTS.container, MOTION_FACTS.codec, MOTION_FACTS.codec_string,
                MOTION_FACTS.bit_depth, MOTION_FACTS.transfer, MOTION_FACTS.width,
                MOTION_FACTS.height, MOTION_FACTS.rotation_deg, MOTION_FACTS.frame_rate,
                MOTION_FACTS.duration_s,
            ),
        )  # fmt: skip
    return photo_key


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_clip_scanned_before_its_still_becomes_a_motion_member_on_the_next_run(
    pg: PgDatabase, project: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = f'{DIR}IMG_1234.MOV'
    clip_photo = _video(pg, project, clip, '2023-05-01T10:00:01')
    other = f'{DIR}IMG_9999.MOV'
    _video(pg, project, other, '2023-05-01T10:00:01')
    photo = _photo(pg, project, PHOTO, '2023-05-01T10:00:00')

    async with _Ctx(project).session() as session:
        adopted = await adopt_clips(session, project, 7, [(photo, PHOTO)])

    assert (adopted.clips, adopted.registered) == (1, (clip_photo,))
    assert [r[:2] for r in _rows(pg, _FILES, project)] == [('motion', clip)]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        sizes = conn.execute('SELECT size_bytes FROM photo_files WHERE project_id = %s', (project,))
        assert sizes.fetchall() == [(9,)], (
            'the member row is written first, with the size of the file'
        )

    from _content_fake import FrontCalls

    from src.services.library.video.register import remove_registered_clips

    # the erasure runner tells the Rust front to forget the clip's derived files; no front runs here
    monkeypatch.setattr('src.services.erasure.files.get_photo_path_client', FrontCalls)
    job = insert_row(pg, project, 'running', kind='library_erasure')
    assert await remove_registered_clips(job, project, adopted.registered) == 1
    left = _rows(pg, 'SELECT path FROM library_videos WHERE project_id = %s', project)
    assert left == [(other,)], 'the clip of the Live Photo is no video of its own'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        gone = conn.execute('SELECT count(*) FROM photos WHERE photo_key = %s', (clip_photo,))
        assert gone.fetchone() == (0,)
    assert [r[:2] for r in _rows(pg, _FILES, project)] == [('motion', clip)], 'still a member'
    assert _rows(pg, 'SELECT count(*) FROM erased_originals WHERE project_id = %s', project) == [
        (0,)
    ], 'no tombstone: the file is not erased'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_recorded_member_is_known_by_its_size_whether_it_has_a_photo_or_not(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    _photo(pg, project, PHOTO, '2023-05-01T10:00:00')
    linked = MemberFile('recipe', f'{DIR}IMG_1234.AAE', 7, recipe=RECIPE)
    orphan = MemberFile('recipe', f'{DIR}IMG_0001.AAE', 6, recipe=RECIPE)
    async with _Ctx(project).session() as session:
        await link_members(session, project, 7, [linked, orphan])

    async with _Ctx(project).session() as session:
        known = await recorded_members(
            session,
            project,
            [
                ('recipe', linked.storage_key, 7),
                ('recipe', orphan.storage_key, 6),
                ('recipe', f'{DIR}IMG_1234.xmp', 3),  # never linked
                ('recipe', f'{DIR}IMG_5555.AAE', 7),  # never seen
            ],
        )
        changed = await recorded_members(session, project, [('recipe', linked.storage_key, 8)])

    assert known == {linked.storage_key, orphan.storage_key}
    assert changed == set(), 'a member that grew is read again'


def test_the_counts_of_two_chunks_add_up_including_the_adopted_clips() -> None:
    total = scan.ScanCounts(linked=1, clips_adopted=2)
    total.add(scan.ScanCounts(linked=3, clips_adopted=1, orphans=4))
    assert (total.linked, total.clips_adopted, total.orphans) == (4, 3, 4)
