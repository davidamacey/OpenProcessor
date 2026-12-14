"""Moved and deleted source files of a library (lane L-N10).

The first group is offline: the classification of a root's photos against its files, the choice of
which new file a gone photo moved to, and the tick. The ``db`` group runs ``scan_sources`` against a
real PostgreSQL (pending the wave run) with a fake photo-path client that fingerprints the real files
of a temporary folder: a rename keeps the photo and its labels, a delete marks it missing, an unmounted
root changes nothing, and the repoint takes the photo lock and re-reads under it, in both orders against
the erasure chunk.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest

from src.clients.photo_path_errors import PhotoPathError
from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.repos.photos import Repoint, repoint_photos
from src.domain.content_ref import ContentRef
from src.services.curation.bulk_ingest.sources import IngestSource
from src.services.library import health_report, source_scan
from src.services.library.metadata import chain
from src.services.library.source_scan import Gone, Move, Reading, _moves


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from unittest.mock import MagicMock

    from fixtures.postgres import PgDatabase

PREFIX = 'source/photos/'
TIMEOUT_S = 120


@dataclass(frozen=True)
class _Row:
    photo_key: int
    storage_key: str
    source_state: str = 'present'
    size_bytes: int = 10
    content_sha256: bytes | None = None


def _gone(photo_key: int, key: str, size: int = 10, state: str = 'present') -> Gone:
    return Gone(photo_key, key, size, state)


def test_a_stored_key_with_a_file_is_present_and_one_without_is_gone() -> None:
    reading = Reading(frozenset({PREFIX + 'a.jpg', PREFIX + 'new.jpg'}))
    reading.take(cast('Any', [_Row(1, PREFIX + 'a.jpg'), _Row(2, PREFIX + 'b.jpg', size_bytes=7)]))

    assert reading.unknown == {PREFIX + 'new.jpg'}
    assert reading.gone == [Gone(2, PREFIX + 'b.jpg', 7, 'present')]
    assert reading.back == {}
    assert reading.holds_present


def test_a_photo_in_another_state_whose_file_is_back_is_listed_to_return() -> None:
    reading = Reading(frozenset({PREFIX + 'a.jpg'}))
    reading.take(cast('Any', [_Row(1, PREFIX + 'a.jpg', 'missing')]))

    assert reading.back == {1: PREFIX + 'a.jpg'}
    assert not reading.holds_present


class _Shas:
    """A front that answers the SHA-256 of what each key holds now; a key it lacks is an error."""

    def __init__(self, held: dict[str, bytes]) -> None:
        self.held = held
        self.asked: list[str] = []

    async def fingerprint(self, keys: list[str]) -> list[Any]:
        self.asked.extend(keys)
        return [
            ContentRef(1, '0' * 32, self.held[k].hex())
            if k in self.held
            else PhotoPathError(key=k, kind='not_found', detail='')
            for k in keys
        ]


def _missing_reading(sha: bytes | None) -> Reading:
    reading = Reading(frozenset({PREFIX + 'a.jpg'}))
    reading.take(cast('Any', [_Row(1, PREFIX + 'a.jpg', 'missing', content_sha256=sha)]))
    return reading


@pytest.mark.asyncio
async def test_a_missing_photo_whose_key_holds_other_bytes_is_not_back() -> None:
    own, other = hashlib.sha256(b'own').digest(), hashlib.sha256(b'other').digest()
    reading = _missing_reading(own)
    tally = source_scan.Tally()

    await source_scan.verify_back(cast('Any', _Shas({PREFIX + 'a.jpg': other})), reading, tally)

    assert reading.back == {}
    assert reading.unknown == {PREFIX + 'a.jpg'}, 'the other file is a file no photo holds'
    assert tally.failed == 0


@pytest.mark.asyncio
async def test_a_missing_photo_whose_own_bytes_return_is_back() -> None:
    own = hashlib.sha256(b'own').digest()
    reading = _missing_reading(own)

    await source_scan.verify_back(
        cast('Any', _Shas({PREFIX + 'a.jpg': own})), reading, source_scan.Tally()
    )

    assert reading.back == {1: PREFIX + 'a.jpg'}
    assert reading.unknown == set()


@pytest.mark.asyncio
async def test_a_missing_photo_with_no_stored_hash_cannot_be_checked_and_stays_missing() -> None:
    reading = _missing_reading(None)
    front = _Shas({PREFIX + 'a.jpg': hashlib.sha256(b'x').digest()})

    await source_scan.verify_back(cast('Any', front), reading, source_scan.Tally())

    assert reading.back == {}


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_fingerprinted_changes_nothing_and_counts_as_failed() -> None:
    reading = _missing_reading(hashlib.sha256(b'own').digest())
    tally = source_scan.Tally()

    await source_scan.verify_back(cast('Any', _Shas({})), reading, tally)

    assert reading.back == {}
    assert reading.unknown == set(), 'unread is not unknown: the next scan reads it again'
    assert tally.failed == 1


@pytest.mark.asyncio
async def test_a_present_photo_is_never_fingerprinted_by_the_back_check() -> None:
    reading = Reading(frozenset({PREFIX + 'a.jpg'}))
    reading.take(cast('Any', [_Row(1, PREFIX + 'a.jpg')]))
    front = _Shas({})

    await source_scan.verify_back(cast('Any', front), reading, source_scan.Tally())

    assert front.asked == []


def test_two_photos_of_one_file_both_count_as_found() -> None:
    reading = Reading(frozenset({PREFIX + 'a.heic'}))
    reading.take(cast('Any', [_Row(1, PREFIX + 'a.heic'), _Row(2, PREFIX + 'a.heic')]))

    assert reading.gone == [], 'the second frame of a file is not gone because the first found it'


def test_a_gone_photo_takes_the_first_file_of_its_content_and_every_frame_follows() -> None:
    sha = hashlib.sha256(b'x').hexdigest()
    gone = [_gone(1, PREFIX + 'old.jpg'), _gone(2, PREFIX + 'old.jpg')]
    by_key = {PREFIX + 'old.jpg': gone}
    claimed: set[str] = set()

    moves = _moves(
        {PREFIX + 'b/copy.jpg': sha, PREFIX + 'a/new.jpg': sha},
        {bytes.fromhex(sha): 1},
        {1: gone[0], 2: gone[1]},
        by_key,
        claimed,
    )

    assert moves == [Move(PREFIX + 'old.jpg', PREFIX + 'a/new.jpg', (1, 2))]
    assert claimed == {PREFIX + 'old.jpg'}


def test_content_no_gone_photo_holds_is_not_a_move() -> None:
    sha = hashlib.sha256(b'x').hexdigest()
    gone = _gone(1, PREFIX + 'old.jpg')

    assert _moves({PREFIX + 'new.jpg': sha}, {}, {1: gone}, {gone.key: [gone]}, set()) == []
    held = {bytes.fromhex(sha): 99}
    assert _moves({PREFIX + 'new.jpg': sha}, held, {1: gone}, {gone.key: [gone]}, set()) == []


@pytest.mark.asyncio
async def test_the_tick_starts_a_scan_only_for_a_library_with_a_folder_source(
    monkeypatch: pytest.MonkeyPatch, library_record: Any, workspace_record: Any
) -> None:
    from src.services.periodic import library_source_scan as tick

    started: list[tuple[Any, ...]] = []

    async def start(project_id: Any, kind: str, key: str, **_: Any) -> bool:
        started.append((kind, key))
        return True

    sources: list[IngestSource] = []

    async def listed() -> list[IngestSource]:
        return sources

    monkeypatch.setattr(tick, 'start_job_or_busy', start)
    monkeypatch.setattr(chain, 'start_job_or_busy', start)
    monkeypatch.setattr(chain, 'list_sources', listed)
    library = cast(
        'Any', type('P', (), {'id': uuid.uuid4(), 'slug': 'memories', 'record': library_record})
    )
    workspace = cast(
        'Any', type('P', (), {'id': uuid.uuid4(), 'slug': 'cats', 'record': workspace_record})
    )

    assert not await tick.scan_one(library, 7), 'no source: no job'
    sources.append(IngestSource(name='s3', backend='s3'))
    assert not await tick.scan_one(library, 7), 'an object store is not a folder'
    sources.append(IngestSource(name='photos', backend='folder', path='/x'))
    assert not await tick.scan_one(workspace, 7), 'a workspace project has no library scan'
    assert await tick.scan_one(library, 7)
    assert started == [
        ('library_source_scan', 'library_source_scan:memories:7'),
        ('library_metadata_scan', 'library_metadata_scan:memories:7'),
    ], 'the media of the folders are read on the same tick'


# --- against PostgreSQL ------------------------------------------------------------------------


class _Ctx:
    def __init__(self, project: uuid.UUID, *, cancelled: bool = False) -> None:
        self.project = project
        self.job_id: uuid.UUID | None = None
        self._cancelled = cancelled

    def cancelled(self) -> bool:
        return self._cancelled

    async def progress(self, *_: Any, **__: Any) -> None:
        return None

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        from src.db.session import async_session_factory, project_tx

        async with async_session_factory()() as session, project_tx(session, self.project):
            yield session


class _Front:
    """The fake front: fingerprints the real files of the folder; counts what it was asked."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.asked: list[str] = []
        self.sidecars: set[str] = set()
        """The sidecars kept under the derived folder, by path below it."""

    async def sidecar(self, _project_key: int, items: list[Any]) -> list[Any]:
        self.sidecars |= {i.destination.split('/derived/', 1)[1] for i in items}
        return [object() for _ in items]

    async def forget_derived(
        self, _project_key: int, *_: Any, paths: list[str] | None = None
    ) -> int:
        gone = self.sidecars & set(paths or ())
        self.sidecars -= gone
        return len(gone)

    async def forget_originals(self, *_: Any, **__: Any) -> int:
        return 0

    async def fingerprint(self, keys: list[str]) -> list[Any]:
        self.asked.extend(keys)
        out: list[Any] = []
        for key in keys:
            path = self.root / key.removeprefix(PREFIX)
            if not path.is_file():
                out.append(PhotoPathError(key=key, kind='not_found', detail=''))
                continue
            data = path.read_bytes()
            out.append(ContentRef(len(data), '0' * 32, hashlib.sha256(data).hexdigest()))
        return out


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / 'photos'
    root.mkdir()

    def key_of(path: str) -> str:
        return PREFIX + str(Path(path).relative_to(root))

    monkeypatch.setattr(source_scan, 'file_key', key_of)
    # the scan takes a source's key prefix from the health report's ``source_prefix``, which reads the
    # name through its own import (https://docs.python.org/3/library/unittest.mock.html#where-to-patch)
    monkeypatch.setattr(health_report, 'file_key', key_of)
    monkeypatch.setattr(source_scan, 'key_path', lambda key: root / key.removeprefix(PREFIX))
    return root


def _source(root: Path, **kw: Any) -> IngestSource:
    return IngestSource(
        name='photos', backend='folder', path=str(root), source_id=str(uuid.uuid4()), **kw
    )


def _write(root: Path, name: str, content: bytes) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return PREFIX + name


@dataclass(frozen=True)
class World:
    pg: Any
    project: uuid.UUID
    keys: dict[str, int]
    """storage key -> photo_key."""

    def row(self, key: str) -> tuple[Any, ...]:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            found = conn.execute(
                'SELECT storage_key, source_state, source_identifier FROM photos WHERE photo_key = %s',
                (self.keys[key],),
            ).fetchone()
        assert found is not None
        return tuple(found)

    @property
    def lock_key(self) -> int:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            found = conn.execute(
                'SELECT lock_key FROM projects WHERE id = %s', (self.project,)
            ).fetchone()
        assert found is not None
        return int(found[0])

    def count(self, table: str = 'photos') -> int:
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            found = conn.execute(
                f'SELECT count(*) FROM {table} WHERE project_id = %s',
                (self.project,),
            ).fetchone()
        assert found is not None
        return int(found[0])


async def _world(pg: Any, files: Sequence[tuple[str, bytes, str | None]]) -> World:
    """A library with one photo (and one item, its label) for each ``(key, content, identifier)``."""
    from _library_gf_seed import library_project

    from src.db.repos.photos import NewPhoto, insert_photos
    from src.db.session import async_session_factory, project_tx

    project = library_project(pg, 'source-scan')
    new = [
        NewPhoto(
            uuid.uuid4().hex,
            hashlib.md5(content, usedforsecurity=False).digest(),
            hashlib.sha256(content).digest(),
            key,
            len(content),
            4,
            3,
            1,
            'gpu',
            'folder',
            source_identifier=identifier,
        )
        for key, content, identifier in files
    ]

    async with async_session_factory()() as session, project_tx(session, project):
        stored = await insert_photos(session, project, new)
    by_image = {n.image_id: n.storage_key for n in new}
    keys = {by_image[image]: photo for image, photo in stored.items()}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for photo in keys.values():
            conn.execute(
                'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s)',
                (project, photo, uuid.uuid4()),
            )
    return World(pg, project, keys)


async def _apply(world: World, session: Any, moves: list[Move], front: _Front | None = None) -> int:
    return await source_scan.apply_repoints(
        session,
        cast('Any', front or _Front(Path())),
        world.project,
        world.lock_key,
        moves,
        [PREFIX],
    )


async def _scan(world: World, front: _Front, root: Path, **kw: Any) -> dict[str, Any]:
    # a job runs with its project bound, record id included: the edit queue of a source is named by it
    record = replace(new_project_record('source-scan', base_curation_config()), id=world.project)
    with bind_project(record):
        result = await source_scan.scan_sources(
            cast('Any', _Ctx(world.project, **kw)),
            cast('Any', front),
            world.project,
            [_source(root)],
        )
    return dict(result.result or {})


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_renamed_file_keeps_its_photo_its_label_and_changes_only_where_it_is(
    pg: PgDatabase, folder: Path
) -> None:
    old = _write(folder, 'trip/IMG_1.jpg', b'one' * 10)
    world = await _world(pg, [(old, b'one' * 10, str(folder / 'trip/IMG_1.jpg'))])
    (folder / 'trip/IMG_1.jpg').rename(folder / 'trip/Paris.jpg')
    front = _Front(folder)

    result = await _scan(world, front, folder)

    assert result['repointed'] == 1
    assert (result['missing'], result['root_unmounted']) == (0, [])
    assert world.row(old) == (
        PREFIX + 'trip/Paris.jpg',
        'present',
        str(folder / 'trip/Paris.jpg'),
    ), 'the key, the state and the identifier that named the file move together'
    assert (world.count('photos'), world.count('items')) == (1, 1), 'no photo made, the label stays'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_an_identifier_that_names_something_else_is_left_alone(
    pg: PgDatabase, folder: Path
) -> None:
    old = _write(folder, 'a.jpg', b'a' * 12)
    world = await _world(pg, [(old, b'a' * 12, 'client-id-7')])
    (folder / 'a.jpg').rename(folder / 'b.jpg')

    await _scan(world, _Front(folder), folder)

    assert world.row(old) == (PREFIX + 'b.jpg', 'present', 'client-id-7')


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_deleted_file_is_missing_and_keeps_its_rows_and_a_returned_one_is_present_again(
    pg: PgDatabase, folder: Path
) -> None:
    gone = _write(folder, 'gone.jpg', b'g' * 9)
    kept = _write(folder, 'kept.jpg', b'k' * 11)
    world = await _world(pg, [(gone, b'g' * 9, None), (kept, b'k' * 11, None)])
    (folder / 'gone.jpg').unlink()
    front = _Front(folder)

    first = await _scan(world, front, folder)

    assert (first['missing'], first['repointed']) == (1, 0)
    assert world.row(gone)[:2] == (gone, 'missing')
    assert world.row(kept)[1] == 'present'
    assert (world.count('photos'), world.count('items')) == (2, 2)
    assert front.asked == [], 'nothing new on disk: nothing is fingerprinted'

    _write(folder, 'gone.jpg', b'g' * 9)
    second = await _scan(world, front, folder)

    assert (second['present_again'], second['missing']) == (1, 0)
    assert world.row(gone)[1] == 'present'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_missing_photo_whose_key_gets_other_bytes_stays_missing_until_its_own_return(
    pg: PgDatabase, folder: Path
) -> None:
    key = _write(folder, 'a.jpg', b'a' * 9)
    kept = _write(folder, 'kept.jpg', b'k' * 11)  # a folder with no file at all reads as unmounted
    world = await _world(pg, [(key, b'a' * 9, None), (kept, b'k' * 11, None)])
    (folder / 'a.jpg').unlink()
    front = _Front(folder)
    assert (await _scan(world, front, folder))['missing'] == 1

    _write(folder, 'a.jpg', b'z' * 12)
    other = await _scan(world, front, folder)

    assert (other['present_again'], other['missing']) == (0, 0)
    assert world.row(key)[1] == 'missing'

    _write(folder, 'a.jpg', b'a' * 9)
    own = await _scan(world, front, folder)

    assert own['present_again'] == 1
    assert world.row(key)[1] == 'present'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_an_unreachable_root_changes_no_row(pg: PgDatabase, folder: Path) -> None:
    key = _write(folder, 'a.jpg', b'a' * 8)
    world = await _world(pg, [(key, b'a' * 8, None)])
    (folder / 'a.jpg').unlink()
    folder.rmdir()

    result = await _scan(world, _Front(folder), folder)

    assert result['root_unmounted'] == ['photos']
    assert (result['missing'], result['repointed']) == (0, 0)
    assert world.row(key)[1] == 'present'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_root_that_lists_no_file_while_photos_are_present_changes_no_row(
    pg: PgDatabase, folder: Path
) -> None:
    files = [(_write(folder, f'{i}.jpg', bytes([i]) * 9), bytes([i]) * 9, None) for i in range(3)]
    world = await _world(pg, files)
    for i in range(3):
        (folder / f'{i}.jpg').unlink()
    assert folder.is_dir(), 'the mount point is there and empty'

    result = await _scan(world, _Front(folder), folder)

    assert result['root_unmounted'] == ['photos']
    assert result['missing'] == 0
    assert {world.row(k)[1] for k, *_ in files} == {'present'}


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_two_files_with_one_content_leave_one_photo_pointing_at_one_of_them(
    pg: PgDatabase, folder: Path
) -> None:
    old = _write(folder, 'old.jpg', b'same' * 5)
    world = await _world(pg, [(old, b'same' * 5, None)])
    (folder / 'old.jpg').unlink()
    _write(folder, 'b/copy.jpg', b'same' * 5)
    _write(folder, 'a/new.jpg', b'same' * 5)

    result = await _scan(world, _Front(folder), folder)

    assert result['repointed'] == 1
    assert world.row(old)[:2] == (PREFIX + 'a/new.jpg', 'present')
    assert world.count('photos') == 1, 'the second copy is not a second photo here'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_new_file_of_another_size_is_never_read_and_other_keys_are_not_touched(
    pg: PgDatabase, folder: Path
) -> None:
    old = _write(folder, 'old.jpg', b'o' * 20)
    stored = 'store/projects/7/originals/ab/' + 'c' * 64
    other = 'source/elsewhere/x.jpg'
    world = await _world(
        pg, [(old, b'o' * 20, None), (stored, b's' * 5, None), (other, b'e' * 5, None)]
    )
    (folder / 'old.jpg').unlink()
    _write(folder, 'fresh.jpg', b'f' * 33)
    front = _Front(folder)

    result = await _scan(world, front, folder)

    assert front.asked == [], 'no size matches the gone photo'
    assert result['missing'] == 1
    assert world.row(old)[1] == 'missing'
    assert (world.row(stored)[1], world.row(other)[1]) == ('present', 'present')


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_file_the_walk_does_not_list_but_that_exists_is_not_missing(
    pg: PgDatabase, folder: Path
) -> None:
    key = _write(folder, 'scan.bmp', b'b' * 14)
    world = await _world(pg, [(key, b'b' * 14, None)])
    _write(folder, 'other.jpg', b'j' * 6)  # a root that lists something

    result = await _scan(world, _Front(folder), folder)

    assert result['missing'] == 0
    assert world.row(key)[1] == 'present'


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_cancelled_scan_changes_nothing(pg: PgDatabase, folder: Path) -> None:
    key = _write(folder, 'a.jpg', b'a' * 8)
    world = await _world(pg, [(key, b'a' * 8, None)])
    (folder / 'a.jpg').unlink()
    _write(folder, 'other.jpg', b'j' * 6)

    result = await _scan(world, _Front(folder), folder, cancelled=True)

    assert result == {'cancelled': True}
    assert world.row(key)[1] == 'present'


# --- the repoint against the erasure chunk, in both orders -------------------------------------


async def _until_a_session_waits_on_a_lock(pg: PgDatabase) -> None:
    """Wait (bounded) until a backend of this database is blocked on a lock, the state both orders of
    the repoint/erase race need before they assert."""
    async with asyncio.timeout(TIMEOUT_S):
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            while not conn.execute(
                "SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = %s",
                (pg.settings.name,),
            ).fetchone():
                await asyncio.sleep(0.02)


def _locked_repoint(world: World, key: str, new: str) -> int:
    async def go() -> int:
        async with asyncio.timeout(TIMEOUT_S), _Ctx(world.project).session() as session:
            move = Move(key, new, (world.keys[key],))
            return await _apply(world, session, [move])

    return asyncio.run(go())


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    from unittest.mock import AsyncMock, MagicMock

    from src.services.erasure import files

    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


def _erase_job(pg: Any, project: uuid.UUID) -> uuid.UUID:
    job = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
            (job, project),
        )
    return job


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'folder', 'front')
def test_an_erase_chunk_holding_the_photo_makes_the_repoint_wait_and_find_nothing(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import runner

    old = PREFIX + 'old.jpg'
    world = asyncio.run(_world(pg, [(old, b'o' * 20, None)]))
    found: list[int | BaseException] = []

    def repoint() -> None:
        from src.db import engine as db_engine

        engine = db_engine.new_task_async_engine('op-test-repoint')
        try:
            with db_engine.bind_async_engine(engine):
                found.append(_locked_repoint(world, old, PREFIX + 'new.jpg'))
        except Exception as exc:  # the thread hands the failure to the assert
            found.append(exc)

    worker = threading.Thread(target=copy_context().run, args=(repoint,))
    original = runner.lock_items

    async def lock_items_then_repoint(session: Any, keys: Any) -> Any:
        locked = await original(session, keys)  # the chunk holds its photos
        worker.start()
        await _until_a_session_waits_on_a_lock(pg)  # the repoint is waiting on the photo lock
        return locked

    monkeypatch.setattr(runner, 'lock_items', lock_items_then_repoint)

    async def erase() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(
                _erase_job(pg, world.project),
                world.project,
                runner.PhotoKeys((world.keys[old],)),
                reach_copies=False,
            )

    result = asyncio.run(erase())
    worker.join(TIMEOUT_S)

    assert result.n_photos == 1
    assert found == [0], 'the photo was erased while the repoint waited: nothing to repoint'
    assert world.count('photos') == 0


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'folder', 'front')
def test_a_repoint_holding_the_photo_makes_the_erase_wait_and_see_the_new_key(
    pg: PgDatabase,
) -> None:
    from src.db.repos.erasure import lock_photos_for_erase
    from src.db.repos.photos import load_photos

    old = PREFIX + 'old.jpg'
    world = asyncio.run(_world(pg, [(old, b'o' * 20, None)]))
    seen: list[str] = []

    async def repoint_then_hold() -> None:
        ctx = _Ctx(world.project)
        async with asyncio.timeout(TIMEOUT_S), ctx.session() as session:
            move = Move(old, PREFIX + 'new.jpg', (world.keys[old],))
            assert await _apply(world, session, [move]) == 1

            async def erase_side() -> None:
                async with ctx.session() as other:
                    await lock_photos_for_erase(other, world.project, [world.keys[old]])
                    rows = await load_photos(other, world.project, [world.keys[old]])
                    seen.append(rows[0].storage_key)

            waiter = asyncio.create_task(erase_side())
            await _until_a_session_waits_on_a_lock(pg)
            assert not waiter.done(), 'the erase waits for the repoint transaction'
        await waiter

    asyncio.run(repoint_then_hold())

    assert seen == [PREFIX + 'new.jpg'], 'the erase reads the key the repoint wrote'


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'folder')
def test_a_repoint_of_a_photo_that_holds_another_key_changes_nothing(pg: PgDatabase) -> None:
    key = PREFIX + 'now.jpg'
    world = asyncio.run(_world(pg, [(key, b'n' * 4, None)]))

    async def go() -> int:
        async with asyncio.timeout(TIMEOUT_S), _Ctx(world.project).session() as session:
            move = Move(PREFIX + 'stale.jpg', PREFIX + 'new.jpg', (world.keys[key],))
            return await _apply(world, session, [move])

    assert asyncio.run(go()) == 0
    assert world.row(key)[0] == key


def _sidecar_of(key: str) -> str:
    from src.domain.sidecar_tags import sidecar_relative

    return sidecar_relative(key)


async def _export_sidecar(front: _Front, project_key: int, key: str) -> None:
    from src.clients.photo_path import SidecarItem
    from src.domain.sidecar_tags import sidecar_key

    await front.sidecar(
        project_key, [SidecarItem(key, sidecar_key(project_key, key), {'dc:description': 'Paris'})]
    )


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_an_erase_after_the_file_moved_leaves_no_sidecar_at_the_old_or_new_path(
    pg: PgDatabase, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import files, runner

    old = _write(folder, 'a/x.jpg', b'x' * 13)
    world = asyncio.run(_world(pg, [(old, b'x' * 13, None)]))
    front = _Front(folder)
    asyncio.run(_export_sidecar(front, world.lock_key, old))
    assert front.sidecars == {_sidecar_of(old)}
    (folder / 'b').mkdir()
    (folder / 'a/x.jpg').rename(folder / 'b/x.jpg')

    result = asyncio.run(_scan(world, front, folder))
    assert result['repointed'] == 1
    assert front.sidecars == set(), 'the repoint removed the sidecar of the key the photo left'
    new = PREFIX + 'b/x.jpg'
    asyncio.run(_export_sidecar(front, world.lock_key, new))
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: front)

    async def erase() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(
                _erase_job(pg, world.project),
                world.project,
                runner.PhotoKeys((world.keys[old],)),
                reach_copies=False,
            )

    assert asyncio.run(erase()).n_photos == 1
    assert front.sidecars == set(), 'nothing of the photo is left at either path'


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'folder')
def test_a_sidecar_stays_while_another_photo_still_holds_the_key(pg: PgDatabase) -> None:
    old = PREFIX + 'two/frames.heic'
    world = asyncio.run(_world(pg, [(old, b'f1' * 6, None), (old, b'f2' * 6, None)]))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        both = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key',
                (world.project,),
            )
        ]
    front = _Front(Path())
    asyncio.run(_export_sidecar(front, world.lock_key, old))

    async def go(moves: list[Move]) -> int:
        async with asyncio.timeout(TIMEOUT_S), _Ctx(world.project).session() as session:
            return await _apply(world, session, moves, front)

    assert asyncio.run(go([Move(old, PREFIX + 'three.heic', (both[0],))])) == 1
    assert front.sidecars == {_sidecar_of(old)}, 'the other frame still names the file'
    assert asyncio.run(go([Move(old, PREFIX + 'three.heic', (both[1],))])) == 1
    assert front.sidecars == set(), 'the last holder left: the sidecar goes'


@pytest.mark.parametrize('bad', ['/abs/new.jpg', 'source/../escape.jpg', 'elsewhere/new.jpg'])
def test_repoint_refuses_a_key_make_key_would_not_build(bad: str) -> None:
    from unittest.mock import AsyncMock

    move = Repoint(1, 'source/a/x.jpg', bad, '/a/x.jpg', '/a/y.jpg')
    with pytest.raises(ValueError, match='storage'):
        asyncio.run(repoint_photos(AsyncMock(), uuid.uuid4(), [move]))


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_file_renamed_to_a_capture_name_becomes_a_utility_photo_by_metadata(
    pg: PgDatabase, folder: Path
) -> None:
    old = _write(folder, 'trip/IMG_2.jpg', b'two' * 10)
    world = await _world(pg, [(old, b'two' * 10, str(folder / 'trip/IMG_2.jpg'))])

    def flag() -> bool:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            found = conn.execute(
                'SELECT utility_by_metadata FROM photo_state WHERE photo_key = %s',
                (world.keys[old],),
            ).fetchone()
        assert found is not None
        return bool(found[0])

    assert flag() is False
    (folder / 'trip/IMG_2.jpg').rename(folder / 'trip/Screenshot 7.jpg')

    result = await _scan(world, _Front(folder), folder)

    assert result['repointed'] == 1
    assert flag() is True, 'the photo is refolded when its identifier follows the renamed file'


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'folder')
def test_a_folder_of_moved_photos_is_repointed_by_one_statement(pg: PgDatabase) -> None:
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    names = [f'old/{i}.jpg' for i in range(6)]
    world = asyncio.run(_world(pg, [(PREFIX + n, n.encode() * 3, None) for n in names]))
    moves = [
        Move(PREFIX + n, PREFIX + n.replace('old/', 'new/'), (world.keys[PREFIX + n],))
        for n in names
    ]
    updates: list[str] = []

    def capture(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        if statement.lstrip().upper().startswith('UPDATE PHOTOS'):
            updates.append(statement)

    async def go() -> int:
        async with asyncio.timeout(TIMEOUT_S), _Ctx(world.project).session() as session:
            return await _apply(world, session, moves)

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        done = asyncio.run(go())
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    assert done == 6
    assert len(updates) == 1, 'one UPDATE for the whole list, not one per photo'
    assert [world.row(PREFIX + n)[0] for n in names] == [
        PREFIX + n.replace('old/', 'new/') for n in names
    ]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'folder')
def test_a_key_outside_every_source_root_is_never_repointed(pg: PgDatabase) -> None:
    key = 'store/projects/7/originals/ab/' + 'd' * 64
    world = asyncio.run(_world(pg, [(key, b'n' * 4, None)]))

    async def go() -> int:
        async with asyncio.timeout(TIMEOUT_S), _Ctx(world.project).session() as session:
            move = Move(key, PREFIX + 'new.jpg', (world.keys[key],))
            return await _apply(world, session, [move])

    assert asyncio.run(go()) == 0
    assert world.row(key)[0] == key
