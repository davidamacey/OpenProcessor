"""Quarantine (chapter 9, lane L-QR): a folder original that leaves the library is moved aside, never
deleted, and comes back with the same bytes.

Two tiers. The first has no database: the key rule, the erasure's entries, the client of the front's two
calls, the walkers that skip the folder and the sentences. The second (``db``, pending the wave run) runs
the real erasure runner, the real tombstones and the real restore against a fake front that moves real
files inside a temporary source root and checks their SHA-256 like ``quarantine_files`` does.

Docs: rename(2) https://man7.org/linux/man-pages/man2/rename.2.html; Compose merge (the overlay) is
``tests/compose/test_quarantine_overlay.py``; the Rust call has its own tests beside ``quarantine.rs``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import psycopg
import pytest
from fixtures import counters

from src.clients.photo_path import MovedFile, PhotoPathClient, QuarantineMove
from src.clients.photo_path_errors import PhotoPathError
from src.domain import quarantine_words as words
from src.domain.storage_keys import QUARANTINE_DIR, is_quarantinable, quarantine_key
from src.services.curation.bulk_ingest.walk import iter_image_paths
from src.services.erasure import files, runner
from src.services.library import quarantine, trash
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.schemas.curation.library_trash import KeptForModels

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

SHA = 'ab' * 32
SHA_B = 'cd' * 32


# ------------------------------------------------------------------ keys and entries (no database)


def test_a_quarantine_key_stays_in_its_source_root_under_the_hidden_folder() -> None:
    assert quarantine_key('source/source_root/trips/a.jpg', 'shelf') == (
        'source/source_root/.op-quarantine/shelf/trips/a.jpg'
    )


@pytest.mark.parametrize(
    'key',
    [
        f'store/projects/1/originals/ab/{SHA}',
        'source/project_state/shelf/uploads/a.jpg',
        'source/source_root/.op-quarantine/shelf/a.jpg',
        'source/source_root',
        'landing/x/a.jpg',
        '../etc/passwd',
    ],
)
def test_only_a_file_read_in_place_from_a_source_folder_is_quarantinable(key: str) -> None:
    assert not is_quarantinable(key)
    with pytest.raises(ValueError, match='not a key quarantine moves'):
        quarantine_key(key, 'shelf')


def test_an_unsafe_project_slug_is_refused() -> None:
    with pytest.raises(ValueError, match='unsafe storage key part'):
        quarantine_key('source/source_root/a.jpg', '../x')


def _entries(*, quarantine_on: bool) -> list[str]:
    return files.chunk_entries(
        [],
        [
            'source/photos/a.jpg',
            'source/project_state/shelf/uploads/u.jpg',
            f'store/projects/7/originals/ab/{SHA}',
        ],
        [],
        project_key=7,
        project_slug='shelf',
        photo_sha256s=[SHA_B, SHA, SHA],
        quarantine=quarantine_on,
    )


def test_with_quarantine_off_a_folder_original_has_no_entry_as_before() -> None:
    assert not [e for e in _entries(quarantine_on=False) if e.startswith('quarantine:')]


def test_with_quarantine_on_only_the_folder_original_has_an_entry_and_the_upload_keeps_its_own() -> (
    None
):
    entries = _entries(quarantine_on=True)
    assert [e for e in entries if e.startswith('quarantine:')] == [
        f'quarantine:{SHA_B}:source/photos/a.jpg'
    ]
    assert f'original:store/projects/7/originals/ab/{SHA}' in entries
    assert 'upload:source/project_state/shelf/uploads/u.jpg' in entries


def test_a_folder_original_another_photo_row_still_holds_gets_no_quarantine_entry() -> None:
    entries = files.chunk_entries(
        [],
        ['source/photos/a.jpg', 'source/photos/b.jpg'],
        [],
        project_key=7,
        project_slug='shelf',
        photo_sha256s=[SHA_B, SHA],
        quarantine=True,
        held_elsewhere=frozenset({'source/photos/a.jpg'}),
    )
    assert [e for e in entries if e.startswith('quarantine:')] == [
        f'quarantine:{SHA}:source/photos/b.jpg'
    ]


def test_a_quarantine_entry_is_sorted_with_its_key_and_hash_and_a_foreign_one_is_refused() -> None:
    pending = files.split_entries([f'quarantine:{SHA_B}:source/photos/a.jpg'], 7)
    assert pending.quarantines == {
        f'quarantine:{SHA_B}:source/photos/a.jpg': ('source/photos/a.jpg', SHA_B)
    }
    for bad in (
        'quarantine:nothex:source/photos/a.jpg',
        f'quarantine:{SHA_B}:source/project_state/shelf/uploads/u.jpg',
        f'quarantine:{SHA_B}:store/projects/7/originals/ab/{SHA}',
    ):
        with pytest.raises(ValueError, match='not a pending file entry'):
            files.split_entries([bad], 7)


# ------------------------------------------------------------------ the walkers skip the folder


def test_the_walk_and_so_the_scans_skip_the_quarantine_folder(tmp_path: Path) -> None:
    (tmp_path / 'trips').mkdir()
    (tmp_path / 'trips' / 'a.jpg').write_bytes(b'a')
    held = tmp_path / QUARANTINE_DIR / 'shelf' / 'trips'
    held.mkdir(parents=True)
    (held / 'b.jpg').write_bytes(b'b')
    found = {p.name for p in iter_image_paths(tmp_path, frozenset({'.jpg'}), 2)}
    assert found == {'a.jpg'}


# ------------------------------------------------------------------ the client


def _client(handler: Any) -> PhotoPathClient:
    return PhotoPathClient('http://front', transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_quarantine_files_sends_the_pairs_and_maps_each_answer_in_order() -> None:
    seen: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                'results': [
                    {
                        'key': 'source/r/a.jpg',
                        'to': 'source/r/.op-quarantine/s/a.jpg',
                        'size': 5,
                        'sha256': SHA,
                        'moved': True,
                    },
                    {
                        'key': 'source/r/b.jpg',
                        'error': {'kind': 'read_only', 'detail': 'rename: EROFS'},
                    },
                ]
            },
        )

    got = await _client(handler).quarantine_files(
        [
            QuarantineMove('source/r/a.jpg', 'source/r/.op-quarantine/s/a.jpg', SHA),
            QuarantineMove('source/r/b.jpg', 'source/r/.op-quarantine/s/b.jpg'),
        ]
    )
    assert seen == [
        (
            '/internal/photo-path/v1/quarantine_files',
            {
                'moves': [
                    {
                        'from': 'source/r/a.jpg',
                        'to': 'source/r/.op-quarantine/s/a.jpg',
                        'sha256': SHA,
                    },
                    {'from': 'source/r/b.jpg', 'to': 'source/r/.op-quarantine/s/b.jpg'},
                ]
            },
        )
    ]
    assert got == [
        MovedFile(key='source/r/.op-quarantine/s/a.jpg', size=5, sha256=SHA, moved=True),
        PhotoPathError(key='source/r/b.jpg', kind='read_only', detail='rename: EROFS'),
    ]


@pytest.mark.asyncio
async def test_quarantine_writable_answers_the_reason_per_root_or_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {'roots': ['source_root', 'archive']}
        return httpx.Response(
            200,
            json={
                'results': [
                    {
                        'root': 'archive',
                        'writable': False,
                        'detail': 'create: Read-only file system',
                    },
                    {'root': 'source_root', 'writable': True, 'detail': None},
                ]
            },
        )

    got = await _client(handler).quarantine_writable(['source_root', 'archive', 'archive'])
    assert got == {'archive': 'create: Read-only file system', 'source_root': None}


# ------------------------------------------------------------------ the sentences


def test_the_served_sentences_name_the_overlay_and_the_reason() -> None:
    assert 'docker-compose' not in words.read_only_sentence(['NAS photos', 'Archive'])
    assert 'Ask the person who runs this server' in words.read_only_sentence(['NAS photos'])
    assert 'NAS photos, Archive' in words.read_only_sentence(['NAS photos', 'Archive'])
    assert 'in the settings' not in words.PAGE_SENTENCE_OFF
    assert 'Move files aside instead of leaving them' in words.PAGE_SENTENCE_OFF
    assert words.state_label(30, ready=False) == 'Held for 30 days'
    assert words.state_label(1, ready=False) == 'Held for 1 day'
    assert words.state_label(30, ready=True) == 'Ready for you to delete'
    assert 'another disk' in words.refusal('a.jpg', 'cross_device', '')
    assert 'read-only' in words.refusal('a.jpg', 'read_only', '')
    assert 'changed' in words.refusal('a.jpg', 'failed', 'changed: SHA-256 differs')
    assert 'could not be moved' in words.refusal('a.jpg', 'failed', 'x')


# ================================================================== database tier (pending wave run)

db = pytest.mark.db


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sql(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


class FakeFront:
    """The front's two calls over a real folder: ``source/photos/<path>`` is ``root/<path>``. A move is a
    ``rename`` inside the root with the SHA-256 checked before and after, as ``quarantine.rs`` does; a
    name in ``fail`` is refused with that kind."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[list[QuarantineMove]] = []
        self.fail: dict[str, str] = {}
        self.unwritable: dict[str, str] = {}

    def path(self, key: str) -> Path:
        return self.root / key.split('/', 2)[2]

    async def quarantine_files(self, moves: list[QuarantineMove]) -> list[Any]:
        self.calls.append(list(moves))
        answers: list[Any] = []
        for m in moves:
            source, target = self.path(m.source), self.path(m.destination)
            name = source.name
            if name in self.fail:
                answers.append(PhotoPathError(m.source, self.fail[name], 'refused'))
            elif not source.exists() and target.is_file() and _sha(target.read_bytes()) == m.sha256:
                answers.append(MovedFile(m.destination, target.stat().st_size, m.sha256, False))
            elif not source.exists():
                answers.append(PhotoPathError(m.source, 'not_found', 'gone'))
            elif m.sha256 and _sha(source.read_bytes()) != m.sha256:
                answers.append(PhotoPathError(m.source, 'failed', 'changed: content differs'))
            elif target.exists():
                answers.append(PhotoPathError(m.source, 'conflict', 'target exists'))
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                data = source.read_bytes()
                source.rename(target)
                answers.append(MovedFile(m.destination, len(data), _sha(data), True))
        return answers

    async def quarantine_writable(self, roots: list[str]) -> dict[str, str | None]:
        return {r: self.unwritable.get(r) for r in roots}


@pytest.fixture
def project(pg: Any) -> uuid.UUID:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = make_project(conn, f'qr-{uuid.uuid4().hex[:8]}')
    _sql(pg, "UPDATE projects SET kind = 'library' WHERE id = %s", found)
    return found


class World:
    def __init__(self, pg: Any, project: uuid.UUID, root: Path, front: FakeFront) -> None:
        self.pg, self.project, self.root, self.front = pg, project, root, front
        self.slug = _sql(pg, 'SELECT slug FROM projects WHERE id = %s', project)[0][0]

    def put(self, relative: str, data: bytes) -> tuple[str, int]:
        """A file under the root and the library photo that was ingested from it."""
        from _library_gf_seed import library_photos

        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        (photo,) = asyncio.run(library_photos(self.project, 1))
        key = f'source/photos/{relative}'
        _sql(
            self.pg,
            'UPDATE photos SET storage_key = %s, content_sha256 = decode(%s, %s), size_bytes = %s '
            'WHERE photo_key = %s',
            key,
            _sha(data),
            'hex',
            len(data),
            photo,
        )
        return key, photo

    def trash_and_empty(self, photo: int) -> None:
        from _library_gf_seed import builder_for

        from src.domain.claim_kinds import ClaimKind
        from src.domain.claim_payloads import Empty
        from src.services.record import human

        async def trash_it() -> None:
            await human.run_gallery_act(
                self.project,
                kind='trash',
                params={},
                photo_keys=[photo],
                build_for=builder_for(ClaimKind.TRASHED, Empty()),
            )

        asyncio.run(trash_it())
        job = uuid.uuid4()
        _sql(
            self.pg,
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
            job,
            self.project,
        )

        async def empty() -> None:
            async with asyncio.timeout(120):
                await runner.erase_photos(
                    job,
                    self.project,
                    runner.TrashedBefore(dt.datetime.now(dt.UTC)),
                    reach_copies=True,
                )

        asyncio.run(empty())

    def quarantine_setting(self, on: bool) -> None:
        _sql(
            self.pg,
            'INSERT INTO project_settings (project_id, updated_by, library) VALUES (%s, %s, %s::jsonb) '
            'ON CONFLICT (project_id) DO UPDATE SET library = EXCLUDED.library',
            self.project,
            'test',
            json.dumps({'quarantine': on}),
        )
        counters.settings_written(self.pg, self.project)

    def source(self) -> uuid.UUID:
        return _sql(
            self.pg,
            'INSERT INTO ingest_sources (project_id, name, kind, config, schedule) '
            "VALUES (%s, 'Photos', 'folder', %s::jsonb, '{}'::jsonb) RETURNING id",
            self.project,
            json.dumps({'path': str(self.root)}),
        )[0][0]

    def tombstone(self, data: bytes) -> tuple[Any, ...] | None:
        rows = _sql(
            self.pg,
            'SELECT source_key, quarantine_key, quarantined_at FROM erased_originals '
            'WHERE project_id = %s AND content_sha256 = decode(%s, %s)',
            self.project,
            _sha(data),
            'hex',
        )
        return rows[0] if rows else None

    def tree(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file())


@pytest.fixture
def world(pg: Any, project: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    root = tmp_path / 'photos'
    root.mkdir()
    front = FakeFront(root)
    forgetter = MagicMock()
    forgetter.forget_derived = AsyncMock(return_value=1)
    forgetter.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: forgetter)
    monkeypatch.setattr(quarantine, 'get_photo_path_client', lambda: front)
    monkeypatch.setattr(quarantine, 'key_path', front.path)
    monkeypatch.setattr(
        quarantine, 'file_key', lambda p: f'source/photos/{Path(p).relative_to(root).as_posix()}'
    )
    return World(pg, project, root, front)


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_with_quarantine_off_emptying_the_trash_moves_no_file(world: World) -> None:
    data = b'off'
    _, photo = world.put('trips/a.jpg', data)
    before = world.tree()
    world.trash_and_empty(photo)
    assert world.tree() == before
    assert world.front.calls == []
    tomb = world.tombstone(data)
    assert tomb is not None
    assert tomb[1:] == (None, None)


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_with_quarantine_on_every_folder_original_is_moved_with_both_keys_and_none_is_deleted(
    world: World,
) -> None:
    data = b'on'
    world.quarantine_setting(True)
    world.source()
    _, photo = world.put('trips/a.jpg', data)
    world.put('keep/b.jpg', b'untouched')
    before = world.tree()
    world.trash_and_empty(photo)
    held = f'{QUARANTINE_DIR}/{world.slug}/trips/a.jpg'
    assert world.tree() == sorted([*(f for f in before if f != 'trips/a.jpg'), held])
    assert (world.root / held).read_bytes() == data
    source_key, q_key, at = world.tombstone(data) or (None, None, None)
    assert source_key == 'source/photos/trips/a.jpg'
    assert q_key == f'source/photos/{held}'
    assert at is not None


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_quarantine_page_lists_the_file_with_its_source_and_path(world: World) -> None:
    from src.db.session import async_session_factory

    data = b'listed'
    world.quarantine_setting(True)
    world.source()
    _, photo = world.put('trips/a.jpg', data)
    world.trash_and_empty(photo)

    async def read() -> Any:
        async with async_session_factory()() as session:
            return await quarantine.list_quarantine(session, world.project, cursor=None, limit=50)

    page = asyncio.run(read())
    assert page.enabled is True
    assert (page.total, page.refusals) == (1, [])
    (item,) = page.items
    assert (item.item_id, item.source_name, item.path) == (_sha(data), 'Photos', 'trips/a.jpg')
    assert item.size_bytes == len(data)
    assert (item.ready_to_delete, item.state_label) == (False, 'Held for 30 days')


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_restore_gives_the_same_bytes_at_the_same_path_and_queues_the_photo_for_ingest(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Red first: a restore that only cleared the tombstone left no queued file and no run, so no photo."""
    data = b'restore me'
    world.quarantine_setting(True)
    source = world.source()
    _, photo = world.put('trips/a.jpg', data)
    world.trash_and_empty(photo)
    assert not (world.root / 'trips/a.jpg').exists()
    runs: list[Any] = []

    async def start(_session: Any, project: Any, src: Any, *, scan: bool, **_k: Any) -> Any:
        runs.append((project, src.source_id, scan))
        return uuid.uuid4()

    monkeypatch.setattr(quarantine, 'start_source_run', start)
    answer = asyncio.run(quarantine.restore(world.project, [_sha(data)]))
    assert (answer.n_photos, answer.changes) == (1, {'restored': 1, 'refused': 0})
    assert answer.op_id is not None
    restored = world.root / 'trips/a.jpg'
    assert _sha(restored.read_bytes()) == _sha(data)
    assert world.tombstone(data) is None
    queued = _sql(
        world.pg,
        'SELECT file_key, status FROM ingest_source_files WHERE source_id = %s',
        source,
    )
    assert [(k.partition('\x1f')[0], s) for k, s in queued] == [(str(restored), 'pending')]
    assert runs == [(world.project, str(source), False)]
    kinds = _sql(world.pg, 'SELECT kind FROM label_operations WHERE project_id = %s', world.project)
    assert ('quarantine_restore',) in kinds


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_move_the_front_refuses_leaves_the_file_and_is_served_as_a_refusal(world: World) -> None:
    from src.db.session import async_session_factory

    data = b'across mounts'
    world.quarantine_setting(True)
    world.source()
    _, photo = world.put('trips/a.jpg', data)
    world.front.fail['a.jpg'] = 'cross_device'
    before = world.tree()
    world.trash_and_empty(photo)
    assert world.tree() == before
    source_key, q_key, _ = world.tombstone(data) or (None, None, None)
    assert (source_key, q_key) == ('source/photos/trips/a.jpg', None)

    async def read() -> Any:
        async with async_session_factory()() as session:
            return await quarantine.list_quarantine(session, world.project, cursor=None, limit=50)

    page = asyncio.run(read())
    assert page.items == []
    assert page.refusals == [words.left_in_place('a.jpg')]


def _kept_copy(world: World, key: str, data: bytes) -> uuid.UUID:
    """A workspace project holding a combine copy of the library photo at the same source key (combine
    shares a folder original as it is), with a trained model that saw it: the copy stays whole."""
    from _research_seed import make_project
    from test_training_protection_record import _export, _run_and_model

    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        workspace = make_project(conn, f'qr-ws-{uuid.uuid4().hex[:8]}')
    lib_image = _sql(
        world.pg,
        'SELECT image_id FROM photos WHERE project_id = %s AND storage_key = %s',
        world.project,
        key,
    )[0][0]
    copy = _sql(
        world.pg,
        'INSERT INTO photos (project_id, image_id, imohash, content_sha256, storage_key, size_bytes, '
        "width, height, frame, decode_route, source) VALUES (%s, %s, %s, decode(%s, 'hex'), %s, %s, "
        "1, 1, 1, 'x', 'camera') RETURNING photo_key",
        workspace,
        lib_image,
        uuid.uuid4().bytes,
        _sha(data),
        key,
        len(data),
    )[0][0]
    _sql(
        world.pg,
        'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
        "origin_image_id) VALUES (%s, %s, 'combine', %s, %s)",
        copy,
        workspace,
        world.slug,
        lib_image,
    )
    export = asyncio.run(_export(workspace, [copy]))
    asyncio.run(_run_and_model(world.pg, workspace, export, 'kept_v1'))
    return workspace


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_folder_original_a_kept_copy_in_another_project_still_uses_is_left_in_place(
    world: World,
) -> None:
    data = b'shared with a model'
    world.quarantine_setting(True)
    world.source()
    # a file name of its own: the other project's row that holds it stays in the module's database after
    # the test, and would hold the file of a later test that used the same key
    key, photo = world.put('trips/kept-copy.jpg', data)
    workspace = _kept_copy(world, key, data)
    before = world.tree()
    world.trash_and_empty(photo)
    assert world.tree() == before
    assert world.front.calls == []
    assert (world.root / 'trips/kept-copy.jpg').read_bytes() == data
    assert _sql(
        world.pg,
        'SELECT count(*) FROM photos WHERE project_id = %s AND storage_key = %s',
        workspace,
        key,
    ) == [(1,)]
    source_key, q_key, _ = world.tombstone(data) or (None, None, None)
    assert (source_key, q_key) == (key, None)


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_folder_original_a_second_library_on_the_same_root_holds_is_left_in_place(
    world: World,
) -> None:
    from _research_seed import make_project

    data = b'two libraries'
    world.quarantine_setting(True)
    world.source()
    # a file name of its own: the other project's row that holds it stays in the module's database after
    # the test, and would hold the file of a later test that used the same key
    key, photo = world.put('trips/second-library.jpg', data)
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        other = make_project(conn, f'qr-lib2-{uuid.uuid4().hex[:8]}')
    _sql(world.pg, "UPDATE projects SET kind = 'library' WHERE id = %s", other)
    _sql(
        world.pg,
        'INSERT INTO photos (project_id, image_id, imohash, content_sha256, storage_key, size_bytes, '
        "width, height, frame, decode_route, source) VALUES (%s, %s, %s, decode(%s, 'hex'), %s, %s, "
        "1, 1, 1, 'x', 'camera')",
        other,
        uuid.uuid4(),
        uuid.uuid4().bytes,
        _sha(data),
        key,
        len(data),
    )
    world.trash_and_empty(photo)
    assert world.front.calls == []
    assert (world.root / 'trips/second-library.jpg').read_bytes() == data


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_crash_between_the_move_and_the_tombstone_write_is_repaired_by_the_next_run(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b'crashed'
    world.quarantine_setting(True)
    world.source()
    _, photo = world.put('trips/a.jpg', data)
    calls = {'n': 0}
    real = quarantine.repo.mark_quarantined

    async def crash_once(*args: Any, **kwargs: Any) -> int:
        calls['n'] += 1
        if calls['n'] == 1:
            msg = 'killed after the rename'
            raise RuntimeError(msg)
        return await real(*args, **kwargs)

    monkeypatch.setattr(quarantine.repo, 'mark_quarantined', crash_once)
    with pytest.raises(RuntimeError, match='killed'):
        world.trash_and_empty(photo)
    held = world.root / QUARANTINE_DIR / world.slug / 'trips/a.jpg'
    assert held.is_file()
    assert (world.tombstone(data) or (None, None, None))[1] is None
    job = _sql(
        world.pg,
        "SELECT id FROM jobs WHERE project_id = %s AND kind = 'library_erasure'",
        world.project,
    )[0][0]

    async def resume() -> None:
        async with asyncio.timeout(120):
            await runner.erase_photos(
                job, world.project, runner.TrashedBefore(dt.datetime.now(dt.UTC)), reach_copies=True
            )

    asyncio.run(resume())
    assert held.read_bytes() == data
    assert (world.tombstone(data) or (None, None, None))[
        1
    ] == f'source/photos/{QUARANTINE_DIR}/{world.slug}/trips/a.jpg'


@pytest.mark.asyncio
async def test_a_root_the_front_did_not_answer_for_is_not_taken_as_writable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.core.exceptions import RequestRejectedError

    async def folders(_s: Any, _p: Any) -> list[Any]:
        return [(SimpleNamespace(name='Trips'), 'source/photos/trips/')]

    class Front:
        def __init__(self, answers: dict[str, str | None]) -> None:
            self.answers = answers

        async def quarantine_writable(self, roots: Any) -> dict[str, str | None]:
            return self.answers

    monkeypatch.setattr(quarantine, '_folders', folders)
    monkeypatch.setattr(quarantine, 'get_photo_path_client', lambda: Front({'photos': None}))
    await quarantine.require_writable(fake_session(), uuid.uuid4())
    monkeypatch.setattr(quarantine, 'get_photo_path_client', lambda: Front({}))
    with pytest.raises(RequestRejectedError) as refused:
        await quarantine.require_writable(fake_session(), uuid.uuid4())
    assert refused.value.status_code == 422


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_turning_the_setting_on_is_refused_with_the_overlay_sentence_while_a_source_is_read_only(
    world: World,
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.db.session import async_session_factory

    world.source()

    async def attempt() -> None:
        async with async_session_factory()() as session:
            await quarantine.require_writable(session, world.project)

    asyncio.run(attempt())
    world.front.unwritable['photos'] = 'create: Read-only file system'
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(attempt())
    assert refused.value.status_code == 422
    assert 'docker-compose' not in refused.value.detail['message']
    assert 'Photos' in refused.value.detail['message']


@db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_trash_preview_counts_the_files_that_would_move(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import kept

    async def preview(*_a: Any, **_k: Any) -> KeptForModels:
        return kept.kept_answer({})

    monkeypatch.setattr(trash, 'kept_preview', preview)
    _, photo = world.put('trips/a.jpg', b'preview')
    from _library_gf_seed import builder_for

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.services.record import human

    asyncio.run(
        human.run_gallery_act(
            world.project,
            kind='trash',
            params={},
            photo_keys=[photo],
            build_for=builder_for(ClaimKind.TRASHED, Empty()),
        )
    )
    off = asyncio.run(trash.empty_trash(world.project, dry_run=True, confirm_count=None))
    world.quarantine_setting(True)
    on = asyncio.run(trash.empty_trash(world.project, dry_run=True, confirm_count=None))
    assert (off.n_quarantine, on.n_quarantine) == (0, 1)


def test_the_front_call_never_removes_copies_or_links_a_file() -> None:
    source = (
        Path(__file__).resolve().parents[2] / 'engine/crates/op_api/src/photo_path/quarantine.rs'
    ).read_text()
    code = source.split('#[cfg(test)]')[0]
    for forbidden in ('remove_file', 'unlink', 'hard_link', 'fs::copy'):
        assert forbidden not in code, forbidden
