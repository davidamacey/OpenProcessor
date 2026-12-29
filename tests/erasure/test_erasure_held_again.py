"""An erasure never removes the file of something a person holds now (``services/erasure/files.py``).

The entries on a job's row can be old: an attempt that stopped left them, and a person can have added the
photo again since, or another library can have scanned the same file. Each file step checks what is held
just before it acts, on every repeat, and an upload-folder file also waits for the jobs that place such
files. The database behaviour is in ``test_erasure_redrive.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from tenacity import wait_none

from src.clients.photo_path_errors import PhotoPathUnavailableError
from src.db.repos import erased_originals, erasure_kept, erasure_redrive
from src.db.repos.erasure import JobRow
from src.services.erasure import files, kept, runner
from src.services.jobs import front_outage


PROJECT_KEY = 7
PROJECT = uuid.UUID(int=3)
JOB = uuid.UUID(int=4)
AGAIN, GONE = uuid.UUID(int=8), uuid.UUID(int=9)
SHA = 'ab' * 32
UPLOADS = 'source/project_state/cars/uploads/'
LEFT = (
    f'derived:{AGAIN.hex}',
    f'outbound:{AGAIN.hex}',
    'sidecar:sidecars/photos/a.jpg.xmp',
    f'derived:{GONE.hex}',
)
HELD = {
    ('image', AGAIN.hex),
    ('key', 'source/photos/a.jpg'),
    ('photo_key', 'source/photos/a.jpg'),
}


def _project(kind: str = 'library') -> Any:
    return SimpleNamespace(id=PROJECT, lock_key=PROJECT_KEY, slug='cars', kind=kind)


def _row(*pending: str, state: str = 'running') -> JobRow:
    return JobRow(uuid.uuid4(), PROJECT, state, {}, pending)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The file steps with the database, the front and the store replaced; nothing is held yet."""
    w = SimpleNamespace(cleared=[], unlinked=[], walked=[])

    @contextlib.asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield object()

    w.front = MagicMock()
    w.front.forget_derived = AsyncMock(return_value=1)
    w.front.remove_links = AsyncMock(return_value=[])
    w.store = MagicMock()
    w.store.delete_upload = lambda key, _slug: w.unlinked.append(key)

    def left(row_pending: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(e for e in row_pending if e not in w.cleared)

    async def clear(_project: Any, row: JobRow, done: Any, _removed: int) -> JobRow:
        w.cleared.extend(done)
        return dataclasses.replace(row, pending_files=left(row.pending_files))

    async def clear_pending(_s: Any, _p: Any, _r: Any, done: Any, _removed: int) -> Any:
        w.cleared.extend(done)
        return (), {}

    async def walk(_job: Any, _project: Any, ids: Any, _erase: Any) -> None:
        w.walked.append(list(ids))

    w.held = AsyncMock(return_value=set())
    w.held_elsewhere = AsyncMock(return_value=set())
    w.refused = AsyncMock(return_value=1)
    w.no_writers = AsyncMock(return_value=True)
    w.move = AsyncMock(return_value=1)
    monkeypatch.setattr(erasure_redrive, 'held_again', w.held)
    monkeypatch.setattr(erasure_redrive, 'lock_without_file_writers', w.no_writers)
    monkeypatch.setattr(erasure_kept, 'source_keys_held', w.held_elsewhere)
    monkeypatch.setattr(erased_originals, 'mark_refused', w.refused)
    monkeypatch.setattr(files, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(files, 'deployment_tx', scope)
    monkeypatch.setattr(files, 'clear_in', clear)
    monkeypatch.setattr(files.repo, 'clear_pending', clear_pending)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: w.front)
    monkeypatch.setattr(files, 'build_rooted_store', lambda _roots: w.store)
    monkeypatch.setattr(files, 'storage_root_paths', dict)
    monkeypatch.setattr(files.quarantine, 'move_pending', w.move)
    monkeypatch.setattr(front_outage, 'FRONT_OUTAGE_WAIT', wait_none())
    monkeypatch.setattr(runner.copies, 'erase_copies', walk)
    monkeypatch.setattr(runner.copies, 'finish_pending', AsyncMock())

    async def no_more(_project: Any, row: JobRow, _subject: Any, *_args: Any) -> Any:
        return row, False

    monkeypatch.setattr(runner, '_photo_chunk', no_more)
    monkeypatch.setattr(runner, 'project_of', AsyncMock(return_value=_project()))
    monkeypatch.setattr(runner, 'finish', AsyncMock())
    monkeypatch.setattr(runner, 'sweep_renders', AsyncMock())
    monkeypatch.setattr(runner.share_zip, 'delete_files', AsyncMock())
    nothing = runner.ErasureResult(0, 0, 0, 0, kept.kept_answer({}))
    monkeypatch.setattr(runner, 'result_of', AsyncMock(return_value=nothing))
    return w


def _images_forgotten(w: Any) -> list[str]:
    """The image ids the front was asked to forget the derived files of, over every call."""
    return [i for c in w.front.forget_derived.await_args_list if len(c.args) > 1 for i in c.args[1]]


# --- a resumed attempt -----------------------------------------------------------------------------


def test_a_resumed_erase_keeps_the_files_and_copies_of_a_photo_added_again(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, 'open_row', AsyncMock(return_value=_row(*LEFT)))
    world.held.return_value = HELD

    asyncio.run(runner.erase_photos(JOB, PROJECT, runner.PhotoKeys((1,)), reach_copies=True))

    assert [i for batch in world.walked for i in batch] == [GONE]
    assert _images_forgotten(world) == [GONE.hex]
    assert sorted(world.cleared) == sorted(LEFT)


def test_the_files_a_copy_project_was_left_with_keep_a_photo_added_again_there(world: Any) -> None:
    world.held.return_value = HELD

    asyncio.run(runner.erase_copy_chunk(_project('workspace'), _row(*LEFT), (), None))

    assert _images_forgotten(world) == [GONE.hex]
    assert sorted(world.cleared) == sorted(LEFT)


def test_a_photo_added_again_while_the_copies_are_walked_keeps_its_files(world: Any) -> None:
    held: set[tuple[str, str]] = set()
    world.held.side_effect = lambda *_a, **_k: set(held)

    async def walk_and_add(*_args: Any) -> None:
        held.update(HELD)

    async def scenario() -> None:
        await walk_and_add()
        await files.remove_pending(_project(), _row(*LEFT))

    asyncio.run(scenario())

    assert _images_forgotten(world) == [GONE.hex]


def test_a_photo_added_again_while_the_front_restarts_keeps_its_files(world: Any) -> None:
    added: set[tuple[str, str]] = set()
    world.held.side_effect = lambda *_a, **_k: set(added)

    def down_then_up(*_args: Any, **_more: Any) -> int:
        if not added:
            added.update(HELD)
            raise PhotoPathUnavailableError('down')
        return 1

    world.front.forget_derived.side_effect = down_then_up

    asyncio.run(files.remove_pending(_project(), _row(f'derived:{AGAIN.hex}')))

    assert world.front.forget_derived.await_count == 1, 'the repeat has nothing left to send'
    assert world.cleared == [f'derived:{AGAIN.hex}']


# --- quarantine: a file another library holds stays -----------------------------------------------


def test_a_left_quarantine_move_of_a_file_another_library_holds_is_refused(world: Any) -> None:
    key = 'source/photos/a.jpg'
    entry = f'quarantine:{SHA}:{key}'
    world.held_elsewhere.return_value = {key}

    asyncio.run(files.remove_pending(_project(), _row(entry)))

    world.move.assert_not_awaited()
    assert world.refused.await_args.args[1:] == (PROJECT, [(bytes.fromhex(SHA), key)])
    assert world.cleared == [entry]


# --- upload folder files ---------------------------------------------------------------------------


def test_an_upload_file_waits_while_a_job_that_places_such_files_is_live(world: Any) -> None:
    entry = f'upload:{UPLOADS}a.jpg'
    world.no_writers.return_value = False

    row = asyncio.run(files.remove_pending(_project(), _row(entry)))

    assert world.unlinked == []
    assert row.pending_files == (entry,)


@pytest.mark.parametrize('held', [False, True])
def test_an_upload_file_is_unlinked_only_when_no_row_names_it(world: Any, held: bool) -> None:
    key = f'{UPLOADS}a.jpg'
    world.held.return_value = {('key', key)} if held else set()

    asyncio.run(files.remove_pending(_project(), _row(f'upload:{key}')))

    assert world.unlinked == ([] if held else [key])
    assert world.cleared == [f'upload:{key}']


def test_upload_files_go_in_batches_each_checked_under_its_own_lock(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The database drops a transaction left idle, so no batch acts on an answer it has outlived."""
    monkeypatch.setattr(files, 'GROUP', 2)
    keys = [f'{UPLOADS}{n}.jpg' for n in range(5)]

    asyncio.run(files.remove_pending(_project(), _row(*(f'upload:{k}' for k in keys))))

    assert world.unlinked == keys
    assert world.no_writers.await_count == 3
    assert [len(c.kwargs['keys']) for c in world.held.await_args_list] == [2, 2, 1]


def test_a_job_that_starts_between_two_upload_batches_keeps_the_rest_waiting(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files, 'GROUP', 2)
    keys = [f'{UPLOADS}{n}.jpg' for n in range(5)]
    world.no_writers.side_effect = [True, False]

    asyncio.run(files.remove_pending(_project(), _row(*(f'upload:{k}' for k in keys))))

    assert world.unlinked == keys[:2]
    assert world.cleared == [f'upload:{k}' for k in keys[:2]]


@pytest.mark.parametrize('live_at', [1, 2])
def test_a_live_writer_is_looked_for_before_and_after_the_project_lock(live_at: int) -> None:
    sent: list[str] = []

    class Answer:
        def __init__(self, found: bool) -> None:
            self.found = found

        def first(self) -> object:
            return (1,) if self.found else None

    class Session:
        async def execute(self, statement: Any, _params: Any) -> Answer:
            sql = str(statement)
            sent.append('lock' if 'FOR UPDATE' in sql else 'live')
            return Answer('FOR UPDATE' in sql or sent.count('live') == live_at)

    session: Any = Session()
    free = asyncio.run(erasure_redrive.lock_without_file_writers(session, PROJECT, ('combine',)))

    assert free is False
    assert sent == (['live'] if live_at == 1 else ['live', 'lock', 'live'])


# --- a first attempt: the copies are walked between the rows and the files -------------------------


def test_a_first_attempt_keeps_what_is_held_again_of_every_kind(world: Any) -> None:
    moved, scanned = 'source/photos/moved.jpg', 'source/photos/scanned.jpg'
    again_key = 'source/photos/again.jpg'
    world.held.return_value = {('image', AGAIN.hex), ('key', again_key), ('photo_key', again_key)}
    world.held_elsewhere.return_value = {scanned}
    row = _row(
        f'derived:{AGAIN.hex}',
        f'derived:{GONE.hex}',
        'sidecar:sidecars/photos/again.jpg.xmp',
        f'quarantine:{SHA}:{scanned}',
        f'quarantine:{"cd" * 32}:{moved}',
    )

    asyncio.run(files.remove_pending(_project(), row))

    assert _images_forgotten(world) == [GONE.hex]
    assert [c for c in world.front.forget_derived.await_args_list if c.kwargs.get('paths')] == []
    (_project_row, items), _more = world.move.await_args
    assert [key for key, _sha in items.values()] == [moved]


def test_the_share_zips_go_while_the_row_still_lists_the_erased_files(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that fails after its files are gone has nothing left to bring the sweep back."""
    monkeypatch.setattr(runner, 'open_row', AsyncMock(return_value=_row(f'derived:{GONE.hex}')))
    zips = AsyncMock()
    monkeypatch.setattr(runner.share_zip, 'delete_files', zips)
    world.front.forget_derived.side_effect = OSError('the disk is gone')

    with pytest.raises(OSError, match='disk is gone'):
        asyncio.run(runner.erase_photos(JOB, PROJECT, runner.PhotoKeys((1,)), reach_copies=False))

    zips.assert_awaited_once_with(PROJECT, PROJECT_KEY)


# --- a member file of another photo -------------------------------------------------------------------


def test_a_clip_that_is_only_a_member_now_leaves_no_exported_sidecar_or_preview(
    world: Any,
) -> None:
    """A Live Photo clip registered as an item and then adopted: the still's member row holds its key
    and hash, so the file stays, but what was made from the item goes with it."""
    clip, upload = 'source/photos/clip.mov', f'{UPLOADS}clip.mov'
    world.held.return_value = {('key', clip), ('key', upload), ('sha', SHA)}
    row = _row(
        'sidecar:sidecars/photos/clip.mov.xmp',
        f'rawpreview:{SHA}',
        f'upload:{upload}',
        f'quarantine:{SHA}:{clip}',
    )

    asyncio.run(files.remove_pending(_project(), row))

    paths = [c.kwargs.get('paths') for c in world.front.forget_derived.await_args_list]
    assert paths == [['sidecars/photos/clip.mov.xmp'], [f'raw_previews/{SHA[:2]}/{SHA}.jpg']]
    assert world.unlinked == []
    world.move.assert_not_awaited()


def test_the_held_answer_says_whether_a_photo_or_only_a_member_row_holds_it() -> None:
    rows = [('photo_key', 'still'), ('key', 'member'), ('photo_sha', 'aa'), ('sha', 'bb')]
    sent: list[str] = []

    class Session:
        async def execute(self, statement: Any, _params: Any) -> list[Any]:
            sent.append(str(statement))
            return [SimpleNamespace(kind=kind, value=value) for kind, value in rows]

    session: Any = Session()
    held = asyncio.run(
        erasure_redrive.held_again(session, PROJECT, images=[], keys=['still'], shas=[], links=[])
    )

    assert held == {*rows, ('key', 'still'), ('sha', 'aa')}
    assert "'photo_key', storage_key FROM photos " in sent[0]
    assert "'key', storage_key FROM photo_files " in sent[0]
