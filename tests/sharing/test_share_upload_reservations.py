"""The places an upload holds on a share link (``docs/design/share_upload_reservations_plan.md``), against a real
PostgreSQL as the application role (``-m db``).

A guest's commit runs through the share guard and the upload service, with only the ingest replaced: a server that
dies in the middle of one, two commits at once on a link's last place, a share that stops while an upload ends, and
the rows that go with a link, a share or a library. The restore is in ``test_share_restore.py``.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import pytest
from _share_registry import Registry
from _sharing_rows import album_share, library, link
from sqlalchemy import func, select
from test_guard import _visit

from src.config.project_context import bind_project, current_project_key
from src.core.exceptions import RequestRejectedError
from src.db.models.sharing import ShareUploadReservation
from src.db.session import async_session_factory, bind_user_actor, project_tx
from src.domain.wire_ids import to_wire
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.services.accounts import audit
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.periodic import share_sweep
from src.services.sharing import albums, guard, link_access, link_sessions, uploads


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from _share_world import Shared

pytestmark = [pytest.mark.db, pytest.mark.asyncio]

ROUNDS: Final = 50
"""How often a race is run."""
SHA: Final = 'a' * 64


class Killed(BaseException):
    """The server process is gone."""


@dataclass(frozen=True)
class Upload:
    """An album link that takes uploads, and a visitor's session of it."""

    shared: Shared
    link_id: uuid.UUID
    link_key: int
    found: Any


async def _upload_link(shared: Shared, *, max_files: int = 5, max_bytes: int = 1_000) -> Upload:
    link_id, token, _found = await _visit(shared.conn, shared.lib, album=True)
    key = shared.conn.execute(
        'UPDATE share_links SET allow_upload = true, upload_max_files = %s, upload_max_bytes = %s '
        'WHERE link_id = %s RETURNING link_key',
        (max_files, max_bytes, link_id),
    ).fetchone()[0]
    found = await link_sessions.read(token)  # the session with the link as it is now
    assert found is not None
    return Upload(shared, link_id, key, found)


@asynccontextmanager
async def _guest(up: Upload) -> AsyncIterator[tuple[guard.ShareScope, uploads.Uploader]]:
    async with guard.link_binding(str(up.link_id), up.found, method='POST') as scope:
        who = await uploads.uploader(scope, share_id=None, contributor=None, guest_name='Grandma')
        yield scope, who


def _body(*sizes: int) -> UploadedRequest:
    """The photos the front landed, one of each size."""
    key = current_project_key()
    photos = [
        UploadedPhoto(
            index=i,
            key=f'landing/{key}/{SHA}.u.{i}',
            identifier=f'IMG_{i}.jpg',
            extension='.jpg',
            size=size,
            imohash='b' * 32,
            sha256=SHA,
        )
        for i, size in enumerate(sizes)
    ]
    return UploadedRequest(project_key=key, photos=photos)


def _ingest(
    up: Upload, *statuses: str, meanwhile: Callable[[], Awaitable[Any]] | None = None
) -> Callable[..., Awaitable[BatchIngestResult]]:
    """An ingest that answers ``statuses``; a stored photo is one of the library's two outside the album."""

    async def ingest(*_a: Any, **_k: Any) -> BatchIngestResult:
        if meanwhile is not None:
            await meanwhile()
        image_ids = up.shared.ids([6, 7, 6, 7, 6])
        results = [
            IngestResult(status=s, image_id=image_id, image_path='/stored/x.jpg', imohash='c' * 32)
            for s, image_id in zip(statuses, image_ids, strict=False)
        ]
        return BatchIngestResult(status='success', summary=IngestSummary(), results=results)

    return ingest


def _finished(up: Upload) -> tuple[int, int]:
    """What the link's row counts."""
    return tuple(
        up.shared.conn.execute(
            'SELECT uploaded_files, uploaded_bytes FROM share_links WHERE link_key = %s',
            (up.link_key,),
        ).fetchone()
    )


def _reservations(up: Upload) -> int:
    return int(
        up.shared.conn.execute(
            'SELECT count(*) FROM share_upload_reservations WHERE link_key = %s', (up.link_key,)
        ).fetchone()[0]
    )


def _age(up: Upload, age: str) -> None:
    """The link's uploads in progress began ``age`` ago: the time that has passed since the server died."""
    up.shared.sql(
        'UPDATE share_upload_reservations SET created_at = now() - %s::interval WHERE link_key = %s',
        age,
        up.link_key,
    )


async def _refused(call: Awaitable[Any]) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        await call
    assert caught.value.status_code == 413
    assert caught.value.detail['error'] == 'share_upload_limit'


async def _kill_during_ingest(
    monkeypatch: pytest.MonkeyPatch,
    scope: guard.ShareScope,
    who: uploads.Uploader,
    body: UploadedRequest,
) -> None:
    """A commit whose server dies while the photos are ingested: nothing it would still write reaches the
    database, whatever its own cleanup tries."""
    with monkeypatch.context() as patch:

        def dead() -> Any:
            raise Killed

        async def ingest(*_a: Any, **_k: Any) -> Any:
            patch.setattr(uploads, 'async_session_factory', dead)
            raise Killed

        patch.setattr(uploads, 'ingest_uploaded', ingest)
        with pytest.raises(Killed):
            await uploads.commit(scope, who, body, registry=None)


async def _sweep(outside: contextvars.Context) -> share_sweep.SweepReport:
    """The hourly tick as the worker runs it: in a context with nothing of the visitor's."""
    return await asyncio.create_task(share_sweep.tick(), context=outside.copy())


# --- a server that dies ------------------------------------------------------------------------------------


async def test_a_killed_upload_holds_its_places_for_two_hours_and_then_frees_them(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = contextvars.copy_context()
    up = await _upload_link(shared, max_files=2)
    async with _guest(up) as (scope, who):
        await _kill_during_ingest(monkeypatch, scope, who, _body(100, 200))
        monkeypatch.setattr(uploads, 'ingest_uploaded', _ingest(up, 'success', 'success'))
        for age in ('0', '1 hour 59 minutes'):
            _age(up, age)
            await _refused(uploads.target(scope, declared_bytes=1))
            await _refused(uploads.commit(scope, who, _body(100), registry=None))
            assert (await link_access.link_view(scope, up.found)).upload_files_left == 0

        _age(up, '2 hours 1 second')
        answer = await uploads.target(scope, declared_bytes=300)
        assert (answer.files_left, answer.bytes_left) == (2, 1_000)
        shown = await link_access.link_view(scope, up.found)
        assert (shown.upload_files_left, shown.upload_bytes_left) == (2, 1_000)
        assert await uploads.commit(scope, who, _body(100, 200), registry=None) == [True, True]
    assert _finished(up) == (2, 300)
    report = await _sweep(outside)
    assert (report.stale_reservations, _reservations(up)) == (1, 0)


async def test_an_upload_in_progress_takes_its_files_and_bytes_from_what_the_link_has_left(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = contextvars.copy_context()
    up = await _upload_link(shared, max_files=5, max_bytes=1_000)
    seen: list[Any] = []

    async def meanwhile() -> None:
        answer = await uploads.target(scope, declared_bytes=None)
        seen.append((answer.files_left, answer.bytes_left, _finished(up), _reservations(up)))
        await _refused(uploads.target(scope, declared_bytes=701))
        await _sweep(outside)
        assert _reservations(up) == 1, 'the sweep leaves the places of a running upload'

    async with _guest(up) as (scope, who):
        monkeypatch.setattr(
            uploads, 'ingest_uploaded', _ingest(up, 'success', 'success', meanwhile=meanwhile)
        )
        await uploads.commit(scope, who, _body(100, 200), registry=None)
    assert seen == [(3, 700, (0, 0), 1)]
    assert (_finished(up), _reservations(up)) == ((2, 300), 0)


# --- two at once ---------------------------------------------------------------------------------------------


async def _commit_answer(
    scope: guard.ShareScope, who: uploads.Uploader, answered: asyncio.Event
) -> str | None:
    """A commit of one photo: ``None``, or the code it was refused with."""
    try:
        await uploads.commit(scope, who, _body(100), registry=None)
    except RequestRejectedError as refused:
        answered.set()
        return refused.detail['error']
    return None


async def _race_for_the_last_place(
    up: Upload,
    scope: guard.ShareScope,
    who: uploads.Uploader,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str | None]:
    """Two commits at once; the winner is still ingesting when the other asks."""
    answered = asyncio.Event()
    entered: list[int] = []

    async def meanwhile() -> None:
        entered.append(1)
        if len(entered) == 2:
            answered.set()
        async with asyncio.timeout(10):
            await answered.wait()

    monkeypatch.setattr(uploads, 'ingest_uploaded', _ingest(up, 'success', meanwhile=meanwhile))
    async with asyncio.TaskGroup() as group:
        both = [group.create_task(_commit_answer(scope, who, answered)) for _ in range(2)]
    return [task.result() for task in both]


async def test_two_commits_at_once_on_the_last_place_let_exactly_one_pass(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = await _upload_link(shared, max_files=1)
    async with _guest(up) as (scope, who):
        for turn in range(ROUNDS):
            up.shared.sql('DELETE FROM share_upload_reservations WHERE link_key = %s', up.link_key)
            up.shared.sql(
                'UPDATE share_links SET uploaded_files = 0, uploaded_bytes = 0 WHERE link_key = %s',
                up.link_key,
            )
            if turn % 2:  # what a server that died long ago left
                up.shared.sql(
                    'INSERT INTO share_upload_reservations (project_id, link_key, files, bytes, '
                    "created_at) VALUES (%s, %s, 1, 100, now() - interval '3 hours')",
                    up.shared.lib.project,
                    up.link_key,
                )
            answers = await _race_for_the_last_place(up, scope, who, monkeypatch)
            assert sorted(answers, key=str) == [None, 'share_upload_limit'], turn
            assert _finished(up) == (1, 100), turn


# --- what counts ---------------------------------------------------------------------------------------------


async def test_refused_photos_a_failed_ingest_and_a_duplicate_count_as_before(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = await _upload_link(shared)
    async with _guest(up) as (scope, who):
        monkeypatch.setattr(
            uploads, 'ingest_uploaded', _ingest(up, 'success', 'duplicate', 'failed')
        )
        accepted = await uploads.commit(scope, who, _body(100, 200, 300), registry=None)
        assert accepted == [True, True, False]
        assert (_finished(up), _reservations(up)) == ((2, 300), 0)

        async def broken() -> None:
            raise RuntimeError('the engine is not ready')

        monkeypatch.setattr(uploads, 'ingest_uploaded', _ingest(up, meanwhile=broken))
        with pytest.raises(RuntimeError):
            await uploads.commit(scope, who, _body(100), registry=None)
        assert (_finished(up), _reservations(up)) == ((2, 300), 0)

        await _refused(uploads.commit(scope, who, _body(1, 1, 1, 1), registry=None))
        assert (_finished(up), _reservations(up)) == ((2, 300), 0)


async def test_the_stored_photos_of_an_album_that_is_gone_are_counted(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = await _upload_link(shared)

    async def hide() -> None:
        up.shared.sql(
            'UPDATE entity_state SET hidden = true WHERE entity_key = %s', up.shared.lib.album
        )

    async with _guest(up) as (scope, who):
        monkeypatch.setattr(
            uploads, 'ingest_uploaded', _ingest(up, 'success', 'failed', meanwhile=hide)
        )
        with pytest.raises(RequestRejectedError) as gone:
            await uploads.commit(scope, who, _body(100, 200), registry=None)
    assert gone.value.status_code == 404
    assert (_finished(up), _reservations(up)) == ((1, 100), 0)


# --- the owner stops sharing while an upload ends ----------------------------------------------------------------


async def _until_blocked_or_done(task: asyncio.Task[None], conn: Any) -> None:
    """Until the delete of the share has finished or waits for a lock."""
    async with asyncio.timeout(10):
        while not task.done():
            waiting = conn.execute(
                'SELECT 1 FROM pg_stat_activity WHERE datname = current_database() '
                "AND query LIKE 'DELETE FROM album_shares%' AND cardinality(pg_blocking_pids(pid)) > 0"
            ).fetchone()
            if waiting is not None:
                return
            await asyncio.sleep(0.005)


async def _stop_sharing(shared: Shared) -> None:
    """The owner's ``DELETE .../share``."""
    slug, album = shared.conn.execute(
        'SELECT p.slug, e.entity_id FROM entities e JOIN projects p ON p.id = e.project_id '
        'WHERE e.entity_key = %s',
        (shared.lib.album,),
    ).fetchone()
    record = await Registry().lookup(slug)
    with bind_project(record), bind_user_actor(shared.lib.owner):
        await albums.stop_sharing(
            shared.lib.project,
            to_wire(album),
            audit.AuditContext(actor_user_key=shared.lib.owner),
        )


STOPS: Final[dict[str, set[int | None]]] = {
    'before the contributions': {None},  # the upload holds the share: the stop waits for it
    'within the settle': {404},  # the share is gone before the album write
    'as the ingest ends': {None, 404},  # either may come first
}
"""When the owner stops the share, and what the upload may then be refused with."""


async def _stop_while_an_upload_ends(
    up: Upload, stop: str, outside: contextvars.Context, monkeypatch: pytest.MonkeyPatch
) -> int | None:
    """A commit during which the owner stops the share, at the moment ``stop`` names: ``None``, or the status it
    was refused with."""
    deleting: list[asyncio.Task[None]] = []

    async def start() -> None:
        deleting.append(asyncio.create_task(_stop_sharing(up.shared), context=outside.copy()))

    meanwhile = start if stop == 'as the ingest ends' else None
    monkeypatch.setattr(
        uploads, 'ingest_uploaded', _ingest(up, 'success', 'failed', meanwhile=meanwhile)
    )
    if meanwhile is None:
        name = 'add_contributions' if stop == 'before the contributions' else 'release'
        statement = getattr(uploads.repo, name)

        async def later(*args: Any, **kwargs: Any) -> Any:
            await start()
            await _until_blocked_or_done(deleting[0], up.shared.conn)
            return await statement(*args, **kwargs)

        monkeypatch.setattr(uploads.repo, name, later)
    status = None
    async with _guest(up) as (scope, who):
        try:
            await uploads.commit(scope, who, _body(100, 200), registry=None)
        except RequestRejectedError as refused:
            status = refused.status_code
    await deleting[0]
    return status


async def test_stopping_the_share_while_an_upload_ends_is_no_deadlock(
    shared: Shared, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = contextvars.copy_context()  # the owner's request has nothing of the visitor's
    for turn in range(ROUNDS):
        if turn:
            share = album_share(shared.conn, shared.lib.project, shared.lib.album)
            shared = shared._replace(lib=dataclasses.replace(shared.lib, share=share))
        up = await _upload_link(shared)
        stop = list(STOPS)[turn % len(STOPS)]
        with monkeypatch.context() as patch:
            answer = await _stop_while_an_upload_ends(up, stop, outside, patch)
        assert answer in STOPS[stop], (turn, stop)
        left = shared.conn.execute(
            'SELECT count(*) FROM album_shares WHERE share_key = %s', (shared.lib.share,)
        ).fetchone()[0]
        assert (left, _reservations(up)) == (0, 0), turn


# --- what goes with a link, a share and a library ----------------------------------------------------------------


def _held(conn: Any, name: str) -> tuple[Any, int]:
    """A library with an album link that has an upload in progress: the library and the link's key."""
    lib = library(conn, name)
    key = link(conn, lib, target='album')
    conn.execute(
        'INSERT INTO share_upload_reservations (project_id, link_key, files, bytes) '
        'VALUES (%s, %s, 1, 1)',
        (lib.project, key),
    )
    return lib, key


async def _seen_by(project: uuid.UUID) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        made = await session.execute(select(func.count()).select_from(ShareUploadReservation))
        return made.scalar_one()


@pytest.mark.parametrize(
    'statement',
    [
        'DELETE FROM share_links WHERE project_id = %s',
        'DELETE FROM album_shares WHERE project_id = %s',
        'DELETE FROM projects WHERE id = %s',
    ],
)
async def test_the_places_go_with_the_link_the_share_and_the_library(
    served_real: None, super_conn: Any, statement: str
) -> None:
    lib, key = _held(super_conn, 'held')
    super_conn.execute(statement, (lib.project,))
    left = super_conn.execute(
        'SELECT count(*) FROM share_upload_reservations WHERE link_key = %s', (key,)
    ).fetchone()[0]
    assert left == 0


async def test_another_library_sees_none_of_the_places(served_real: None, super_conn: Any) -> None:
    mine, _key = _held(super_conn, 'mine')
    other = library(super_conn, 'other')
    with bind_user_actor(mine.owner):
        assert await _seen_by(mine.project) == 1
    with bind_user_actor(other.owner):
        assert await _seen_by(other.project) == 0
