"""Quarantine: a folder original that leaves the library is moved aside, never deleted, and can come back.

Off by default (the library setting ``quarantine``), and possible only for a source folder the person
opened to the front through ``deploy/compose/docker-compose.quarantine.yml``. When it is on, emptying the trash does
not leave a folder original where it was: the erasure's file step (``services.erasure.files``) moves it
with :func:`move_pending`, inside its own source root, to ``.op-quarantine/<project slug>/<path>``
(one ``rename`` in the front, the SHA-256 checked before and after; never a copy and a delete), and the
photo's tombstone (``erased_originals``) records where. Nothing here deletes a file: after
``quarantine_days`` the page only says the file is the person's to delete.

:func:`restore` moves the bytes back (the same SHA-256 at the same path), and in one transaction clears
the tombstone as an explicit re-add does and queues the file in its source's ingest queue; after the
commit it starts the source's run, so the photo comes back without a walk of the folder.
Uploaded originals and the project's own ``project_state`` files are not quarantined: they are erased as
before.

Docs: rename(2) https://man7.org/linux/man-pages/man2/rename.2.html (atomic inside one file system,
``EXDEV`` across mounts).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from src.clients.photo_path import MAX_ITEMS, QuarantineMove, get_photo_path_client
from src.clients.photo_path_errors import (
    PhotoPathCallError,
    PhotoPathError,
    PhotoPathUnavailableError,
)
from src.clients.photo_path_keys import file_key, key_path
from src.db.repos import erased_originals as repo, ingest_sources as sources_repo
from src.db.repos.records import save_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain import quarantine_words as words
from src.domain.library_operations import QUARANTINE_RESTORE
from src.domain.list_totals import TOTAL_CAP
from src.domain.storage_keys import PROJECT_STATE_ROOT_NAME, parse_key, quarantine_key
from src.schemas.curation.library_organise import LibraryOpResponse
from src.schemas.curation.library_tidy import Quarantine, QuarantineItem
from src.services.curation.bulk_ingest.source_queue import QueueEntry, file_key_for
from src.services.curation.bulk_ingest.source_runs import BulkBusyError, start_source_run
from src.services.curation.bulk_ingest.sources import IngestSource, from_row
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library.settings import read_values
from src.services.record.human import LIBRARY_WRITER, open_operation
from src.services.rejections import rejection
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

    from src.db.repos.projects import ProjectRow

logger = logging.getLogger(__name__)

_SORT_ID = 'library_quarantine'
PROJECT_STATE_PREFIX = f'source/{PROJECT_STATE_ROOT_NAME}/'
REFUSALS_SHOWN = 20
"""The refused moves the page names (the latest ones)."""


# --- which source holds a key -----------------------------------------------------------------


def _folder_sources(rows: Sequence[sources_repo.SourceRow]) -> list[tuple[IngestSource, str]]:
    """Each folder source of the project with the key prefix of its folder
    (``source/<root name>/<folder path>/``); a source outside every configured root is left out."""
    found: list[tuple[IngestSource, str]] = []
    for row in rows:
        source = from_row(row)
        if source.backend != 'folder':
            continue
        try:
            prefix = file_key(str(Path(source.path) / 'x')).removesuffix('x')
        except ValueError:
            continue
        found.append((source, prefix))
    return found


def _owner(
    key: str, folders: Sequence[tuple[IngestSource, str]]
) -> tuple[IngestSource, str] | None:
    """The folder source of ``key`` (the deepest folder when several hold it) and the key's path
    inside it."""
    best: tuple[IngestSource, str] | None = None
    for source, prefix in folders:
        if key.startswith(prefix) and (best is None or len(prefix) > len(best[1])):
            best = (source, prefix)
    return None if best is None else (best[0], key.removeprefix(best[1]))


def root_name(prefix: str) -> str:
    """The source root a ``source/<root name>/...`` key or prefix names."""
    return parse_key(prefix.rstrip('/')).parts[0]


async def _folders(session: AsyncSession, project: uuid.UUID) -> list[tuple[IngestSource, str]]:
    async with project_tx(session, project):
        rows = await session.run_sync(lambda sync: sources_repo.list_for_project(sync, project))
    return _folder_sources(rows)


# --- the setting ------------------------------------------------------------------------------


async def require_writable(session: AsyncSession, project: uuid.UUID) -> None:
    """Refuse turning ``quarantine`` on while a folder source of the library is read-only for the front.

    The front is asked, per source root, whether it can write there. A front that does not answer
    refuses too: the setting never turns on for a folder nobody proved writable.

    Raises:
        RequestRejectedError: 422 ``read_only`` with the plain sentence, or 503
            ``image_engine_unavailable`` when the front could not be asked.
    """
    folders = await _folders(session, project)
    roots = sorted({root_name(prefix) for _, prefix in folders})
    if not roots:
        return
    try:
        answers = await get_photo_path_client().quarantine_writable(roots)
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        raise rejection(503, 'image_engine_unavailable', words.UNREACHABLE) from exc
    # a root the front did not answer for is not proven writable: it counts as blocked
    blocked = sorted(
        {
            source.name
            for source, prefix in folders
            if root_name(prefix) not in answers or answers[root_name(prefix)] is not None
        }
    )
    if blocked:
        raise rejection(422, 'read_only', words.read_only_sentence(blocked))


# --- the move (the erasure's file step) --------------------------------------------------------


async def move_pending(project: ProjectRow, items: Mapping[str, tuple[str, str]]) -> int:
    """Move the originals of the erasure's ``quarantine:`` entries (``entry -> (source key, SHA-256
    hex)``) and record each on its tombstone; the number moved.

    A move the front refuses leaves the file where it was and is recorded as a refusal the quarantine
    page serves (never a delete). A front that cannot be reached raises, and the entries stay pending
    for the resumed job. Repeating it is safe: a file already in quarantine with the same content
    counts as moved.
    """
    client = get_photo_path_client()
    ordered = sorted(items.values())
    moved_total = 0
    for start in range(0, len(ordered), MAX_ITEMS):
        group = ordered[start : start + MAX_ITEMS]
        moves = [QuarantineMove(key, quarantine_key(key, project.slug), sha) for key, sha in group]
        answers = await client.quarantine_files(moves)
        moved: list[repo.Moved] = []
        refused: list[tuple[bytes, str]] = []
        for (key, sha), move, answer in zip(group, moves, answers, strict=True):
            if isinstance(answer, PhotoPathError):
                logger.warning(
                    'quarantine_move_refused key=%s kind=%s detail=%s',
                    key,
                    answer.kind,
                    answer.detail,
                )
                refused.append((bytes.fromhex(sha), key))
            else:
                moved.append(repo.Moved(bytes.fromhex(sha), key, move.destination))
        async with async_session_factory()() as session, project_tx(session, project.id):
            await repo.mark_quarantined(session, project.id, moved)
            await repo.mark_refused(session, project.id, refused)
        moved_total += len(moved)
    return moved_total


async def to_move(session: AsyncSession, project: uuid.UUID, watermark: dt.datetime) -> int:
    """How many files emptying the trash up to ``watermark`` would move into quarantine: 0 with the
    setting off. ``session`` is inside the project transaction."""
    if not (await read_values(session, project)).quarantine:
        return 0
    return await repo.quarantinable_trashed(session, project, watermark, PROJECT_STATE_PREFIX)


# --- the page ---------------------------------------------------------------------------------


def _after(cursor: str | None) -> tuple[dt.datetime, bytes] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=_SORT_ID)
    try:
        return dt.datetime.fromisoformat(values[0]), bytes.fromhex(values[1])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the quarantine list served'
        raise CursorError(msg) from exc


def _item(
    row: repo.QuarantinedRow,
    folders: Sequence[tuple[IngestSource, str]],
    days: int,
    now: dt.datetime,
) -> QuarantineItem:
    owner = _owner(row.source_key, folders)
    name, path = (
        (owner[0].name, owner[1])
        if owner is not None
        else (root_name(row.source_key), row.source_key.split('/', 2)[2])
    )
    ready = now - row.quarantined_at >= dt.timedelta(days=days)
    return QuarantineItem(
        item_id=row.content_sha256.hex(),
        source_name=name,
        path=path,
        size_bytes=row.size_bytes or 0,
        quarantined_at=row.quarantined_at.isoformat(),
        ready_to_delete=ready,
        state_label=words.state_label(days, ready=ready),
    )


async def list_quarantine(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> Quarantine:
    """``GET {L}/quarantine``: the quarantined files newest first, with the refusals of the latest moves.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    folders = await _folders(session, project)
    async with project_tx(session, project):
        values = await read_values(session, project)
        rows = await repo.quarantine_page(session, project, after=after, limit=limit + 1)
        counted = await repo.quarantine_count(session, project, TOTAL_CAP + 1)
        refused = await repo.refused_moves(session, project, REFUSALS_SHOWN)
    page = rows[:limit]
    now = dt.datetime.now(dt.UTC)
    return Quarantine(
        enabled=values.quarantine,
        days=values.quarantine_days,
        items=[_item(r, folders, values.quarantine_days, now) for r in page],
        refusals=[words.left_in_place(key.rsplit('/', 1)[-1]) for key in refused],
        sentence=words.PAGE_SENTENCE if values.quarantine else words.PAGE_SENTENCE_OFF,
        next_cursor=(
            encode_cursor(
                _SORT_ID, [page[-1].quarantined_at.isoformat(), page[-1].content_sha256.hex()]
            )
            if len(rows) > limit
            else None
        ),
        total=min(counted, TOTAL_CAP),
        total_capped=counted > TOTAL_CAP,
        total_unknown=False,
    )


# --- restore ----------------------------------------------------------------------------------


def _shas(item_ids: Sequence[str]) -> list[bytes]:
    try:
        return [bytes.fromhex(i) for i in item_ids if len(i) == 64]
    except ValueError:
        return []


async def _queue_keys(paths: Sequence[str]) -> list[str]:
    """The ``ingest_source_files`` key of each restored file as a scan makes it: its path and the
    ``mtime_ns:size`` of what is on disk now."""

    def stat_all() -> list[str]:
        keys = []
        for path in paths:
            stat = Path(path).stat()
            keys.append(
                file_key_for(
                    QueueEntry(path, f'{stat.st_mtime_ns}:{stat.st_size}'), backend='folder'
                )
            )
        return keys

    return await asyncio.to_thread(stat_all)


async def restore(project: uuid.UUID, item_ids: Sequence[str]) -> LibraryOpResponse:
    """``POST {L}/quarantine/restore``: put these files back and bring their photos back.

    Each file moves back to its path (the front checks the SHA-256 before and after). Then, in one
    transaction, the tombstones go (as an explicit re-add does), each file is queued in its source's
    ingest queue and the operation is recorded; after the commit each source's run starts, so the photos
    return without a walk. A file that cannot move back stays in quarantine and counts as ``refused``.
    """
    shas = _shas(item_ids)
    async with async_session_factory()() as session:
        folders = await _folders(session, project)
        async with project_tx(session, project):
            rows = await repo.quarantined_by_sha(session, project, shas)
    moves = [QuarantineMove(r.quarantine_key, r.source_key, r.content_sha256.hex()) for r in rows]
    answers = await get_photo_path_client().quarantine_files(moves) if moves else []
    back = [r for r, a in zip(rows, answers, strict=True) if not isinstance(a, PhotoPathError)]
    queued: dict[str, tuple[IngestSource, list[str]]] = {}
    for row in back:
        owner = _owner(row.source_key, folders)
        if owner is not None:
            entry = queued.setdefault(owner[0].source_id, (owner[0], []))
            entry[1].append(str(key_path(row.source_key)))
    keys = {sid: await _queue_keys(paths) for sid, (_, paths) in queued.items()}
    op_id: uuid.UUID | None = None
    async with async_session_factory()() as session, project_tx(session, project):
        if back:
            op_id = await _record(session, project, len(back))
            await repo.clear(session, project, [r.content_sha256 for r in back])
            for sid, source_keys in keys.items():
                await _enqueue(session, uuid.UUID(sid), source_keys)
    await _start_runs(project, [source for source, _ in queued.values()])
    return LibraryOpResponse(
        dry_run=False,
        n_photos=len(back),
        changes={'restored': len(back), 'refused': len(rows) - len(back)},
        op_id=None if op_id is None else str(op_id),
        job_id=None,
    )


async def _enqueue(session: AsyncSession, source: uuid.UUID, file_keys: list[str]) -> None:
    """Queue the files in the source's ingest queue (new rows only: erasure deleted the old ones)."""

    def write(sync: Session) -> tuple[int, int]:
        return sources_repo.enqueue(sync, source, file_keys)

    await session.run_sync(write)


async def _record(session: AsyncSession, project: uuid.UUID, n_files: int) -> uuid.UUID:
    params = {'n_photos': n_files}
    op_id = await open_operation(
        session, project, kind=QUARANTINE_RESTORE, created_by=LIBRARY_WRITER, params=params
    )
    await save_label_operation(
        session,
        project,
        op_id,
        status='written',
        params={**params, 'finished_at': now_iso()},
    )
    return op_id


async def _start_runs(project: uuid.UUID, sources: Sequence[IngestSource]) -> None:
    """Start each source's run (no scan: the files are queued). A run that already holds the project
    drains what was queued, as the source poll relies on."""
    async with async_session_factory()() as session:
        for source in sources:
            try:
                await start_source_run(session, project, source, scan=False)
            except BulkBusyError:
                logger.info('quarantine_restore_run_deferred source=%s', source.source_id)
