"""The trash of GPX tracks: moving them in and out, and the list of what is in it.

One trash, one retention (:mod:`src.services.library.trash`); this module is its track side. A video is a
photo (chapter 14) and goes through the photo trash with its claims. A move is a direct write of
``trashed_at`` under the row lock (a track has no claim log) and records an operation of kind
``media_trash`` or ``media_restore``, so the operations list shows it and its undo is the opposite move
through the same function. An embedded track follows its video: trashing one alone is refused
(:class:`EmbeddedTrackError`).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING

from src.config.retention import TRASH_RETENTION_DAYS
from src.db.repos import library_media_trash as repo
from src.db.repos.records import save_label_operation
from src.db.session import project_tx
from src.domain.list_totals import TOTAL_CAP
from src.schemas.curation.library_trash import MediaTrashResponse, TrashPage, TrashTrackTile
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library.trash import days_left, list_trash as list_photo_trash
from src.services.record.human import LIBRARY_WRITER, open_operation
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PHOTO = 'photo'
TRACK = 'track'
_SORT = 'library_trash_tracks'


class EmbeddedTrackError(Exception):
    """A track read from a video goes to the trash with its video (422)."""


def wire_ids(raw: Sequence[str]) -> list[uuid.UUID]:
    """The ids that are well-formed; an id of nothing is skipped, as an unknown one is."""
    found: list[uuid.UUID] = []
    for text in raw:
        try:
            found.append(uuid.UUID(text))
        except ValueError:
            continue
    return found


async def move_tracks(
    session: AsyncSession,
    project: uuid.UUID,
    raw_ids: Sequence[str],
    *,
    trash: bool,
    dry_run: bool,
) -> MediaTrashResponse:
    """Trash or restore the GPX tracks with these wire ids, as one operation.

    Raises:
        EmbeddedTrackError: one id is an embedded track (422).
    """
    ids = wire_ids(raw_ids)
    async with project_tx(session, project):
        if await repo.embedded_track_ids(session, project, ids):
            raise EmbeddedTrackError
        if dry_run:
            n = await repo.count_changing(session, project, ids, trash=trash)
            return MediaTrashResponse(n_changed=n, dry_run=True, op_id=None)
        op_kind = 'media_trash' if trash else 'media_restore'
        params = {'media': TRACK, 'ids': [str(i) for i in ids], 'count': 0}
        op_id = await open_operation(
            session, project, kind=op_kind, created_by=LIBRARY_WRITER, params=params
        )
        changed = await repo.set_trashed(session, project, ids, trash=trash)
        await save_label_operation(
            session,
            project,
            op_id,
            status='written',
            params={**params, 'count': len(changed), 'finished_at': now_iso()},
        )
    return MediaTrashResponse(n_changed=len(changed), dry_run=False, op_id=str(op_id))


async def undo_media_operation(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, kind: str, params: dict
) -> int:
    """Undo a ``media_trash`` (restore) or ``media_restore`` (trash again) operation by the same move
    its routes make, and mark it undone; the rows changed. An operation recorded for videos before they
    became photos names rows that migration ``0037`` deleted: it changes nothing."""
    ids = wire_ids(params.get('ids', []) if params.get('media') == TRACK else [])
    async with project_tx(session, project):
        changed = await repo.set_trashed(session, project, ids, trash=kind == 'media_restore')
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params=params,
            undone_at=dt.datetime.now(dt.UTC),
        )
    return len(changed)


def _after(cursor: str | None, sort_id: str) -> tuple[dt.datetime, int] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=sort_id)
    try:
        return dt.datetime.fromisoformat(values[0]), int(values[1])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the trash served'
        raise CursorError(msg) from exc


async def list_tracks(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> tuple[list[TrashTrackTile], str | None, int]:
    """One page of the trashed tracks with the days each has left, the next cursor and the total.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor, _SORT)
    async with project_tx(session, project):
        rows = await repo.trash_page(session, project, after=after, limit=limit + 1)
        total = await repo.trash_total(session, project)
    page = rows[:limit]
    last = page[-1] if len(rows) > limit else None
    nxt = None if last is None else encode_cursor(_SORT, [last.trashed_at.isoformat(), last.key])
    now = dt.datetime.now(dt.UTC)
    tiles = [
        TrashTrackTile(
            track_id=str(r.wire_id),
            file_name=r.file_name,
            start_utc=None if r.when_utc is None else r.when_utc.isoformat(),
            n_points=r.n_points or 0,
            trashed_at=r.trashed_at.isoformat(),
            days_left=days_left(r.trashed_at, now),
        )
        for r in page
    ]
    return tiles, nxt, total


async def with_track_count(session: AsyncSession, project: uuid.UUID, page: TrashPage) -> TrashPage:
    """The page with the number of trashed GPS tracks, for the screen's tabs."""
    async with project_tx(session, project):
        n_tracks = await repo.trash_total(session, project)
    return page.model_copy(update={'n_tracks': n_tracks})


async def list_trash_by_kind(
    session: AsyncSession, project: uuid.UUID, kind: str, *, cursor: str | None, limit: int
) -> TrashPage:
    """``GET {L}/trash?kind=``: the photo page (videos are in it, each with its ``media_kind``) or a page
    of GPX tracks, each with the number of trashed tracks for the screen's tabs.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    if kind == PHOTO:
        page = await list_photo_trash(session, project, cursor=cursor, limit=limit)
    else:
        tiles, nxt, total = await list_tracks(session, project, cursor=cursor, limit=limit)
        page = TrashPage(
            photos=[],
            tracks=tiles,
            retention_days=TRASH_RETENTION_DAYS,
            next_cursor=nxt,
            total=min(total, TOTAL_CAP),
            total_capped=total > TOTAL_CAP,
            total_unknown=False,
        )
    return await with_track_count(session, project, page)
