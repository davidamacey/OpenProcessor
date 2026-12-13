"""Adding photos to an album, taking them out, and deleting an album.

A selection (named photos, a filter, or both) is resolved by lane L-A3's resolver, as every bulk act of
the library. Up to :data:`INLINE_MAX` photos are written in the request; more start job
``library_album_members``, which opens the operation once (its id is the job's checkpoint) and writes the
claims in chunks of 1,000 through ``write_gallery_act``, so a killed run resumes on the same operation and
appends nothing twice. Every chunk locks the album (rank 4) before its photos, reads which of the chunk's
photos are members under that lock and writes a claim for the ones that change only: adding a member again
or removing a non-member writes nothing, so an undo never reverts what the act did not set.

An added photo goes to the end of the person's order: its position is ``base + 1 + its rank`` among the
photos of the act, where ``base`` is the album's last position when the act was asked (kept in the job's
parameters, so a resumed chunk makes the claims it made before). Two acts on one album at once may give two
photos one position; the photo key then breaks the tie, so the order stays total and nothing is lost.

Photos added to an album that is shared tell the people it is shared with, one ``photos_added`` row for each person
and chunk, written in the chunk's own transaction (``audience``): the audience is read once, before the first chunk.

Deleting an album hides it and takes every member out, one operation ``album_edit`` (undo brings both back).
"""

from __future__ import annotations

import uuid
from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.db.repos import library_albums as repo
from src.db.repos.entities import lock_entities
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.search_copy import CHUNK
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_entity import entity_hidden, member_added, member_removed
from src.schemas.curation.library_organise import LibraryOpResponse, LibrarySelection, TrashRequest
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import albums, annotations as photo_acts, query
from src.services.library.metadata import batch_edit
from src.services.library.metadata.edits import EditOutcome, paged_builder_for
from src.services.privacy.cover_redaction import covers_by_image_id
from src.services.record import human
from src.services.sharing import audience
from src.services.sharing.email.outbox import tell_photos_added


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.schemas.curation.library_browse import Album
    from src.tasks.runtime.context import JobContext

INLINE_MAX = photo_acts.INLINE_MAX_PHOTOS
JOB_KIND = 'library_album_members'
type Mode = Literal['add', 'remove']
_CHANGED: dict[str, str] = {'add': 'added', 'remove': 'removed'}


@dataclass(frozen=True)
class _Chunk:
    members: dict[int, Any]
    ids: dict[int, str]


def builder_for(
    album: int,
    mode: Mode,
    keys: Sequence[int],
    base: float,
    told: audience.Audience | None = None,
) -> human.GalleryBuilderFor:
    """The act's builder: each chunk is loaded under the album's lock and writes the claims of the
    photos that change. An add also writes, for each person of ``told``, the row that says which of the
    chunk's photos are new to the album (the chunk's transaction holds both)."""
    ordered = sorted(set(keys))

    async def load(session: AsyncSession, page: list[int]) -> _Chunk:
        await lock_entities(session, [album])
        chunk = _Chunk(
            await repo.member_positions(session, album, page), await pin_image_ids(session, page)
        )
        if mode == 'add' and told is not None:
            new = [chunk.ids[k] for k in page if k in chunk.ids and k not in chunk.members]
            await tell_photos_added(session, told.share_id, told.people, new)
        return chunk

    def claims(chunk: _Chunk, page: Sequence[int], op_id: str) -> list[ClaimDraft]:
        drafts: list[ClaimDraft] = []
        for key in page:
            if key not in chunk.ids or (key in chunk.members) == (mode == 'add'):
                continue
            if mode == 'add':
                spot = base + 1 + bisect_left(ordered, key)
                drafts.append(
                    member_added(
                        album, photo_key=key, photo_id=chunk.ids[key], position=spot, op_id=op_id
                    )
                )
            else:
                drafts.append(
                    member_removed(album, photo_key=key, photo_id=chunk.ids[key], op_id=op_id)
                )
        return drafts

    return paged_builder_for(ordered, load, claims)


async def _write(
    project: uuid.UUID,
    album: repo.AlbumRow,
    mode: Mode,
    keys: Sequence[int],
    base: float,
    params: dict[str, Any],
    op_id: uuid.UUID | None = None,
    added_by: int | None = None,
) -> human.GalleryActResult:
    told = (
        await audience.of_album(project, album.entity_key, excluding=added_by)
        if mode == 'add'
        else None
    )
    build_for = builder_for(album.entity_key, mode, keys, base, told)
    if op_id is not None:
        return await human.write_gallery_act(
            project,
            op_id,
            params=params,
            photo_keys=keys,
            entity_keys=[album.entity_key],
            build_for=build_for,
        )
    return await human.run_gallery_act(
        project,
        kind=f'album_{mode}',
        params=params,
        photo_keys=keys,
        entity_keys=[album.entity_key],
        build_for=build_for,
    )


def _params(album_id: str, mode: Mode, selection: LibrarySelection) -> dict[str, Any]:
    return {
        'album': album_id,
        'mode': mode,
        'selection': selection.model_dump(mode='json', exclude_none=True),
    }


async def _would_change(
    session: AsyncSession, project: uuid.UUID, album: int, mode: Mode, selection: LibrarySelection
) -> int:
    """How many photos of the selection the act would change, the selection walked chunk by chunk."""
    scope = await photo_acts.selection_scope(session, project, selection)
    changed = 0
    async for chunk in query.resolve_selection(session, scope, selection):
        members = await repo.member_positions(session, album, chunk.photo_keys)
        changed += len(members) if mode == 'remove' else len(chunk.photo_keys) - len(members)
    return changed


async def change_members(
    project: uuid.UUID,
    album_id: str,
    mode: Mode,
    request: TrashRequest,
    *,
    added_by: int | None = None,
) -> LibraryOpResponse:
    """Add the selection to the album, or take it out: a dry run, an inline act of at most
    :data:`INLINE_MAX` photos, or a job. A selection that changes nothing records no operation.
    ``added_by`` is the person who sends the photos when the act is run on their behalf (an upload to a shared
    album): the people the album is shared with are told of an add, but not that person.

    Raises:
        RequestRejectedError: the Favourites album (409 ``read_only``), no such album (404).
        FilterNotMovedError, ValueError: a pending or malformed filter field (400).
    """
    if albums.is_favourites(project, album_id):
        raise albums.read_only_album()
    selection = request.selection
    async with async_session_factory()() as session, project_tx(session, project):
        row = await albums.album_row(session, project, album_id)
        if request.dry_run:
            n = await _would_change(session, project, row.entity_key, mode, selection)
            return LibraryOpResponse(
                dry_run=True, n_photos=n, changes={_CHANGED[mode]: n}, op_id=None, job_id=None
            )
        scope = await photo_acts.selection_scope(session, project, selection)
        near = await query.count_selection(session, scope, selection, cap=INLINE_MAX)
        keys: list[int] = []
        if not near.capped:
            keys = [
                k async for chunk in query.resolve_selection(session, scope, selection)
                for k in chunk.photo_keys
            ]  # fmt: skip
            present = await repo.member_positions(session, row.entity_key, keys)
            keys = [k for k in keys if (k in present) == (mode == 'remove')]
        else:
            exact = (await query.count_selection(session, scope, selection)).n
            watermark = await query.selection_watermark(session, project)
        last = await repo.end_position(session, row.entity_key, 'last')
    base = 0.0 if last is None else float(last)
    params = _params(album_id, mode, selection)
    if near.capped:
        started = await _start_job(project, params, base, watermark, added_by)
        return LibraryOpResponse(
            dry_run=False, n_photos=exact, changes={}, op_id=None, job_id=started
        )
    if not keys:
        return LibraryOpResponse(dry_run=False, n_photos=0, changes={}, op_id=None, job_id=None)
    done = await _write(project, row, mode, keys, base, params, added_by=added_by)
    return LibraryOpResponse(
        dry_run=False,
        n_photos=done.written,
        changes={_CHANGED[mode]: done.written},
        op_id=str(done.op_id),
        job_id=None,
    )


async def _start_job(
    project: uuid.UUID,
    params: dict[str, Any],
    base: float,
    watermark: int | None,
    added_by: int | None,
) -> str:
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            JOB_KIND,
            project,
            params={**params, 'base': base, 'max_key': watermark, 'added_by': added_by},
            requested_by='api',
        )
    return str(started.job.id)


async def run_members_job(ctx: JobContext) -> dict[str, Any]:
    """``library_album_members``: every photo of the stored selection, in chunks of one operation."""
    async with bound_job_project(ctx) as project:
        params = ctx.params
        mode: Mode = 'add' if params['mode'] == 'add' else 'remove'
        selection = LibrarySelection.model_validate(params['selection'])
        async with async_session_factory()() as session, project_tx(session, project):
            row = await albums.album_row(session, project, params['album'])
            scope = await photo_acts.selection_scope(session, project, selection)
            keys = [
                k
                async for chunk in query.resolve_selection(
                    session, scope, selection, watermark=params['max_key']
                )
                for k in chunk.photo_keys
            ]
        done = _params(params['album'], mode, selection)

        async def write(op_id: uuid.UUID) -> EditOutcome:
            act = await _write(
                project, row, mode, keys, params['base'], done, op_id, params.get('added_by')
            )
            return EditOutcome(
                'written' if act.written else 'skipped',
                str(op_id),
                act.written,
                len(act.missing.photo_keys),
            )

        return await batch_edit.run_operation_job(
            ctx, project, f'album_{mode}', done, write, len(keys)
        )


async def delete_album(project: uuid.UUID, album_id: str) -> Album:
    """Hide the album and take every member out of it, one operation ``album_edit`` (undo brings the
    album and its members back). Answers the album as it was.

    Raises:
        RequestRejectedError: the Favourites album (409 ``read_only``), no such album (404).
    """
    if albums.is_favourites(project, album_id):
        raise albums.read_only_album()
    async with async_session_factory()() as session, project_tx(session, project):
        row = await albums.album_row(session, project, album_id)
        was = albums.wire_of(row, await covers_by_image_id(session, project, [row.cover]))
        members: list[int] = []
        while page := await repo.member_keys_after(
            session, row.entity_key, members[-1] if members else 0, CHUNK
        ):
            members.extend(page)

    async def load(session: AsyncSession, page: list[int]) -> dict[int, str]:
        await lock_entities(session, [row.entity_key])
        return await pin_image_ids(session, page)

    def claims(ids: dict[int, str], page: Sequence[int], op_id: str) -> list[ClaimDraft]:
        return [
            entity_hidden(row.entity_key, hidden=True, op_id=op_id),
            *(
                member_removed(row.entity_key, photo_key=k, photo_id=ids[k], op_id=op_id)
                for k in page
                if k in ids
            ),
        ]

    await human.run_gallery_act(
        project,
        kind='album_edit',
        params={'album': album_id, 'delete': True},
        photo_keys=members,
        entity_keys=[row.entity_key],
        build_for=paged_builder_for(members, load, claims),
    )
    return was
