"""Comments, likes and the activity list of a shared album (chapter 15 INTERFACE sections 4 and 11, lane L-AC).

A person of an album share may comment on the album or on one of its photos, like a photo, and read the list of
what happened; the author deletes their own line and the library's owner any. Text is stored and served as plain
text: the backend produces no markup, and what it refuses is what can make a line read as something else (control
characters, direction overrides). A photo that stops being shared (hidden, archived, trashed, kept out, taken out
of the album, erased) takes its lines out of every answer at the next read: the list tests each line's photo by
set under ``where_shared`` (:mod:`src.db.repos.share_activity`).

Writes run in a transaction that may write; every read runs in the share's read-only one
(:func:`src.services.sharing.views.share_read`). The email to the album's owner is one outbox row written in the
comment's own transaction, so a rolled-back comment sends nothing.
"""

from __future__ import annotations

import unicodedata
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.db.repos import album_shares, share_activity as repo
from src.db.repos.photo_reads import pin_pictures
from src.db.repos.project_members import owner_key_of
from src.db.session import async_session_factory, project_tx
from src.domain.share_words import (
    BIDI_CONTROLS,
    COMMENT_REFUSAL_WORDS,
    COMMENTS_OFF_WORDS,
    LINE_BREAKS,
    PERSON_LEFT_NAME,
    activity_sentence,
)
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.sharing import MAX_COMMENT
from src.schemas.curation.sharing_reads import AddedBy, ShareActivity, ShareActivityItem
from src.services.curation.image_facts import shared_picture_url
from src.services.curation.list_cursor import cursor_for_row, decode_cursor_state
from src.services.library import albums as library_albums
from src.services.rejections import rejection
from src.services.sharing import credentials, views
from src.services.sharing.email.outbox import enqueue
from src.services.sharing.guard import AlbumSource, ShareScope
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.share_activity import ActivityRow, AddedRow, Written


# --- the text of a comment ------------------------------------------------------------------------------


def _refused(reason: str, status: int = 422) -> Exception:
    words = COMMENT_REFUSAL_WORDS[reason].format(limit=MAX_COMMENT)
    return rejection(status, 'share_comment_refused', words)


def clean_comment(raw: str) -> str:
    """The text a comment is stored as: ``raw`` in Unicode NFC, 1 to 2,000 characters of it.

    Raises:
        RequestRejectedError: 422 ``share_comment_refused`` for a length outside 1 to 2,000, a control character
            other than a line break (a tab and NUL included), a lone surrogate, or a direction override.
    """
    text = unicodedata.normalize('NFC', raw)
    if not 1 <= len(text) <= MAX_COMMENT:
        raise _refused('length')
    for char in text:
        if char in BIDI_CONTROLS:
            raise _refused('direction')
        if char not in LINE_BREAKS and unicodedata.category(char) in ('Cc', 'Cs'):
            raise _refused('control')
    return text


# --- a transaction that may write -------------------------------------------------------------------------


@asynccontextmanager
async def _write(scope: ShareScope) -> AsyncIterator[AsyncSession]:
    """A transaction of the share's library that commits on a clean exit (the share's actor is already bound by
    the guard; row security keeps it to this library)."""
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        yield session


def _album(scope: ShareScope) -> AlbumSource:
    if not isinstance(scope.source, AlbumSource):
        raise not_found('not_an_album_share')
    return scope.source


# --- the line as it is served ---------------------------------------------------------------------------


def _author(key: int | None, owner: int | None, names: dict[int, str]) -> AddedBy:
    if key is None or key not in names:
        return AddedBy(name=PERSON_LEFT_NAME, kind='left')
    return AddedBy(name=names[key], kind='owner' if key == owner else 'person')


def _iso(moment: Any) -> str:
    return str(moment.isoformat())


def _tile(base: str, image_id: uuid.UUID | None, key: str | None) -> tuple[str | None, str | None]:
    if image_id is None or key is None:
        return None, None
    wire = to_wire(image_id)
    return wire, shared_picture_url(base, wire, 'thumbnail', key)


def _item(
    kind: str,
    written: Written | ActivityRow,
    *,
    author: AddedBy,
    body: str | None,
    image_id: uuid.UUID | None,
    cache_key: str | None,
    base: str,
    can_delete: bool,
) -> ShareActivityItem:
    wire, tile = _tile(base, image_id, cache_key)
    created = written.created_at
    return ShareActivityItem(
        activity_id=to_wire(written.activity_id),
        kind=kind,
        author=author,
        body=body,
        image_id=wire,
        thumbnail_url=tile,
        n_photos=None,
        sentence=activity_sentence(kind, author.name),
        created_at=_iso(created),
        can_delete=can_delete,
    )


async def _me(person: int) -> AddedBy:
    return AddedBy(
        name=(await credentials.display_names([person])).get(person, PERSON_LEFT_NAME),
        kind='person',
    )


# --- writes ---------------------------------------------------------------------------------------------


async def post_comment(
    scope: ShareScope,
    *,
    person: int,
    person_id: uuid.UUID,
    share_id: str,
    body: str,
    image_id: str | None,
    base: str,
) -> ShareActivityItem:
    """Comment on the album, or on one of its photos (which must be in the album and shared now: the one 404).
    The album's owner gets one ``comment_added`` email row, never the author of the comment.

    Raises:
        RequestRejectedError: 403 ``share_comment_refused`` while the owner has comments off; 422 for the text;
            the one 404 for a photo that is not shared now.
    """
    source = _album(scope)
    if not scope.comments_enabled:
        raise rejection(403, 'share_comment_refused', COMMENTS_OFF_WORDS)
    text = clean_comment(body)
    async with _write(scope) as session:
        photo = None if image_id is None else await views.shared_photo_key(session, scope, image_id)
        key = None if photo is None else (await pin_pictures(session, [photo]))[photo].cache_key
        written = await repo.insert_comment(
            session, scope.project_id, source.share_key, photo, person, text
        )
        owner = await owner_key_of(session, scope.project_id)
        if owner is not None and owner != person:
            await enqueue(
                session,
                owner,
                'comment_added',
                {'share_id': str(uuid.UUID(share_id)), 'author': str(person_id)},
                f'comment_added:{written.activity_id}',
            )
    me = await _me(person)
    shown = me.model_copy(update={'kind': 'owner'}) if owner == person else me
    image = None if image_id is None else to_uuid(image_id)
    return _item(
        'comment',
        written,
        author=shown,
        body=text,
        image_id=image,
        cache_key=key,
        base=base,
        can_delete=True,
    )


async def post_like(
    scope: ShareScope, *, person: int, image_id: str, base: str
) -> tuple[ShareActivityItem, bool]:
    """Like a photo of the album that is shared now. A second like by the same person answers the first, and the
    answer says it was not new.

    Raises:
        RequestRejectedError: the one 404 for a photo that is not shared now.
    """
    source = _album(scope)
    async with _write(scope) as session:
        photo = await views.shared_photo_key(session, scope, image_id)
        key = (await pin_pictures(session, [photo]))[photo].cache_key
        written, created = await repo.insert_like(
            session, scope.project_id, source.share_key, photo, person
        )
        owner = await owner_key_of(session, scope.project_id)
    me = await _me(person)
    shown = me.model_copy(update={'kind': 'owner'}) if owner == person else me
    item = _item(
        'like',
        written,
        author=shown,
        body=None,
        image_id=to_uuid(image_id),
        cache_key=key,
        base=base,
        can_delete=True,
    )
    return item, created


async def _delete_line(
    session: AsyncSession, project: uuid.UUID, share_key: int, *, person: int, activity_id: str
) -> None:
    """The one rule of deleting a line: the author's own, or any when ``person`` owns the library. Anyone else,
    an unknown line and a malformed id get the one 404."""
    try:
        wanted = to_uuid(activity_id)
    except WireIdError:
        raise not_found('malformed_activity_id') from None
    owner = await owner_key_of(session, project)
    if not await repo.delete_activity(session, share_key, wanted, person, owner=owner == person):
        raise not_found('activity_not_deletable')


async def delete_activity(scope: ShareScope, *, person: int, activity_id: str) -> None:
    """Delete a comment or a like of the share a recipient is bound to (the recipient's route).

    Raises:
        RequestRejectedError: the one 404.
    """
    source = _album(scope)
    async with _write(scope) as session:
        await _delete_line(
            session, scope.project_id, source.share_key, person=person, activity_id=activity_id
        )


async def delete_as_owner(
    project: uuid.UUID, album_id: str, *, person: int | None, activity_id: str
) -> None:
    """``DELETE {L}/albums/{album_id}/share/activity/{activity_id}``: the library's owner takes any line out of
    their album's share (moderation). The owner holds no grant, so this runs outside the recipient's guard; the
    rule is :func:`_delete_line`'s, so a person who is not the owner gets the one 404.

    Raises:
        RequestRejectedError: 404 for an unknown album, an album that is not shared, an unknown or malformed
            line, a person who is not the owner, or a caller that is no person.
    """
    if person is None:
        raise not_found('not_a_person')
    async with async_session_factory()() as session, project_tx(session, project):
        album = await library_albums.album_row(session, project, album_id)
        share = await album_shares.share_of_album(session, project, album.entity_key)
        if share is None:
            raise not_found('album_not_shared')
        await _delete_line(
            session, project, share.share_key, person=person, activity_id=activity_id
        )


# --- the list ---------------------------------------------------------------------------------------------


def _merged(
    comments: Sequence[ActivityRow], added: Sequence[AddedRow], limit: int
) -> tuple[list[ActivityRow | AddedRow], str | None]:
    """The two streams in the one order, ``limit`` of them, and the cursor of the next page."""
    both: list[ActivityRow | AddedRow] = sorted(
        [*comments, *added],
        key=lambda r: (r.keys['k0'], r.keys['k1'], r.keys['k2']),
        reverse=True,
    )
    kept = both[:limit]
    more = len(both) > limit
    return kept, (cursor_for_row(repo.ACTIVITY_SORT, kept[-1].keys) if more and kept else None)


def _added_item(
    row: AddedRow, owner: int | None, names: dict[int, str], base: str
) -> ShareActivityItem:
    if row.author is None and row.guest_name:
        who = AddedBy(name=row.guest_name, kind='guest')
    else:
        who = _author(row.author, owner, names)
    wire, tile = _tile(base, row.image_id, row.cache_key)
    return ShareActivityItem(
        activity_id=None,
        kind='photos_added',
        author=who,
        body=None,
        image_id=wire,
        thumbnail_url=tile,
        n_photos=row.n_photos,
        sentence=activity_sentence('photos_added', who.name, row.n_photos),
        created_at=_iso(row.at),
        can_delete=False,
    )


async def activity_page(
    scope: ShareScope, *, person: int, after: str | None, limit: int, base: str
) -> ShareActivity:
    """One page of the list, newest first: comments, likes and "Sam added 12 photos" (by author and day), the
    lines of photos not shared now left out. A line is the person's to delete when they wrote it or own the
    library.

    Raises:
        CursorError: ``after`` is not a cursor this list served.
    """
    source = _album(scope)
    state = None if after is None else decode_cursor_state(after, repo.ACTIVITY_SORT).after
    rule, values = scope.rule.where_shared, scope.rule.params
    async with views.share_read(scope) as session:
        args = (scope.project_id, source.share_key, source.album_entity_key, rule, values, state)
        comments = await repo.activity_page(session, *args, limit + 1)
        added = await repo.added_page(session, *args, limit + 1)
        owner = await owner_key_of(session, scope.project_id)
    kept, next_after = _merged(comments, added, limit)
    wanted = {r.author for r in kept if r.author is not None}
    if owner is not None:
        wanted.add(owner)
    names = await credentials.display_names(sorted(wanted))
    items = [
        _added_item(r, owner, names, base)
        if isinstance(r, repo.AddedRow)
        else _item(
            r.kind,
            r,
            author=_author(r.author, owner, names),
            body=r.body,
            image_id=r.image_id,
            cache_key=r.cache_key,
            base=base,
            can_delete=person in (r.author, owner),
        )
        for r in kept
    ]
    return ShareActivity(
        items=items,
        next_cursor=next_after,
        comments_enabled=scope.comments_enabled,
        comments_off_sentence=None if scope.comments_enabled else COMMENTS_OFF_WORDS,
        comment_max_length=MAX_COMMENT,
    )
