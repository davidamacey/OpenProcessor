"""The email outbox and the preferences (chapter 15 INTERFACE section 4; statements S18 and S20).

Every function takes a session and never commits.

* The writer's statement (:func:`insert_outbox`) runs in the transaction of the event that causes the mail, in any
  bound scope: row security lets any scope insert a row for another person and lets only that person, or the
  system, read it back. So the insert reads nothing (no ``RETURNING``, no ``ON CONFLICT``) and a person's
  preferences are out of its sight: the tick applies them.
* The tick's statements run in a deployment transaction as the system: S18 reads the due rows (one join to the
  person), :func:`due_group` the rest of a digest, and the marks end a row. A row's ``sent_at`` is set when the
  row is *finished*; ``last_error_code`` is null for a mail the server accepted and a code for a row that ended
  without one. An ``account_link`` row is emptied in the statement that finishes it.
* S20 reads a preference by the SHA-256 of the unsubscribe token (``uq_notification_prefs_unsubscribe``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from src.db.models.accounts import User
from src.db.models.sharing import NotificationOutbox, NotificationPref
from src.db.params import chunked


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

DEDUPE_CONSTRAINT = 'uq_notification_outbox_dedupe'


class DueRow(NamedTuple):
    """A pending outbox row with the person it is for (S18)."""

    outbox_key: int
    user_key: int
    kind: str
    payload: dict[str, Any]
    dedupe_key: str
    created_at: dt.datetime
    attempts: int
    user_id: uuid.UUID
    email: str | None
    display_name: str
    state: str


_DUE_COLUMNS = (
    NotificationOutbox.outbox_key,
    NotificationOutbox.user_key,
    NotificationOutbox.kind,
    NotificationOutbox.payload,
    NotificationOutbox.dedupe_key,
    NotificationOutbox.created_at,
    NotificationOutbox.attempts,
    User.id,
    User.email,
    User.display_name,
    User.state,
)


async def insert_outbox(
    session: AsyncSession,
    *,
    user_key: int,
    kind: str,
    payload: dict[str, Any],
    dedupe_key: str,
    send_after: dt.datetime | None,
) -> None:
    """Write one row for ``user_key`` in the caller's transaction. A second row with the same ``dedupe_key`` is
    dropped (at-least-once writers may repeat an event). ``send_after`` ``None`` is now."""
    values: dict[str, Any] = {
        'user_key': user_key,
        'kind': kind,
        'payload': payload,
        'dedupe_key': dedupe_key,
    }
    if send_after is not None:
        values['send_after'] = send_after
    # A plain insert in a savepoint: ``ON CONFLICT`` makes PostgreSQL read the other rows under the writer's
    # scope, which row security refuses (nobody reads a row for another person), and ``RETURNING`` likewise.
    # The unique key refuses a repeated event; the savepoint keeps the caller's transaction alive.
    try:
        async with session.begin_nested():
            await session.execute(pg_insert(NotificationOutbox).values(**values).inline())
    except IntegrityError as exc:
        if DEDUPE_CONSTRAINT not in str(exc.orig):
            raise


class OutboxRow(NamedTuple):
    """One row to write for one person, due at ``send_after``."""

    user_key: int
    kind: str
    payload: dict[str, Any]
    dedupe_key: str
    send_after: dt.datetime


async def insert_outbox_many(session: AsyncSession, rows: Sequence[OutboxRow]) -> None:
    """Write ``rows`` in the caller's transaction, one ``INSERT`` for each parameter-limit's worth of them (no
    statement per row). A repeated event (a ``dedupe_key`` already held) refuses its whole statement, so that
    statement's rows are written one by one, each by :func:`insert_outbox`, which drops only the repeated ones."""
    for batch in chunked(rows, len(OutboxRow._fields)):
        values = [row._asdict() for row in batch]
        try:
            async with session.begin_nested():
                await session.execute(pg_insert(NotificationOutbox).values(values).inline())
        except IntegrityError as exc:
            if DEDUPE_CONSTRAINT not in str(exc.orig):
                raise
            for row in batch:
                await insert_outbox(session, **row._asdict())


def due_rows_stmt(now: dt.datetime, limit: int) -> Select[Any]:
    """S18: the pending rows whose time has come, oldest first, with their person (the partial index
    ``ix_notification_outbox_due``, then the person by primary key)."""
    return (
        select(*_DUE_COLUMNS)
        .join(User, User.user_key == NotificationOutbox.user_key)
        .where(NotificationOutbox.sent_at.is_(None), NotificationOutbox.send_after <= now)
        .order_by(NotificationOutbox.send_after, NotificationOutbox.outbox_key)
        .limit(limit)
    )


async def due_rows(session: AsyncSession, now: dt.datetime, limit: int) -> list[DueRow]:
    """S18: see :func:`due_rows_stmt`."""
    found = await session.execute(due_rows_stmt(now, limit))
    return [DueRow(*row) for row in found.all()]


async def due_group(
    session: AsyncSession,
    now: dt.datetime,
    *,
    user_key: int,
    kind: str,
    key_prefix: str,
) -> list[DueRow]:
    """The other due rows of one digest: the person's pending rows of ``kind`` whose ``dedupe_key`` starts with
    ``key_prefix`` (the album's), read through the same partial index."""
    found = await session.execute(
        select(*_DUE_COLUMNS)
        .join(User, User.user_key == NotificationOutbox.user_key)
        .where(
            NotificationOutbox.sent_at.is_(None),
            NotificationOutbox.send_after <= now,
            NotificationOutbox.user_key == user_key,
            NotificationOutbox.kind == kind,
            func.starts_with(NotificationOutbox.dedupe_key, key_prefix),
        )
        .order_by(NotificationOutbox.outbox_key)
    )
    return [DueRow(*row) for row in found.all()]


async def finish(
    session: AsyncSession,
    outbox_keys: Sequence[int],
    now: dt.datetime,
    *,
    code: str | None,
) -> None:
    """End rows: ``sent_at`` is now, ``last_error_code`` is ``code`` (``None``: the server accepted the mail).
    A row that held a setup link no longer does."""
    await session.execute(
        update(NotificationOutbox)
        .where(NotificationOutbox.outbox_key.in_(outbox_keys), NotificationOutbox.sent_at.is_(None))
        .values(
            sent_at=now,
            last_error_code=code,
            payload=func.jsonb_build_object(),
        )
    )


async def fail(
    session: AsyncSession,
    outbox_key: int,
    *,
    code: str,
    retry_at: dt.datetime | None,
    now: dt.datetime,
) -> None:
    """A send failed: ``attempts + 1`` and ``send_after`` moved to ``retry_at``; ``None`` ends the row (the
    code stays, no message text is kept)."""
    values: dict[str, Any] = {
        'attempts': NotificationOutbox.attempts + 1,
        'last_error_code': code,
    }
    if retry_at is None:
        values.update(sent_at=now, payload=func.jsonb_build_object())
    else:
        values['send_after'] = retry_at
    await session.execute(
        update(NotificationOutbox)
        .where(NotificationOutbox.outbox_key == outbox_key, NotificationOutbox.sent_at.is_(None))
        .values(**values)
    )


async def preferences_off(
    session: AsyncSession, user_keys: Collection[int]
) -> set[tuple[int, str]]:
    """The (person, kind) pairs among ``user_keys`` that are switched off (the primary key's leading column)."""
    if not user_keys:
        return set()
    found = await session.execute(
        select(NotificationPref.user_key, NotificationPref.kind).where(
            NotificationPref.user_key.in_(user_keys), NotificationPref.email.is_(False)
        )
    )
    return {(row[0], row[1]) for row in found.all()}


async def preferences_of(session: AsyncSession, user_key: int) -> dict[str, bool]:
    """A person's rows: kind to whether it is on. A kind with no row is on."""
    found = await session.execute(
        select(NotificationPref.kind, NotificationPref.email).where(
            NotificationPref.user_key == user_key
        )
    )
    return {row[0]: row[1] for row in found.all()}


async def remember_token(
    session: AsyncSession, user_key: int, kind: str, token_hash: bytes
) -> None:
    """Make sure the person's row for ``kind`` holds the hash of the token an email now carries: a new row is
    on, an existing row keeps its choice and takes the hash (the same one, unless the signing key changed)."""
    # upsert kept as written: already guarded by a WHERE on the hash; one row per call
    stmt = pg_insert(NotificationPref).values(
        user_key=user_key, kind=kind, unsubscribe_hash=token_hash
    )
    await session.execute(
        stmt.on_conflict_do_update(
            index_elements=['user_key', 'kind'],
            set_={'unsubscribe_hash': stmt.excluded.unsubscribe_hash},
            where=NotificationPref.unsubscribe_hash != stmt.excluded.unsubscribe_hash,
        )
    )


async def set_preference(
    session: AsyncSession, user_key: int, kind: str, email: bool, token_hash: bytes
) -> None:
    """A person's own choice: the row is made (with the hash of the token later emails carry) or changed."""
    # upsert kept as written: one row per call, written with the person's own choice
    stmt = pg_insert(NotificationPref).values(
        user_key=user_key, kind=kind, email=email, unsubscribe_hash=token_hash
    )
    await session.execute(
        stmt.on_conflict_do_update(
            index_elements=['user_key', 'kind'],
            set_={'email': email, 'unsubscribe_hash': stmt.excluded.unsubscribe_hash},
        )
    )


def kind_by_hash_stmt(token_hash: bytes) -> Select[Any]:
    """S20: the kind a token's hash belongs to (``uq_notification_prefs_unsubscribe``)."""
    return select(NotificationPref.kind).where(NotificationPref.unsubscribe_hash == token_hash)


async def kind_by_hash(session: AsyncSession, token_hash: bytes) -> str | None:
    """S20: see :func:`kind_by_hash_stmt`."""
    found = await session.execute(kind_by_hash_stmt(token_hash))
    kind: str | None = found.scalar_one_or_none()
    return kind


async def switch_off_by_hash(session: AsyncSession, token_hash: bytes) -> str | None:
    """S20: turn off the kind a token's hash belongs to; the kind, or ``None`` for an unknown token."""
    found = await session.execute(
        update(NotificationPref)
        .where(NotificationPref.unsubscribe_hash == token_hash)
        .values(email=False)
        .returning(NotificationPref.kind)
    )
    return found.scalar_one_or_none()


class ShareFact(NamedTuple):
    """An album share as an email names it: its library and album (to count under) and the album's title."""

    share_id: uuid.UUID
    project_id: uuid.UUID
    album_entity_key: int
    title: str | None


async def share_facts(
    session: AsyncSession, share_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, ShareFact]:
    """The shares an email names, by wire id in one read (``uq_album_shares_share_id``, then the album's
    ``entity_state`` by its primary key)."""
    if not share_ids:
        return {}
    found = await session.execute(
        text(
            'SELECT a.share_id, a.project_id, a.album_entity_key, es.name '
            'FROM album_shares a LEFT JOIN entity_state es ON es.entity_key = a.album_entity_key '
            'WHERE a.share_id = ANY(:ids)'
        ),
        {'ids': list(share_ids)},
    )
    return {row[0]: ShareFact(*row) for row in found.all()}


async def display_names(
    session: AsyncSession, user_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, str]:
    """People's current display names by wire id in one read (their unique ``id``)."""
    if not user_ids:
        return {}
    found = await session.execute(
        select(User.id, User.display_name).where(User.id.in_(list(user_ids)))
    )
    return {row[0]: row[1] for row in found.all()}


async def count_shared(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    album_entity_key: int,
    image_ids: Sequence[uuid.UUID],
    where_shared: Sequence[str],
    params: Mapping[str, Any],
) -> int:
    """How many of ``image_ids`` (photos and videos) are in the album now and pass the share rule: one set statement (the photos by
    ``uq_photos_image_id``, their membership and state by primary key). ``where_shared`` are the conjuncts of
    :attr:`~src.services.library.memories.eligibility.SharedEligibility.where_media` over ``photo_state s``; the session is
    inside the library's ``project_tx``."""
    conjuncts = ''.join(f' AND {clause}' for clause in where_shared)
    found = await session.execute(
        text(
            'SELECT count(*) FROM photos p '  # nosec B608  the conjuncts are the library's own rule fragments; values are bound
            "JOIN membership_state m ON m.entity_key = :album AND m.subject_kind = 'photo' "
            'AND m.subject_key = p.photo_key '
            'JOIN photo_state s ON s.photo_key = p.photo_key '
            f'WHERE p.project_id = :project AND p.image_id = ANY(:ids){conjuncts}'
        ),
        {**params, 'album': album_entity_key, 'project': project_id, 'ids': list(image_ids)},
    )
    return int(found.scalar_one())
