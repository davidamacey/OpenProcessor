"""Calendar accounts and their sources: the statements of sign-in, the list and the disconnect.

Every function takes a session inside ``project_tx`` and never commits. An account is addressed from
outside by its ``account_id`` (a uuid) and inside by ``account_key``. The accounts of a project are a
handful, read by the project prefix of ``uq_calendar_accounts_account_id (project_id, account_id)``;
the sources of an account by ``uq_calendar_sources_account_external (account_key, external_id)``. The
secret column is written here and read only by :func:`secret_of`, so a list never loads it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    DateTime,
    Text,
    Uuid,
    all_,
    and_,
    any_,
    cast,
    delete,
    func,
    literal,
    or_,
    select,
    text,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert as pg_insert

from src.db.models.library_advanced import (
    CalendarAccount,
    CalendarEvent,
    CalendarMatch,
    CalendarSource,
)
from src.db.models.photos import PhotoCapture
from src.db.repos import calendar_albums
from src.db.repos.upserts import upsert_distinct
from src.db.rowcount import rows_affected
from src.domain.calendar_albums import album_window, frozen_rule
from src.domain.calendar_words import PRIVATE_VISIBILITIES


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy import ColumnElement, Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.calendar_remote import RemoteCalendar


@dataclass(frozen=True)
class AccountRow:
    """An account without its secret."""

    account_key: int
    account_id: uuid.UUID
    provider: str
    display_name: str
    status: str
    last_sync_at: dt.datetime | None
    last_error: str | None
    sources_enabled: int
    provider_subject: str | None = None
    n_events: int = 0
    n_matches: int = 0


_ENABLED = (
    select(func.count())
    .where(
        CalendarSource.account_key == CalendarAccount.account_key,
        CalendarSource.enabled,
    )
    .correlate(CalendarAccount)
    .scalar_subquery()
)
_N_EVENTS = (
    select(func.count())
    .select_from(CalendarEvent)
    .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
    .where(CalendarSource.account_key == CalendarAccount.account_key)
    .correlate(CalendarAccount)
    .scalar_subquery()
)
_N_MATCHES = (
    select(func.count())
    .select_from(CalendarMatch)
    .join(CalendarEvent, CalendarEvent.calendar_event_key == CalendarMatch.calendar_event_key)
    .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
    .where(CalendarSource.account_key == CalendarAccount.account_key)
    .correlate(CalendarAccount)
    .scalar_subquery()
)
"""What a disconnect that deletes would take, counted with the account row in the one statement: the
entries by ``uq_calendar_events_source_external`` (it leads with ``source_key``), the matches by
``uq_calendar_matches_pair`` (it leads with the entry), under the account's few sources."""
_ROW = (
    CalendarAccount.account_key,
    CalendarAccount.account_id,
    CalendarAccount.provider,
    CalendarAccount.display_name,
    CalendarAccount.status,
    CalendarAccount.last_sync_at,
    CalendarAccount.last_error,
    _ENABLED.label('sources_enabled'),
    CalendarAccount.provider_subject,
    _N_EVENTS.label('n_events'),
    _N_MATCHES.label('n_matches'),
)


def _row(values: Sequence[Any]) -> AccountRow:
    return AccountRow(*values)


async def list_accounts(session: AsyncSession, project: uuid.UUID) -> list[AccountRow]:
    """Every account of the project, oldest first (a handful: no paging)."""
    rows = await session.execute(
        select(*_ROW)
        .where(CalendarAccount.project_id == project)
        .order_by(CalendarAccount.account_key)
    )
    return [_row(r) for r in rows]


async def get_account(
    session: AsyncSession, project: uuid.UUID, account_id: uuid.UUID
) -> AccountRow | None:
    found = (
        await session.execute(
            select(*_ROW).where(
                CalendarAccount.project_id == project, CalendarAccount.account_id == account_id
            )
        )
    ).first()
    return None if found is None else _row(found)


async def secret_of(
    session: AsyncSession, project: uuid.UUID, account_key: int
) -> tuple[bytes | None, str | None]:
    """``(ciphertext, key_id)`` of an account: the one read of the sealed secret."""
    found = (
        await session.execute(
            select(CalendarAccount.secret_ciphertext, CalendarAccount.secret_key_id).where(
                CalendarAccount.project_id == project, CalendarAccount.account_key == account_key
            )
        )
    ).first()
    return (None, None) if found is None else (found[0], found[1])


def clear_descriptions_statement(project: uuid.UUID) -> Any:
    """The one statement :func:`clear_descriptions` sends: the project's described entries by the partial index
    ``ix_calendar_events_described`` (the plan test reads its plan)."""
    return (
        update(CalendarEvent)
        .where(CalendarEvent.project_id == project, CalendarEvent.description.is_not(None))
        .values(description=None)
    )


async def clear_descriptions(session: AsyncSession, project: uuid.UUID) -> None:
    """Forget every stored description of the project's entries: the setting that keeps them was turned
    off, and Google's next incremental sync would not resend an entry that did not change."""
    await session.execute(clear_descriptions_statement(project))


async def subject_is_held(
    session: AsyncSession,
    subject: str,
    account_key: int | None,
    *,
    in_projects: Collection[uuid.UUID] | None,
) -> bool:
    """Whether an account other than ``account_key``, in one of ``in_projects`` (the projects of one
    person: another person's accounts are not their concern; ``None``: any project), holds a live grant of the Google
    person ``subject``: it has a sealed secret and was not disconnected. Reads only the ``sub`` and the
    status, through ``uq_calendar_accounts_google_identity`` (``provider_subject`` leads it). The caller
    runs it in a deployment-wide transaction."""
    held = (
        select(CalendarAccount.account_key)
        .where(
            CalendarAccount.provider == 'google',
            CalendarAccount.provider_subject == subject,
            CalendarAccount.secret_ciphertext.is_not(None),
            CalendarAccount.status != 'disabled',
        )
        .limit(1)
    )
    if account_key is not None:
        held = held.where(CalendarAccount.account_key != account_key)
    if in_projects is not None:
        held = held.where(CalendarAccount.project_id.in_(list(in_projects)))
    return (await session.execute(held)).first() is not None


async def upsert_google_account(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    subject: str,
    display_name: str,
    ciphertext: bytes,
    key_id: str,
    scopes: Sequence[str],
) -> AccountRow:
    """The project's Google account of this person (OpenID ``subject``) with the sealed secret, made if
    it is new and replaced if it exists, in one statement on ``uq_calendar_accounts_google_identity``: two
    sign-ins at once make one row. The address (``display_name``) is refreshed, never compared. An account
    that was disconnected (``disabled``) is active again with its calendars and entries."""
    # upsert kept as written: the account is made active again and last_error cleared on every write, beyond the inserted columns
    insert = pg_insert(CalendarAccount).values(
        project_id=project,
        provider='google',
        provider_subject=subject,
        display_name=display_name,
        status='active',
        secret_ciphertext=ciphertext,
        secret_key_id=key_id,
        scopes=list(scopes),
    )
    key = (
        await session.execute(
            insert.on_conflict_do_update(
                index_elements=['provider_subject', 'project_id'],
                index_where=text("provider = 'google'"),
                set_={
                    'display_name': insert.excluded.display_name,
                    'secret_ciphertext': insert.excluded.secret_ciphertext,
                    'secret_key_id': insert.excluded.secret_key_id,
                    'scopes': insert.excluded.scopes,
                    'status': 'active',
                    'last_error': None,
                },
            ).returning(CalendarAccount.account_key)
        )
    ).scalar_one()
    # upsert kept as written: the account is made active again and last_error cleared on every write, beyond the inserted columns
    saved = (await session.execute(select(*_ROW).where(CalendarAccount.account_key == key))).first()
    assert saved is not None
    return _row(saved)


async def replace_secret(
    session: AsyncSession,
    project: uuid.UUID,
    account_key: int,
    *,
    display_name: str,
    ciphertext: bytes,
    key_id: str,
    scopes: Sequence[str],
) -> None:
    """A reconnect: the new sealed secret replaces the old, the account is active again and keeps its
    sources, events and sync tokens. The address is refreshed (the person may have changed it)."""
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(
            display_name=display_name,
            secret_ciphertext=ciphertext,
            secret_key_id=key_id,
            scopes=list(scopes),
            status='active',
            last_error=None,
        )
    )


async def upsert_sources(
    session: AsyncSession,
    project: uuid.UUID,
    account_key: int,
    calendars: Sequence[RemoteCalendar],
) -> None:
    """The account's calendars by ``uq_calendar_sources_account_external``. A new one starts switched
    off (the person picks); a known one keeps its switch and sync state and takes the new title and
    time zone."""
    if not calendars:
        return
    # upsert kept as written: a known calendar keeps its enabled switch: the update writes only title and time zone, upsert_distinct writes every inserted column
    insert = pg_insert(CalendarSource).values(
        [
            {
                'project_id': project,
                'account_key': account_key,
                'external_id': c.external_id,
                'title': c.title,
                'time_zone': c.time_zone,
                'enabled': False,
            }
            for c in calendars
        ]
    )
    await session.execute(
        insert.on_conflict_do_update(
            index_elements=['account_key', 'external_id'],
            set_={'title': insert.excluded.title, 'time_zone': insert.excluded.time_zone},
        )
    )


@dataclass(frozen=True)
class Counts:
    """What an account holds that a disconnect may delete."""

    events: int
    matches: int


def counts_statement(project: uuid.UUID, account_key: int) -> Select[Any]:
    """The one statement :func:`counts_of` sends (the plan test reads its plan)."""
    sources = select(CalendarSource.source_key).where(
        CalendarSource.project_id == project, CalendarSource.account_key == account_key
    )
    events = (
        select(func.count())
        .select_from(CalendarEvent)
        .where(CalendarEvent.source_key.in_(sources))
        .scalar_subquery()
    )
    matches = (
        select(func.count())
        .select_from(CalendarMatch)
        .join(CalendarEvent, CalendarEvent.calendar_event_key == CalendarMatch.calendar_event_key)
        .where(CalendarEvent.source_key.in_(sources))
        .scalar_subquery()
    )
    return select(events, matches)


async def counts_of(session: AsyncSession, project: uuid.UUID, account_key: int) -> Counts:
    """The entries and matches under an account: the entries by ``uq_calendar_events_source_external``
    (it leads with ``source_key``), the matches by ``uq_calendar_matches_pair`` (it leads with the
    entry), the sources by ``uq_calendar_sources_account_external``."""
    found = (await session.execute(counts_statement(project, account_key))).one()
    return Counts(events=found[0], matches=found[1])


async def claim_disconnect(session: AsyncSession, project: uuid.UUID, account_key: int) -> None:
    """The first step of a disconnect: the account is ``disabled`` (secret still in place, to be revoked)
    so no running sync writes for it any more (:func:`account_is_active`)."""
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(status='disabled')
    )


def active_statement(project: uuid.UUID, account_key: int) -> Select[Any]:
    """The one statement :func:`account_is_active` sends (the plan test reads its plan): one row by the
    primary key."""
    return (
        select(CalendarAccount.account_key)
        .where(
            CalendarAccount.project_id == project,
            CalendarAccount.account_key == account_key,
            CalendarAccount.status == 'active',
            CalendarAccount.secret_ciphertext.is_not(None),
        )
        .with_for_update(read=True)
    )


async def account_is_active(session: AsyncSession, project: uuid.UUID, account_key: int) -> bool:
    """Whether the account still holds a secret and is ``active``, with a share lock on its row kept to the
    end of the transaction: a sync write made after this check in the same transaction cannot interleave
    with a disconnect, whose ``UPDATE`` or ``DELETE`` of the row waits for it."""
    found = await session.execute(active_statement(project, account_key))
    return found.first() is not None


async def drop_secret(session: AsyncSession, project: uuid.UUID, account_key: int) -> None:
    """A disconnect that keeps the events: the sealed secret and the granted scopes are deleted, the
    account is ``disabled`` and its calendars forget their sync tokens (a reconnect starts with a full
    sync). The stored entries stay as a frozen snapshot."""
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(
            secret_ciphertext=None,
            secret_key_id=None,
            scopes=[],
            status='disabled',
            last_error=None,
        )
    )
    await session.execute(
        update(CalendarSource)
        .where(CalendarSource.project_id == project, CalendarSource.account_key == account_key)
        .values(sync_token=None)
    )


async def delete_account(session: AsyncSession, project: uuid.UUID, account_key: int) -> None:
    """The account and, through the cascading foreign keys, its calendars, entries and matches. The albums
    of its entries are frozen or deleted first (:func:`freeze_albums_of`)."""
    await freeze_albums_of(
        session,
        project,
        CalendarEvent.source_key.in_(
            select(CalendarSource.source_key).where(CalendarSource.account_key == account_key)
        ),
    )
    await session.execute(
        delete(CalendarAccount).where(
            CalendarAccount.project_id == project, CalendarAccount.account_key == account_key
        )
    )


@dataclass(frozen=True)
class SyncTarget:
    """What a sync job needs of an account, the sealed secret included (the one read besides
    :func:`secret_of`)."""

    account_key: int
    account_id: uuid.UUID
    provider: str
    status: str
    ciphertext: bytes | None


@dataclass(frozen=True)
class SourceRow:
    """A calendar of an account: its switch, time zone and the sync state of its entries."""

    source_key: int
    source_id: uuid.UUID
    external_id: str
    title: str
    enabled: bool
    time_zone: str
    sync_token: str | None
    full_synced_at: dt.datetime | None
    instances_from: dt.datetime | None
    instances_to: dt.datetime | None
    auto_album_min_photos: int | None = None
    auto_accept_min_score: float | None = None
    trust_offer_dismissed: str | None = None


_SOURCE = (
    CalendarSource.source_key,
    CalendarSource.source_id,
    CalendarSource.external_id,
    CalendarSource.title,
    CalendarSource.enabled,
    CalendarSource.time_zone,
    CalendarSource.sync_token,
    CalendarSource.full_synced_at,
    CalendarSource.instances_from,
    CalendarSource.instances_to,
    CalendarSource.auto_album_min_photos,
    CalendarSource.auto_accept_min_score,
    CalendarSource.trust_offer_dismissed,
)
LIMIT_COLUMNS = frozenset(
    {'auto_album_min_photos', 'auto_accept_min_score', 'trust_offer_dismissed'}
)
"""The columns a toggle may write with ``enabled``: the two switches and the answer to the trust offer. A
column left out of ``limits`` is unchanged."""


def _source(values: Sequence[Any]) -> SourceRow:
    return SourceRow(*values)


async def sync_target(
    session: AsyncSession, project: uuid.UUID, account_id: uuid.UUID
) -> SyncTarget | None:
    found = (
        await session.execute(
            select(
                CalendarAccount.account_key,
                CalendarAccount.account_id,
                CalendarAccount.provider,
                CalendarAccount.status,
                CalendarAccount.secret_ciphertext,
            ).where(CalendarAccount.project_id == project, CalendarAccount.account_id == account_id)
        )
    ).first()
    return None if found is None else SyncTarget(*found)


async def sources_of(
    session: AsyncSession, project: uuid.UUID, account_key: int, *, enabled_only: bool = False
) -> list[SourceRow]:
    """The calendars of an account in the order they were listed, by
    ``uq_calendar_sources_account_external`` (its ``account_key`` prefix)."""
    statement = select(*_SOURCE).where(
        CalendarSource.project_id == project, CalendarSource.account_key == account_key
    )
    if enabled_only:
        statement = statement.where(CalendarSource.enabled)
    rows = await session.execute(statement.order_by(CalendarSource.source_key))
    return [_source(r) for r in rows]


async def set_enabled(
    session: AsyncSession,
    project: uuid.UUID,
    account_key: int,
    source_ids: Sequence[uuid.UUID],
    enabled: bool,
    *,
    limits: Mapping[str, int | float | str | None] | None = None,
) -> None:
    """Switch calendars of one account on or off, by set, and set the ``limits`` (the columns of
    :data:`LIMIT_COLUMNS`, ``None`` for off or forgotten) of the same calendars; a column not named is
    left as it is."""
    if not source_ids:
        return
    unknown = set(limits or ()) - LIMIT_COLUMNS
    if unknown:
        msg = f'not a switch of a calendar: {sorted(unknown)}'
        raise ValueError(msg)
    await session.execute(
        update(CalendarSource)
        .where(
            CalendarSource.project_id == project,
            CalendarSource.account_key == account_key,
            CalendarSource.source_id == any_(literal(list(source_ids), type_=ARRAY(Uuid()))),
        )
        .values(enabled=enabled, **(limits or {}))
    )


async def upsert_events(
    session: AsyncSession, project: uuid.UUID, source_key: int, rows: Sequence[dict[str, Any]]
) -> int:
    """The entries of a page by ``uq_calendar_events_source_external``; an unchanged entry is not written. The
    suggested albums of an entry the page turned private or cancelled are deleted
    (:func:`calendar_albums.drop_hidden_albums`)."""
    written = await upsert_distinct(
        session,
        CalendarEvent,
        [{**r, 'project_id': project, 'source_key': source_key} for r in rows],
        key=('source_key', 'external_id'),
        no_compare=('updated_at',),
    )
    await calendar_albums.drop_hidden_albums(
        session,
        project,
        source_key,
        [
            r['external_id']
            for r in rows
            if r.get('status') == 'cancelled' or r.get('visibility') in PRIVATE_VISIBILITIES
        ],
    )
    return written


def _text_array(values: Sequence[str]) -> Any:
    return literal(list(values), type_=ARRAY(Text()))


async def freeze_albums_of(
    session: AsyncSession, project: uuid.UUID, where: ColumnElement[bool]
) -> None:
    """Before the entries ``where`` names (a condition on ``calendar_events``) are deleted: each saved
    calendar album of them keeps its photos as the rule ``taken_at between`` its last window and stays a
    calendar album (so it is still a created output, with its overrides; ``calendar_event_key`` goes null by
    the foreign key), and the suggested and dismissed ones are deleted. Every statement below that deletes
    entries calls this first, in the same transaction, so a caller cannot forget it. It holds the
    ``LIBRARY_CALENDAR_ALBUMS`` lock, so an album made meanwhile is either read here or made after the delete."""
    await calendar_albums.lock(session, project)
    found = await calendar_albums.albums_of_entries(session, project, where)
    frozen: dict[int, tuple[str, bool]] = {}
    for album in found:
        window = album_window(album.entry)
        if album.state == 'saved' and window is not None:
            frozen[album.smart_album_key] = (json.dumps(frozen_rule(*window)), album.private)
    await calendar_albums.freeze_rules(session, project, frozen)
    await calendar_albums.delete_albums(
        session, project, [a.smart_album_key for a in found if a.state != 'saved']
    )


async def _delete_entries(
    session: AsyncSession, project: uuid.UUID, *conditions: ColumnElement[bool]
) -> int:
    where = and_(CalendarEvent.project_id == project, *conditions)
    await freeze_albums_of(session, project, where)
    result = await session.execute(delete(CalendarEvent).where(where))
    return rows_affected(result)


async def delete_events(
    session: AsyncSession, project: uuid.UUID, source_key: int, external_ids: Sequence[str]
) -> int:
    """These entries, and the occurrences of any of them that is a recurring entry (by
    ``ix_calendar_events_instances``)."""
    if not external_ids:
        return 0
    return await _delete_entries(
        session,
        project,
        CalendarEvent.source_key == source_key,
        or_(
            CalendarEvent.external_id == any_(_text_array(external_ids)),
            CalendarEvent.recurring_event_id == any_(_text_array(external_ids)),
        ),
    )


async def delete_events_not_in(
    session: AsyncSession, project: uuid.UUID, source_key: int, external_ids: Sequence[str]
) -> int:
    """The entries of a calendar a full pass did not list (deleted at Google while no token followed).
    An occurrence stays while the recurring entry it belongs to is listed: a pass lists the recurring
    entry, and its occurrences are fetched on their own."""
    return await _delete_entries(
        session,
        project,
        CalendarEvent.source_key == source_key,
        CalendarEvent.external_id != all_(_text_array(external_ids)),
        or_(
            CalendarEvent.recurring_event_id.is_(None),
            CalendarEvent.recurring_event_id != all_(_text_array(external_ids)),
        ),
    )


async def delete_instances_not_in(
    session: AsyncSession,
    project: uuid.UUID,
    source_key: int,
    master_id: str,
    external_ids: Sequence[str],
) -> int:
    """The occurrences of one recurring entry that Google no longer lists, by
    ``ix_calendar_events_instances``."""
    return await _delete_entries(
        session,
        project,
        CalendarEvent.source_key == source_key,
        CalendarEvent.recurring_event_id == master_id,
        CalendarEvent.external_id != all_(_text_array(external_ids)),
    )


async def master_ids(session: AsyncSession, project: uuid.UUID, source_key: int) -> list[str]:
    """The recurring entries of a calendar, by ``ix_calendar_events_recurring``: the ones whose
    occurrences are listed again when the window of the library grows."""
    rows = await session.execute(
        select(CalendarEvent.external_id)
        .where(
            CalendarEvent.project_id == project,
            CalendarEvent.source_key == source_key,
            CalendarEvent.recurrence.is_not(None),
        )
        .order_by(CalendarEvent.calendar_event_key)
    )
    return [r[0] for r in rows]


def earliest_capture_statement(project: uuid.UUID) -> Select[Any]:
    """The one statement :func:`earliest_capture` sends (the plan test reads its plan): the first row of
    ``ix_photo_capture_taken`` read backward (ascending, nulls first) past the ``IS NOT NULL`` condition."""
    return (
        select(PhotoCapture.taken_local)
        .where(PhotoCapture.project_id == project, PhotoCapture.taken_local.is_not(None))
        .order_by(PhotoCapture.taken_local.asc().nulls_first())
        .limit(1)
    )


async def earliest_capture(session: AsyncSession, project: uuid.UUID) -> dt.date | None:
    """The date of the library's oldest photo (the local time it was taken), or ``None`` when no photo
    has one."""
    found = (await session.execute(earliest_capture_statement(project))).scalar_one_or_none()
    return None if found is None else found.date()


async def finish_source(
    session: AsyncSession,
    project: uuid.UUID,
    source_key: int,
    sync_token: str | None,
    window: tuple[dt.datetime, dt.datetime] | None = None,
) -> None:
    """A pass over a calendar ended: its new sync token, the time of the pass and, when the occurrences
    of its recurring entries were listed again, the window they were listed for."""
    values: dict[str, Any] = {'sync_token': sync_token, 'full_synced_at': func.now()}
    if window is not None:
        values['instances_from'], values['instances_to'] = window
    await session.execute(
        update(CalendarSource)
        .where(CalendarSource.project_id == project, CalendarSource.source_key == source_key)
        .values(**values)
    )


async def finish_account(
    session: AsyncSession, project: uuid.UUID, account_key: int, error: str | None
) -> None:
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(last_sync_at=func.now(), last_error=error)
    )


async def mark_needs_reauth(
    session: AsyncSession, project: uuid.UUID, account_key: int, reason: str
) -> None:
    """The grant is gone or unreadable: the account stops syncing until the person reconnects."""
    await session.execute(
        update(CalendarAccount)
        .where(CalendarAccount.project_id == project, CalendarAccount.account_key == account_key)
        .values(status='needs_reauth', last_error=reason)
    )


def syncable_statement(project: uuid.UUID) -> Select[Any]:
    """The one statement :func:`syncable_account_ids` sends (the plan test reads its plan): the project's
    accounts by the project prefix of ``uq_calendar_accounts_account_id``, each with its calendars by
    ``uq_calendar_sources_account_external``; or, from the calendars that are switched on, each one's account by
    ``pk_calendar_accounts`` (the planner takes whichever has fewer rows to read)."""
    on = (
        select(1)
        .where(CalendarSource.account_key == CalendarAccount.account_key, CalendarSource.enabled)
        .correlate(CalendarAccount)
        .exists()
    )
    return (
        select(CalendarAccount.account_id)
        .where(
            CalendarAccount.project_id == project,
            CalendarAccount.provider.in_(('google', 'ics_url', 'caldav')),
            CalendarAccount.status == 'active',
            CalendarAccount.secret_ciphertext.is_not(None),
            on,
        )
        .order_by(CalendarAccount.account_key)
    )


async def syncable_account_ids(session: AsyncSession, project: uuid.UUID) -> list[uuid.UUID]:
    """The tick's list: active Google, CalDAV and calendar-link accounts that hold a secret and have a calendar
    switched on (a file account is a snapshot: nothing to poll)."""
    return [r[0] for r in await session.execute(syncable_statement(project))]


# --- the window read of GET calendar/events ------------------------------------------------------

TOTAL_CAP = 10_000


@dataclass(frozen=True)
class EntryRow:
    """An entry as the list serves it."""

    sort_at: dt.datetime
    calendar_event_key: int
    calendar_event_id: uuid.UUID
    summary: str
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str
    event_type: str
    visibility: str
    source_title: str
    person_entity_key: int | None = None


_SORT_AT = func.coalesce(
    CalendarEvent.start_at, func.timezone('UTC', cast(CalendarEvent.start_date, DateTime))
)
_ENTRY = (
    _SORT_AT.label('sort_at'),
    CalendarEvent.calendar_event_key,
    CalendarEvent.calendar_event_id,
    CalendarEvent.summary,
    CalendarEvent.start_at,
    CalendarEvent.end_at,
    CalendarEvent.start_date,
    CalendarEvent.end_date,
    CalendarEvent.time_zone,
    CalendarEvent.event_type,
    CalendarEvent.visibility,
    CalendarSource.title,
    CalendarEvent.person_entity_key,
)
_SHOWN = (CalendarSource.enabled,)


def _entry(values: Sequence[Any]) -> EntryRow:
    return EntryRow(*values)


def _starts_in(
    lo: dt.datetime, hi: dt.datetime, first: dt.date, last: dt.date
) -> ColumnElement[bool]:
    """Timed entries by ``ix_calendar_events_start``, all-day ones by ``ix_calendar_events_date``: a
    BitmapOr of the two."""
    return or_(
        and_(CalendarEvent.start_at >= lo, CalendarEvent.start_at < hi),
        and_(CalendarEvent.start_date >= first, CalendarEvent.start_date <= last),
    )


def _of_type(event_type: str | None) -> tuple[ColumnElement[bool], ...]:
    return () if event_type is None else (CalendarEvent.event_type == event_type,)


def window_statement(
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    first: dt.date,
    last: dt.date,
    after: tuple[dt.datetime, int] | None,
    limit: int,
    event_type: str | None = None,
) -> Any:
    """The entries that start in ``[lo, hi)`` (or on ``first``..``last`` when all-day), switched-on
    calendars only, recurring entries themselves left out (their occurrences are stored entries), in
    (start, key) order after ``after``."""
    statement = (
        select(*_ENTRY)
        .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
        .where(
            CalendarEvent.project_id == project,
            CalendarEvent.recurrence.is_(None),
            *_SHOWN,
            _starts_in(lo, hi, first, last),
            *_of_type(event_type),
        )
    )
    if after is not None:
        statement = statement.where(
            tuple_(_SORT_AT, CalendarEvent.calendar_event_key) > tuple_(*after)
        )
    return statement.order_by(_SORT_AT, CalendarEvent.calendar_event_key).limit(limit)


async def window_page(
    session: AsyncSession,
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    first: dt.date,
    last: dt.date,
    after: tuple[dt.datetime, int] | None,
    limit: int,
    event_type: str | None = None,
) -> list[EntryRow]:
    rows = await session.execute(
        window_statement(project, lo, hi, first, last, after, limit, event_type)
    )
    return [_entry(r) for r in rows]


async def entries_by_keys(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, EntryRow]:
    """These entries of switched-on calendars as the list serves them, by the primary key."""
    if not keys:
        return {}
    rows = await session.execute(
        select(*_ENTRY)
        .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
        .where(
            CalendarEvent.project_id == project,
            CalendarEvent.calendar_event_key.in_(list(keys)),
            *_SHOWN,
        )
    )
    return {e.calendar_event_key: e for e in (_entry(r) for r in rows)}


async def window_total(
    session: AsyncSession,
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    first: dt.date,
    last: dt.date,
    event_type: str | None = None,
) -> int:
    """How many stored entries start in the window, counted to ``TOTAL_CAP + 1``."""
    inner = (
        select(literal(1))
        .select_from(CalendarEvent)
        .join(CalendarSource, CalendarSource.source_key == CalendarEvent.source_key)
        .where(
            CalendarEvent.project_id == project,
            CalendarEvent.recurrence.is_(None),
            *_SHOWN,
            _starts_in(lo, hi, first, last),
            *_of_type(event_type),
        )
        .limit(TOTAL_CAP + 1)
        .subquery()
    )
    return int((await session.execute(select(func.count()).select_from(inner))).scalar_one())
