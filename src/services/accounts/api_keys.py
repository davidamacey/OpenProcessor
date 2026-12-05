"""A person's API keys: make one, list them, revoke one (chapter 13 INTERFACE sections 6 and 8).

The key and its digest come from ``src.domain.api_key_secrets``. The secret is returned once, by
:func:`create_key`, and never logged or audited.

Every function runs as the person under ``credentials.person_tx``, so the account policies of the database show
it that person's rows alone; the statements also filter on the person's own key. The audit row of an act
commits with the act.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.db.repos import api_keys as repo
from src.domain.api_key_records import KeyRow
from src.domain.api_key_secrets import new_secret
from src.domain.wire_ids import parse_dashed
from src.services.accounts import audit
from src.services.accounts.credentials import person_tx
from src.services.curation.list_cursor import CursorError, decode_cursor_state, split_rows


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.api_key_records import OwnedLibrary

MAX_KEYS_PER_PERSON: Final = 50
"""Live keys a person may hold: a key is a standing credential, so the number is bounded."""


class KeyRequestError(Exception):
    """A request about keys that cannot be met. ``code`` is one of ``account_words.KEY_REQUEST_WORDS``; the
    route turns it into a status and a served sentence."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class KeyPage:
    keys: list[KeyRow]
    libraries: list[OwnedLibrary]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class CreatedKey:
    key: KeyRow
    secret: str = field(repr=False)


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _expiry(raw: str | None, now: dt.datetime) -> dt.datetime | None:
    if raw is None:
        return None
    try:
        when = dt.datetime.fromisoformat(raw)
    except ValueError:
        raise KeyRequestError('expiry_invalid') from None
    if when.tzinfo is None:
        raise KeyRequestError('expiry_invalid')
    when = when.astimezone(dt.UTC)
    if when <= now:
        raise KeyRequestError('expiry_past')
    return when


def _project(raw: str | None) -> uuid.UUID | None:
    if raw is None:
        return None
    parsed = parse_dashed(raw)
    if parsed is None:
        raise KeyRequestError('library_not_found')
    return parsed


async def list_keys(user_key: int, *, cursor: str | None, limit: int) -> KeyPage:
    """One page of a person's live keys, newest first, with the libraries they may limit a key to."""
    try:
        state = None if cursor is None else decode_cursor_state(cursor, repo.PERSON_KEY_SORT)
    except CursorError as exc:
        raise KeyRequestError('cursor_invalid') from exc
    async with person_tx(user_key, 'api key list') as session:
        rows, mappings = await repo.list_person_keys(
            session, user_key, after=None if state is None else state.after, limit=limit
        )
        libraries = await repo.owned_libraries(session, user_key)
    kept, next_cursor = split_rows(mappings, repo.PERSON_KEY_SORT, limit)
    return KeyPage(rows[: len(kept)], libraries, next_cursor)


async def create_key(
    user_key: int,
    *,
    allowed_scopes: Iterable[str],
    name: str,
    scopes: list[str],
    project_id: str | None,
    expires_at: str | None,
    context: audit.AuditContext,
    within: Callable[[AsyncSession, uuid.UUID], Awaitable[None]] | None = None,
) -> CreatedKey:
    """Make a key for the person. ``allowed_scopes`` is what their role may hand out (the router passes
    it; ``events.publish`` is never in it). ``within`` is awaited with the key's id inside the same
    transaction, after the key and its audit row are written, so a further row commits or rolls back with
    the key. Raises :class:`KeyRequestError` for a request that cannot be met, among them a library the
    person does not own (``library_not_found``)."""
    now = utc_now()
    if not set(scopes) <= set(allowed_scopes):
        raise KeyRequestError('scope_not_allowed')
    expiry = _expiry(expires_at, now)
    wanted = _project(project_id)
    fresh = new_secret()
    async with person_tx(user_key, 'api key create') as session:
        if await repo.count_person_keys(session, user_key) >= MAX_KEYS_PER_PERSON:
            raise KeyRequestError('too_many_keys')
        library = None
        if wanted is not None:
            library = await repo.owned_library(session, user_key, wanted)
            if library is None:
                raise KeyRequestError('library_not_found')
        key_key, key_id = await repo.insert_key(
            session,
            kind='person',
            user_key=user_key,
            service_name=None,
            project_id=wanted,
            name=name,
            prefix=fresh.prefix,
            secret_sha256=fresh.digest,
            scopes=scopes,
            created_at=now,
            expires_at=expiry,
        )
        await audit.record_in(
            session,
            'api_key_created',
            'ok',
            context,
            subject_user_key=user_key,
            project_id=wanted,
            detail={'key_id': str(key_id), 'scopes': scopes, 'expires': expiry is not None},
        )
        if within is not None:
            await within(session, key_id)
    row = KeyRow(
        key_key=key_key,
        id=key_id,
        name=name,
        prefix=fresh.prefix,
        scopes=list(scopes),
        project_id=wanted,
        project_name=None if library is None else library.display_name,
        created_at=now,
        last_used_at=None,
        expires_at=expiry,
        revoked_at=None,
    )
    return CreatedKey(row, fresh.raw)


async def revoke_key(user_key: int, key_id: uuid.UUID, context: audit.AuditContext) -> None:
    """End the person's own key. A key that is another person's, already ended or unknown is
    ``key_not_found`` in every case, so the answer says nothing about other people's keys."""
    async with person_tx(user_key, 'api key revoke') as session:
        project = await repo.revoke_person_key(session, user_key, key_id, utc_now())
        if project is None:
            raise KeyRequestError('key_not_found')
        await audit.record_in(
            session,
            'api_key_revoked',
            'ok',
            context,
            subject_user_key=user_key,
            project_id=None if project == uuid.UUID(int=0) else project,
            detail={'key_id': str(key_id)},
        )
