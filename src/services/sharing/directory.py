"""The people directory a share dialog picks from (chapter 13 fact C13-14, chapter 15 INTERFACE sections 4 and 11).

A person sees of another person a display name, a public id and a masked address that tells two people called
"Mum" apart (``d***@host``; none for an account with no address). Never a full address, a state, a role or a
key. Only active people are found by the search, and it needs a start of a name of at least two characters, so
it never serves the whole list.

A person's own actor sees no other person's ``users`` row, so these reads run as the system in a deployment
transaction (``src.db.scope_allowlist`` lists this module for both, with its reason); the route class ``user``
is the permission and the repository returns nothing but the columns above.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from src.db.repos import people_directory as repo, share_directory
from src.db.session import async_session_factory, deployment_tx, system_actor
from src.domain.share_words import PEOPLE_FOUND_MAX, PEOPLE_QUERY_MAX, PEOPLE_QUERY_MIN


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

MASK = '***'
AUDIENCE_PAGE = 500
"""Candidates the audience of a share judges in one read (a share holds at most ``MAX_GRANTS`` grants of up to
``MAX_GROUP_MEMBERS`` people each)."""


class PeopleRequestError(Exception):
    """A search that cannot be answered. ``code`` is one of ``share_words.GROUP_REFUSAL_WORDS``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Pick(NamedTuple):
    """A person as another person may see them."""

    user_key: int
    user_id: uuid.UUID
    display_name: str
    address_hint: str | None


def address_hint(email: str | None) -> str | None:
    """``d***@host`` for ``dave@host``; ``None`` for no address (or one that is not ``name@host``)."""
    if not email:
        return None
    local, at, host = email.partition('@')
    if not local or not at or not host:
        return None
    return f'{local[0]}{MASK}@{host}'


def _pick(row: repo.DirectoryRow) -> Pick:
    return Pick(row.user_key, row.user_id, row.display_name, address_hint(row.email))


async def picks_of(user_keys: Collection[int]) -> dict[int, Pick]:
    """The people of these keys by key (a person who left is absent)."""
    with system_actor('people directory: people of keys'):
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'people directory'),
        ):
            return {row.user_key: _pick(row) for row in await repo.people_of(session, user_keys)}


async def active_keys(public_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, int]:
    """The key of each active person among these public ids; an id of nobody, of a person not yet set up, of
    a disabled person and of one who left is absent."""
    with system_actor('people directory: active people by public id'):
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'people directory'),
        ):
            return await repo.active_by_public_id(session, public_ids)


async def audience(share_key: int) -> list[int]:
    """The keys of the people an album share reaches now (direct grants, and group grants unless the person
    left), read a page of candidates at a time; ``op_share_role`` judges each, so a person who is not active,
    or a share whose library owner is not, is absent."""
    keys: list[int] = []
    after = 0
    with system_actor('people directory: the audience of a share'):
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'people directory'),
        ):
            while page := await share_directory.grantees_of_share(
                session, share_key, after=after, limit=AUDIENCE_PAGE
            ):
                keys.extend(key for key, role in page if role is not None)
                after = page[-1][0]
                if len(page) < AUDIENCE_PAGE:
                    break
    return keys


async def search(query: str) -> list[Pick]:
    """At most ``PEOPLE_FOUND_MAX`` active people whose display name starts with ``query`` (trimmed, at least
    ``PEOPLE_QUERY_MIN`` characters), by name."""
    needle = query.strip()[:PEOPLE_QUERY_MAX]
    if len(needle) < PEOPLE_QUERY_MIN:
        raise PeopleRequestError('query_too_short')
    with system_actor('people directory: search by name'):
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'people directory'),
        ):
            rows = await repo.search_active(session, needle, PEOPLE_FOUND_MAX)
    return [_pick(row) for row in rows]
