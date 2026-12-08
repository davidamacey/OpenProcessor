"""A library shared three ways, for the share tests (database tier): the eight-photo library of the exclusion
tests with its first photos as an album, its owner, and a person who holds a contributor grant on it."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, NamedTuple

from _accounts_rows import member, person
from _sharing_rows import Library, album_share, entity, grant

from src.domain.share_words import CONTRIBUTOR
from src.services.sharing import guard, views


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

BASE = '/curation/shared/albums/00000000-0000-0000-0000-000000000001'
MEMBERS = 6


class Shared(NamedTuple):
    world: dict[str, Any]
    conn: Any
    lib: Library
    alice: int
    share_id: uuid.UUID

    def sql(self, statement: str, *args: Any) -> None:
        self.conn.execute(statement, args)

    def ids(self, positions: list[int]) -> list[str]:
        return [self.world['ids'][self.world['keys'][i]] for i in positions]

    def key(self, i: int) -> int:
        return int(self.world['keys'][i])


def make_share(world: dict[str, Any], conn: Any, details: str = 'keep') -> Shared:
    """The first ``MEMBERS`` photos of the world as an album in the order they were made; Alice a contributor."""
    project = world['project']
    owner = person(conn)
    conn.execute("UPDATE users SET display_name = 'Sam' WHERE user_key = %s", (owner,))
    member(conn, project, owner)
    album = entity(conn, project)
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'album', 'Trip', 'active', 1, now())",
        (album, project),
    )
    for i, key in enumerate(world['keys'][:MEMBERS]):
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, '
            "position) VALUES (%s, %s, 'photo', %s, 'human', %s)",
            (album, project, key, i + 1),
        )
    share = album_share(conn, project, album, details)
    lib = Library(project, owner, album, share)
    alice = person(conn)
    conn.execute("UPDATE users SET display_name = 'Alice' WHERE user_key = %s", (alice,))
    grant(conn, lib, user=alice, role=CONTRIBUTOR)
    share_id = conn.execute(
        'SELECT share_id FROM album_shares WHERE share_key = %s', (share,)
    ).fetchone()[0]
    return Shared(world, conn, lib, alice, share_id)


@asynccontextmanager
async def album_scope(s: Shared, user: int | None = None) -> AsyncIterator[guard.ShareScope]:
    async with guard.album_binding(
        str(s.share_id), user_key=user or s.alice, method='GET'
    ) as scope:
        yield scope


async def all_photos(scope: guard.ShareScope, limit: int = 2) -> list[Any]:
    """Every page of the share, ``limit`` to a page, by the cursor."""
    out: list[Any] = []
    cursor = None
    while True:
        page = await views.photo_page(scope, cursor, limit, base=BASE)
        out.extend(page.photos)
        if page.next_cursor is None:
            return out
        cursor = page.next_cursor
