"""Rows of the sharing tables (chapter 15 tests), written as the superuser, past row-level security.

Every helper returns the new row's integer key. A library is a project with an owner person (a library has exactly
one owner member) and an album entity; hashes are random so rows never collide.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from _accounts_rows import member, person
from _research_seed import make_project


_HASH = "sha256(convert_to(gen_random_uuid()::text, 'UTF8'))"


@dataclass(frozen=True)
class Library:
    project: uuid.UUID
    owner: int
    album: int
    share: int


def entity(conn: Any, project: uuid.UUID, kind: str = 'album') -> int:
    return conn.execute(
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        (project, kind),
    ).fetchone()[0]


def album_share(conn: Any, project: uuid.UUID, album: int, details: str = 'keep') -> int:
    return conn.execute(
        'INSERT INTO album_shares (project_id, album_entity_key, details) VALUES (%s, %s, %s) '
        'RETURNING share_key',
        (project, album, details),
    ).fetchone()[0]


def library(
    conn: Any, name: str, *, owner_state: str = 'active', owner: int | None = None
) -> Library:
    """A project owned by ``owner`` (a new person by default), with one album and its share."""
    project = make_project(conn, f'{name}-{uuid.uuid4().hex[:8]}')
    owner = person(conn, state=owner_state) if owner is None else owner
    member(conn, project, owner)
    album = entity(conn, project)
    return Library(project, owner, album, album_share(conn, project, album))


def group(conn: Any, owner: int, name: str | None = None) -> int:
    return conn.execute(
        'INSERT INTO user_groups (owner_user_key, name) VALUES (%s, %s) RETURNING group_key',
        (owner, name or f'group-{uuid.uuid4().hex[:8]}'),
    ).fetchone()[0]


def group_member(conn: Any, group_key: int, user: int) -> None:
    conn.execute(
        'INSERT INTO user_group_members (group_key, user_key) VALUES (%s, %s)', (group_key, user)
    )


def grant(
    conn: Any,
    lib: Library,
    *,
    user: int | None = None,
    group_key: int | None = None,
    role: str = 'viewer',
) -> int:
    return conn.execute(
        'INSERT INTO share_grants (project_id, share_key, grantee_user_key, grantee_group_key, role) '
        'VALUES (%s, %s, %s, %s, %s) RETURNING grant_key',
        (lib.project, lib.share, user, group_key, role),
    ).fetchone()[0]


def exit_row(conn: Any, lib: Library, user: int) -> None:
    conn.execute(
        'INSERT INTO share_grant_exits (share_key, user_key, project_id) VALUES (%s, %s, %s)',
        (lib.share, user, lib.project),
    )


def link(
    conn: Any,
    lib: Library,
    *,
    target: str = 'photos',
    expires: str = "now() + interval '7 days'",
    revoked: bool = False,
) -> int:
    """A key link (a random key hash); an ``album`` link names the library's share."""
    return conn.execute(
        'INSERT INTO share_links (project_id, share_key, target, key_hash, expires_at, details, '
        f'allow_download, revoked_at) SELECT %s, %s, %s, {_HASH}, {expires}, %s, true, '
        f'{"now()" if revoked else "NULL"} RETURNING link_key',
        (lib.project, lib.share if target == 'album' else None, target, 'keep'),
    ).fetchone()[0]


def link_session(
    conn: Any,
    lib: Library,
    link_key: int,
    *,
    state: str = 'open',
    expires: str = "now() + interval '1 hour'",
) -> int:
    return conn.execute(
        'INSERT INTO share_link_sessions (project_id, link_key, token_hash, state, expires_at) '
        f'SELECT %s, %s, {_HASH}, %s, {expires} RETURNING session_key',
        (lib.project, link_key, state),
    ).fetchone()[0]


def partner(conn: Any, lib: Library, partner_user: int) -> int:
    return conn.execute(
        'INSERT INTO partner_shares (project_id, owner_user_key, partner_user_key, details, '
        "allow_download) VALUES (%s, %s, %s, 'keep', true) RETURNING partner_key",
        (lib.project, lib.owner, partner_user),
    ).fetchone()[0]


def bulk_photos(conn: Any, project: uuid.UUID, count: int) -> list[int]:
    """``count`` photos in one statement (the limit tests need thousands)."""
    return [
        r[0]
        for r in conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) SELECT %s, gen_random_uuid(), decode(md5(gen_random_uuid()::text), 'hex'), "
            "'source/bulk-' || n || '.jpg', 10, 640, 480, 1, 'gpu', 'test' FROM generate_series(1, %s) n "
            'RETURNING photo_key',
            (project, count),
        ).fetchall()
    ]
