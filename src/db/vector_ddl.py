"""The statements that make one vector table per embedding space (15a section 6.1), and the role grants.

The builders run nothing; the few functions at the end of the module (``table_exists``, ``run_statements``,
``size_trigger_count``, ``row_security_forced``) run the table job's statements on its connection. The embedding-space job (a later lane) runs them as the login role
``op_vector``, on its own autocommit connection: ``CREATE INDEX CONCURRENTLY`` cannot run inside a
transaction block, and ``SET ROLE`` does not apply a role's ``ALTER ROLE`` settings
(https://www.postgresql.org/docs/18/sql-createindex.html, https://www.postgresql.org/docs/18/sql-set-role.html).
The migration ``0010_storage_record`` creates only the schema ``vec`` and, when the role exists, its
grants; the tables are made here, when a space is added.

A vector lives alone in its row (R6). ``SET STORAGE PLAIN`` keeps the 2 kB of a 1,024-dimension
``halfvec`` inline: pgvector declares ``halfvec`` with ``STORAGE = external``, so without it every row
moves to the TOAST table, and an exact scan or a bulk read pays two extra page reads per row
(15a section 6.2). The approximate index is gate B's and is not made here.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Protocol

from sqlalchemy import text

from src.config.database import VECTOR_USER
from src.db.size_counters import VECTOR_CODE, trigger_statements
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncConnection


SCHEMA = 'vec'
OWNER_ROLE = VECTOR_USER
# The role of 15a section 6.1 (the bootstrap adds LOGIN and the password): granted to nobody and
# cannot bypass row security. Its timeouts are set on the role (applied at login), not by SET ROLE.
ROLE_ATTRIBUTES = 'NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS'
ROLE_SETTINGS = {'statement_timeout': '0', 'lock_timeout': '0'}
MAX_TABLE_NAME = (
    63  # PostgreSQL NAMEDATALEN - 1; a longer name is cut silently, so it is refused here
)
# One letter per target: an item space and a box space may share a space_key, so the target is in the name.
TARGET_CODES = {
    Target.ITEM: 'i',
    Target.BOX: 'b',
    Target.FRAME: 'f',
    Target.ITEM_TEXT: 't',
    Target.FACE: 'x',
    Target.VIDEO_FRAME: 'v',
    Target.VIDEO_TRACK: 'k',
}
# The spaces whose rows the stats count (``/query/stats``): their tables carry the size triggers.
SIZED_TARGETS = frozenset({Target.FRAME, Target.ITEM, Target.FACE, Target.VIDEO_FRAME})
_SPACE_KEY = re.compile(r'^[a-z][a-z0-9_]{2,47}$')  # the check on embedding_spaces.space_key
_IDENTIFIER = re.compile(r'^[a-z_][a-z0-9_]{0,62}$')
_POLICY = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'


class VectorDdlError(ValueError):
    """A space that cannot have a table: its key, its dimension or a role name is not valid."""


class SpaceName(Protocol):
    """What names a space's table: its target and its key (a ``SpaceRow`` has both)."""

    @property
    def target(self) -> str: ...

    @property
    def space_key(self) -> str: ...


def table_name(lock_key: int, target: str, space_key: str) -> str:
    """``v<lock_key>_<target code>_<space_key>``, at most 63 bytes (a project's ``lock_key`` is an
    integer). The one builder of a vector table's name; refuses what is not a space or is too long."""
    try:
        code = TARGET_CODES[Target(target)]
    except (KeyError, ValueError):
        raise VectorDdlError(f'not a target: {target!r}') from None
    if lock_key < 0 or not _SPACE_KEY.fullmatch(space_key):
        raise VectorDdlError(f'not a space: lock_key={lock_key!r} space_key={space_key!r}')
    name = f'v{lock_key}_{code}_{space_key}'
    if len(name.encode()) > MAX_TABLE_NAME:
        raise VectorDdlError(f'table name {name!r} is longer than {MAX_TABLE_NAME} bytes')
    return name


def qualified(lock_key: int, target: str, space_key: str) -> str:
    return f'{SCHEMA}.{table_name(lock_key, target, space_key)}'


def qualified_of(lock_key: int, space: SpaceName) -> str:
    """:func:`qualified` for a space row."""
    return qualified(lock_key, space.target, space.space_key)


def create_statements(
    lock_key: int, target: str, space_key: str, dim: int, *, app_role: str
) -> tuple[str, ...]:
    """The table, its storage setting, row-level security (enabled and forced), the project policy
    and the application role's rights, in the order the job runs them."""
    if not 8 <= dim <= 4096:
        raise VectorDdlError(f'dimension {dim} is outside 8..4096')
    if not _IDENTIFIER.fullmatch(app_role):
        raise VectorDdlError(f'not a role name: {app_role!r}')
    table = qualified(lock_key, target, space_key)
    return (
        (
            f'CREATE TABLE {table} ('  # nosec B608  names are validated above, dim is an int
            'subject_key bigint NOT NULL, '
            'project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE, '
            'input_rev integer NOT NULL DEFAULT 0, '
            f'embedding halfvec({int(dim)}) NOT NULL, '
            # the policy's column carried in the key: a key probe under row security is index-only (0057)
            'PRIMARY KEY (subject_key) INCLUDE (project_id))'
        ),
        f'ALTER TABLE {table} ALTER COLUMN embedding SET STORAGE PLAIN',
        f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY',
        f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY',
        # the policy name is per table; the 02a form ``p_<table>_project`` would pass 63 characters
        f'CREATE POLICY p_vec_project ON {table} FOR ALL USING ({_POLICY}) WITH CHECK ({_POLICY})',
        f'GRANT SELECT, INSERT, DELETE ON {table} TO {app_role}',
        *size_statements(lock_key, target, space_key),
    )


def size_statements(lock_key: int, target: str, space_key: str) -> tuple[str, ...]:
    """The data-size triggers of a space's table (``src/db/size_counters.py``); none for a target
    the stats do not count. Idempotent, so a table made before they existed gets them from the same call."""
    if Target(target) not in SIZED_TARGETS:
        return ()
    return trigger_statements(qualified(lock_key, target, space_key), VECTOR_CODE)


def drop_statement(lock_key: int, target: str, space_key: str) -> str:
    """The retire step: a short transaction with ``SET LOCAL lock_timeout`` retries this (15a 6.3)."""
    return f'DROP TABLE {qualified(lock_key, target, space_key)}'  # nosec B608  names validated by table_name


def row_security_flags(lock_key: int, target: str, space_key: str) -> str:
    """The query the job runs before a space becomes ``ready``, and the schema test on every table of
    ``vec``: both flags must be true, because an owner could turn ``FORCE`` off."""
    return (
        'SELECT relrowsecurity AND relforcerowsecurity FROM pg_class '  # nosec B608  validated name
        f"WHERE oid = '{qualified(lock_key, target, space_key)}'::regclass"
    )


def role_grants() -> tuple[str, ...]:
    """What the role needs from the schema owner: tables in ``vec``, and REFERENCES on ``projects`` for
    the project foreign key of the template. Run as the owner of both, after the schema is at head."""
    return (
        f'GRANT USAGE, CREATE ON SCHEMA {SCHEMA} TO {OWNER_ROLE}',
        f'GRANT REFERENCES (id) ON projects TO {OWNER_ROLE}',
    )


async def table_exists(conn: AsyncConnection, table: str) -> bool:
    found = await conn.execute(text('SELECT to_regclass(:name) IS NOT NULL'), {'name': table})
    return bool(found.scalar_one())


async def run_statements(conn: AsyncConnection, statements: Iterable[str]) -> None:
    """Run the builders' statements in order on the table job's connection."""
    for statement in statements:
        await conn.execute(text(statement))


async def size_trigger_count(conn: AsyncConnection, table: str) -> int:
    """The size-counter triggers the table already has."""
    held = await conn.execute(
        text(
            'SELECT count(*) FROM pg_trigger WHERE tgrelid = CAST(:name AS regclass) '
            "AND NOT tgisinternal AND tgname LIKE 'size\\_counter\\_%'"
        ),
        {'name': table},
    )
    return int(held.scalar_one())


async def row_security_forced(
    conn: AsyncConnection, lock_key: int, target: str, space_key: str
) -> bool:
    """Whether ``row_security_flags`` answers true for the space's table."""
    flags = await conn.execute(text(row_security_flags(lock_key, target, space_key)))
    return bool(flags.scalar_one() is True)
