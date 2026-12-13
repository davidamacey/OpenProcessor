"""The statements a backup restore runs against a PostgreSQL server it makes a database on (chapter 11).

A verify restores the newest backup into a scratch server and a restore into a database beside the live one. Both
create a database shaped like the live one, load the dump into it, read what it holds, and drop it. The functions
here are that SQL and nothing else; the order, the child process and the refusals are in
``src/services/backup/dump_restore.py``.

Two kinds of connection, because two kinds of statement. The DDL (``CREATE DATABASE``, ``DROP DATABASE``, ``ANALYZE``)
runs on an autocommit :mod:`psycopg` connection as the superuser of that server (PostgreSQL 18 ``CREATE DATABASE`` and
``DROP DATABASE`` cannot run in a transaction block). The reads of the restored copy take a SQLAlchemy connection to
that database, a ``REPEATABLE READ`` one for the counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import psycopg
from psycopg import sql
from sqlalchemy import text

from src.db.repos import backup_runs as runs_repo


if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

LOCALE_PROVIDERS: Final = {'b': 'builtin', 'c': 'libc', 'i': 'icu'}
"""``pg_database.datlocprovider`` to the word ``CREATE DATABASE ... LOCALE_PROVIDER`` takes."""

READ_SPEC_SQL: Final = (
    'SELECT pg_get_userbyid(d.datdba) AS owner, pg_encoding_to_char(d.encoding) AS encoding, '
    'd.datlocprovider AS provider, d.datcollate AS collate, d.datctype AS ctype, d.datlocale AS locale '
    'FROM pg_database d WHERE d.datname = %s'
)
"""The owner, encoding, locale provider and collation of one database (``pg_database``, by its name)."""
LIST_DATABASES_SQL: Final = (
    'SELECT datname FROM pg_database WHERE starts_with(datname, %s) ORDER BY datname'
)
"""The databases whose name begins with a prefix: what an earlier verify left behind."""


@dataclass(frozen=True)
class DatabaseSpec:
    """What a restored database needs to equal in the database it replaces: its owner and its collation.

    A restored index is only right under the collation it was built with, so a restore creates the database with the
    live one's encoding and locale provider (PostgreSQL 18 ``CREATE DATABASE``).
    """

    owner: str
    encoding: str
    locale_provider: str
    collate: str
    ctype: str
    locale: str | None


def read_spec(conn: psycopg.Connection[Any], name: str) -> DatabaseSpec | None:
    """The spec of database ``name``, or ``None`` when the server has no such database."""
    row = conn.execute(READ_SPEC_SQL, (name,)).fetchone()
    if row is None:
        return None
    owner, encoding, provider, collate, ctype, locale = row
    return DatabaseSpec(owner, encoding, LOCALE_PROVIDERS[provider], collate, ctype, locale)


def create_statement(name: str, spec: DatabaseSpec) -> sql.Composed:
    """``CREATE DATABASE`` for ``name`` from ``template0`` (the one template that may change encoding and locale,
    PostgreSQL 18 ``CREATE DATABASE``), every value quoted as an identifier or a literal."""
    parts = [
        sql.SQL('CREATE DATABASE {} WITH OWNER {} TEMPLATE template0 ENCODING {}').format(
            sql.Identifier(name), sql.Identifier(spec.owner), sql.Literal(spec.encoding)
        ),
        sql.SQL('LOCALE_PROVIDER {}').format(sql.SQL(spec.locale_provider)),
        sql.SQL('LC_COLLATE {} LC_CTYPE {}').format(
            sql.Literal(spec.collate), sql.Literal(spec.ctype)
        ),
    ]
    if spec.locale is not None and spec.locale_provider == 'icu':
        parts.append(sql.SQL('ICU_LOCALE {}').format(sql.Literal(spec.locale)))
    if spec.locale is not None and spec.locale_provider == 'builtin':
        parts.append(sql.SQL('BUILTIN_LOCALE {}').format(sql.Literal(spec.locale)))
    return sql.SQL(' ').join(parts)


def create_database(conn: psycopg.Connection[Any], name: str, spec: DatabaseSpec) -> None:
    """Make database ``name`` (``conn`` is autocommit, a superuser, on the maintenance database)."""
    conn.execute(create_statement(name, spec))


def drop_database(conn: psycopg.Connection[Any], name: str) -> None:
    """Drop database ``name`` if it exists, ending sessions that still use it (``WITH (FORCE)``)."""
    conn.execute(sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(sql.Identifier(name)))


def list_databases(conn: psycopg.Connection[Any], prefix: str) -> list[str]:
    """The databases of the server whose name begins with ``prefix``."""
    return [str(r[0]) for r in conn.execute(LIST_DATABASES_SQL, (prefix,))]


def analyse(conn: psycopg.Connection[Any]) -> None:
    """``ANALYZE`` the database ``conn`` is connected to: a restore brings no optimizer statistics for every table
    (PostgreSQL 18 ``pg_restore``)."""
    conn.execute('ANALYZE')


# --- reads of the restored copy -------------------------------------------------------------------------

_ORIGINAL_KEYS: Final = (
    'p.storage_key COLLATE "C" >= \'store/projects/\' AND p.storage_key COLLATE "C" < \'store/projects0\' '
    "AND p.storage_key ~ '^store/projects/[0-9]+/originals/'"
)
SAMPLE_ORIGINALS_SQL: Final = text(
    'SELECT p.storage_key, p.content_sha256 FROM photos p WHERE '  # nosec B608  constants only
    + _ORIGINAL_KEYS
    + ' ORDER BY md5(p.storage_key || :salt) LIMIT :n'
)
"""A spread of the uploaded originals, the same for the same ``salt``: a job statement over the whole table of the
restored scratch copy, never a request."""
ORIGINALS_AFTER_SQL: Final = text(
    'SELECT p.storage_key FROM photos p WHERE p.storage_key COLLATE "C" > :after AND '  # nosec B608  constants only
    + _ORIGINAL_KEYS
    + ' ORDER BY p.storage_key COLLATE "C" LIMIT :n'
)
"""The uploaded originals' keys in key order after ``:after``: a bucket store's presence check pages through them."""


def count_rows(conn: Connection) -> dict[str, int]:
    """The exact row count of every table of the connected database, the same statement the manifest is read with."""
    return runs_repo.read_row_counts(conn)


def sample_originals(conn: Connection, salt: str, limit: int) -> list[tuple[str, bytes | None]]:
    """Up to ``limit`` uploaded originals of the copy as ``(storage key, content SHA-256 or None)``."""
    rows = conn.execute(SAMPLE_ORIGINALS_SQL, {'salt': salt, 'n': limit})
    return [
        (str(r.storage_key), None if r.content_sha256 is None else bytes(r.content_sha256))
        for r in rows
    ]


def originals_after(conn: Connection, after: str, limit: int) -> list[str]:
    """The next ``limit`` uploaded originals' storage keys after ``after`` (``''`` for the first page)."""
    rows = conn.execute(ORIGINALS_AFTER_SQL, {'after': after, 'n': limit})
    return [str(r.storage_key) for r in rows]


def advisory_lock(conn: psycopg.Connection[Any], key: tuple[int, int]) -> None:
    """Take the session advisory lock ``key`` (waits); it lasts until :func:`advisory_unlock` or the session ends."""
    conn.execute('SELECT pg_advisory_lock(%s, %s)', key)


def advisory_unlock(conn: psycopg.Connection[Any], key: tuple[int, int]) -> None:
    conn.execute('SELECT pg_advisory_unlock(%s, %s)', key)
