"""The statements of revision 0057, frozen as they were written.

A vector table (``src/db/vector_ddl.py``) is read under forced row-level security whose policy tests the row's
``project_id``. A probe of the primary key alone (``subject_key``) must then visit the heap for every key to read
the project, so the key test of the pool count and the search coverage count (``vector_search.count_filtered``) was
an index scan of one heap row per candidate. With ``project_id`` carried as a non-key column of the key
(``PRIMARY KEY (subject_key) INCLUDE (project_id)``) the policy and the probe are answered from the index: an
index-only scan (PostgreSQL 18 "Index-Only Scans and Covering Indexes": every column the query references,
including those of the row security policy, must be in the index). The key stays unique on ``subject_key`` alone.

Each table's key is swapped without blocking writes for longer than the swap itself: the covering unique index is
built concurrently under a staging name, checked valid, then one ``ALTER TABLE`` drops the old key and adds the
new one ``USING INDEX``, which renames the index to the key's name (PostgreSQL 18 ALTER TABLE, "ADD
table_constraint_using_index"; the documented example swaps a primary key this way). The swap takes an ACCESS
EXCLUSIVE lock for a catalogue change only (``subject_key`` is already NOT NULL), bounded by ``lock_timeout``.
"""

from __future__ import annotations

import hashlib
import re


SCHEMA = 'vec'
MAX_NAME = 63
LOCK_TIMEOUT = '60s'
_BARE = re.compile(r'^v\d+_[a-z]_[a-z][a-z0-9_]{2,47}$')
_KEY_NAME = re.compile(r'^[a-z0-9_]{1,63}$')

#: Every vector table's primary key, and whether it already carries non-key columns (``indnatts`` counts the
#: key and the included columns, ``indnkeyatts`` the key only). Read from the catalogue, so a table of a failed
#: or still filling space is changed too.
KEYS_SQL = (
    'SELECT c.relname AS table_name, k.conname AS key_name, x.indnatts > x.indnkeyatts AS covered '
    'FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid JOIN pg_index x ON x.indexrelid = k.conindid '
    "WHERE c.relnamespace = 'vec'::regnamespace AND k.contype = 'p' ORDER BY c.relname"
)
INDEX_VALID_SQL = (
    'SELECT i.indisvalid AND i.indisready FROM pg_index i WHERE i.indexrelid = to_regclass(:name)'
)


def _checked(table: str, key: str) -> tuple[str, str]:
    if not _BARE.fullmatch(table) or not _KEY_NAME.fullmatch(key):
        msg = f'not a vector table and key: {table!r} {key!r}'
        raise ValueError(msg)
    return table, key


def staging_name(table: str) -> str:
    """``kc_<table>`` cut to 63 bytes with a digest: the covering index before it takes the key's name."""
    digest = hashlib.sha256(table.encode()).hexdigest()[:6]
    return f'kc_{table[: MAX_NAME - 3 - 7]}_{digest}'


def drop_staging(table: str) -> str:
    """A failed build's INVALID leftover goes first."""
    return f'DROP INDEX CONCURRENTLY IF EXISTS {SCHEMA}.{staging_name(table)}'


def create_staging(table: str, *, covered: bool) -> str:
    """The unique index on ``subject_key``, with ``project_id`` carried (``covered``) or without it (the way down)."""
    _checked(table, 'k')
    carried = ' INCLUDE (project_id)' if covered else ''
    return (
        f'CREATE UNIQUE INDEX CONCURRENTLY {staging_name(table)} '
        f'ON {SCHEMA}.{table} (subject_key){carried}'
    )


def swap_key(table: str, key: str) -> str:
    """The old key out and the staging index in as the key, under the key's own name."""
    _checked(table, key)
    return (
        f'ALTER TABLE {SCHEMA}.{table} DROP CONSTRAINT {key}, '
        f'ADD CONSTRAINT {key} PRIMARY KEY USING INDEX {staging_name(table)}'
    )
