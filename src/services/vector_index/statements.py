"""The statements of a space's approximate index (15a section 6.3), built from its ``VectorIndexSpec``.

Nothing here runs a statement. The index is built ``CONCURRENTLY`` after the fill, so the fill never
waits on it and readers and writers are not blocked; the statement "cannot be executed inside a
transaction block" and a failed or killed build "leave[s] behind an invalid index" that still costs
update overhead and that ``IF NOT EXISTS`` would skip, so the job drops it with
``DROP INDEX CONCURRENTLY`` before every retry
(https://www.postgresql.org/docs/18/sql-createindex.html, https://www.postgresql.org/docs/18/sql-dropindex.html).
HNSW on ``halfvec`` with ``halfvec_cosine_ops`` and ``m`` / ``ef_construction`` as given
(https://github.com/pgvector/pgvector, "HNSW"; gate B's sweep: m 16, ef_construction 128).
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

from src.db.vector_ddl import MAX_TABLE_NAME, SCHEMA, VectorDdlError


if TYPE_CHECKING:
    from src.domain.embedding_spaces import VectorIndexSpec


_TABLE = re.compile(rf'^{SCHEMA}\.(v\d+_[ibft]_[a-z][a-z0-9_]{{2,47}})$')


def checked_table(qualified_name: str) -> str:
    """The qualified table name when it has the form ``vector_ddl.qualified`` builds, else refused.

    A stored ``embedding_spaces.vector_table`` reaches a statement only through this check."""
    if not _TABLE.fullmatch(qualified_name):
        raise VectorDdlError(f'not a vector table name: {qualified_name!r}')
    return qualified_name


def index_name(qualified_name: str) -> str:
    """``hv_<table>`` cut to 63 bytes with a digest of the full name, so two tables never collide."""
    bare = _TABLE.fullmatch(checked_table(qualified_name))
    assert bare is not None
    table = bare.group(1)
    digest = hashlib.sha256(table.encode()).hexdigest()[:6]
    return f'hv_{table[: MAX_TABLE_NAME - 4 - 7]}_{digest}'


def create_index_statement(qualified_name: str, spec: VectorIndexSpec) -> str:
    table = checked_table(qualified_name)
    return (
        f'CREATE INDEX CONCURRENTLY {index_name(table)} ON {table} '  # nosec B608  validated names, int settings
        f'USING {spec.method} (embedding {spec.operator_class}) '
        f'WITH (m = {int(spec.m)}, ef_construction = {int(spec.ef_construction)})'
    )


def drop_index_statement(qualified_name: str) -> str:
    return f'DROP INDEX CONCURRENTLY IF EXISTS {SCHEMA}.{index_name(qualified_name)}'


def index_state_query(qualified_name: str) -> str:
    """One row ``(indisvalid, indisready)`` of the table's index, or none when it does not exist."""
    return (
        'SELECT i.indisvalid, i.indisready FROM pg_index i '  # nosec B608  validated names
        f"WHERE i.indexrelid = to_regclass('{SCHEMA}.{index_name(qualified_name)}')"
    )
