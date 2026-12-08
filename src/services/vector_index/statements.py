"""The statements of a space's approximate index (15a section 6.3), built from its ``VectorIndexSpec``.

Nothing here runs a statement. The index is built ``CONCURRENTLY`` after the fill, so the fill never
waits on it and readers and writers are not blocked; the statement "cannot be executed inside a
transaction block" and a failed or killed build "leave[s] behind an invalid index" that still costs
update overhead and that ``IF NOT EXISTS`` would skip, so the job drops it with
``DROP INDEX CONCURRENTLY`` before every retry
(https://www.postgresql.org/docs/18/sql-createindex.html, https://www.postgresql.org/docs/18/sql-dropindex.html).

A (re)build makes the new index under the staging name beside the live one, drops the live one and
renames the staging one into its place (``ALTER INDEX ... RENAME`` takes a ``SHARE UPDATE EXCLUSIVE``
lock, https://www.postgresql.org/docs/18/sql-alterindex.html), so a search always has an index and a
growing space can change its lists without a gap.

VectorChord ``vchordrq`` on ``halfvec`` with ``halfvec_cosine_ops``; the options are TOML inside
``options = $$ ... $$`` (https://vchord.pgsty.com/docs/vchord/usage/indexing/: ``residual_quantization``
and ``rerank_in_table`` at the top, ``lists``, ``spherical_centroids``, ``sampling_factor`` and
``build_threads`` under ``[build.internal]``), written only from the spec's validated fields.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.vector_ddl import SCHEMA
from src.db.vector_names import checked_table, index_name


if TYPE_CHECKING:
    from src.domain.embedding_spaces import VectorIndexSpec


def _flag(value: bool) -> str:
    return 'true' if value else 'false'


def index_options(spec: VectorIndexSpec) -> str:
    """The ``options`` text of a ``vchordrq`` index."""
    return '\n'.join(
        (
            '',
            f'residual_quantization = {_flag(spec.residual_quantization)}',
            f'rerank_in_table = {_flag(spec.rerank_in_table)}',
            '[build.internal]',
            f'lists = [{int(spec.lists)}]',
            f'spherical_centroids = {_flag(spec.spherical_centroids)}',
            f'sampling_factor = {int(spec.sampling_factor)}',
            f'build_threads = {int(spec.build_threads)}',
        )
    )


def create_index_statement(qualified_name: str, spec: VectorIndexSpec) -> str:
    """Build the table's index concurrently under the staging name."""
    table = checked_table(qualified_name)
    return (
        f'CREATE INDEX CONCURRENTLY {index_name(table, staging=True)} ON {table} '  # nosec B608  validated names, validated settings
        f'USING {spec.method} (embedding {spec.operator_class}) '
        f'WITH (options = $${index_options(spec)}\n$$)'
    )


def drop_index_statement(qualified_name: str, *, staging: bool = False) -> str:
    return (
        f'DROP INDEX CONCURRENTLY IF EXISTS {SCHEMA}.{index_name(qualified_name, staging=staging)}'
    )


def rename_staging_statement(qualified_name: str) -> str:
    """Give the freshly built staging index the live name (after the live one was dropped)."""
    staging = index_name(qualified_name, staging=True)
    return f'ALTER INDEX {SCHEMA}.{staging} RENAME TO {index_name(qualified_name)}'


def index_state_query(qualified_name: str, *, staging: bool = False) -> str:
    """One row ``(indisvalid, indisready)`` of the table's index, or none when it does not exist."""
    name = index_name(qualified_name, staging=staging)
    return (
        'SELECT i.indisvalid, i.indisready FROM pg_index i '  # nosec B608  validated names
        f"WHERE i.indexrelid = to_regclass('{SCHEMA}.{name}')"
    )
