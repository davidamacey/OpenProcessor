"""The statements and numbers of revision 0054, frozen as they were written.

A migration must not import application code that may change, so the index names, the two index bodies and
the lists rule are repeated here; ``tests/storage/test_vchord_migration_offline.py`` compares each with the code
that builds a space's index today (``src/db/vector_names.py``, ``src/services/vector_index/statements.py``,
``src/domain/vector_index.py``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re


SCHEMA = 'vec'
MAX_NAME = 63
TABLE_PATTERN = re.compile(rf'^{SCHEMA}\.(v\d+_[a-z]_[a-z][a-z0-9_]{{2,47}})$')

#: The spec revision 0014 wrote for every space (pgvector HNSW, gate B's settings).
HNSW_SPEC = {
    'method': 'hnsw',
    'operator_class': 'halfvec_cosine_ops',
    'm': 16,
    'ef_construction': 128,
}
BUILD_THREADS = 8
SAMPLE_BUDGET_BYTES = 1 << 30
MIN_SAMPLING_FACTOR = 64
MAX_SAMPLING_FACTOR = 256

#: The spaces whose table may hold an index: every space with a table name.
SPACES_SQL = (
    'SELECT s.id, s.vector_table, s.dim, GREATEST(COALESCE(c.reltuples, 0), 0)::bigint AS rows '
    'FROM embedding_spaces s LEFT JOIN pg_class c ON c.oid = to_regclass(s.vector_table) '
    'ORDER BY s.vector_table'
)
SET_SPEC_SQL = 'UPDATE embedding_spaces SET vector_index = CAST(:spec AS jsonb) WHERE id = :id'
INDEX_EXISTS_SQL = 'SELECT to_regclass(:name) IS NOT NULL'
INDEX_VALID_SQL = (
    'SELECT i.indisvalid AND i.indisready FROM pg_index i WHERE i.indexrelid = to_regclass(:name)'
)
LOCK_TIMEOUT = '60s'

#: A ``relist`` run rebuilds only the index of a ready space (src/services/embedding_spaces/reindex.py).
MODE_CHECK = 'ck_embedding_reindex_runs_mode'
MODES_UP = ('build', 'backfill', 'clear', 'relist')
MODES_DOWN = ('build', 'backfill', 'clear')
DROP_RELIST_RUNS_SQL = "DELETE FROM embedding_reindex_runs WHERE mode = 'relist'"


def mode_check(modes: tuple[str, ...]) -> tuple[str, str]:
    """Drop and re-add the run-mode check with ``modes`` (the table holds one row per run: small)."""
    listed = ', '.join(f"'{m}'" for m in modes)
    return (
        f'ALTER TABLE embedding_reindex_runs DROP CONSTRAINT {MODE_CHECK}',
        f'ALTER TABLE embedding_reindex_runs ADD CONSTRAINT {MODE_CHECK} CHECK (mode IN ({listed}))',
    )


def _bare(table: str) -> str:
    found = TABLE_PATTERN.fullmatch(table)
    if found is None:
        msg = f'not a vector table name: {table!r}'
        raise ValueError(msg)
    return found.group(1)


def index_name(table: str, prefix: str) -> str:
    """``<prefix>_<table>`` cut to 63 bytes with a digest (``hv`` HNSW, ``rq`` vchordrq, ``rs`` staging)."""
    bare = _bare(table)
    digest = hashlib.sha256(bare.encode()).hexdigest()[:6]
    return f'{prefix}_{bare[: MAX_NAME - 4 - 7]}_{digest}'


def target_lists(rows: int) -> int:
    """Immich's ``targetListCount``."""
    if rows < 128_000:
        return 1
    if rows < 2_048_000:
        return 1 << (rows // 1000).bit_length()
    return 1 << (math.isqrt(rows).bit_length() + 1)


def sampling_factor(lists: int, dim: int) -> int:
    fits = SAMPLE_BUDGET_BYTES // max(1, lists * dim * 4)
    return max(MIN_SAMPLING_FACTOR, min(MAX_SAMPLING_FACTOR, fits))


def vchord_spec(rows: int, dim: int) -> dict[str, object]:
    lists = target_lists(rows)
    return {
        'method': 'vchordrq',
        'operator_class': 'halfvec_cosine_ops',
        'lists': lists,
        'sampling_factor': sampling_factor(lists, dim),
        'residual_quantization': True,
        'rerank_in_table': True,
        'spherical_centroids': True,
        'build_threads': BUILD_THREADS,
    }


def spec_json(spec: dict[str, object]) -> str:
    return json.dumps(spec, sort_keys=True)


def create_vchordrq(table: str, spec: dict[str, object]) -> str:
    """The vchordrq build of ``src/services/vector_index/statements.py`` under the staging name."""
    _bare(table)
    options = '\n'.join(
        (
            '',
            f'residual_quantization = {str(spec["residual_quantization"]).lower()}',
            f'rerank_in_table = {str(spec["rerank_in_table"]).lower()}',
            '[build.internal]',
            f'lists = [{int(str(spec["lists"]))}]',
            f'spherical_centroids = {str(spec["spherical_centroids"]).lower()}',
            f'sampling_factor = {int(str(spec["sampling_factor"]))}',
            f'build_threads = {int(str(spec["build_threads"]))}',
        )
    )
    return (
        f'CREATE INDEX CONCURRENTLY {index_name(table, "rs")} ON {table} '  # nosec B608  validated names
        f'USING vchordrq (embedding halfvec_cosine_ops) WITH (options = $${options}\n$$)'
    )


def create_hnsw(table: str) -> str:
    """The HNSW build revision 0014's code made (``hv_``), for the way down."""
    return (
        f'CREATE INDEX CONCURRENTLY {index_name(table, "hv")} ON {table} '  # nosec B608  validated names
        f'USING hnsw (embedding halfvec_cosine_ops) WITH (m = {HNSW_SPEC["m"]}, '
        f'ef_construction = {HNSW_SPEC["ef_construction"]})'
    )


def drop(table: str, prefix: str) -> str:
    return f'DROP INDEX CONCURRENTLY IF EXISTS {SCHEMA}.{index_name(table, prefix)}'


def rename_staging(table: str) -> str:
    return f'ALTER INDEX {SCHEMA}.{index_name(table, "rs")} RENAME TO {index_name(table, "rq")}'
