"""Revision 0054 (offline): its frozen statements and rules match the code that builds a space's index today.

A migration repeats what it needs instead of importing code that may change; these tests prove the copy was
exact when it was written, so an upgraded library holds the same index a new space gets.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.db import vector_ddl, vector_names
from src.db.migrations.schema_0054 import changes
from src.db.queries import vector_index as statements
from src.domain import vector_index
from src.domain.embedding_spaces import VectorIndexSpec


TABLES = [
    vector_ddl.qualified(7, 'item', 'pe_core_l14_336_v1'),
    vector_ddl.qualified(2**31 - 1, 'box', 'a' + 'b' * 40),
    'vec.v3_x_arcface_v1',
]


def test_the_revision_chains_after_the_autovacuum_tuning() -> None:
    module = importlib.import_module('src.db.migrations.versions.0054_vchord_indexes')
    assert module.revision == '0054_vchord_indexes'
    assert module.down_revision == '0053_autovacuum_tuning'


@pytest.mark.parametrize('table', TABLES)
def test_the_index_names_are_the_ones_the_code_builds(table: str) -> None:
    assert changes.index_name(table, 'rq') == vector_names.index_name(table)
    assert changes.index_name(table, 'rs') == vector_names.index_name(table, staging=True)
    assert changes.index_name(table, 'hv').startswith('hv_')
    assert len(changes.index_name(table, 'hv').encode()) <= 63


@pytest.mark.parametrize(
    ('rows', 'dim'), [(0, 1024), (127_999, 512), (957_196, 1024), (3_000_000, 1024), (10**8, 768)]
)
def test_the_spec_and_the_build_are_the_ones_a_new_space_gets(rows: int, dim: int) -> None:
    frozen = changes.vchord_spec(rows, dim)
    assert VectorIndexSpec.model_validate(frozen) == VectorIndexSpec().sized(rows=rows, dim=dim)
    assert changes.target_lists(rows) == vector_index.target_lists(rows)
    table = TABLES[0]
    assert changes.create_vchordrq(table, frozen) == statements.create_index_statement(
        table, VectorIndexSpec.model_validate(frozen)
    )


def test_the_staging_rename_and_the_drops_match_the_build_job() -> None:
    table = TABLES[0]
    assert changes.rename_staging(table) == statements.rename_staging_statement(table)
    assert changes.drop(table, 'rs') == statements.drop_index_statement(table, staging=True)
    assert changes.drop(table, 'rq') == statements.drop_index_statement(table)


def test_the_way_down_rebuilds_revision_0014s_hnsw_index() -> None:
    sql = changes.create_hnsw(TABLES[0])
    assert sql.startswith(f'CREATE INDEX CONCURRENTLY {changes.index_name(TABLES[0], "hv")} ')
    assert 'USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 128)' in sql
    source = Path('src/db/migrations/versions/0014_vector_cutover.py').read_text(encoding='utf-8')
    assert '"m": 16, "ef_construction": 128' in source


@pytest.mark.parametrize('name', ['items', 'public.v1_i_abc', 'vec.v1_i_abc; DROP TABLE x'])
def test_a_table_name_the_code_would_not_build_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match='not a vector table name'):
        changes.create_vchordrq(name, changes.vchord_spec(0, 8))


def test_the_run_mode_check_gains_relist_as_the_model_lists_it() -> None:
    from src.db.models.embeddings import REINDEX_MODES
    from src.services.embedding_spaces.reindex import ReindexMode

    assert changes.MODES_UP == REINDEX_MODES == tuple(m.value for m in ReindexMode)
    drop, add = changes.mode_check(changes.MODES_UP)
    assert drop.endswith('DROP CONSTRAINT ck_embedding_reindex_runs_mode')
    assert "CHECK (mode IN ('build', 'backfill', 'clear', 'relist'))" in add
