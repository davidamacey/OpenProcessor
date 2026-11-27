"""SQL and settings the VectorChord adapter generates, and its place in the runner (no database)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from scripts.bench.vectordb import run
from scripts.bench.vectordb.adapters.pgvector import PgvectorAdapter
from scripts.bench.vectordb.adapters.vchord import VchordAdapter, immich_lists_for, lists_for
from scripts.bench.vectordb.arms import ARMS
from scripts.bench.vectordb.vdb_lib import FilterSpec


VECTOR = np.zeros(4, dtype=np.float32)


class FakeConn:
    def __init__(self) -> None:
        self.sql: list[tuple[str, Any]] = []

    def execute(self, sql: str, args: Any = None) -> FakeConn:
        self.sql.append((sql, args))
        return self

    def fetchall(self) -> list[tuple[int]]:
        return [(1,), (2,)]


def _with_rows(rows: int, **arm: Any) -> VchordAdapter:
    adapter = _adapter(**arm)
    adapter.rows = rows
    return adapter


def _adapter(**arm: Any) -> VchordAdapter:
    return VchordAdapter({'store': 'vchord', 'half': True, **arm}, '127.0.0.1:4707')


@pytest.mark.parametrize(
    ('rows', 'lists'),
    [
        (50_000, []),
        (100_000, [200]),
        (957_196, [1914]),
        (1_999_999, [4000]),
        (2_000_000, [8485]),
        (10_000_000, [18974]),
        (50_000_000, [84853]),
    ],
)
def test_lists_follow_the_documented_rows_table(rows: int, lists: list[int]) -> None:
    assert lists_for(rows) == lists


@pytest.mark.parametrize(
    ('rows', 'lists'),
    [
        (50_000, 1),
        (127_999, 1),
        (128_000, 256),
        (957_196, 1024),
        (2_047_999, 2048),
        (2_048_000, 4096),
        (10_000_000, 8192),
        (100_000_000, 32768),
    ],
)
def test_immich_lists_match_its_target_list_count(rows: int, lists: int) -> None:
    assert immich_lists_for(rows) == [lists]


def test_immich_grid_holds_its_probe_count_at_957k_rows() -> None:
    """Immich searches ceil(lists / 8) probes: 128 of the 1,024 lists."""
    assert {'probes': -(-immich_lists_for(957_196)[0] // 8)} in ARMS['vchord_immich']['grid']


def test_immich_arm_index_has_its_options_and_no_residual_quantization() -> None:
    arm = ARMS['vchord_immich']
    adapter = VchordAdapter(arm, '127.0.0.1:4707')
    adapter.rows = 957_196
    sql = adapter.index_sql()
    assert 'residual_quantization = false' in sql
    assert 'lists = [1024]' in sql
    assert 'sampling_factor = 1024' in sql
    assert 'spherical_centroids = true' in sql


def test_docs_arm_index_has_residual_quantization_and_the_docs_lists() -> None:
    adapter = VchordAdapter(ARMS['vchord_docs'], '127.0.0.1:4707')
    adapter.rows = 957_196
    sql = adapter.index_sql()
    assert 'residual_quantization = true' in sql
    assert 'lists = [1914]' in sql
    assert 'sampling_factor' not in sql


def test_cosine_index_uses_residual_quantization_and_spherical_centroids() -> None:
    sql = _with_rows(957_196).index_sql()
    assert sql.startswith(
        'CREATE INDEX vchordrq_idx ON items USING vchordrq (embedding halfvec_cosine_ops)'
    )
    assert 'residual_quantization = true' in sql
    assert 'spherical_centroids = true' in sql
    assert 'lists = [1914]' in sql


def test_small_tables_are_not_partitioned() -> None:
    assert 'lists = []' in _with_rows(1000).index_sql()


def test_arm_can_set_the_lists_and_turn_residual_quantization_off() -> None:
    sql = _with_rows(10, lists=[800, 640000], residual_quantization=False).index_sql()
    assert 'lists = [800, 640000]' in sql
    assert 'residual_quantization = false' in sql


def test_session_setup_has_no_hnsw_settings() -> None:
    adapter = _adapter()
    assert adapter.session_sql() == []
    assert 'hnsw.iterative_scan = relaxed_order' in ' '.join(
        PgvectorAdapter({}, 'h:1').session_sql()
    )


def test_extension_is_created_with_cascade() -> None:
    assert VchordAdapter.extension_sql == 'CREATE EXTENSION IF NOT EXISTS vchord CASCADE'
    assert PgvectorAdapter.extension_sql == 'CREATE EXTENSION IF NOT EXISTS vector'


def test_search_sets_probes_and_epsilon_once_per_change() -> None:
    adapter, conn = _adapter(), FakeConn()
    adapter.local.c = conn
    flt = FilterSpec('none')
    adapter.search(VECTOR, 10, flt, {'probes': 40, 'epsilon': 1.9})
    adapter.search(VECTOR, 10, flt, {'probes': 40, 'epsilon': 1.9})
    adapter.search(VECTOR, 10, flt, {'probes': 80, 'epsilon': 1.9})
    sets = [s for s, _ in conn.sql if s.startswith('SET')]
    assert sets == [
        "SET vchordrq.probes = '40'",
        'SET vchordrq.epsilon = 1.9',
        "SET vchordrq.probes = '80'",
        'SET vchordrq.epsilon = 1.9',
    ]
    selects = [s for s, _ in conn.sql if s.startswith('SELECT')]
    assert selects[0] == 'SELECT id FROM items ORDER BY embedding <=> %s::halfvec LIMIT 10'


def test_prefilter_arm_turns_the_documented_setting_on_for_every_session() -> None:
    assert _adapter(prefilter=True).session_sql() == ['SET vchordrq.prefilter = on']


def test_filtered_search_keeps_the_pgvector_where_clause() -> None:
    adapter, conn = _adapter(), FakeConn()
    adapter.local.c = conn
    adapter.search(VECTOR, 10, FilterSpec('p', eq=(('project', 3),)), {'probes': 20})
    assert any('WHERE project = %s ORDER BY embedding <=> %s::halfvec' in s for s, _ in conn.sql)


def test_unpartitioned_index_searches_with_empty_probes() -> None:
    adapter, conn = _adapter(), FakeConn()
    adapter.rows = 1000
    adapter.index_sql()
    adapter.local.c = conn
    adapter.search(VECTOR, 10, FilterSpec('none'), {'probes': 20})
    assert ("SET vchordrq.probes = ''", None) in conn.sql


def test_runner_lists_the_candidate_and_builds_its_adapter() -> None:
    assert run.ADAPTERS['vchord'] == (
        'scripts.bench.vectordb.adapters.vchord',
        'VchordAdapter',
    )
    arms = {n: a for n, a in ARMS.items() if a['store'] == 'vchord'}
    assert {
        'vchord_immich',
        'vchord_immich_prefilter',
        'vchord_docs',
        'vchord_docs_prefilter',
    } <= set(arms)
    for name, arm in arms.items():
        assert arm['half'] is True
        assert all('probes' in p for p in arm['grid']), name
        assert arm.get('prefilter', False) == name.endswith('_prefilter')
        assert isinstance(run.make_adapter(name, '127.0.0.1:4707'), VchordAdapter)


def test_orchestrator_knows_the_service_and_its_port() -> None:
    from scripts.bench.vectordb import orchestrate

    assert orchestrate.SERVICES['vchord'][:2] == ('vchord', '127.0.0.1:4707')
