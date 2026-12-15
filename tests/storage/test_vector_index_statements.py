"""The index statements of a space's vector table and the registry's index spec (15a section 6.3)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.db import vector_ddl, vector_names
from src.db.queries import vector_index as statements
from src.domain.embedding_spaces import Target, VectorIndexSpec


TABLE = vector_ddl.qualified(7, 'item', 'pe_core_l14_336_v1')
LONGEST = vector_ddl.qualified(2**31 - 1, 'item', 'a' + 'b' * 40)


def test_the_create_statement_is_a_concurrent_vchordrq_build_on_halfvec() -> None:
    """``halfvec_cosine_ops`` for the ``<=>`` the searches order by, the cosine options the vchord docs
    recommend (residual quantization, spherical centroids), the vectors reranked from the table, and the
    lists and samples of the spec, built under the staging name and renamed into place."""
    spec = VectorIndexSpec(lists=1024, sampling_factor=256, build_threads=8)
    sql = statements.create_index_statement(TABLE, spec)
    staging = vector_names.index_name(TABLE, staging=True)
    assert sql.startswith(f'CREATE INDEX CONCURRENTLY {staging} ON {TABLE} ')
    assert ' USING vchordrq (embedding halfvec_cosine_ops) ' in sql
    options = sql.split('WITH (options = $$', 1)[1].removesuffix('$$)')
    assert options.splitlines() == [
        '',
        'residual_quantization = true',
        'rerank_in_table = true',
        '[build.internal]',
        'lists = [1024]',
        'spherical_centroids = true',
        'sampling_factor = 256',
        'build_threads = 8',
    ]


def test_the_spec_options_are_written_from_validated_fields_only() -> None:
    sql = statements.create_index_statement(
        TABLE, VectorIndexSpec(residual_quantization=False, rerank_in_table=False, lists=1)
    )
    assert 'residual_quantization = false' in sql
    assert 'rerank_in_table = false' in sql
    assert 'lists = [1]' in sql


def test_the_swap_renames_the_staging_index_after_the_live_one_is_dropped() -> None:
    live = vector_names.index_name(TABLE)
    staging = vector_names.index_name(TABLE, staging=True)
    assert statements.drop_index_statement(TABLE) == f'DROP INDEX CONCURRENTLY IF EXISTS vec.{live}'
    assert statements.drop_index_statement(TABLE, staging=True) == (
        f'DROP INDEX CONCURRENTLY IF EXISTS vec.{staging}'
    )
    assert statements.rename_staging_statement(TABLE) == (
        f'ALTER INDEX vec.{staging} RENAME TO {live}'
    )


def test_an_index_name_fits_the_63_byte_limit_and_differs_per_table_and_role() -> None:
    names = {vector_names.index_name(t, staging=s) for t in (TABLE, LONGEST) for s in (False, True)}
    assert len(names) == 4
    assert all(len(n.encode()) <= 63 for n in names)
    assert vector_names.index_name(TABLE).startswith('rq_v7_i_pe_core_l14_336_v1_')


def test_the_spec_is_sized_from_the_rows_and_the_dimension() -> None:
    spec = VectorIndexSpec().sized(rows=1_000_000, dim=1024)
    assert (spec.lists, spec.sampling_factor) == (1024, 256)
    big = VectorIndexSpec().sized(rows=10_000_000, dim=1024)
    assert (big.lists, big.sampling_factor) == (8192, 64)
    assert VectorIndexSpec().sized(rows=5_000, dim=512).lists == 1


@pytest.mark.parametrize(
    'name', ['items', 'vec.items', 'vec.v1_z_abc', 'vec.v1_i_abc; DROP TABLE x', 'public.v1_i_abc']
)
def test_a_name_that_vector_ddl_would_not_build_is_refused(name: str) -> None:
    with pytest.raises(vector_ddl.VectorDdlError):
        vector_names.checked_table(name)


def test_the_face_space_code_is_a_legal_table_name() -> None:
    assert vector_names.checked_table('vec.v1_x_abc') == 'vec.v1_x_abc'


def test_the_state_query_reads_the_live_index() -> None:
    name = vector_names.index_name(TABLE)
    assert f"to_regclass('vec.{name}')" in statements.index_state_query(TABLE)
    staging = vector_names.index_name(TABLE, staging=True)
    assert f"to_regclass('vec.{staging}')" in statements.index_state_query(TABLE, staging=True)


def test_the_spec_refuses_what_vchordrq_would_refuse() -> None:
    with pytest.raises(ValueError, match='lists'):
        VectorIndexSpec(lists=0)
    with pytest.raises(ValueError, match='sampling_factor'):
        VectorIndexSpec(sampling_factor=2048)
    with pytest.raises(ValueError, match='extra'):
        VectorIndexSpec.model_validate({'method': 'vchordrq', 'm': 16})
    with pytest.raises(ValueError, match='method'):
        VectorIndexSpec.model_validate({'method': 'hnsw'})


def test_the_migration_spells_the_four_target_codes_as_vector_ddl_does() -> None:
    source = Path('src/db/migrations/versions/0014_vector_cutover.py').read_text()
    case = dict(re.findall(r"WHEN '(\w+)' THEN '(\w)'", source))
    else_code = re.search(r"ELSE '(\w)'", source)
    assert else_code is not None
    case['item_text'] = else_code.group(1)
    # 0019 adds the face target (code x), chapter 14 the video-frame target (code v) and plan 14 the video-track
    # target (code k) after this revision: none makes a vector table in a migration
    later = (Target.FACE, Target.VIDEO_FRAME, Target.VIDEO_TRACK)
    known = {t: c for t, c in vector_ddl.TARGET_CODES.items() if t not in later}
    assert case == {t.value: c for t, c in known.items()}
    assert set(case) == {t.value for t in Target} - {t.value for t in later}
