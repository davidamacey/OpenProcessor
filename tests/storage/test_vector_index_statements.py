"""The index statements of a space's vector table and the registry's index spec (15a section 6.3)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.db import vector_ddl
from src.domain.embedding_spaces import Target, VectorIndexSpec
from src.services.vector_index import statements


TABLE = vector_ddl.qualified(7, 'item', 'pe_core_l14_336_v1')
LONGEST = vector_ddl.qualified(2**31 - 1, 'item', 'a' + 'b' * 40)


def test_the_create_statement_is_a_concurrent_hnsw_build_on_halfvec() -> None:
    sql = statements.create_index_statement(TABLE, VectorIndexSpec())
    assert sql.startswith('CREATE INDEX CONCURRENTLY hv_v7_i_pe_core_l14_336_v1_')
    assert f' ON {TABLE} USING hnsw (embedding halfvec_cosine_ops) ' in sql
    assert sql.endswith('WITH (m = 16, ef_construction = 128)')


def test_an_index_name_fits_the_63_byte_limit_and_differs_per_table() -> None:
    names = {statements.index_name(t) for t in (TABLE, LONGEST)}
    assert len(names) == 2
    assert all(len(n.encode()) <= 63 for n in names)


@pytest.mark.parametrize(
    'name', ['items', 'vec.items', 'vec.v1_z_abc', 'vec.v1_i_abc; DROP TABLE x', 'public.v1_i_abc']
)
def test_a_name_that_vector_ddl_would_not_build_is_refused(name: str) -> None:
    with pytest.raises(vector_ddl.VectorDdlError):
        statements.checked_table(name)


def test_the_face_space_code_is_a_legal_table_name() -> None:
    assert statements.checked_table('vec.v1_x_abc') == 'vec.v1_x_abc'


def test_the_drop_and_state_statements_name_the_same_index() -> None:
    name = statements.index_name(TABLE)
    assert statements.drop_index_statement(TABLE) == f'DROP INDEX CONCURRENTLY IF EXISTS vec.{name}'
    assert f"to_regclass('vec.{name}')" in statements.index_state_query(TABLE)


def test_the_spec_refuses_what_pgvector_would_refuse() -> None:
    with pytest.raises(ValueError, match='m'):
        VectorIndexSpec(m=1)
    with pytest.raises(ValueError, match='extra'):
        VectorIndexSpec.model_validate({'method': 'hnsw', 'lists': 100})


def test_the_migration_spells_the_four_target_codes_as_vector_ddl_does() -> None:
    source = Path('src/db/migrations/versions/0014_vector_cutover.py').read_text()
    case = dict(re.findall(r"WHEN '(\w+)' THEN '(\w)'", source))
    case['item_text'] = re.search(r"ELSE '(\w)'", source).group(1)  # type: ignore[union-attr]
    # 0019 adds the face target (code x) and chapter 14 the video-frame target (code v) after this revision:
    # neither makes a vector table in a migration
    later = (Target.FACE, Target.VIDEO_FRAME)
    known = {t: c for t, c in vector_ddl.TARGET_CODES.items() if t not in later}
    assert case == {t.value: c for t, c in known.items()}
    assert set(case) == {t.value for t in Target} - {t.value for t in later}
