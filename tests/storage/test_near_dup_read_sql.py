"""The statements of the near-duplicate reads, as text; no database (the plans are
``tests/db/test_near_dup_keys.py``)."""

from __future__ import annotations

import pytest

from src.db.repos.near_dup import without_vector_sql
from src.db.vector_ddl import VectorDdlError


TABLE = 'vec.v7_i_pe_item_v1'


@pytest.mark.parametrize(
    ('level', 'source', 'order'),
    [('image', 'photos s', ' ORDER BY s.photo_key'), ('item', 'item_state s', '')],
)
def test_the_count_without_vector_probes_by_a_scalar_subquery(
    level: str, source: str, order: str
) -> None:
    sql = without_vector_sql(level, TABLE)
    assert f'FROM {source} WHERE s.project_id = :project' in sql
    assert f'(SELECT 1 FROM {TABLE} v WHERE v.subject_key = ' in sql
    assert f'LIMIT 1) IS NULL{order} LIMIT :cap' in sql
    assert 'EXISTS' not in sql


def test_the_count_without_vector_refuses_a_table_outside_the_vector_schema() -> None:
    with pytest.raises(VectorDdlError):
        without_vector_sql('item', 'public.items; DROP TABLE items')
