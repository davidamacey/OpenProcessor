"""The size estimate of a new space (src/services/embedding_spaces/capacity.py): table plus vchordrq codes."""

from __future__ import annotations

import pytest

from src.services.embedding_spaces import capacity


def test_the_estimate_is_the_halfvec_table_and_the_vchordrq_codes() -> None:
    """957,196 PE vectors measured 2.73 GB of table and 0.204 GB of rerank-in-table index
    (docs/research/vector_index_vectorchord.md section 3); the estimate lands within 10 % of 2.93 GB."""
    estimate = capacity.bytes_estimate(957_196, 1024)
    assert 0.9 * 2.93e9 <= estimate <= 1.1 * 2.93e9


def test_the_index_part_is_a_small_share_of_the_table() -> None:
    table = capacity.table_bytes(1_000_000, 1024)
    codes = capacity.index_bytes(1_000_000, 1024)
    assert codes < table / 10


@pytest.mark.parametrize(('docs', 'dim'), [(0, 1024), (10, 512), (10_000_000, 1024)])
def test_the_estimate_grows_linearly_with_the_rows(docs: int, dim: int) -> None:
    assert capacity.bytes_estimate(docs, dim) == capacity.table_bytes(
        docs, dim
    ) + capacity.index_bytes(docs, dim)
    assert capacity.bytes_estimate(2 * docs, dim) == 2 * capacity.bytes_estimate(docs, dim)
