"""What each vector reader returns, pinned from the documents alone (not from any reader's code).

The expectations are computed here from the seeded float32 vectors, so the same tests hold for
the reader that asked for ``_source`` and for the one that asks for ``docvalue_fields``.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from src.services.curation.selection.pool_fetch import fetch_pool_embeddings
from tests.curation.vector_os_fake import VectorOS, random_docs


FIELD = 'pe_embedding'


async def _zero_count(**_kw: Any) -> dict[str, int]:
    return {'count': 0}


def _with_vector(docs: list[tuple[str, dict[str, Any]]]) -> dict[str, np.ndarray]:
    return {i: f[FIELD] for i, f in docs if FIELD in f}


@pytest.mark.asyncio
async def test_pool_fetch_returns_every_vector_and_truncates_past_the_cap() -> None:
    docs = random_docs(40, seed=2)
    want = _with_vector(docs)
    ids, matrix, truncated = await fetch_pool_embeddings(
        cast('Any', VectorOS(docs)), 'i', {'match_all': {}}, cap=1000, embedding_field=FIELD
    )
    assert not truncated
    assert sorted(ids) == sorted(want)
    by_id = dict(zip(ids, matrix, strict=True))
    assert all(np.array_equal(by_id[i], want[i]) for i in want)

    # the count says the pool fits, the read finds more: it stops with the first `cap` ids
    liar = VectorOS(docs)
    liar.count = _zero_count  # type: ignore[method-assign]
    ids, matrix, truncated = await fetch_pool_embeddings(
        cast('Any', liar), 'i', {'match_all': {}}, cap=5, embedding_field=FIELD
    )
    assert truncated
    assert len(ids) == 5
    assert matrix.shape == (0, 0)
