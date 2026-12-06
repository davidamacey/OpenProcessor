"""How big would a new vector space be, and is that a sensible size to start?

A new space stores one ``halfvec(dim)`` row per subject and a VectorChord ``vchordrq`` index that keeps only the
quantized codes and reranks from the table (``rerank_in_table``). The estimate is the two, from what 957,196 PE
vectors (1,024 dimensions) measured (docs/research/vector_index_vectorchord.md section 3): a table of 2.73 GB, about
``2 * dim + 800`` bytes per row with tuple and page overhead, and an index of 0.204 GB, about ``dim / 8 + 85`` bytes
per row (one RaBitQ bit per dimension plus its factors and the list pages). Unlike pgvector's HNSW graph the index
need not sit in memory to be served, so no memory ceiling applies; the build's own memory is bounded by
:func:`src.domain.vector_index.sampling_factor`. The target's subject count comes from the summaries
(:func:`src.db.repos.reindex_reads.count_subjects`, 15b row 78), so asking costs no scan. There is no free-space
check: PostgreSQL offers no SQL read of the free disk and refuses a write itself when the volume is full (fix log
``plan_review_1119/fixlog_ch2.md``). It fails closed: a count that cannot be read refuses the start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from src.db.repos.reindex_reads import count_subjects
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError


if TYPE_CHECKING:
    import uuid

    from src.domain.embedding_spaces import Target

BYTES_PER_HALF = 2
TABLE_ROW_OVERHEAD = 800
INDEX_ROW_OVERHEAD = 85


class SpaceCapacity(Protocol):
    async def doc_count(self, target: Target) -> int: ...


def table_bytes(docs: int, dim: int) -> int:
    return docs * (dim * BYTES_PER_HALF + TABLE_ROW_OVERHEAD)


def index_bytes(docs: int, dim: int) -> int:
    return docs * (dim // 8 + INDEX_ROW_OVERHEAD)


def bytes_estimate(docs: int, dim: int) -> int:
    return table_bytes(docs, dim) + index_bytes(docs, dim)


async def require_room(capacity: SpaceCapacity, target: Target, dim: int) -> int:
    """The estimated bytes of the new space's vectors; ``embedding_capacity_unknown`` when the
    count cannot be read."""
    try:
        return bytes_estimate(await capacity.doc_count(target), dim)
    except Exception as exc:  # fail closed: an unanswered question is a refusal
        raise EmbeddingSpaceError(
            'embedding_capacity_unknown', f'cannot read the subject count: {exc}'
        ) from exc


class RecordCapacity:
    """``SpaceCapacity`` over the project's summaries."""

    def __init__(self, project_id: uuid.UUID) -> None:
        self._project = project_id

    async def doc_count(self, target: Target) -> int:
        async with async_session_factory()() as session, project_tx(session, self._project):
            return await count_subjects(session, self._project, target)
