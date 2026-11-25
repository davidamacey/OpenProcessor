"""The phrase vectors of a document revision: every phrase encoded once by the text tower of the library's
frame space, before any database session opens.

The tower is the one library search uses (:func:`src.services.library.search.encode_query_text`), so a
space whose text model this deployment cannot encode is refused the same way (``EmbeddingSpaceError``),
and the build then writes nothing. The encoder is a worker-side :class:`~src.clients.pe_encoder.PEEncoder`
over a routed Triton pool that lives for the encoding only.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import numpy as np

from src.clients.pe_encoder import PEEncoder
from src.services.library.search import encode_query_text
from src.services.serving_router import open_routed_pool


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from src.domain.embedding_spaces import ResolvedSpace
    from src.schemas.curation.meaning_set import MeaningSetBody


class TextModelNotReadyError(RuntimeError):
    """Triton's text model does not answer yet: the build waits for the next run."""


class PhraseShapeError(RuntimeError):
    """A phrase vector has not the dimension of the space (the encoder and the space disagree)."""


def phrases_of(body: MeaningSetBody) -> list[str]:
    """Every distinct phrase and contrast phrase of the document, in document order."""
    seen: dict[str, None] = {}
    for m in body.meanings:
        for text in (*m.phrases, *m.contrast_phrases):
            seen.setdefault(text)
    return list(seen)


@asynccontextmanager
async def text_encoder() -> AsyncIterator[PEEncoder]:
    """A text encoder over a pool of its own (one connection: a few hundred short phrases)."""
    pool = await open_routed_pool(pool_size=1, max_concurrent=4)
    try:
        encoder = PEEncoder(triton_pool=pool)
        if not await asyncio.to_thread(encoder.ensure_text_ready):
            msg = 'the text model is not ready'
            raise TextModelNotReadyError(msg)
        yield encoder
    finally:
        await pool.close()


async def encode(
    encoder: PEEncoder, texts: Iterable[str], space: ResolvedSpace
) -> dict[str, np.ndarray]:
    """The unit vector of each text in ``space``, one encoder call each (the encoder keeps its own
    cache). Call it before a session opens."""
    vectors: dict[str, np.ndarray] = {}
    for text in dict.fromkeys(texts):
        query = await encode_query_text(encoder, None, text, space)
        vector = np.asarray(json.loads(query.literal), dtype=np.float32)
        if vector.shape != (space.dim,):
            msg = f'the phrase {text!r} has {vector.shape[0]} dimensions, the space {space.dim}'
            raise PhraseShapeError(msg)
        vectors[text] = vector
    return vectors


__all__ = [
    'PhraseShapeError',
    'TextModelNotReadyError',
    'encode',
    'phrases_of',
    'text_encoder',
]
