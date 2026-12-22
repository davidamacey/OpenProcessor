"""The phrase vectors of a document revision: every phrase encoded once by the text tower of the library's
frame space, before any database session opens.

The tower is the one library search uses (:func:`src.services.library.search.encode_query_text`), so a
space whose text model this deployment cannot encode is refused the same way (``EmbeddingSpaceError``),
and the build then writes nothing. The tower of a PE space is a worker-side
:class:`~src.clients.pe_encoder.PEEncoder` over a routed model pool that lives for the encoding only;
that of a MobileCLIP space is the process's :class:`~src.services.clip_text_encoder.ClipTextEncoder`.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import numpy as np

from src.clients.pe_encoder import PEEncoder
from src.config.frame_engine import frame_engine_url
from src.services.embedding_spaces.text_towers import text_tower_for
from src.services.library.search import encode_query_text
from src.services.models import residency
from src.services.serving_router import open_routed_pool


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from src.domain.embedding_spaces import ResolvedSpace
    from src.schemas.curation.meaning_set import MeaningSetBody
    from src.services.embedding_spaces.text_towers import TextEncoding


class TextModelNotReadyError(RuntimeError):
    """The frame engine's text model does not answer yet: the build waits for the next run."""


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
async def text_encoder(space: ResolvedSpace) -> AsyncIterator[TextEncoding]:
    """The ready text tower of the model behind ``space``, over a pool of its own for PE (one
    connection: a few hundred short phrases).

    Raises:
        EmbeddingSpaceError: the space needs a text model this deployment cannot encode.
        TextModelNotReadyError: the text model is turned off or does not answer yet.
    """
    pool = await open_routed_pool(pool_size=1, max_concurrent=4)
    try:
        encoder = text_tower_for(
            space,
            PEEncoder(model_pool=pool, make_room=residency.make_room_sync(frame_engine_url())),
        )
        if encoder.text_model in await residency.turned_off():
            msg = f'the text model {encoder.text_model} is turned off'
            raise TextModelNotReadyError(msg)
        if not await asyncio.to_thread(encoder.ensure_text_ready):
            msg = f'the text model {encoder.text_model} is not ready'
            raise TextModelNotReadyError(msg)
        yield encoder
    finally:
        await pool.close()


async def encode(
    encoder: TextEncoding, texts: Iterable[str], space: ResolvedSpace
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
