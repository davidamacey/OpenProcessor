"""The look-score model of a library: the prompts of :mod:`src.domain.photo_look` encoded once by the text
tower of its frame space (the tower library search and the meanings build use), before any session opens.
``None`` when the library has no frame space or this deployment cannot reach its text model: memories are
then made as before, with a neutral look score and no floor (nothing is refused).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.photo_look import look_model as model_of, prompts
from src.services.library import search
from src.services.library.meanings import phrases


if TYPE_CHECKING:
    from src.domain.photo_look import LookModel

logger = get_logger(__name__)


async def look_model() -> LookModel | None:
    """The look model of the bound library's frame space, or ``None`` when it cannot be made."""
    texts = prompts()
    try:
        space = await search.frame_space()
        async with phrases.text_encoder(space) as encoder:
            encoded = await phrases.encode(encoder, texts, space)
    except (EmbeddingSpaceError, phrases.TextModelNotReadyError, phrases.PhraseShapeError) as exc:
        logger.info('memories_look_unavailable', reason=type(exc).__name__)
        return None
    return model_of([encoded[t] for t in texts])
