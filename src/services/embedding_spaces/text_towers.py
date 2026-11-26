"""Which text tower answers a query for a space: the one of the space's own text model.

A space is registered for a model version, and the version names its text model
(``triton_text_model``). Library search, the meanings build and a memory from words encode the
query with that model's tower: PE-Core's (:class:`~src.clients.pe_encoder.PEEncoder`) or
MobileCLIP's (:class:`~src.services.clip_text_encoder.ClipTextEncoder`). A space of any other text
model is refused (422), never encoded with the wrong tower.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services.clip_text_encoder import clip_text_encoder


if TYPE_CHECKING:
    import numpy as np

    from src.domain.embedding_spaces import ResolvedSpace


class TextEncoding(Protocol):
    """The three members both towers have."""

    @property
    def text_model(self) -> str: ...

    def ensure_text_ready(self) -> bool: ...

    def encode_text(self, queries: list[str]) -> np.ndarray: ...


def text_tower_for(space: ResolvedSpace, pe_encoder: TextEncoding | None) -> TextEncoding:
    """The tower of ``space``'s text model: the process's MobileCLIP tower when the model is
    MobileCLIP's, ``pe_encoder`` when it is the PE tower's own.

    Raises:
        EmbeddingSpaceError: ``embedding_model_unavailable`` (422), the space needs a text model
            this API does not serve (or PE's, with no PE tower open).
    """
    model = space.triton_text_model
    if model == TritonModelConfig.CLIP_TEXT_MODEL:
        return clip_text_encoder()
    if pe_encoder is not None and model == pe_encoder.text_model:
        return pe_encoder
    pe_model = TritonModelConfig.PE_TEXT_MODEL if pe_encoder is None else pe_encoder.text_model
    raise EmbeddingSpaceError(
        'embedding_model_unavailable',
        f'space {space.space_key} needs the text model {model!r}; this API encodes text with '
        f'{pe_model!r} and {TritonModelConfig.CLIP_TEXT_MODEL!r}',
        status=422,
    )
