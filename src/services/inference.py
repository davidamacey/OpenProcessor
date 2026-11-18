"""Text encoding of the core routes, by the deployment's encoder family.

Pictures go to the frame engine (:mod:`src.services.engine_inference`); this service only turns
query text into a vector of the same space: ``pe`` uses the PE-Core text encoder, ``mobileclip`` the
MobileCLIP one (``OP_CORE_ENCODER``, :mod:`src.services.core_encoder`).
"""

import hashlib
import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from src.config import get_settings
from src.config.settings import TritonModelConfig
from src.services.core_encoder import core_encoder
from src.services.sync_triton import routed_triton_client
from src.utils.cache import clip_text_tokens, get_text_cache


if TYPE_CHECKING:
    from src.clients.pe_encoder import PEEncoder

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _pe_text_encoder() -> 'PEEncoder':
    from src.app.resources import AppResources
    from src.clients.pe_encoder import PEEncoder  # imported late: it loads a tokenizer

    encoder = PEEncoder(triton_pool=AppResources.async_triton_pool)
    encoder.warm_text_encoder()
    return encoder


class InferenceService:
    """Text encoding for ``/embed/text`` and ``/search/text``."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def encode_text(
        self,
        text: str,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Encode text with the text encoder of ``core_encoder().key``.

        Args:
            text: Query text
            use_cache: Use embedding cache (default True)

        Returns:
            L2-normalized vector, as wide as the core encoder (1,024 for ``pe``, 512 for
            ``mobileclip``)
        """
        enc = core_encoder()
        cache = get_text_cache()
        cache_key = hashlib.sha256(f'{enc.key}:{text}'.encode()).hexdigest()
        if use_cache:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached

        if enc.key == 'pe':
            embedding = _pe_text_encoder().encode_text([text])[0]
        else:
            client = routed_triton_client(TritonModelConfig.CLIP_TEXT_MODEL)
            embedding = client.encode_text(clip_text_tokens(text))

        if use_cache:
            cache.set(cache_key, embedding)
        result: np.ndarray = embedding
        return result
