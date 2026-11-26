"""The MobileCLIP text tower, with the three members the PE text tower has.

:class:`~src.clients.pe_encoder.PEEncoder` answers a text query for a PE space; this class answers
one for a MobileCLIP space (``OP_CORE_ENCODER=mobileclip``): ``text_model``, ``ensure_text_ready``
and ``encode_text`` (rows L2-normalised). It is synchronous, like the PE tower: callers run it on a
worker thread. The Triton call is :meth:`~src.clients.triton_client.TritonClient.encode_text`; the
tokens are open_clip's (:func:`~src.utils.cache.clip_text_tokens`, context 77, zero padded).
"""

from __future__ import annotations

from functools import cache

import numpy as np

from src.clients.pe_encoder import _l2_normalize
from src.clients.triton_client_manager import TritonClientManager
from src.clients.triton_router import NoServerError
from src.config.settings import TritonModelConfig
from src.core.logging import get_logger
from src.services.sync_triton import routed_triton_client, routed_url
from src.utils.cache import clip_text_tokens
from src.utils.retry import TRITON_CALL_ERRORS, retry_sync


logger = get_logger(__name__)

#: Readiness probe retries: the probe is cheap and Triton may come up after the API did.
_READY_RETRIES = 1
_PROBE_ERRORS: tuple[type[Exception], ...] = (NoServerError, *TRITON_CALL_ERRORS)


class ClipTextEncoder:
    """The text tower of the MobileCLIP model the deployment names (``CLIP_TEXT_MODEL``)."""

    def __init__(self, text_model: str | None = None) -> None:
        self._text_model = text_model or TritonModelConfig.CLIP_TEXT_MODEL
        self._ready = False  # a positive probe is kept (the PE tower does the same)

    @property
    def text_model(self) -> str:
        """The Triton model that answers text queries."""
        return self._text_model

    def ensure_text_ready(self) -> bool:
        """Whether Triton reports the text model ready (reports, never raises)."""
        if self._ready:
            return True
        try:
            client = TritonClientManager.get_sync_client(routed_url(self._text_model))
            self._ready = bool(
                retry_sync(client.is_model_ready, self._text_model, max_retries=_READY_RETRIES)
            )
        except _PROBE_ERRORS as exc:
            logger.info('clip_text_model_not_ready', error=str(exc))
            return False
        return self._ready

    def encode_text(self, queries: list[str]) -> np.ndarray:
        """``(N, 512)`` L2-normalised float32, one row per query, in order."""
        if not queries:
            return np.zeros((0, 0), dtype=np.float32)
        client = routed_triton_client(self._text_model)
        rows = [np.asarray(client.encode_text(clip_text_tokens(q)), np.float32) for q in queries]
        return _l2_normalize(np.stack(rows))


@cache
def clip_text_encoder() -> ClipTextEncoder:
    """The process's one MobileCLIP text tower."""
    return ClipTextEncoder()
