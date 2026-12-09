"""Unified PE-Core-L14 client.

The class serves the text tower; the image encoders run in the frame engine:

* **Image encoders** (names and sizes here, calls in the engine): the frame encoder
  ``pe_image_encoder`` (336 input, one centre square per photo) and the crop encoder
  ``pe_crop_encoder`` (its own input size, the whole box letterboxed; the same weights built at a
  224 input). They are two models and two vector spaces; the text tower below matches both.
* **Text encoder**: the text-tower graph from ``export/export_pe_text_encoder.py`` served as
  ``pe_text_encoder`` (a ``tensorrt_plan`` FP16 engine on the GPU, one instance shared by every uvicorn worker),
  called synchronously through :class:`~src.clients.pe_text_backends.TritonTextBackend` and
  LRU-cached so the same phrase typed twice is never re-encoded. There is no in-process
  fallback: with the text model not ready :meth:`PEEncoder.warm_text_encoder` raises
  :class:`TextModelNotReady` (before the tokenizer, and so any ``torch`` import, is loaded) and
  semantic search answers 503 naming that model.

Tokenization stays in Python with the Transformers ``CLIPTokenizer`` (the same BPE as PE's
``SimpleTokenizer``) and PE's text cleaning, at context length 32. Because the
text tower's attention mask is strictly causal and pooling reads the EOT position, padding after
a row's EOT can never change its embedding, so the model is fed tokens trimmed to the batch's
last EOT (:func:`~src.clients.pe_text_backends.trim_text_tokens`).

Heavy imports (the tokenizer, tritonclient) live inside the loaders so this module
stays importable without them.

Embedding contract: shape ``(N, 1024)`` for a batch, ``float32``, each row
L2-normalized, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict, namedtuple
from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients.pe_text_backends import (
    PE_TEXT_CHECKPOINT,
    PE_TEXT_CONTEXT_LENGTH,
    PE_TEXT_TRITON_MODEL,
    UNAVAILABLE_RETRIES,
    TritonTextBackend,
    trim_text_tokens,
)
from src.config.env import env_str
from src.config.faces import FACE_INPUT_SIZE, FRAME_ENGINE_FACE_RECOGNISER
from src.config.settings import TritonModelConfig
from src.core.logging import get_logger
from src.domain.embedding_spaces import EncoderBuild, Target
from src.utils.retry import retry_sync
from src.utils.search_timing import search_annotate


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.clients.triton_pool_core import AsyncTritonPool

logger = get_logger(__name__)


PE_IMAGE_MODEL = TritonModelConfig.PE_IMAGE_MODEL
PE_CROP_MODEL = TritonModelConfig.PE_CROP_MODEL
PE_CROP_SIZE = TritonModelConfig.PE_CROP_SIZE
#: the frame encoder's input edge in pixels (shorter edge to this, then the centre square)
PE_SIZE = 336


def crop_encoder_build() -> EncoderBuild:
    """The crop encoder as this deployment runs it: its model at ``PE_CROP_SIZE``."""
    return EncoderBuild(PE_CROP_MODEL, PE_CROP_SIZE)


def served_encoder_for(target: Target) -> EncoderBuild:
    """The image encoder build whose vectors fill a space of ``target``: the frame encoder (its
    336 input) for frame and video-frame vectors, the face recogniser (its 112 input) for face vectors, the crop
    encoder for the vectors of items and boxes. A space is registered for one such build and takes
    no other."""
    if target in (Target.FRAME, Target.VIDEO_FRAME):
        return EncoderBuild(PE_IMAGE_MODEL, PE_SIZE)
    if target is Target.FACE:
        return EncoderBuild(FRAME_ENGINE_FACE_RECOGNISER, FACE_INPUT_SIZE)
    return crop_encoder_build()


PE_EMBEDDING_DIM = 1024

# Maximum number of distinct text queries to keep cached. The labeler
# typically explores a few dozen prompts per session — 256 is plenty.
_TEXT_CACHE_SIZE = 256

TextCacheInfo = namedtuple('TextCacheInfo', ['hits', 'misses', 'maxsize', 'currsize'])


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2-D matrix (no-op on zero vectors)."""
    if matrix.ndim == 1:
        norm = float(np.linalg.norm(matrix))
        if norm == 0.0:
            return matrix.astype(np.float32, copy=False)
        return (matrix / norm).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (matrix / norms).astype(np.float32, copy=False)


class TextModelNotReady(RuntimeError):  # noqa: N818 - names the state, not an error class
    """Triton's PE text model is not ready; nothing else can answer a text query."""


class PEEncoder:
    """Unified PE-Core-L14-336 client.

    The text path (``pe_text_encoder``) runs on Triton; text queries sit behind a per-query LRU
    cache. The text model name defaults to
    ``OP_PE_TEXT_TRITON_MODEL``; the keyword overrides it (tests, scripts).
    """

    def __init__(
        self,
        triton_pool: AsyncTritonPool | None = None,
        *,
        text_triton_model: str | None = None,
        triton_client_factory: Any = None,
    ) -> None:
        self.triton_pool = triton_pool
        self._text_triton_model = text_triton_model or env_str(
            'OP_PE_TEXT_TRITON_MODEL', PE_TEXT_TRITON_MODEL
        )
        self._triton_client_factory = triton_client_factory

        # Populated by warm_text_encoder().
        self._text_tokenizer: Any = None
        self._text_backend: Any = None
        self._text_ready: bool = False
        self._text_lock = threading.RLock()

        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Text path: Triton's pe_text_encoder, LRU-cached per query
    # ------------------------------------------------------------------

    def warm_text_encoder(self) -> None:
        """Bind the Triton text backend and load the tokenizer (idempotent).

        Raises :class:`TextModelNotReady` when Triton does not report the text model ready; the
        tokenizer (and whatever it imports) is loaded only after that check passes.
        """
        if self._text_ready:
            return
        with self._text_lock:
            if self._text_ready:
                return
            backend = self._triton_backend()
            if self._text_tokenizer is None:
                self._text_tokenizer = self._load_tokenizer()
            self._text_backend = backend
            self._text_ready = True
            logger.info(
                'pe_text_encoder_ready',
                checkpoint=PE_TEXT_CHECKPOINT,
                model=self._text_triton_model,
            )

    def ensure_text_ready(self) -> bool:
        """:meth:`warm_text_encoder`, reporting instead of raising: whether text queries can run.

        Triton may come up after the API did, so a request retries the (cheap) readiness probe
        instead of trusting the one made at startup.
        """
        try:
            self.warm_text_encoder()
        except TextModelNotReady as exc:
            logger.info('pe_text_model_not_ready', error=str(exc))
            return False
        return True

    def prime_text_backend(self) -> None:
        """Send one trivial query to Triton, bypassing the LRU.

        Opens the gRPC channel and the model instance so a worker's first real search does not
        pay for them. A backend error propagates (the lifespan logs it and carries on; the first
        real query then retries).
        """
        if self._text_ready:
            self._encode_uncached(['warmup'])

    @property
    def text_model(self) -> str:
        """The Triton model that answers text queries."""
        return self._text_triton_model

    def text_status(self) -> dict[str, Any]:
        """Operator-facing snapshot for ``GET /health/pe_text``."""
        info = self.text_cache_info()
        return {
            # The LRU and its counters live in this uvicorn worker only; with N
            # workers each /health/pe_text call reports whichever one answered.
            'cache_scope': 'process',
            'pid': os.getpid(),
            'ready': self._text_ready,
            'triton_model': self._text_triton_model,
            'cache': info._asdict(),
        }

    # -- loaders ---------------------------------------------------------

    def _load_tokenizer(self) -> Callable[[list[str]], np.ndarray]:
        """The torch-free CLIP tokenizer of ``src/utils/cache.py`` at PE's context length.

        ``perception_models``' own ``SimpleTokenizer`` imports torch, which the API image does not
        carry; ``tests/curation/test_pe_text_tokenizer.py`` pins the ids to it. Loading the
        tokenizer files here makes a missing file fail at warm-up, not on the first query.
        """
        from src.utils.cache import clip_text_tokens, get_clip_tokenizer

        get_clip_tokenizer()

        def tokenize(queries: list[str]) -> np.ndarray:
            return clip_text_tokens(queries, PE_TEXT_CONTEXT_LENGTH, clean=True)

        return tokenize

    def _triton_backend(self) -> TritonTextBackend:
        try:
            client = self._make_triton_client()
            ready = retry_sync(
                client.is_model_ready, self._text_triton_model, max_retries=UNAVAILABLE_RETRIES
            )
        except Exception as exc:
            raise TextModelNotReady(
                f'the model server is unreachable, so its text model {self._text_triton_model!r} is not '
                f'ready: {exc}'
            ) from exc
        if not ready:
            raise TextModelNotReady(f'text model {self._text_triton_model!r} is not ready')
        return TritonTextBackend(self._make_triton_client, self._text_triton_model)

    def _make_triton_client(self) -> Any:
        if self._triton_client_factory is not None:
            return self._triton_client_factory()
        from src.clients.model_server import engine_url_for
        from src.clients.triton_client_manager import TritonClientManager

        engine_url = engine_url_for(self._text_triton_model)
        if engine_url is not None:
            # a text tower of a native family is the frame engine's (OP_FRAME_ENGINE_NATIVE_FAMILIES)
            url = engine_url
        elif self.triton_pool is not None:
            # The server the pool's router picks now; encode_text runs on worker threads, so the
            # choice is made without counting (the router's counts belong to the event loop).
            url = self.triton_pool.router.choose(self._text_triton_model).url
        else:
            # A PEEncoder built without a pool (a one-shot script) has no router to ask.
            from src.config import get_settings

            url = get_settings().triton_url
        return TritonClientManager.get_sync_client(url)

    # -- encoding --------------------------------------------------------

    def _tokenize(self, queries: list[str]) -> np.ndarray:
        tokens = np.asarray(self._text_tokenizer(queries), dtype=np.int64)
        return trim_text_tokens(tokens)

    def _encode_uncached(self, queries: list[str]) -> np.ndarray:
        if not self._text_ready:
            raise RuntimeError('PEEncoder text encoder not warmed; call warm_text_encoder() first.')
        tokens = self._tokenize(queries)
        vectors = self._text_backend.encode(tokens)
        return _l2_normalize(np.asarray(vectors, dtype=np.float32).reshape(len(queries), -1))

    def encode_text(self, queries: list[str]) -> np.ndarray:
        """Encode a batch of text queries with LRU caching.

        Cache misses are encoded together in one backend call.

        Args:
            queries: list of UTF-8 strings.

        Returns:
            ``(N, 1024)`` L2-normalized float32.
        """
        if not queries:
            return np.zeros((0, PE_EMBEDDING_DIM), dtype=np.float32)

        found: dict[str, np.ndarray] = {}
        missing: list[str] = []
        with self._cache_lock:
            for query in queries:
                if query in found or query in missing:
                    continue
                cached = self._text_cache.get(query)
                if cached is None:
                    missing.append(query)
                    self._cache_misses += 1
                else:
                    self._text_cache.move_to_end(query)
                    found[query] = cached
                    self._cache_hits += 1

        search_annotate('encode_cache_hit', int(not missing))
        if missing:
            vectors = self._encode_uncached(missing)
            with self._cache_lock:
                for query, vec in zip(missing, vectors, strict=True):
                    vec.setflags(write=False)
                    found[query] = vec
                    self._text_cache[query] = vec
                    self._text_cache.move_to_end(query)
                while len(self._text_cache) > _TEXT_CACHE_SIZE:
                    self._text_cache.popitem(last=False)

        return np.vstack([found[q] for q in queries]).astype(np.float32)

    def text_cache_info(self) -> TextCacheInfo:
        """Hits/misses/size of the per-query cache (``lru_cache``-shaped)."""
        with self._cache_lock:
            return TextCacheInfo(
                self._cache_hits, self._cache_misses, _TEXT_CACHE_SIZE, len(self._text_cache)
            )
