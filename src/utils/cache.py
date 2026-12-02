"""
Caching Utilities for Performance Optimization

Provides in-memory caching for embeddings to reduce Triton inference calls.

Key Features:
- LRU cache for image embeddings
- TTL-based expiration
- Thread-safe operations
- Memory-efficient storage

Usage:
    from src.utils.cache import EmbeddingCache

    cache = EmbeddingCache(max_size=1000, ttl_seconds=3600)

    # Try cache first
    embedding = cache.get(image_hash)
    if embedding is None:
        embedding = await encode_image(image_bytes)
        cache.set(image_hash, embedding)
"""

from __future__ import annotations

import html
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ftfy
import numpy as np
from transformers import CLIPTokenizer


if TYPE_CHECKING:
    from collections.abc import Sequence


class EmbeddingCache:
    """
    Thread-safe LRU cache for image/text embeddings.

    Features:
    - LRU eviction policy
    - TTL-based expiration
    - Memory-efficient numpy storage
    - Thread-safe access
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        """
        Initialize embedding cache.

        Args:
            max_size: Maximum number of embeddings to cache
            ttl_seconds: Time-to-live for cached embeddings (seconds)
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.lock = threading.RLock()

        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> np.ndarray | None:
        """
        Get embedding from cache.

        Args:
            key: Cache key (hash of input data)

        Returns:
            Cached embedding or None if not found/expired
        """
        with self.lock:
            if key not in self.cache:
                self.misses += 1
                return None

            entry = self.cache[key]

            # Check TTL
            if time.time() - entry['timestamp'] > self.ttl_seconds:
                del self.cache[key]
                self.misses += 1
                return None

            # Move to end (LRU)
            self.cache.move_to_end(key)
            self.hits += 1

            embedding: np.ndarray = entry['embedding']
            return embedding

    def set(self, key: str, embedding: np.ndarray) -> None:
        """
        Store embedding in cache.

        Args:
            key: Cache key (hash of input data)
            embedding: Numpy array to cache
        """
        with self.lock:
            # Evict oldest if at capacity
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)  # Remove oldest (first item)

            # Store embedding with timestamp
            self.cache[key] = {
                'embedding': embedding.copy(),  # Copy to avoid external mutations
                'timestamp': time.time(),
            }

    def clear(self) -> None:
        """Clear all cached embeddings."""
        with self.lock:
            self.cache.clear()
            self.hits = 0
            self.misses = 0

    def get_stats(self) -> dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache metrics
        """
        with self.lock:
            total_requests = self.hits + self.misses
            hit_rate = self.hits / total_requests if total_requests > 0 else 0.0

            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'hits': self.hits,
                'misses': self.misses,
                'hit_rate': hit_rate,
                'ttl_seconds': self.ttl_seconds,
            }

    def __len__(self) -> int:
        """Return current cache size."""
        with self.lock:
            return len(self.cache)


# Global cache instances (singletons)
# Justification: Shared caches reduce redundant embedding computations across requests
# - Image embeddings are expensive (~10-20ms per image on GPU)
# - Text embeddings are expensive (~5-10ms per query)
# - Thread-safe LRU cache with TTL prevents unbounded memory growth
# - Alternative (per-request caches) would waste computation on duplicate queries
_image_embedding_cache: EmbeddingCache | None = None
_text_embedding_cache: EmbeddingCache | None = None


def get_image_cache(max_size: int = 1000, ttl_seconds: int = 3600) -> EmbeddingCache:
    """
    Get or create global image embedding cache.

    Thread-safe singleton with LRU eviction and TTL expiry.

    Args:
        max_size: Maximum cache size
        ttl_seconds: TTL for cached embeddings

    Returns:
        Singleton EmbeddingCache instance
    """
    global _image_embedding_cache  # noqa: PLW0603 - Singleton pattern documented above

    if _image_embedding_cache is None:
        _image_embedding_cache = EmbeddingCache(max_size=max_size, ttl_seconds=ttl_seconds)

    return _image_embedding_cache


def get_text_cache(max_size: int = 1000, ttl_seconds: int = 3600) -> EmbeddingCache:
    """
    Get or create global text embedding cache.

    Thread-safe singleton with LRU eviction and TTL expiry.

    Args:
        max_size: Maximum cache size
        ttl_seconds: TTL for cached embeddings

    Returns:
        Singleton EmbeddingCache instance
    """
    global _text_embedding_cache  # noqa: PLW0603 - Singleton pattern documented above

    if _text_embedding_cache is None:
        _text_embedding_cache = EmbeddingCache(max_size=max_size, ttl_seconds=ttl_seconds)

    return _text_embedding_cache


# CLIPTokenizer singleton (loading is expensive - ~500ms)
# Justification: Tokenizer loading from HuggingFace is expensive (~500ms)
# - Shared instance across all text embedding requests prevents repeated loading
# - Thread-safe lock prevents concurrent initialization attempts
_clip_tokenizer: CLIPTokenizer | None = None
# The tokenizer files (vocab.json, merges.txt, ...) are fetched once at image build time (Dockerfile
# builder stage), so the API never reaches huggingface.co at run time.
CLIP_TOKENIZER_DIR = Path('/opt/clip-tokenizer')
_tokenizer_lock = threading.Lock()


def get_clip_tokenizer() -> CLIPTokenizer:
    """
    Get cached CLIPTokenizer (singleton, thread-safe).

    Loads from local files only (no network). from_pretrained() takes ~500ms.
    This singleton ensures it's only loaded once per process.

    Returns:
        CLIPTokenizer instance
    """
    global _clip_tokenizer  # noqa: PLW0603 - Singleton pattern for CLIP tokenizer

    if _clip_tokenizer is None:
        with _tokenizer_lock:
            # Double-check locking pattern
            if _clip_tokenizer is None:
                if not (CLIP_TOKENIZER_DIR / 'vocab.json').is_file():
                    raise RuntimeError(
                        f'CLIP tokenizer files not found in {CLIP_TOKENIZER_DIR}; the image build '
                        'downloads them (rebuild the api image)'
                    )
                _clip_tokenizer = CLIPTokenizer.from_pretrained(
                    CLIP_TOKENIZER_DIR, local_files_only=True
                )

    return _clip_tokenizer


CLIP_CONTEXT_LENGTH = 77


def clean_text(text: str) -> str:
    """PE's text cleaning before tokenizing: ``ftfy.fix_text``, then two ``html.unescape`` passes.

    The tokenizer of ``perception_models`` does this (its ``basic_clean``) and imports torch, so the
    cleaning is repeated here with the two maintained libraries; the case and whitespace steps are the
    ``CLIPTokenizer``'s own normalizers. ``tests/fixtures/pe_text_ids.json`` pins the equality.
    """
    return html.unescape(html.unescape(ftfy.fix_text(text))).strip()


def clip_text_tokens(
    texts: str | Sequence[str], context_length: int = CLIP_CONTEXT_LENGTH, *, clean: bool = False
) -> np.ndarray:
    """``[n, context_length]`` int64 token ids of one text or a list of texts.

    MobileCLIP uses the default 77; the PE text tower passes its own length (32) and ``clean=True``.

    The model was trained on open_clip's tokenizer, which pads with id ``0``
    after the end-of-text token. The HuggingFace tokenizer pads with the
    end-of-text id (49407) instead, and the text tower attends to padding
    (no causal mask), so that padding yields embeddings unrelated to the
    image tower's (a cosine of ~0.06 for every pair, found live). Pad
    explicitly with zeros; longer text is truncated with the end-of-text
    token kept as the last id.
    """
    items = [texts] if isinstance(texts, str) else list(texts)
    tokenizer = get_clip_tokenizer()
    tokens = np.zeros((len(items), context_length), dtype=np.int64)
    for row, item in enumerate(items):
        ids = tokenizer(
            clean_text(item) if clean else item, truncation=True, max_length=context_length
        )['input_ids']
        tokens[row, : len(ids)] = ids
    return tokens
