"""What is known about a photo's bytes without holding them, and the one implementation of the hashes.

``imohash`` and SHA-256 are computed here for the few places that still hold bytes
(:meth:`ContentRef.of_bytes`); every other file is hashed by the Rust front and arrives as a
:class:`ContentRef` already.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import imohash


def imohash_hex(data: bytes) -> str:
    """Lowercase hex ``imohash`` of the bytes (32 characters)."""
    digest: str = imohash.hashfileobject(io.BytesIO(data)).hex()
    return digest


def sha256_hex(data: bytes) -> str:
    """Lowercase hex SHA-256 of the whole byte string (64 characters)."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ContentRef:
    """What is known about a file's bytes without holding them."""

    size: int
    imohash: str
    """32 hex characters."""
    sha256: str
    """64 hex characters."""

    @classmethod
    def of_bytes(cls, data: bytes) -> ContentRef:
        """Hash bytes already in memory; only for the byte paths that still hold them."""
        return cls(size=len(data), imohash=imohash_hex(data), sha256=sha256_hex(data))


@dataclass(frozen=True)
class PhotoFile:
    """A photo on a mounted folder: its key and its content."""

    key: str
    """``landing/...``, ``source/...`` or ``store/projects/<key>/originals/<xx>/<sha256>``."""
    content: ContentRef
