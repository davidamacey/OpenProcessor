"""What is known about a photo's bytes without holding them, and the one implementation of the hashes.

``imohash`` and SHA-256 are computed here for the few places that still hold bytes
(:meth:`ContentRef.of_bytes`); every other file is hashed by the Rust front and arrives as a
:class:`ContentRef` already.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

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
    mtime_ns: int | None = field(default=None, kw_only=True, compare=False)
    """Modification time of the file the Rust front hashed, in nanoseconds since the epoch; ``None``
    when the bytes did not come from a file read by the front. Half of the file version
    (``"<mtime_ns>:<size>"``). It is a fact about the file, not about the bytes, so two refs of the
    same bytes are equal whatever it is."""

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
