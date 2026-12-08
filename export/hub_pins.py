"""A Hugging Face file pinned to a commit and a checksum; one type for every model download.

A hub branch moves and a commit does not, so every download names the commit it was read at
(``resolve/<commit>/<file>``, the documented form of the file URL; see
https://huggingface.co/docs/hub/models-downloading) and is checked against the file's SHA-256 after it
lands. For a file stored with Git LFS (every model weight) the Hub's ``X-Linked-ETag`` header and the
tree API's ``lfs.oid`` are that SHA-256 (https://huggingface.co/docs/hub/api#get-apimodelsrepo_idtreerevision).
A cache filled from these pins is what ``HF_HUB_OFFLINE=1`` reads.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote


if TYPE_CHECKING:
    from collections.abc import Iterable


logger = logging.getLogger(__name__)

HUB_BASE_URL = 'https://huggingface.co'


@dataclass(frozen=True)
class HubFilePin:
    """A reproducible reference to one file of a Hub repo.

    ``revision`` and ``sha256`` are ``None`` only for a reference that is deliberately unpinned
    (the PE variants with no pin on record); such a pin verifies nothing and has no URL.
    """

    repo_id: str
    filename: str
    revision: str | None
    sha256: str | None
    size_bytes: int | None = None

    @property
    def url(self) -> str:
        """The ``resolve`` URL of this file at the pinned commit."""
        if self.revision is None:
            raise ValueError(f'{self.repo_id}:{self.filename} has no pinned revision')
        return f'{HUB_BASE_URL}/{self.repo_id}/resolve/{self.revision}/{quote(self.filename)}'


class ChecksumMismatchError(RuntimeError):
    """The file on disk is not the pinned file."""


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    """Streaming SHA-256 of a (multi-GB) file."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, pin: HubFilePin) -> None:
    """Raise :class:`ChecksumMismatchError` unless ``path`` is the file ``pin`` names.

    A pin without a checksum verifies nothing (and says so).
    """
    if pin.sha256 is None:
        logger.warning(f'No checksum on record for {pin.repo_id}; skipping verification.')
        return
    if pin.size_bytes is not None:
        size = Path(path).stat().st_size
        if size != pin.size_bytes:
            raise ChecksumMismatchError(
                f'{path} is {size} bytes, expected {pin.size_bytes} for {pin.repo_id}@'
                f'{pin.revision} - truncated or wrong file.'
            )
    logger.info(f'Verifying SHA-256 of {path} ...')
    actual = sha256_file(path)
    if actual != pin.sha256:
        raise ChecksumMismatchError(
            f'{path} has SHA-256 {actual}, expected {pin.sha256} ({pin.repo_id}@{pin.revision}).'
        )
    logger.info('  checksum OK')


def matches_any(path: Path, pins: Iterable[HubFilePin]) -> bool:
    """Whether ``path`` has the SHA-256 of one of ``pins`` (a file left by an earlier download)."""
    actual = sha256_file(path)
    return any(pin.sha256 == actual for pin in pins)
