"""Erased originals do not come back from a source folder (owner ruling M13).

The runner tombstones the content of an erased photo, video or GPX track whose original sits in a
read-only source folder (:mod:`src.db.repos.erased_originals`: SHA-256 and size). The ingest route a
folder walk uses answers a tombstoned file as already handled, and the source scan stores no tombstoned
video or GPX file. An explicit re-add (an upload, a GPX upload) clears the tombstone first, so what a
person adds on purpose is stored. Lightroom's "removed photos return only by an explicit import" is the
practice this follows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.clients.photo_path_errors import PhotoPathError
from src.db.repos import erased_originals as repo
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import PhotoPathClient
    from src.domain.content_ref import PhotoFile

SOURCE_PREFIX = 'source/'
"""A key under a read-only source folder; landed and kept files are never tombstoned."""


async def erased_positions(project: uuid.UUID, files: Sequence[PhotoFile]) -> set[int]:
    """The positions of the files whose content was erased from a source folder: one read."""
    wanted = {
        i: bytes.fromhex(f.content.sha256)
        for i, f in enumerate(files)
        if f.key.startswith(SOURCE_PREFIX)
    }
    if not wanted:
        return set()
    async with async_session_factory()() as session, project_tx(session, project):
        found = await repo.tombstoned(session, project, list(wanted.values()))
    return {i for i, sha in wanted.items() if sha in found}


async def readd(project: uuid.UUID, shas_hex: Sequence[str]) -> int:
    """An explicit re-add of these contents: their tombstones go. The number cleared."""
    if not shas_hex:
        return 0
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.clear(session, project, [bytes.fromhex(s) for s in shas_hex])


async def erased_new_files(
    session: AsyncSession,
    client: PhotoPathClient,
    project: uuid.UUID,
    files: Sequence[tuple[str, int]],
) -> set[str]:
    """The keys among ``files`` (``(storage key, size)`` of files the project holds no row for) whose
    content was erased earlier. Only a file with the size of some tombstone is fingerprinted by the
    Rust front, so a scan reads no other new file for this."""
    sizes = await repo.tombstoned_sizes(session, project)
    keys = [key for key, size in files if size in sizes]
    if not keys:
        return set()
    shas = {
        key: bytes.fromhex(found.sha256)
        for key, found in zip(keys, await client.fingerprint(keys), strict=True)
        if not isinstance(found, PhotoPathError)
    }
    held = await repo.tombstoned(session, project, list(shas.values()))
    return {key for key, sha in shas.items() if sha in held}


async def gpx_erased(session: AsyncSession, project: uuid.UUID, sha256: bytes) -> bool:
    """Whether a GPX file's bytes were erased earlier."""
    return bool(await repo.tombstoned(session, project, [sha256]))
