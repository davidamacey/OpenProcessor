"""Ingest dedup: the exact-content lookup against the project's ``photos``, before the engine runs.

:class:`IngestDedupMixin` is mixed into
:class:`~src.services.curation.ingest.CurationIngestService`. A photo is stored whole in one
transaction (:func:`~src.services.curation.ingest_index.commit_group`), so a stored photo with the
same SHA-256 is a ``duplicate`` and there is nothing to repair.

A file's new id derives from its ``imohash`` (:func:`content_key.content_image_id`); when a photo
with other bytes already holds that id (an ``imohash`` collision), the id derives from its SHA-256.
The engine writes the photo's derived files under that id, so it is decided here, before the call;
``commit_group`` checks it again under the ``imohash`` lock.

A file of a source folder is also known by its key (:func:`resolve_files`): when its bytes are new and the key already
holds a photo, the file was edited in place and the photo is refreshed, not duplicated
(:func:`~src.domain.photo_refresh.decide_path_identity`, ``docs/design/changed_file_same_photo_plan.md`` section 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos.library_files import StoredAtKey, stored_at_keys
from src.db.repos.photos import photo_keys_by_image_id, photos_by_sha256, set_source_versions
from src.db.session import async_session_factory, project_tx
from src.domain.photo_refresh import (
    AtKeyFacts,
    Decision,
    PathIdentity,
    decide_path_identity,
    file_version,
)
from src.domain.storage_keys import is_quarantinable
from src.services.config_store.bound_project import bound_project_id
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.content_ref import ContentRef, PhotoFile


@dataclass(frozen=True)
class Resolved:
    """One file against the stored photos."""

    existing: dict[str, Any] | None
    """The stored photo that holds these exact bytes (``{'image_id': ...}``), or None."""
    key: str
    """What a new photo of these bytes derives its id from (:func:`content_key.content_image_id`):
    the ``imohash``, or the SHA-256 when another photo holds the ``imohash``'s id."""
    identity: PathIdentity = PathIdentity.NEW
    """What the file is to the photos holding its bytes and its key (a file with no folder key is ``new`` or
    ``duplicate``)."""
    at_key: StoredAtKey | None = None
    """The photo a ``refresh`` rewrites (the one present photo at the file's key)."""
    version: str | None = None
    """``<mtime_ns>:<size>`` of the file the front hashed; ``None`` when the content did not come from a file read by
    the front. A refreshed or new folder photo records it as its ``source_version``."""
    refusal_kind: str | None = None
    """The error kind of a ``refused`` file."""


class IngestDedupMixin:
    """Dedup lookups of :class:`~src.services.curation.ingest.CurationIngestService`."""

    async def _lookup_image(self, content: ContentRef) -> Resolved:
        """The stored photo that holds this exact content (if any) and the key a new one uses."""
        return (await resolve_stored_contents([content]))[0]

    async def stored_image(self, image_id: str) -> dict[str, Any] | None:
        """The stored photo ``image_id`` (``{'image_id': ...}``), or None when the project has none."""
        project = await bound_project_id()
        async with async_session_factory()() as session, project_tx(session, project):
            found = await photo_keys_by_image_id(session, project, [image_id])
        return {'image_id': image_id} if image_id in found else None

    async def resolve_files(self, files: Sequence[PhotoFile]) -> list[Resolved]:
        return await resolve_files(files)


async def resolve_stored_contents(entries: Sequence[ContentRef]) -> list[Resolved]:
    """Each file's content against the stored photos: one read by SHA-256, one by the ids the
    other files would take."""
    if not entries:
        return []
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return [r for r, _ in await _resolve_in(session, project, entries)]


async def _resolve_in(
    session: AsyncSession, project: uuid.UUID, entries: Sequence[ContentRef]
) -> list[tuple[Resolved, int | None]]:
    """Each content's lookup and the ``photo_key`` of the photo that holds it (``None``: none does)."""
    shas = [bytes.fromhex(c.sha256) for c in entries]
    held = await photos_by_sha256(session, project, shas)
    fresh = [c for c, sha in zip(entries, shas, strict=True) if sha not in held]
    taken = await photo_keys_by_image_id(
        session, project, [content_image_id(c.imohash) for c in fresh]
    )
    resolved: list[tuple[Resolved, int | None]] = []
    for content, sha in zip(entries, shas, strict=True):
        holder = held.get(sha)
        if holder is not None:
            resolved.append((Resolved({'image_id': holder[1]}, content.imohash), holder[0]))
        elif content_image_id(content.imohash) in taken:
            resolved.append((Resolved(None, content.sha256), None))
        else:
            resolved.append((Resolved(None, content.imohash), None))
    return resolved


def _version_of(file: PhotoFile) -> str | None:
    mtime_ns = file.content.mtime_ns
    return None if mtime_ns is None else file_version(mtime_ns, file.content.size)


def _facts(stored: StoredAtKey) -> AtKeyFacts:
    return AtKeyFacts(
        stored.photo_key,
        stored.source_state,
        stored.media_kind,
        stored.source_version,
        stored.created_at,
    )


def _with_path_identity(
    base: Resolved, file: PhotoFile, held_key: int | None, at_key: Sequence[StoredAtKey]
) -> tuple[Resolved, Decision]:
    """``base`` (the content's lookup) with what the file's key adds to it."""
    folder_key = is_quarantinable(file.key)  # a file read in place from a source folder
    version = _version_of(file) if folder_key else None
    decision = decide_path_identity(
        folder_key=folder_key,
        held_key=held_key,
        at_key=[_facts(a) for a in at_key],
        version=version,
        mtime_ns=file.content.mtime_ns,
    )
    here = next((a for a in at_key if a.photo_key == decision.photo_key), None)
    refreshed = decision.identity is PathIdentity.REFRESH
    return Resolved(
        base.existing,
        base.key,
        decision.identity,
        here if refreshed else None,
        version,
        decision.refusal_kind,
    ), decision


async def resolve_files(files: Sequence[PhotoFile]) -> list[Resolved]:
    """Each file against the stored photos: its content (:func:`resolve_stored_contents`) and its key.

    One read by SHA-256, one by the ids the other files would take and one by storage key, in one transaction. A
    ``touched`` file (the photo's own bytes with a new modification time) has its photo's ``source_version`` written
    here, one statement for the request, and is answered as the duplicate it is: nothing else changes."""
    if not files:
        return []
    project = await bound_project_id()
    folder_keys = sorted({f.key for f in files if is_quarantinable(f.key)})
    async with async_session_factory()() as session, project_tx(session, project):
        by_content = await _resolve_in(session, project, [f.content for f in files])
        at_keys = await stored_at_keys(session, project, folder_keys)
        decided = [
            _with_path_identity(base, file, held_key, at_keys.get(file.key, ()))
            for (base, held_key), file in zip(by_content, files, strict=True)
        ]
        touches = {
            d.photo_key: (r.version, bytes.fromhex(file.content.sha256))
            for (r, d), file in zip(decided, files, strict=True)
            if d.identity is PathIdentity.TOUCHED and d.photo_key is not None and r.version
        }
        if touches:
            await set_source_versions(
                session,
                project,
                [(key, version) for key, (version, _) in touches.items()],
                of_content={key: sha for key, (_, sha) in touches.items()},
            )
    return [r for r, _ in decided]
