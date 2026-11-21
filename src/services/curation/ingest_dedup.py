"""Ingest dedup: the exact-content lookup against the project's ``photos``, before the engine runs.

:class:`IngestDedupMixin` is mixed into
:class:`~src.services.curation.ingest.CurationIngestService`. A photo is stored whole in one
transaction (:func:`~src.services.curation.ingest_index.commit_group`), so a stored photo with the
same SHA-256 is a ``duplicate`` and there is nothing to repair.

A file's new id derives from its ``imohash`` (:func:`content_key.content_image_id`); when a photo
with other bytes already holds that id (an ``imohash`` collision), the id derives from its SHA-256.
The engine writes the photo's derived files under that id, so it is decided here, before the call;
``commit_group`` checks it again under the ``imohash`` lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos.photos import photo_keys_by_image_id, photos_by_sha256
from src.db.session import async_session_factory, project_tx
from src.services.config_store.bound_project import bound_project_id
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.content_ref import ContentRef


@dataclass(frozen=True)
class Resolved:
    """One file against the stored photos."""

    existing: dict[str, Any] | None
    """The stored photo that holds these exact bytes (``{'image_id': ...}``), or None."""
    key: str
    """What a new photo of these bytes derives its id from (:func:`content_key.content_image_id`):
    the ``imohash``, or the SHA-256 when another photo holds the ``imohash``'s id."""


class IngestDedupMixin:
    """Dedup lookups of :class:`~src.services.curation.ingest.CurationIngestService`."""

    async def _lookup_image(self, content: ContentRef) -> Resolved:
        """The stored photo that holds this exact content (if any) and the key a new one uses."""
        return (await self.resolve_contents([content]))[0]

    async def stored_image(self, image_id: str) -> dict[str, Any] | None:
        """The stored photo ``image_id`` (``{'image_id': ...}``), or None when the project has none."""
        project = await bound_project_id()
        async with async_session_factory()() as session, project_tx(session, project):
            found = await photo_keys_by_image_id(session, project, [image_id])
        return {'image_id': image_id} if image_id in found else None

    async def resolve_contents(self, entries: Sequence[ContentRef]) -> list[Resolved]:
        return await resolve_stored_contents(entries)


async def resolve_stored_contents(entries: Sequence[ContentRef]) -> list[Resolved]:
    """Each file's content against the stored photos: one read by SHA-256, one by the ids the
    other files would take."""
    if not entries:
        return []
    project = await bound_project_id()
    shas = [bytes.fromhex(c.sha256) for c in entries]
    async with async_session_factory()() as session, project_tx(session, project):
        held = await photos_by_sha256(session, project, shas)
        fresh = [c for c, sha in zip(entries, shas, strict=True) if sha not in held]
        taken = await photo_keys_by_image_id(
            session, project, [content_image_id(c.imohash) for c in fresh]
        )
    resolved: list[Resolved] = []
    for content, sha in zip(entries, shas, strict=True):
        holder = held.get(sha)
        if holder is not None:
            resolved.append(Resolved({'image_id': holder[1]}, content.imohash))
        elif content_image_id(content.imohash) in taken:
            resolved.append(Resolved(None, content.sha256))
        else:
            resolved.append(Resolved(None, content.imohash))
    return resolved
