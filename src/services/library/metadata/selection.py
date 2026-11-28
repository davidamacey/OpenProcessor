"""The media a metadata edit applies to: a ``MediaSelection`` as photo keys.

Named ids and a media filter reach the photo keys only through lane L-A3's resolver
(:func:`~src.services.library.query.resolve_spec`): the filter's terms become a
``LibraryFilterSpec`` (the media family adds ``serial_suffix`` and the folders family ``folder`` to the
capture, time and location families' terms), so a batch edit lists exactly what a library list
shows. A video id names no photo and is counted as missing (edits of videos wait for a later lane).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.list_totals import Total
    from src.schemas.curation.library_metadata import MediaFilter, MediaSelection


@dataclass(frozen=True)
class MediaTarget:
    """The ids a request named and the list its filter makes; either is ``None`` when absent."""

    image_ids: tuple[str, ...] | None
    spec: query.ListSpec | None


def filter_spec(f: MediaFilter) -> LibraryFilterSpec:
    """The domain filter of a media filter's terms; every term narrows."""
    return LibraryFilterSpec(
        taken_from=f.taken_from,
        taken_to=f.taken_to,
        camera_model=None if f.camera_model is None else (f.camera_model,),
        has_location=f.has_location,
        serial_suffix=f.serial_suffix,
        folder=f.folder_prefix,
    )


def target_of(selection: MediaSelection, *, max_key: int | None = None) -> MediaTarget:
    """The target of ``selection``; ``max_key`` (the library's newest photo key when a job
    started) keeps a photo ingested later out of the act."""
    ids = None if selection.media_ids is None else tuple(selection.media_ids)
    spec = (
        None
        if selection.filter is None
        else query.ListSpec(filter_spec(selection.filter), max_key=max_key)
    )
    return MediaTarget(ids, spec)


async def count_media(
    session: AsyncSession, project: uuid.UUID, target: MediaTarget, *, cap: int | None = None
) -> Total:
    """How many photos the target names (exact, or counted to ``cap``)."""
    scope = await query.library_scope(session, project)
    return await query.count_spec(session, scope, target.image_ids, target.spec, cap=cap)


async def resolve_media(
    session: AsyncSession, project: uuid.UUID, target: MediaTarget, *, first_chunk: bool = False
) -> tuple[list[int], int]:
    """The ascending keys of the target and how many named ids matched no photo of the project.
    ``first_chunk`` stops after the first chunk (a bounded sample)."""
    scope = await query.library_scope(session, project)
    keys: list[int] = []
    missing = 0
    async for chunk in query.resolve_spec(session, scope, target.image_ids, target.spec):
        keys.extend(chunk.photo_keys)
        missing += chunk.missing
        if first_chunk:
            break
    return sorted(set(keys)), missing
