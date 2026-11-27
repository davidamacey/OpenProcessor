"""The albums of calendar entries: suggested when an entry holds photos, kept by the person, pinned on request.

An album is a stored rule (kind ``calendar_album``) over the entry's window, read when it is opened, so a photo
that arrives later is in it with no rebuild. Its photos are always read through the album's own test
(:func:`src.db.queries.library_filter.smart_album_clause`): an excluded person's photo and, unless the person
added it, a utility photo are never in it. Nothing is saved without the person unless they set a source's
``auto_album_min_photos``. Every function takes a session inside ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def suggest_calendar_albums(
    session: AsyncSession,
    project: uuid.UUID,
    entry_keys: Sequence[int],
    *,
    auto_min_photos: Mapping[int, int | None],
) -> list[int]:
    """Make or change the albums of these entries (``calendar_event_key``) and return their keys
    (``smart_album_key``).

    An entry that has started, is not private, cancelled or of a skipped type, belongs to an enabled source and
    has no album row yet gets a ``suggested`` album when its window holds at least ``MIN_ALBUM_PHOTOS`` photos
    by the album's own test. ``auto_min_photos`` maps a source (``source_key``) to its ``auto_album_min_photos``:
    a suggestion with at least that many photos is made ``saved``; ``None`` or a missing source never saves
    anything. At most ``MAX_SUGGESTED`` suggested albums exist at once, the newest entries first. Runs under
    the advisory lock ``LIBRARY_CALENDAR_ALBUMS`` so two callers never race the cap.
    """
    raise NotImplementedError


async def pin_matches(session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]) -> int:
    """For each saved ``add_only`` album of these entries, record an ``added`` override for every photo its
    test matches now, so a photo once in never leaves. Returns the overrides written."""
    raise NotImplementedError
