"""The default music track of a memory (``INTERFACE.md`` section 13), pure.

The tracks of the memory's mood come first, else the tracks with no mood; among them the one whose
length is closest to the slideshow's, then the lowest ``music_track_key``. Tracks of another mood are
never used, so a library with none that fits gives no track rather than a wrong-feeling one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class TrackChoice:
    """What the pick reads of a track: its identity, its mood tag and its length in seconds."""

    music_track_key: int
    mood: str | None
    duration_s: float


def pick_track(
    tracks: Sequence[TrackChoice], mood: str | None, length_s: float
) -> TrackChoice | None:
    """The default track for a memory of ``mood`` and ``length_s`` seconds, or ``None``."""
    same = [t for t in tracks if t.mood == mood]
    pool = same or [t for t in tracks if t.mood is None]
    if not pool:
        return None
    return min(pool, key=lambda t: (abs(t.duration_s - length_s), t.music_track_key))
