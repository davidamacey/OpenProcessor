"""The default music track of a memory (``INTERFACE.md`` section 13), pure.

The tracks of the memory's mood come first, else the tracks with no mood; among them the one whose
length is closest to the slideshow's, then the lowest ``music_track_key``. Tracks of another mood are
never used, so a library with none that fits gives no track rather than a wrong-feeling one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from src.domain.memory_timeline import (
    END_CARD_S,
    MUSIC_FADE_IN_S,
    MUSIC_FADE_OUT_S,
    MUSIC_GAIN_DB,
    EndCard,
    Music,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.memory_timeline import Timeline

LENGTH_S: Final = {'short': 30.0, 'standard': 60.0, 'long': 120.0}
"""The slideshow length a render request's ``length`` stands for (the memories' length presets)."""
MAX_END_CARD_LINES: Final = 10
"""The most lines an end card holds (the wire model's bound)."""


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


def with_default_music(timeline: Timeline, track_id: str) -> Timeline:
    """``timeline`` with the track ``track_id`` at the default level and fades from the start of the track.
    A timeline that already has music is returned as it is."""
    if timeline.music is not None:
        return timeline
    music = Music(track_id, 0.0, MUSIC_GAIN_DB, MUSIC_FADE_IN_S, MUSIC_FADE_OUT_S)
    return replace(timeline, music=music)


def with_credit(timeline: Timeline, credit: str | None) -> Timeline:
    """``timeline`` whose end card carries the music's ``credit`` line (an end card is added when there is
    none; a line already there is not repeated, and the card never holds more than
    :data:`MAX_END_CARD_LINES` lines). No credit leaves the timeline as it is."""
    if not credit:
        return timeline
    card = timeline.end_card
    lines = () if card is None else card.lines
    if credit in lines or len(lines) >= MAX_END_CARD_LINES:
        return timeline
    duration_s = END_CARD_S if card is None else card.duration_s
    return replace(timeline, end_card=EndCard((*lines, credit), duration_s))
