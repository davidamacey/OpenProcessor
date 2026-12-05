"""The mood of a memory, which picks its music (INTERFACE section 13). No model returns a mood.

In order: the ``mood`` of the meaning that decides the memory's event kind or theme, else the table by
holiday name, else the default of the memory kind.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal


if TYPE_CHECKING:
    from collections.abc import Iterable

Mood = Literal['calm', 'warm', 'upbeat']

DEFAULT_MOODS: Final[dict[str, Mood]] = {
    'on_this_day': 'calm',
    'trip': 'upbeat',
    'event': 'warm',
    'person': 'warm',
    'holiday': 'warm',
    'birthday': 'upbeat',
    'calendar': 'warm',
    'theme': 'calm',
    'prompt': 'calm',
    'period': 'calm',
    'rediscover': 'calm',
    'tradition': 'warm',
    'group': 'warm',
    'last_seen': 'calm',
}
"""One mood for every memory kind of ``memory_details.kind``."""

HOLIDAY_MOODS: Final[dict[str, Mood]] = {
    'christmas': 'warm',
    'christmas day': 'warm',
    'easter': 'calm',
    'new year': 'upbeat',
    "new year's day": 'upbeat',
    'halloween': 'upbeat',
    'thanksgiving': 'warm',
    "valentine's day": 'warm',
    'independence day': 'upbeat',
}
"""The holidays whose mood differs from the kind's default, by lower-case name."""


def mood_of(
    kind: str,
    *,
    meaning_moods: Iterable[tuple[float, Mood | None]] = (),
    holiday: str | None = None,
) -> Mood:
    """The mood of a memory of ``kind``.

    ``meaning_moods`` are ``(score, mood)`` of the event-kind and theme meanings the memory matches: the
    best-scoring one that has a mood wins. A holiday name in the table comes next, then the kind's default.

    Raises:
        KeyError: ``kind`` is not a memory kind.
    """
    with_mood = [(score, mood) for score, mood in meaning_moods if mood is not None]
    if with_mood:
        return max(with_mood, key=lambda pair: pair[0])[1]
    if holiday is not None and (found := HOLIDAY_MOODS.get(holiday.strip().lower())):
        return found
    return DEFAULT_MOODS[kind]
