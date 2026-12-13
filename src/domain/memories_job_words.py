"""The sentences a finished memories build is served with (``result.sentence`` of job ``library_memories_build``).

The web and the phone show the sentence as it is: the screen decides none of it. The minimum a memory needs is
read from the library's ``memories_profile`` (:func:`fewest_photos`), never written here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from src.schemas.curation.memories_profile import CandidateMinimums

UP_TO_DATE: Final = 'Your memories are up to date: there is nothing new to make.'
MEMORIES_OFF: Final = 'Memories are switched off in the library settings.'
PAUSED: Final = 'The build was paused before it finished.'


def fewest_photos(minimums: CandidateMinimums) -> int:
    """The fewest eligible photos any kind of memory needs before it is made: the smallest of the kinds' minimums
    and of the distinct moments every memory needs (``event_moments``)."""
    return min(
        minimums.on_this_day,
        minimums.trip,
        minimums.event,
        minimums.event_moments,
        minimums.person,
        minimums.group,
        minimums.last_seen,
    )


def made(created: int, rebuilt: int) -> str:
    """``Made 3 memories.`` (``Made 1 memory.``), and the ones rebuilt when none is new."""
    if created:
        return f'Made {created} {"memory" if created == 1 else "memories"}.'
    return f'Updated {rebuilt} {"memory" if rebuilt == 1 else "memories"}.'


def too_few_photos(n: int) -> str:
    return f'Not enough photos yet: a memory needs at least {n} photos taken close together in time and place.'
