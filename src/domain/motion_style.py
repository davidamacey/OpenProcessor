"""How a memory moves: the style of each mood (calm, warm, upbeat), pure data.

The style is the one place that says how fast a shot is held, which motions a mood favours, which
transition joins the shots and whether a portrait pair or a burst trio may share the frame. The timeline
builder reads the hold and the transitions (``memory_timeline.build_timeline``); the framing reads the
weights and the split rules (``framing.frame_timeline``). A mood no style knows (a memory with none) is
``warm``, which is also what the builder did before moods were told apart.

The numbers are our own starting values, set from the public memories curation research note
(sections 3.6 and 4, "Motion"), not measurements of a viewer:

* **Pace.** A still is held about 2 s at the medium pace (warm), longer when calm and shorter when upbeat
  (``hold_target_s``, which ``memory_timeline.hold_beats`` rounds to whole beats of the track). The first
  shot is held half as long again (``first_hold``) and the last twice as long (``last_hold``); the outro is
  the end card (``memory_timeline.END_CARD_S``, about 4 s).
* **Motion mix.** About two zooms (push in or pull out) to each pan, never a rotation (the vocabulary has
  none), aimed at the faces or else the subject's box by the framing; a shot whose crop is already a small
  part of the photo is not zoomed (``zoom_min_area``).
* **Shared frames.** Only photos that compose in a cell (the faces held by the cell's crop), and at most
  ``max_cards_in_row`` such frames in a row.
* **Joins.** Cuts inside a chapter and a fade between chapters; an upbeat memory cuts more and a calm one
  fades more (``within_every``: every n-th join inside a chapter fades; 0 is cuts only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.memory_timeline import Move, Transition


@dataclass(frozen=True)
class MotionStyle:
    """The look of one mood."""

    hold_target_s: float
    """The hold of a shot the beat grid rounds to a whole number of beats."""
    hold_s: float
    """The hold of a shot when the track has no beats."""
    weights: Mapping[Move, float]
    """How likely each motion is to be tried first for a shot; a motion with no weight is never chosen."""
    within: Transition
    """The transition that joins two shots of one chapter, on every ``within_every``-th join; the others are cuts."""
    within_every: int
    within_s: float
    chapter: Transition
    """The transition into the first shot of a chapter."""
    chapter_s: float
    chapter_card_s: float
    """Seconds the chapter's title stands over the first shot of the chapter."""
    split_odds: float
    """The chance that a portrait pair shares the frame (a burst trio always does)."""
    first_hold: float = 1.5
    """The first shot is held this many times the hold."""
    last_hold: float = 2.0
    """... and the last shot this many times."""
    max_cards_in_row: int = 2
    """The most shared frames that may follow one another."""
    zoom_min_area: float = 0.5
    """A crop that is less than this share of the photo is not pushed in or pulled out of (a portrait photo
    on the landscape frame is already a small part of it); it may still pan or hold."""
    demote: Transition = 'dissolve'
    """What a join becomes when two shots cannot be matched across a cut."""
    demote_s: float = 0.5
    name: str = field(default='warm', compare=False)


STYLES: Final[dict[str, MotionStyle]] = {
    'calm': MotionStyle(
        hold_target_s=2.5,
        hold_s=2.6,
        weights={'still': 0.15, 'pan': 0.25, 'push_in': 0.3, 'pull_out': 0.3},
        within='dissolve',
        within_every=2,
        within_s=0.7,
        chapter='dissolve',
        chapter_s=1.2,
        chapter_card_s=2.0,
        split_odds=0.5,
        demote_s=0.8,
        name='calm',
    ),
    'warm': MotionStyle(
        hold_target_s=2.0,
        hold_s=2.1,
        weights={'still': 0.05, 'pan': 0.3, 'push_in': 0.35, 'pull_out': 0.3},
        within='dissolve',
        within_every=4,
        within_s=0.5,
        chapter='dissolve',
        chapter_s=0.8,
        chapter_card_s=1.6,
        split_odds=0.6,
        name='warm',
    ),
    'upbeat': MotionStyle(
        hold_target_s=1.6,
        hold_s=1.7,
        weights={'still': 0.05, 'pan': 0.3, 'push_in': 0.38, 'pull_out': 0.27},
        within='dissolve',
        within_every=0,
        within_s=0.35,
        chapter='dissolve',
        chapter_s=0.5,
        chapter_card_s=1.2,
        split_odds=0.8,
        demote='slide',
        demote_s=0.35,
        name='upbeat',
    ),
}
DEFAULT_STYLE: Final = STYLES['warm']


def style_of(mood: str | None) -> MotionStyle:
    """The style of ``mood``; a memory with no mood, or one no style knows, gets the default."""
    return STYLES.get(mood or '', DEFAULT_STYLE)
