"""The moment of a video on a list that is not a search: where in it the thing the list asks for was found.

A search names the moment itself (:mod:`src.services.library.video.moments`). Every other list that holds a video
because something is in it names it here, in the shape the search uses (``VideoMoment``, the field ``moment`` of a
``MomentTile``):

* the classes a list asks for (its ``class_name`` filter, or the classes a smart album's rule keeps) open a video at
  its best object track (:func:`~src.services.library.video.moments.object_spans`);
* the persons a list asks for (its ``person`` filters, or the persons a smart album's rule keeps) open a video at the
  frame of the sharpest face of their tracks (:func:`person_spans`);
* a memory opens a video at the start of its highlight (:func:`highlights`).

One read per kind for the whole page of videos, never one per video. A video no read places keeps no moment, so a
list by date behaves as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.db.queries.library_filter.objects import LibraryScope
from src.db.queries.library_filter.people import canonical_person_id
from src.db.repos import video_highlight_reads, video_people_reads
from src.domain.library_rules import holds_meaning, positive_values
from src.domain.video_analysis import shown_span
from src.schemas.curation.library_moment import MomentTile
from src.services.library.video import moments
from src.services.library.video.moments import Span


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.schemas.curation.library_organise import PhotoTile

PERSON_TRACKS_MAX: Final = 2_000
"""The most tracks one page's person read returns (a page holds at most 500 videos)."""


def _rule_of(scope: FilterScope, f: LibraryFilterSpec) -> Mapping[str, Any] | None:
    """The stored rule of the smart album the list is, when it has one a plain filter can read."""
    if f.smart_album is None or not isinstance(scope, LibraryScope):
        return None
    rule = scope.smart_album_rules.get(f.smart_album)
    return None if rule is None or holds_meaning(rule) else rule


def _person_keys(
    scope: FilterScope, f: LibraryFilterSpec, rule: Mapping[str, Any] | None
) -> list[int]:
    """The live person each person the list asks for stands for (a person no longer held asks for nothing)."""
    if not isinstance(scope, LibraryScope):
        return []
    asked = [
        *(f.person or ()),
        *(f.person_any or ()),
        *(positive_values(rule, 'person') if rule else ()),
    ]
    found: set[int] = set()
    for given in asked:
        try:
            key = scope.person_keys.get(canonical_person_id(given))
        except ValueError:
            continue
        if key is not None:
            found.add(key)
    return sorted(found)


async def person_spans(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    person_keys: Sequence[int],
) -> dict[int, Span]:
    """The person moment of each of ``photo_keys`` that holds a track of ``person_keys``: the track of the
    sharpest face (the earliest on a tie), opened at the frame the face was found in."""
    tracks = await video_people_reads.person_tracks_in(
        session, project_id, photo_keys, person_keys, cap=PERSON_TRACKS_MAX
    )
    best: dict[int, video_people_reads.PersonTrack] = {}
    for track in tracks:
        have = best.get(track.photo_key)
        rank = (-(track.quality or 0.0), track.start_s)
        if have is None or rank < (-(have.quality or 0.0), have.start_s):
            best[track.photo_key] = track
    return {
        key: Span('person', t.t_s, *shown_span(t.start_s, t.end_s), t.quality or 0.0)
        for key, t in best.items()
    }


async def spans_for(
    session: AsyncSession,
    scope: FilterScope,
    project_id: uuid.UUID,
    f: LibraryFilterSpec,
    video_keys: Sequence[int],
) -> dict[int, Span]:
    """The moment of each video of ``video_keys`` for what the list ``f`` asks for: the class first, then the
    person for a video the class did not place, each with its storyboard tile. The session is inside ``project_tx``."""
    if not video_keys:
        return {}
    rule = _rule_of(scope, f)
    classes = [*(f.class_name or ()), *(positive_values(rule, 'class_name') if rule else ())]
    names = await moments.object_names(session, project_id, scope, classes, None)
    found = await moments.object_spans(session, project_id, video_keys, names) if names else {}
    persons = _person_keys(scope, f, rule)
    rest = [key for key in video_keys if key not in found]
    if persons and rest:
        found = {**found, **await person_spans(session, project_id, rest, persons)}
    return await moments.framed_by_key(session, project_id, found)


async def highlights(
    session: AsyncSession, project_id: uuid.UUID, video_keys: Sequence[int]
) -> dict[int, Span]:
    """The highlight of each video of ``video_keys`` that has one: where a memory opens it. Two reads (the highlights, the storyboards)."""
    found = await video_highlight_reads.spans_of(session, project_id, video_keys)
    return await moments.framed_by_key(
        session,
        project_id,
        {
            key: Span('highlight', h.start_s, *shown_span(h.start_s, h.end_s), h.score)
            for key, h in found.items()
        },
    )


def video_keys_of(tiles: Sequence[tuple[int, PhotoTile]]) -> list[int]:
    """The keys of the video tiles of a page: the only tiles a moment can be read for."""
    return [key for key, tile in tiles if tile.media_kind == 'video']


def attach(tiles: Sequence[tuple[int, PhotoTile]], spans: Mapping[int, Span]) -> list[MomentTile]:
    """The page's tiles as ``MomentTile`` rows, each video with its moment when one was found."""
    return [
        MomentTile(
            **tile.model_dump(),
            moment=moments.wire(spans[key], tile.image_id) if key in spans else None,
        )
        for key, tile in tiles
    ]
