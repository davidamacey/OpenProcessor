"""Step 1 of the video follow-up pass: place one video's object tracks in time and space (plan 15 section 4.4).

The pass reads the video's GPS segments the way the video's own track route does (``track.choose_track``: the
video's embedded track, else the GPX track that covers it the most; the library's location policy decides whether
positions are kept at all), turns each track's start, end and best moment into a time and a position with the
pure rules of :mod:`src.domain.track_place`, and writes them with the ledger row ``video_track_places`` ``done`` in
one transaction. What is written is within the location policy the caller read in this transaction: the points can
still be finer than it (the purge takes the tracks last), so every position is rounded or left out again, and a
coarse one is never interpolated.

The video's row is locked ``FOR SHARE`` first: a re-analysis rewinds that row in its first window's transaction, so
either it waits for this one (and then deletes the tracks and the ledger row this step wrote) or this step sees the
video as not analysed and writes nothing. A ledger row can never outlive the tracks it describes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from src.db.repos import video_track_places as repo
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.domain.location_policy import position_within, serves_places
from src.domain.track_place import PLACES_VERSION, TrackPlace, place_track
from src.services.library.video import track as video_track


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.video_track_time import Segment

ANALYSER_NAME: Final = 'video_track_places'


async def places_analyser(session: AsyncSession) -> int:
    """The analyser the ``video_track_places`` ledger rows name: the rules' version is its version."""
    return await get_or_create_analyser(
        session, kind=repo.KIND, name=ANALYSER_NAME, version=PLACES_VERSION, params={}
    )


async def _segments(
    session: AsyncSession, project: uuid.UUID, clock: repo.VideoClock, policy: str
) -> tuple[list[Segment], bool]:
    """The video's GPS segments on its own timeline and whether positions may be interpolated between their points
    (only when every row was stored in full); none for a video the library has no track for."""
    video = {
        'video_key': clock.video_key,
        'start_utc': clock.start_utc,
        'end_utc': clock.end_utc,
        'duration_s': clock.duration_s,
    }
    choice = await video_track.choose_track(session, project, video, policy)
    if choice.state is not None:
        return [], False
    alignment, segments, _stride = await video_track.read_segments(session, choice, video, policy)
    if alignment == 'none':
        return [], False
    return segments, all(row['policy_applied'] == 'store' for row in choice.rows)


def _kept(at: tuple[float, float] | None, policy: str) -> tuple[float, float] | None:
    return None if at is None else position_within(at[0], at[1], policy)


def _within(place: TrackPlace, policy: str) -> TrackPlace:
    """The track's place as ``policy`` lets it be stored: the path length goes with the positions."""
    return replace(
        place,
        start=_kept(place.start, policy),
        end=_kept(place.end, policy),
        best=_kept(place.best, policy),
        path_m=place.path_m if serves_places(policy) else None,
    )


async def place_video(
    session: AsyncSession, project: uuid.UUID, photo_key: int, *, analyser: int, policy: str
) -> int | None:
    """Place the tracks of one video and settle its ledger row; how many tracks were placed, or ``None`` when the
    video is not analysed (gone, or a re-analysis is under way) and nothing was written. The session is inside
    ``project_tx``; the caller commits."""
    clock = await repo.lock_analysed_video(session, project, photo_key)
    if clock is None:
        return None
    spans = await repo.track_spans(session, photo_key)
    segments: list[Segment] = []
    interpolate = False
    if spans:
        segments, interpolate = await _segments(session, project, clock, policy)
    places = [
        _within(
            place_track(span, segments, video_start_utc=clock.start_utc, interpolate=interpolate),
            policy,
        )
        for span in spans
    ]
    await repo.store_places(session, photo_key, places)
    await record_ledger(session, project, [LedgerEntry(photo_key, repo.KIND, analyser, 'done')])
    return len(places)
