"""The face tracks of one video: which faces follow one person, and the face that stands for them (chapter 14).

The tracks themselves come from the video engine's tracker (NvDCF, ``INTERFACE.md`` change note of 3 December):
each stored face carries the engine's track number in ``faces.track_no``. This module is the pure part of what
the people service does with them: a tracker's track never spans two scene segments (a cut ends it), a face the
tracker did not follow is a track of its own, and one **exemplar** per track is the face the grouping sees
(``INTERFACE.md`` section 8). No I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class TrackFace:
    """One stored face of a video as the tracks job reads it."""

    face_key: int
    track_no: int | None
    """The engine's number; ``None``: the tracker did not follow this face."""
    t_s: float
    segment_no: int
    quality: float | None
    confirmed: bool
    """A person confirmed this face: it stays the exemplar (the lock rule)."""
    held: bool
    """An earlier run made it the exemplar (it has a ``face_state`` row): the exemplar stays put so a person's
    decisions on it keep applying to the track."""


@dataclass(frozen=True)
class Track:
    track_no: int
    start_s: float
    end_s: float
    exemplar_face_key: int
    face_keys: tuple[int, ...]

    @property
    def n_faces(self) -> int:
        return len(self.face_keys)


def exemplar_of(faces: Sequence[TrackFace]) -> TrackFace:
    """The face that stands for a track: a face a person confirmed, else the one an earlier run chose, else the
    best quality (the earliest, then the lowest key, on a tie)."""
    return min(
        faces,
        key=lambda f: (
            not f.confirmed,
            not f.held,
            -(f.quality if f.quality is not None else float('-inf')),
            f.t_s,
            f.face_key,
        ),
    )


def build_tracks(
    faces: Sequence[TrackFace], *, first_free: int
) -> tuple[list[Track], dict[int, int]]:
    """The tracks of a video's faces and the track number each face now has where it changed.

    A tracker's track that spans scene segments is split at the cut: its first segment keeps the number, each
    later segment takes the next free number; a face with no track gets one of its own. Two faces of one frame
    are two people (the same-frame rule), so of the faces of one frame that carry one number (face path P gives
    every face of a person box that person's number) the face a person confirmed, else the one an earlier run
    chose as exemplar, else the lowest key keeps it and each other takes the next free number.
    ``first_free`` is above every number the video has (``video_frames.track_base`` plus one). The result is a
    pure function of the faces, so a re-run on the stored numbers makes the same tracks and renumbers nothing.
    """
    ordered = sorted(faces, key=lambda f: (f.t_s, f.face_key))
    followed: dict[tuple[int, int], list[TrackFace]] = {}
    for face in ordered:
        if face.track_no is not None:
            followed.setdefault((face.track_no, face.segment_no), []).append(face)
    free = first_free
    parts: list[tuple[int, list[TrackFace]]] = []
    first_segment: dict[int, int] = {}
    crowded: list[TrackFace] = []
    for (number, segment), group in sorted(followed.items()):
        members, extra = _one_face_per_frame(group)
        crowded += extra
        first_segment.setdefault(number, segment)
        if first_segment[number] == segment:
            parts.append((number, members))
        else:
            parts.append((free, members))
            free += 1
    alone = sorted(
        [f for f in ordered if f.track_no is None] + crowded, key=lambda f: (f.t_s, f.face_key)
    )
    for face in alone:
        parts.append((free, [face]))
        free += 1
    tracks = [_track(number, members) for number, members in parts]
    renumbered = {
        f.face_key: number for number, members in parts for f in members if f.track_no != number
    }
    return sorted(tracks, key=lambda t: t.track_no), renumbered


def _one_face_per_frame(
    group: Sequence[TrackFace],
) -> tuple[list[TrackFace], list[TrackFace]]:
    """``group`` (one number in one segment, in time order) as the faces that stay on it, one per frame, and the
    faces of a crowded frame that leave it."""
    by_frame: dict[float, list[TrackFace]] = {}
    for face in group:
        by_frame.setdefault(face.t_s, []).append(face)
    stay: list[TrackFace] = []
    leave: list[TrackFace] = []
    for faces in by_frame.values():
        ranked = sorted(faces, key=lambda f: (not f.confirmed, not f.held, f.face_key))
        stay.append(ranked[0])
        leave += ranked[1:]
    return sorted(stay, key=lambda f: (f.t_s, f.face_key)), leave


def _track(track_no: int, members: Sequence[TrackFace]) -> Track:
    chosen = exemplar_of(members)
    return Track(
        track_no,
        min(f.t_s for f in members),
        max(f.t_s for f in members),
        chosen.face_key,
        tuple(sorted(f.face_key for f in members)),
    )
