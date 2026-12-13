"""The analysis of one video as the database keeps it: its job facts, the window store and the poster.

A window (one engine call's worth of stills, at most ``WINDOW_MAX_S`` of media) is written in the caller's
one transaction (:func:`store_window`): the frames upserted on (``photo_key``, ``t_s``) so a repeated window
stores nothing twice, the frames' vectors by key set in the video-frame space, the faces of each frame with
their ``video_frame_key`` and ``track_no`` and their vectors in the face space (and **no** ``face_state``
row: a video's faces enter the grouping only through its tracks), the text lines of each frame, the ended
object tracks with their appearance vectors in the video-track space, and ``library_videos.analysed_to_s``, the
resume point. One statement per table.

``t_s`` is a ``real`` column (4 bytes): :func:`frame_time` is the value the column holds, and every key the
caller builds from a time goes through it, so the time the engine sent and the time read back are the same.

A video has one track numbering across ``faces.track_no``, ``video_object_tracks`` and
``video_face_tracks``; :func:`track_base` is the highest number stored, which a resumed analysis adds to the
engine's numbers (the engine counts from 1 per request).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import ARRAY, BigInteger, Text, bindparam, delete, text
from sqlalchemy.types import REAL

from src.db.models.boxes import TextLine
from src.db.models.library_video import VideoFrame, VideoObjectTrack
from src.db.repos.analysers import FOLLOW_UP_LEDGER_KINDS, forget_ledger_kinds
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.faces import face_keys_by_id
from src.db.repos.photo_colours import replace_colours
from src.db.repos.results import ResultWrite, upsert_results
from src.db.repos.text_search import insert_text_lines
from src.db.repos.upserts import any_of, upsert_distinct
from src.db.repos.vectors import VectorRow, delete_vectors, replace_vectors
from src.db.repos.video_still_boxes import (
    BestStill,
    BoxAnalysers,
    StillBoxWrite,
    replace_still_boxes,
    store_best_stills,
)
from src.db.repos.video_track_vectors import delete_for_videos, write_vectors
from src.domain.embedding_spaces import Role, Target
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.embedding_spaces import SpaceRow
    from src.domain.colours import ColourHit


def frame_time(t_s: float) -> float:
    """The value of ``video_frames.t_s`` for ``t_s``: rounded to 4 bytes as the ``real`` column does."""
    return float(np.float32(t_s))


@dataclass(frozen=True)
class VideoJobFacts:
    """A registered video as the analysis job reads it, in one statement."""

    photo_key: int
    video_key: int
    image_id: uuid.UUID
    width: int
    height: int
    size_bytes: int
    path: str
    source_state: str
    duration_s: float | None
    frame_rate: float | None
    rotation_deg: int
    analysed_to_s: float | None
    analysed_at: Any
    trashed: bool
    requested_choice: Any
    """The choice the video asked for (``None``: it follows the library's)."""
    analysed_choice: Any
    analysed_stages: list[str] | None
    sample_every_s: float | None
    """What the run's first window stored: the choice, the stages and the step its frames were made with."""
    reanalyse_from_zero: bool
    """The next run starts at 0 s and drops what an earlier one stored with its first window."""
    confirmed_losses: Any
    """The losses (``[kind, stage]`` pairs) the person confirmed for that run; ``None``: none."""


_FACTS = text(
    'SELECT ph.photo_key, v.video_key, ph.image_id, ph.width, ph.height, v.size_bytes, v.path, v.source_state, v.duration_s, '
    'v.frame_rate, COALESCE(v.rotation_deg, 0) AS rotation_deg, v.analysed_to_s, v.analysed_at, '
    '(ps.trashed_at IS NOT NULL) AS trashed, v.requested_choice, v.analysed_choice, v.analysed_stages, '
    'v.sample_every_s, v.reanalyse_from_zero, v.confirmed_losses '
    'FROM photos ph JOIN library_videos v ON v.photo_key = ph.photo_key '
    'JOIN photo_state ps ON ps.photo_key = ph.photo_key '
    'WHERE ph.project_id = :project AND ph.image_id = :image_id'
)
_TRACK_BASE = text(
    'SELECT GREATEST('
    '(SELECT COALESCE(max(track_no), 0) FROM faces WHERE photo_key = :photo AND track_no IS NOT NULL), '
    '(SELECT COALESCE(max(track_no), 0) FROM video_object_tracks WHERE photo_key = :photo), '
    '(SELECT COALESCE(max(track_no), 0) FROM video_face_tracks WHERE photo_key = :photo))'
)
_FRAME_KEYS = text(
    'SELECT video_frame_key, t_s FROM video_frames WHERE photo_key = :photo AND t_s = ANY(:times)'
).bindparams(bindparam('times', type_=ARRAY(REAL())))
_SEGMENT_NEXT = text(
    'SELECT COALESCE(max(segment_no), -1) + 1 FROM video_frames WHERE photo_key = :photo'
)
_RESUME = text(
    'UPDATE library_videos SET analysed_to_s = GREATEST(COALESCE(analysed_to_s, 0), :to_s) '
    'WHERE photo_key = :photo'
)


async def video_facts(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID
) -> VideoJobFacts | None:
    """The video ``image_id`` names, or ``None`` (``uq_photos_image_id``, then the unique ``photo_key`` of
    ``library_videos`` and the primary key of ``photo_state``)."""
    row = (await session.execute(_FACTS, {'project': project, 'image_id': image_id})).one_or_none()
    if row is None:
        return None
    return VideoJobFacts(**row._mapping)


async def track_base(session: AsyncSession, photo_key: int) -> int:
    """The highest track number of the video in its faces, object tracks and face tracks, ``0`` for none:
    three index reads (``ix_faces_video_track``, the two primary keys) in one statement."""
    return int((await session.execute(_TRACK_BASE, {'photo': photo_key})).scalar_one())


async def next_segment(session: AsyncSession, photo_key: int) -> int:
    """The first scene segment number a resumed analysis may use: one above the stored ones (``0`` for none)."""
    return int((await session.execute(_SEGMENT_NEXT, {'photo': photo_key})).scalar_one())


@dataclass(frozen=True)
class FaceWrite:
    """One face of a frame: the ``faces`` row the photo path builds (``ingest_library.library_rows``) with
    the engine's track, and its vector."""

    row: Mapping[str, Any]
    track_no: int | None
    vector: Sequence[float]


@dataclass(frozen=True)
class FrameWrite:
    """One sampled frame: its measurements, its vector, its faces and its text lines."""

    t_s: float
    segment_no: int
    quality: float | None
    motion: float | None
    still_key: str | None
    vector: Sequence[float] | None
    faces: Sequence[FaceWrite]
    text_lines: Sequence[Mapping[str, Any]]
    still_sha256: str | None = None
    """The SHA-256 (hex) of the kept still's bytes: what its landing in a labeling project is checked against."""
    boxes: Sequence[StillBoxWrite] = ()
    """The boxes found in the kept still (only while the choice keeps stills for labeling)."""


@dataclass(frozen=True)
class TrackWrite:
    """One object track the engine ended (its number already offset), with the registry's class name."""

    track_no: int
    class_name: str
    start_s: float
    end_s: float
    best_t_s: float
    best_box: Sequence[float]
    score: float
    n_frames: int
    appearance: Sequence[float] | None = None
    """The track's appearance vector as the engine sent it (``None``: the track's group makes none)."""
    appearance_model: str | None = None
    """The served model name that made ``appearance``."""
    sample_boxes: Sequence[float] | None = None
    """Flat ``t_s, x1, y1, x2, y2`` of each sampled still where the track had a box, in time order (``None``: none)."""
    best_still: BestStill | None = None
    """The kept still the track is read on for plates (a vehicle track of a run with ``plates``); ``None``: none."""


@dataclass(frozen=True)
class RunStart:
    """What the first window of a run stores beside the window: what the run is made with, and whether it first
    drops what an earlier analysis stored (a video flagged ``reanalyse_from_zero``)."""

    reset: bool
    choice: Mapping[str, Any]
    stages: Sequence[str]
    sample_every_s: float


@dataclass(frozen=True)
class WindowWrite:
    frames: Sequence[FrameWrite]
    tracks: Sequence[TrackWrite]
    analysed_to_s: float
    start: RunStart | None = None
    """Set on the first window of a run only: its transaction holds the reset and the run's record."""
    cleared_stills: Sequence[str] = ()
    """The still keys of kept stills this window supersedes: the caller deletes the files after the commit, and the
    transaction stops their frame rows naming them."""


@dataclass(frozen=True)
class WindowSpaces:
    """The vector spaces a window writes: the video-frame space and, when faces are on, the face space, and the
    video-track space of the object tracks (``None``: the library has none yet)."""

    frame: SpaceRow
    face: SpaceRow | None
    track: SpaceRow | None = None
    track_model: str | None = None
    """The served model name of the track space's encoder: a track vector made by another model is never stored."""


@dataclass(frozen=True)
class StoredWindow:
    """What :func:`store_window` did beyond its rows."""

    dropped: list[str]
    """The store keys of the still files the run's reset dropped (the caller deletes them after the commit)."""
    tracks_without_vector: int
    """Tracks that came with an appearance vector which was not stored: no track space, another model's vector, a
    vector of another width."""


def usable_appearance(track: TrackWrite, spaces: WindowSpaces) -> bool:
    """Whether the track's vector belongs in the track space: the space exists, the vector says which model made it,
    that model is the space's and the vector has the space's width. Anything else is stored without a vector."""
    space = spaces.track
    return (
        space is not None
        and bool(track.appearance)
        and track.appearance_model is not None
        and track.appearance_model == spaces.track_model
        and len(track.appearance or ()) == space.dim
    )


async def _store_frames(
    session: AsyncSession, project: uuid.UUID, photo_key: int, frames: Sequence[FrameWrite]
) -> dict[float, int]:
    await upsert_distinct(
        session,
        VideoFrame,
        [
            {
                'project_id': project,
                'photo_key': photo_key,
                't_s': frame_time(f.t_s),
                'segment_no': f.segment_no,
                'quality': f.quality,
                'motion': f.motion,
                'faces': len(f.faces),
                'has_text': bool(f.text_lines),
                'still_key': f.still_key,
                'still_sha256': f.still_sha256,
            }
            for f in frames
        ],
        key=('photo_key', 't_s'),
    )
    rows = await session.execute(
        _FRAME_KEYS, {'photo': photo_key, 'times': [frame_time(f.t_s) for f in frames]}
    )
    return {frame_time(r.t_s): r.video_frame_key for r in rows}


async def _store_faces(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    photo_key: int,
    keys: Mapping[float, int],
    frames: Sequence[FrameWrite],
    space: SpaceRow | None,
) -> None:
    rows = [
        {
            **face.row,
            'photo_key': photo_key,
            'video_frame_key': keys[frame_time(frame.t_s)],
            'track_no': face.track_no,
        }
        for frame in frames
        for face in frame.faces
    ]
    if not rows or space is None:
        return
    await upsert_results(session, project, [ResultWrite('faces', rows)])
    face_keys = await face_keys_by_id(session, project, [to_wire(r['face_id']) for r in rows])
    await replace_vectors(
        session,
        project,
        lock_key,
        space,
        [
            VectorRow(face_keys[to_wire(face.row['face_id'])], face.vector)
            for frame in frames
            for face in frame.faces
        ],
    )


async def _store_text(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    analyser: int,
    keys: Mapping[float, int],
    frames: Sequence[FrameWrite],
) -> None:
    """Replace the whole-frame lines of the window's frames: delete by ``ix_text_lines_video_frame_key``,
    insert in one statement per :data:`~src.db.repos.text_search.LINE_INSERT_CHUNK` rows."""
    frame_keys = [keys[frame_time(f.t_s)] for f in frames]
    await session.execute(
        delete(TextLine).where(
            TextLine.project_id == project, any_of(TextLine.video_frame_key, frame_keys)
        )
    )
    rows = [
        {
            'project_id': project,
            'photo_key': photo_key,
            'item_key': None,
            'analyser_id': analyser,
            'video_frame_key': keys[frame_time(f.t_s)],
            'seq': seq,
            'text': line['text'],
            'box_norm': list(line['box_norm']),
            'polygon': None if line.get('polygon') is None else list(line['polygon']),
            'det_score': line.get('det_score'),
            'rec_score': line.get('rec_score'),
        }
        for f in frames
        for seq, line in enumerate(f.text_lines)
    ]
    await insert_text_lines(session, rows)


async def store_window(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    photo_key: int,
    window: WindowWrite,
    spaces: WindowSpaces,
    *,
    text_analyser: int,
    box_analysers: BoxAnalysers | None = None,
    object_analyser: int | None = None,
) -> StoredWindow:
    """Write one window in the caller's transaction; the store keys of the still files the run's reset dropped
    (the caller deletes them after the commit; empty for any window but the first of a reset run) and how many
    tracks arrived with a vector that was not stored.
    ``box_analysers`` (``None``: the choice keeps no stills for labeling) names the sources whose boxes in the
    window's frames are replaced by the window's own. ``object_analyser`` is the analyser of the object detector, which
    a track's ``best_still`` row of the ``object`` source is written under (needed whenever a track carries one).

    The first window of a run (``window.start``) first drops what an earlier analysis stored, in the same
    transaction as the new window, so a refusal or a failure before this commit leaves the video as it was.
    A window with no frame still writes its tracks and moves the resume point: the engine closes a window
    at its time limit whether or not it took a still.
    """
    dropped: list[str] = []
    if window.start is not None:
        dropped = await begin_run(session, lock_key, photo_key, window.start, spaces)
    keys: dict[float, int] = {}
    if window.frames:
        keys = await _store_frames(session, project, photo_key, window.frames)
        await replace_vectors(
            session,
            project,
            lock_key,
            spaces.frame,
            [
                VectorRow(keys[frame_time(f.t_s)], f.vector)
                for f in window.frames
                if f.vector is not None
            ],
        )
        await _store_faces(session, project, lock_key, photo_key, keys, window.frames, spaces.face)
        await _store_text(session, project, photo_key, text_analyser, keys, window.frames)
        if box_analysers is not None:
            await replace_still_boxes(
                session,
                project,
                photo_key,
                box_analysers,
                {keys[frame_time(f.t_s)]: f.boxes for f in window.frames},
            )
    await _clear_stills(session, photo_key, window.cleared_stills)
    await upsert_distinct(
        session,
        VideoObjectTrack,
        [
            {
                'project_id': project,
                'photo_key': photo_key,
                'track_no': t.track_no,
                'class_name': t.class_name,
                'start_s': t.start_s,
                'end_s': t.end_s,
                'best_t_s': t.best_t_s,
                'best_box': list(t.best_box),
                'score': t.score,
                'n_frames': t.n_frames,
                'sample_boxes': None if t.sample_boxes is None else list(t.sample_boxes),
            }
            for t in window.tracks
        ],
        key=('photo_key', 'track_no'),
    )
    await _store_best_stills(session, project, photo_key, window.tracks, object_analyser)
    refused = await _store_track_vectors(
        session, project, lock_key, photo_key, window.tracks, spaces
    )
    await session.execute(_RESUME, {'to_s': window.analysed_to_s, 'photo': photo_key})
    return StoredWindow(dropped, refused)


_CLEAR_STILLS = text(
    'UPDATE video_frames SET still_key = NULL, still_sha256 = NULL '
    'WHERE photo_key = :photo AND still_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(Text())))


async def _clear_stills(session: AsyncSession, photo_key: int, keys: Sequence[str]) -> None:
    """Stop the frame rows of the video naming still files the window supersedes (the caller deletes the files after
    the commit): one statement on ``uq_video_frames_time``'s leading ``photo_key``, a video having at most
    ``MAX_FRAMES_PER_VIDEO`` frames."""
    if keys:
        await session.execute(_CLEAR_STILLS, {'photo': photo_key, 'keys': sorted(set(keys))})


async def _store_best_stills(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    tracks: Sequence[TrackWrite],
    analyser: int | None,
) -> None:
    """The ``object`` still box of each ended track's final pick and the track's ``best_still_box_key``; after the
    tracks' own upsert, so the track rows exist."""
    best = {t.track_no: t for t in tracks if t.best_still is not None}
    if not best:
        return
    if analyser is None:
        msg = 'a track carries a best still but the window has no object analyser'
        raise ValueError(msg)
    times = {frame_time(t.best_still.t_s) for t in best.values() if t.best_still is not None}
    rows = await session.execute(_FRAME_KEYS, {'photo': photo_key, 'times': sorted(times)})
    frames = {frame_time(r.t_s): r.video_frame_key for r in rows}
    picked = {
        no: (t.class_name, frames[frame_time(t.best_still.t_s)], t.best_still)
        for no, t in best.items()
        if t.best_still is not None and frame_time(t.best_still.t_s) in frames
    }
    if picked:
        await store_best_stills(session, project, photo_key, picked, analyser)


async def _store_track_vectors(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    photo_key: int,
    tracks: Sequence[TrackWrite],
    spaces: WindowSpaces,
) -> int:
    """The appearance vectors of the window's tracks that belong in the track space (never a vector of another
    model: fail closed); how many tracks sent one that did not."""
    sent = [t for t in tracks if t.appearance]
    usable = [t for t in sent if usable_appearance(t, spaces)]
    if usable and spaces.track is not None:
        await write_vectors(
            session,
            project,
            lock_key,
            spaces.track,
            photo_key,
            {t.track_no: t.appearance or () for t in usable},
        )
    return len(sent) - len(usable)


@dataclass(frozen=True)
class PosterWrite:
    """What the poster still gave the video: its placeholder and thumbnail, its whole-frame vector and its quality
    signals (the video's own, as a photo's)."""

    t_s: float
    thumbhash: bytes | None
    aspect: float
    grid_key: str | None
    vector: Sequence[float] | None
    """The whole-frame vector; ``None`` while the video's choice has ``embed_frame`` off."""
    sharpness: float | None
    exposure: float | None
    colours: Sequence[ColourHit] | None


_DONE = text(
    'UPDATE library_videos SET analysed_at = now(), analysis_version = :version, '
    'poster_t_s = :poster, analysed_to_s = COALESCE(:duration, analysed_to_s) '
    'WHERE photo_key = :photo'
)
_ROUTE = text(
    'UPDATE photos SET decode_route = :route WHERE photo_key = :photo AND decode_route <> :route'
)


async def finish_video(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    photo_key: int,
    *,
    poster: PosterWrite | None,
    frame_space: SpaceRow | None,
    analysers: Mapping[str, int],
    version: str,
    route: str,
    duration_s: float | None,
) -> None:
    """After the last window: the poster's thumbnail row, signals and whole-frame vector (a video is read by
    every photo path through them), the analysis facts of the video row and the decode route that was used.
    ``analysers`` names the ``renditions`` and ``signals`` analysers."""
    if poster is not None:
        writes = [
            ResultWrite(
                'photo_derivatives',
                [
                    {
                        'photo_key': photo_key,
                        'analyser_id': analysers['renditions'],
                        'thumbhash': poster.thumbhash,
                        'aspect': poster.aspect,
                        'grid_key': poster.grid_key,
                    }
                ],
            )
        ]
        if poster.sharpness is not None:
            writes.append(
                ResultWrite(
                    'photo_signals',
                    [
                        {
                            'photo_key': photo_key,
                            'analyser_id': analysers['signals'],
                            'sharpness': poster.sharpness,
                            'exposure': poster.exposure,
                            'colours_read': poster.colours is not None,
                        }
                    ],
                )
            )
        await upsert_results(session, project, writes)
        if poster.sharpness is not None:
            await replace_colours(session, project, {photo_key: poster.colours or ()})
        if frame_space is not None and poster.vector is not None:
            await replace_vectors(
                session, project, lock_key, frame_space, [VectorRow(photo_key, poster.vector)]
            )
    await session.execute(
        _DONE,
        {
            'version': version,
            'poster': None if poster is None else frame_time(poster.t_s),
            'duration': duration_s,
            'photo': photo_key,
        },
    )
    await session.execute(_ROUTE, {'route': route, 'photo': photo_key})


_DROPPABLE = text(
    'SELECT video_frame_key, still_key FROM video_frames WHERE photo_key = ANY(:photos) AND NOT EXISTS ('
    'SELECT 1 FROM faces f JOIN face_state fs ON fs.face_key = f.face_key '
    "WHERE f.video_frame_key = video_frames.video_frame_key AND fs.person_state = 'confirmed')"
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))
_FACES_OF = text('SELECT face_key FROM faces WHERE video_frame_key = ANY(:frames)').bindparams(
    bindparam('frames', type_=ARRAY(BigInteger()))
)
_DROP_FRAMES = text('DELETE FROM video_frames WHERE video_frame_key = ANY(:frames)').bindparams(
    bindparam('frames', type_=ARRAY(BigInteger()))
)
_DROP_TRACKS = text('DELETE FROM video_object_tracks WHERE photo_key = ANY(:photos)').bindparams(
    bindparam('photos', type_=ARRAY(BigInteger()))
)
_DROP_STILL_BOXES = text('DELETE FROM video_still_boxes WHERE photo_key = ANY(:photos)').bindparams(
    bindparam('photos', type_=ARRAY(BigInteger()))
)
_REWIND = text(
    'UPDATE library_videos SET analysed_at = NULL, analysed_to_s = NULL, poster_t_s = NULL '
    'WHERE photo_key = ANY(:photos)'
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))
_RECORD_RUN = text(
    'UPDATE library_videos SET analysed_choice = CAST(:choice AS jsonb), analysed_stages = :stages, '
    'sample_every_s = :step, reanalyse_from_zero = false, confirmed_losses = NULL, refusal_basis = NULL WHERE photo_key = :photo'
).bindparams(bindparam('stages', type_=ARRAY(Text())))
_FLAG = text(
    'UPDATE library_videos SET reanalyse_from_zero = true, confirmed_losses = NULL, refusal_basis = NULL '
    'WHERE photo_key = ANY(:photos)'
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))
_CONFIRM = text(
    'UPDATE library_videos SET confirmed_losses = CAST(:losses AS jsonb) WHERE photo_key = ANY(:photos)'
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))
_SET_BASIS = text('UPDATE library_videos SET refusal_basis = :basis WHERE photo_key = :photo')
_SET_REQUESTED = text(
    'UPDATE library_videos SET requested_choice = CAST(:choice AS jsonb) WHERE photo_key = ANY(:photos)'
).bindparams(bindparam('photos', type_=ARRAY(BigInteger())))
_SURVIVOR_NUMBERS = text(
    'SELECT COALESCE(max(f.track_no), 0) AS base, COALESCE(max(v.segment_no), -1) + 1 AS segment '
    'FROM video_frames v LEFT JOIN faces f ON f.video_frame_key = v.video_frame_key AND f.track_no IS NOT NULL '
    'WHERE v.photo_key = :photo AND EXISTS (SELECT 1 FROM faces c JOIN face_state fs ON fs.face_key = c.face_key '
    "WHERE c.video_frame_key = v.video_frame_key AND fs.person_state = 'confirmed')"
)


@dataclass(frozen=True)
class Reset:
    """What :func:`reset_for_analysis` dropped: the frames, and the store keys of their still files."""

    frames: int
    still_keys: list[str]


async def reset_for_analysis(
    session: AsyncSession,
    lock_key: int,
    photos: Sequence[int],
    spaces: WindowSpaces,
) -> Reset:
    """Send videos back to the start of their analysis; what was dropped.

    Every frame of the videos goes with its faces, text lines and vectors, and their object tracks, except a
    frame that holds a face a person confirmed (their decision stays, and the new analysis writes its frame
    again in place). The follow-up pass's ledger rows go (:data:`FOLLOW_UP_LEDGER_KINDS`): the tracks and readings they
    described are gone, so the next analysis places and reads the video again. The still boxes of every frame go, a kept frame's too: they are machine output of the earlier
    run, and their track numbers belong to tracks that are gone. The resume point and the analysed time are cleared; the caller sets the ledger rows.
    One statement per table, by key set.
    """
    if not photos:
        return Reset(0, [])
    keys = sorted(set(photos))
    found = list(await session.execute(_DROPPABLE, {'photos': keys}))
    frames = [r[0] for r in found]
    if frames:
        faces = [r[0] for r in await session.execute(_FACES_OF, {'frames': frames})]
        await session.execute(_DROP_FRAMES, {'frames': frames})
        await delete_vectors(session, lock_key, [spaces.frame], frames)
        if spaces.face is not None and faces:
            await delete_vectors(session, lock_key, [spaces.face], faces)
    if spaces.track is not None:
        await delete_for_videos(session, lock_key, spaces.track, keys)
    await session.execute(_DROP_TRACKS, {'photos': keys})
    await session.execute(_DROP_STILL_BOXES, {'photos': keys})
    await forget_ledger_kinds(session, keys, FOLLOW_UP_LEDGER_KINDS)
    await session.execute(_REWIND, {'photos': keys})
    return Reset(len(frames), [r[1] for r in found if r[1] is not None])


async def begin_run(
    session: AsyncSession,
    lock_key: int,
    photo_key: int,
    start: RunStart,
    spaces: WindowSpaces,
) -> list[str]:
    """The first window's share of a run: drop what an earlier analysis stored (when the video is flagged) and
    record what this run is made with, clearing the flag. The still keys dropped are returned."""
    dropped: list[str] = []
    if start.reset:
        dropped = (await reset_for_analysis(session, lock_key, [photo_key], spaces)).still_keys
    await session.execute(
        _RECORD_RUN,
        {
            'choice': json.dumps(start.choice),
            'stages': list(start.stages),
            'step': start.sample_every_s,
            'photo': photo_key,
        },
    )
    return dropped


async def flag_for_reanalysis(
    session: AsyncSession,
    photos: Sequence[int],
    *,
    confirmed: Mapping[int, Sequence[Sequence[str]]] | None = None,
) -> None:
    """Mark videos so their next analysis starts from zero. Nothing stored is dropped now: the first window of
    that run drops it, in its own transaction. ``confirmed`` names, for a video, the losses (``[kind, stage]``) the
    person confirmed; the job refuses a loss outside them (a model removed since). Videos with none confirmed
    clear what an earlier flag left."""
    if not photos:
        return
    await session.execute(_FLAG, {'photos': sorted(set(photos))})
    groups: dict[str, list[int]] = {}
    for key, losses in (confirmed or {}).items():
        if losses:
            groups.setdefault(json.dumps(sorted([k, s] for k, s in losses)), []).append(key)
    for document, keys in groups.items():
        await session.execute(_CONFIRM, {'photos': sorted(keys), 'losses': document})


async def set_refusal_basis(session: AsyncSession, photo_key: int, basis: str | None) -> None:
    """Record what the engine's refusal of the video's tasks was made under (``None``: not an engine's refusal)."""
    await session.execute(_SET_BASIS, {'basis': basis, 'photo': photo_key})


async def set_requested_choice(
    session: AsyncSession, photos: Sequence[int], choice: Mapping[str, Any] | None
) -> None:
    """Replace the choice each of ``photos`` asked for (``None``: they follow the library's again)."""
    if photos:
        document = None if choice is None else json.dumps(choice)
        await session.execute(_SET_REQUESTED, {'photos': sorted(set(photos)), 'choice': document})


async def run_numbers(session: AsyncSession, photo_key: int, *, from_zero: bool) -> tuple[int, int]:
    """``(track base, next segment)`` a run numbers its tracks and scene segments from. A run that starts from
    zero numbers after what survives its reset (the frames that hold a face a person confirmed), not after what
    the reset drops."""
    if not from_zero:
        return await track_base(session, photo_key), await next_segment(session, photo_key)
    row = (await session.execute(_SURVIVOR_NUMBERS, {'photo': photo_key})).one()
    return int(row.base), int(row.segment)


async def primary_spaces(session: AsyncSession, project: uuid.UUID) -> dict[Target, SpaceRow]:
    """The live primary vector space of each target of the project (video frame, face, frame, ...)."""
    live = await list_spaces(session, project, live_only=True)
    return {s.target: s for s in live if s.role is Role.PRIMARY}
