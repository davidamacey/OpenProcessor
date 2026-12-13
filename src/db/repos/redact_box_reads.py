"""The boxes a surface blurs or covers, read for a page of photos (Q11) or for one video (Q13) (plan 15 section 4.5).

Every function takes a session inside ``project_tx`` and never commits. The statements are module constants so
the plan test (``tests/db/test_redact_box_plans.py``) reads the very text the code sends.

Q11, a page of photos by ``photo_key = ANY``: the ledger rows (``analysis_ledger`` primary key), the videos among
them (``uq_library_videos_photo``), a photo's faces (``ix_faces_photo_key``), the faces of a video's poster frame
(``uq_video_frames_time``, ``fk_index('faces', 'video_frame_key')``), a photo's plate boxes (``ix_item_state_photo_rank``,
then ``uq_box_state_item_box``), and the vehicle tracks that run over a poster's time (primary key of
``video_object_tracks``).
Q11f, the faces and vehicle tracks of a page of video frames named by (photo key, time), for the kept stills a
page shows: ``unnest`` of the pairs, the same indexes as Q11 (``uq_video_frames_time``, the primary key of
``video_object_tracks``).
Q13m, the set form of Q13 for the videos of a zip or a page of a list (``photo_key`` through ``unnest``, each key with
its own row cap, so one long video cannot crowd out the others): the same indexes as Q13 (``uq_video_frames_time``,
the primary key of ``video_object_tracks``). It answers only for a video whose frames, faces and tracks fit one page of
Q13; a longer one is read page by page with Q13.
Q13, one video: its frames from a time on (``uq_video_frames_time``), their faces, and the vehicle tracks that
overlap the page (primary key of ``video_object_tracks``). Both read a vehicle track's best still and the plate boxes
found in it by ``video_still_boxes``' primary key and ``ix_video_still_boxes_parent``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger, Float, Text

from src.domain.redaction_track import SAMPLE_TOLERANCE_S, BestStill, Box, FaceBox, VehicleTrack
from src.domain.video_analysis import SAMPLE_EVERY_S


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

FRAMES_PER_PAGE: Final = 900
"""The most sampled frames one redaction answer covers (the longest video: plan 15 section 4.5, Q13)."""
FACE_ROWS_CAP: Final = 20_000
"""The most face boxes one answer reads; a page of frames that holds more is cut at the last whole frame."""

_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))
_CLASSES = bindparam('classes', type_=ARRAY(Text()))
_TIMES = bindparam('times', type_=ARRAY(Float(53)))

Frame = tuple[int, float]
"""One frame of a video: its photo key and its time in seconds, as ``video_frames`` stores them."""

LEDGER_SQL = text(
    'SELECT photo_key, kind, state FROM analysis_ledger WHERE project_id = :project '
    'AND photo_key = ANY(:keys) AND kind = ANY(:kinds)'
).bindparams(_KEYS, bindparam('kinds', type_=ARRAY(Text())))

VIDEOS_SQL = text(
    'SELECT v.photo_key, v.poster_t_s, COALESCE(v.sample_every_s, :default_step) AS interval_s, '
    'CASE WHEN v.rotation_deg IN (90, 270) THEN v.height ELSE v.width END AS frame_w, '
    'CASE WHEN v.rotation_deg IN (90, 270) THEN v.width ELSE v.height END AS frame_h '
    'FROM library_videos v WHERE v.project_id = :project AND v.photo_key = ANY(:keys)'
).bindparams(_KEYS)

PHOTO_FACES_SQL = text(
    'SELECT f.photo_key, f.bbox FROM faces f WHERE f.project_id = :project '
    'AND f.photo_key = ANY(:keys) AND f.video_frame_key IS NULL ORDER BY f.photo_key, f.face_key'
).bindparams(_KEYS)

POSTER_FACES_SQL = text(
    'SELECT v.photo_key, f.bbox FROM library_videos v '
    'JOIN video_frames vf ON vf.photo_key = v.photo_key AND vf.t_s = v.poster_t_s '
    'JOIN faces f ON f.video_frame_key = vf.video_frame_key '
    'WHERE v.project_id = :project AND v.photo_key = ANY(:keys) AND f.project_id = :project '
    'ORDER BY v.photo_key, f.face_key'
).bindparams(_KEYS)

PHOTO_PLATES_SQL = text(
    'SELECT s.photo_key, b.bbox FROM item_state s JOIN box_state b ON b.item_key = s.item_key '
    'WHERE s.project_id = :project AND s.photo_key = ANY(:keys) '
    'AND lower(s.detector_class_name) = ANY(:classes) AND b.project_id = :project '
    "AND b.state <> 'rejected' ORDER BY s.photo_key, s.item_key, b.ordinal"
).bindparams(_KEYS, _CLASSES)

POSTER_TRACKS_SQL = text(
    'SELECT t.photo_key, t.track_no, t.sample_boxes, t.best_still_box_key FROM library_videos v '
    'JOIN video_object_tracks t ON t.photo_key = v.photo_key '
    'WHERE v.project_id = :project AND v.photo_key = ANY(:keys) AND v.poster_t_s IS NOT NULL '
    'AND t.project_id = :project AND lower(t.class_name) = ANY(:classes) '
    'AND t.start_s <= v.poster_t_s + :tol AND t.end_s >= v.poster_t_s - :tol '
    'ORDER BY t.photo_key, t.track_no'
).bindparams(_KEYS, _CLASSES)

_FRAME_PAIRS = (
    'unnest(:keys, :times, CAST(:lows AS real[]), CAST(:highs AS real[])) AS k(key, t, lo, hi)'
)
"""The frames of a page: the photo key and time of each, and the time's tolerance window as ``real`` (the type of
``t_s``), computed by the caller. The bounds are values, not an expression of the row, so the row-level policy's
leak rule keeps them as index conditions (an expression such as ``k.t - :tol`` is not leak-proof)."""

FRAME_FACES_AT_SQL = text(
    f'SELECT k.key AS photo_key, k.t AS t_s, f.bbox FROM {_FRAME_PAIRS} '  # nosec B608  constant fragment
    'JOIN video_frames vf ON vf.project_id = :project AND vf.photo_key = k.key '
    'AND vf.t_s >= k.lo AND vf.t_s <= k.hi '
    'JOIN faces f ON f.video_frame_key = vf.video_frame_key AND f.project_id = :project '
    'ORDER BY k.key, k.t, f.face_key'
).bindparams(_KEYS, _TIMES)

FRAME_TRACKS_AT_SQL = text(
    'SELECT k.key AS photo_key, k.t AS t_s, t.track_no, t.sample_boxes, t.best_still_box_key '  # nosec B608
    f'FROM {_FRAME_PAIRS} '
    'JOIN video_object_tracks t ON t.project_id = :project AND t.photo_key = k.key '
    'AND lower(t.class_name) = ANY(:classes) AND t.start_s <= k.hi AND t.end_s >= k.lo '
    'ORDER BY k.key, k.t, t.track_no'
).bindparams(_KEYS, _TIMES, _CLASSES)

BEST_STILLS_SQL = text(
    'SELECT p.still_box_key, p.box AS vehicle_box, r.box AS plate_box '
    'FROM video_still_boxes p LEFT JOIN video_still_boxes r ON r.parent_still_box_key = p.still_box_key '
    'WHERE p.project_id = :project AND p.still_box_key = ANY(:keys) '
    'ORDER BY p.still_box_key, r.ordinal'
).bindparams(_KEYS)

FRAMES_SQL = text(
    'SELECT t_s FROM video_frames WHERE project_id = :project AND photo_key = :key AND t_s >= :from_s '
    'ORDER BY t_s LIMIT :cap'
)

FRAME_FACES_SQL = text(
    'SELECT vf.t_s, f.face_key, f.track_no, f.bbox FROM video_frames vf '
    'JOIN faces f ON f.video_frame_key = vf.video_frame_key '
    'WHERE vf.project_id = :project AND vf.photo_key = :key AND vf.t_s >= :from_s AND vf.t_s <= :to_s '
    'AND f.project_id = :project ORDER BY vf.t_s, f.face_key LIMIT :cap'
)

VIDEO_TRACKS_SQL = text(
    'SELECT t.photo_key, t.track_no, t.sample_boxes, t.best_still_box_key FROM video_object_tracks t '
    'WHERE t.project_id = :project AND t.photo_key = :key AND lower(t.class_name) = ANY(:classes) '
    'AND t.end_s >= :from_s AND t.start_s <= :to_s ORDER BY t.track_no'
).bindparams(_CLASSES)


VIDEO_SLICE: Final = 100
"""Videos per statement of the set form (Q13m): at most this many times :data:`FACE_ROWS_CAP` rows come back."""

FRAMES_MANY_SQL = text(
    'SELECT k.key AS photo_key, f.t_s FROM unnest(:keys) AS k(key) '
    'CROSS JOIN LATERAL (SELECT t_s FROM video_frames WHERE project_id = :project AND photo_key = k.key '
    'ORDER BY t_s LIMIT :cap) f ORDER BY k.key, f.t_s'
).bindparams(_KEYS)

FRAME_FACES_MANY_SQL = text(
    'SELECT k.key AS photo_key, f.t_s, f.face_key, f.track_no, f.bbox FROM unnest(:keys) AS k(key) '
    'CROSS JOIN LATERAL (SELECT vf.t_s, fc.face_key, fc.track_no, fc.bbox FROM video_frames vf '
    'JOIN faces fc ON fc.video_frame_key = vf.video_frame_key '
    'WHERE vf.project_id = :project AND vf.photo_key = k.key AND fc.project_id = :project '
    'ORDER BY vf.t_s, fc.face_key LIMIT :cap) f ORDER BY k.key, f.t_s, f.face_key'
).bindparams(_KEYS)

VIDEO_TRACKS_MANY_SQL = text(
    'SELECT t.photo_key, t.track_no, t.sample_boxes, t.best_still_box_key, t.start_s, t.end_s '
    'FROM video_object_tracks t WHERE t.project_id = :project AND t.photo_key = ANY(:keys) '
    'AND lower(t.class_name) = ANY(:classes) ORDER BY t.photo_key, t.track_no'
).bindparams(_KEYS, _CLASSES)


@dataclass(frozen=True)
class VideoRow:
    """What a video's redaction needs of its row: the poster's time, the sampling step and the displayed size."""

    poster_t_s: float | None
    interval_s: float
    frame_px: tuple[int, int] | None


@dataclass(frozen=True)
class TrackRow:
    """A vehicle track as stored, before its best still is joined."""

    photo_key: int
    track_no: int
    sample_boxes: tuple[float, ...] | None
    best_still_box_key: int | None


def _box(values: Sequence[float]) -> Box:
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


async def ledger_states(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], kinds: Sequence[str]
) -> dict[int, dict[str, str]]:
    """``photo key -> {kind: state}`` of the ledger rows of ``kinds`` (a kind never run is absent)."""
    found = await session.execute(
        LEDGER_SQL, {'project': project, 'keys': list(keys), 'kinds': list(kinds)}
    )
    states: dict[int, dict[str, str]] = {}
    for row in found:
        states.setdefault(row.photo_key, {})[row.kind] = row.state
    return states


async def video_rows(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, VideoRow]:
    """The videos among ``keys``, by photo key; a key that is no video of the library has no entry."""
    found = await session.execute(
        VIDEOS_SQL, {'project': project, 'keys': list(keys), 'default_step': SAMPLE_EVERY_S}
    )
    return {
        r.photo_key: VideoRow(
            r.poster_t_s,
            float(r.interval_s),
            None if r.frame_w is None or r.frame_h is None else (int(r.frame_w), int(r.frame_h)),
        )
        for r in found
    }


async def _boxes_by_photo(
    session: AsyncSession, statement: object, params: Mapping[str, object]
) -> dict[int, list[Box]]:
    found = await session.execute(statement, dict(params))  # type: ignore[call-overload]
    boxes: dict[int, list[Box]] = {}
    for row in found:
        boxes.setdefault(row.photo_key, []).append(_box(row.bbox))
    return boxes


async def photo_faces(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, list[Box]]:
    """The face boxes of the still photos among ``keys``."""
    return await _boxes_by_photo(session, PHOTO_FACES_SQL, {'project': project, 'keys': list(keys)})


async def poster_faces(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, list[Box]]:
    """The face boxes on the poster frame of each video among ``keys``."""
    return await _boxes_by_photo(
        session, POSTER_FACES_SQL, {'project': project, 'keys': list(keys)}
    )


async def photo_plates(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], classes: Sequence[str]
) -> dict[int, list[Box]]:
    """The live plate boxes (not rejected) of the vehicle items of the photos among ``keys``; ``classes`` are the
    lower-case vehicle names."""
    return await _boxes_by_photo(
        session,
        PHOTO_PLATES_SQL,
        {'project': project, 'keys': list(keys), 'classes': list(classes)},
    )


def _track(row: object) -> TrackRow:
    boxes = row.sample_boxes  # type: ignore[attr-defined]
    return TrackRow(
        row.photo_key,  # type: ignore[attr-defined]
        row.track_no,  # type: ignore[attr-defined]
        None if boxes is None else tuple(float(v) for v in boxes),
        row.best_still_box_key,  # type: ignore[attr-defined]
    )


async def poster_tracks(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], classes: Sequence[str]
) -> list[TrackRow]:
    """The vehicle tracks that run over the poster's time of each video among ``keys``."""
    found = await session.execute(
        POSTER_TRACKS_SQL,
        {
            'project': project,
            'keys': list(keys),
            'classes': list(classes),
            'tol': SAMPLE_TOLERANCE_S,
        },
    )
    return [_track(r) for r in found]


def _frame_params(project: uuid.UUID, frames: Sequence[Frame]) -> dict[str, object]:
    return {
        'project': project,
        'keys': [k for k, _ in frames],
        'times': [t for _, t in frames],
        'lows': [t - SAMPLE_TOLERANCE_S for _, t in frames],
        'highs': [t + SAMPLE_TOLERANCE_S for _, t in frames],
    }


async def frame_faces_at(
    session: AsyncSession, project: uuid.UUID, frames: Sequence[Frame]
) -> dict[Frame, list[Box]]:
    """The face boxes on each sampled frame among ``frames``, one statement for all of them."""
    found = await session.execute(FRAME_FACES_AT_SQL, _frame_params(project, frames))
    boxes: dict[Frame, list[Box]] = {}
    for row in found:
        boxes.setdefault((row.photo_key, float(row.t_s)), []).append(_box(row.bbox))
    return boxes


async def frame_tracks_at(
    session: AsyncSession, project: uuid.UUID, frames: Sequence[Frame], classes: Sequence[str]
) -> dict[Frame, list[TrackRow]]:
    """The vehicle tracks that run over the time of each frame among ``frames``, one statement for all of them."""
    found = await session.execute(
        FRAME_TRACKS_AT_SQL, {**_frame_params(project, frames), 'classes': list(classes)}
    )
    tracks: dict[Frame, list[TrackRow]] = {}
    for row in found:
        tracks.setdefault((row.photo_key, float(row.t_s)), []).append(_track(row))
    return tracks


async def video_tracks(
    session: AsyncSession,
    project: uuid.UUID,
    key: int,
    classes: Sequence[str],
    *,
    from_s: float,
    to_s: float,
) -> list[TrackRow]:
    """The video's vehicle tracks that overlap ``[from_s, to_s]``."""
    found = await session.execute(
        VIDEO_TRACKS_SQL,
        {
            'project': project,
            'key': key,
            'classes': list(classes),
            'from_s': from_s,
            'to_s': to_s,
        },
    )
    return [_track(r) for r in found]


async def best_stills(
    session: AsyncSession, project: uuid.UUID, still_box_keys: Sequence[int]
) -> dict[int, BestStill]:
    """``still box key -> its vehicle box and the plate boxes found inside it``."""
    if not still_box_keys:
        return {}
    found = await session.execute(
        BEST_STILLS_SQL, {'project': project, 'keys': sorted(set(still_box_keys))}
    )
    vehicles: dict[int, Box] = {}
    plates: dict[int, list[Box]] = {}
    for row in found:
        vehicles[row.still_box_key] = _box(row.vehicle_box)
        if row.plate_box is not None:
            plates.setdefault(row.still_box_key, []).append(_box(row.plate_box))
    return {k: BestStill(box, tuple(plates.get(k, ()))) for k, box in vehicles.items()}


def vehicle_tracks_of(
    rows: Sequence[TrackRow], stills: Mapping[int, BestStill]
) -> list[VehicleTrack]:
    """The tracks with their best stills joined (a track whose still key is gone has none)."""
    return [
        VehicleTrack(
            r.track_no,
            r.sample_boxes,
            None if r.best_still_box_key is None else stills.get(r.best_still_box_key),
        )
        for r in rows
    ]


async def frame_times(
    session: AsyncSession, project: uuid.UUID, key: int, *, from_s: float, cap: int
) -> list[float]:
    """The video's sampled times from ``from_s`` on, in order, at most ``cap``."""
    found = await session.execute(
        FRAMES_SQL, {'project': project, 'key': key, 'from_s': from_s, 'cap': cap}
    )
    return [float(r.t_s) for r in found]


async def frame_faces(
    session: AsyncSession,
    project: uuid.UUID,
    key: int,
    *,
    from_s: float,
    to_s: float,
    cap: int,
) -> list[FaceBox]:
    """The faces on the video's frames in ``[from_s, to_s]``, in time order, at most ``cap``."""
    found = await session.execute(
        FRAME_FACES_SQL,
        {'project': project, 'key': key, 'from_s': from_s, 'to_s': to_s, 'cap': cap},
    )
    return [FaceBox(float(r.t_s), _box(r.bbox), r.face_key, r.track_no) for r in found]


@dataclass(frozen=True)
class WholeVideo:
    """What Q13 reads of one video that fits one page: its face boxes and the vehicle tracks that overlap its frames."""

    faces: tuple[FaceBox, ...]
    tracks: tuple[TrackRow, ...]


async def whole_videos(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    classes: Sequence[str],
    *,
    faces: bool,
    plates: bool,
) -> tuple[dict[int, WholeVideo], list[int]]:
    """Q13m: what Q13 reads of each video of ``keys`` (at most :data:`VIDEO_SLICE`), in one statement per kind. The
    second answer lists the videos that do not fit one page (more than :data:`FRAMES_PER_PAGE` frames or
    :data:`FACE_ROWS_CAP` face boxes): the caller reads those page by page with Q13. A video with no frame has no
    boxes. The faces are read only when ``faces`` and the tracks only when ``plates``."""
    found = await session.execute(
        FRAMES_MANY_SQL, {'project': project, 'keys': list(keys), 'cap': FRAMES_PER_PAGE + 1}
    )
    times: dict[int, list[float]] = {k: [] for k in keys}
    for row in found:
        times[row.photo_key].append(float(row.t_s))
    longer = [k for k, t in times.items() if len(t) > FRAMES_PER_PAGE]
    by_face: dict[int, list[FaceBox]] = {k: [] for k in keys}
    if faces:
        rows = await session.execute(
            FRAME_FACES_MANY_SQL, {'project': project, 'keys': list(keys), 'cap': FACE_ROWS_CAP + 1}
        )
        for row in rows:
            by_face[row.photo_key].append(
                FaceBox(float(row.t_s), _box(row.bbox), row.face_key, row.track_no)
            )
        longer += [k for k, f in by_face.items() if len(f) > FACE_ROWS_CAP and k not in longer]
    by_track: dict[int, list[TrackRow]] = {k: [] for k in keys}
    if plates:
        rows = await session.execute(
            VIDEO_TRACKS_MANY_SQL,
            {'project': project, 'keys': list(keys), 'classes': list(classes)},
        )
        for row in rows:
            last = times[row.photo_key][-1] if times[row.photo_key] else None
            if last is not None and row.end_s >= 0 and row.start_s <= last:
                by_track[row.photo_key].append(_track(row))
    return (
        {k: WholeVideo(tuple(by_face[k]), tuple(by_track[k])) for k in keys if k not in longer},
        longer,
    )
