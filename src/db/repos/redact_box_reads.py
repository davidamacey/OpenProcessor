"""The boxes a surface blurs or covers, read for a page of photos (Q11) or for one video (Q13) (plan 15 section 4.5).

Every function takes a session inside ``project_tx`` and never commits. The statements are module constants so
the plan test (``tests/db/test_redact_box_plans.py``) reads the very text the code sends.

Q11, a page of photos by ``photo_key = ANY``: the ledger rows (``analysis_ledger`` primary key), the videos among
them (``uq_library_videos_photo``), a photo's faces (``ix_faces_photo_key``), the faces of a video's poster frame
(``uq_video_frames_time``, ``fk_index('faces', 'video_frame_key')``), a photo's plate boxes (``ix_item_state_photo_rank``,
then ``uq_box_state_item_box``), and the vehicle tracks that run over a poster's time (primary key of
``video_object_tracks``).
Q13, one video: its frames from a time on (``uq_video_frames_time``), their faces, and the vehicle tracks that
overlap the page (primary key of ``video_object_tracks``). Both read a vehicle track's best still and the plate boxes
found in it by ``video_still_boxes``' primary key and ``ix_video_still_boxes_parent``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger, Text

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
