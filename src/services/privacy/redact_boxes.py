"""What a surface blurs or covers on a page of photos (plan 15 sections 4.2, 4.9).

:func:`surface_styles` says, for one surface, which subjects are drawn over and with what style: a subject whose
action is ``show``, or whose feature is off (faces off for the library, plate mode ``off``), is not in the answer.
:func:`redact_for_photos` then collects, for a page of photos, the boxes of those subjects in one batched read per
kind (:mod:`src.db.repos.redact_box_reads`, Q11): the face boxes and the plate boxes of a photo, and for a video
its poster frame's face boxes and the places of its vehicles' plates at the poster's time. The styles are a
parameter, so the share and export surfaces ask the same question with their own.

Fail closed: a photo whose analysis has not settled (:data:`SETTLED`) is ``pending``, and the surface draws a
placeholder instead of the picture. A photo with no stored box is not pending once its analysis is settled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config.library_plates import PLATE_VEHICLE_MIN_PX, VEHICLE_CLASSES
from src.config.plate_text import effective_mode
from src.db.repos import privacy_policies, redact_box_reads as reads
from src.domain.privacy_display import PrivacyValues, Surface, effective_action
from src.domain.redaction_track import (
    PHOTO_MARGIN,
    Kind,
    Style,
    boxes_at,
    grown,
    has_no_samples,
    style_of,
    track_samples,
)
from src.schemas.curation.privacy_display import RedactBox
from src.services.library import settings
from src.services.library.people.face_switch import faces_on


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.redaction_track import Box

SETTLED: Final = frozenset({'done', 'skipped'})
"""The ledger states that say the analysis has finished (``skipped`` is a finished analysis with nothing to do)."""
FACE_KIND: Final = 'face_detector'
PHOTO_PLATE_KINDS: Final = ('plate_boxes', 'plate_read')
VIDEO_PLATE_KIND: Final = 'video_object_reads'
_SUBJECTS: Final[tuple[Kind, ...]] = ('face', 'plate')


@dataclass(frozen=True)
class PhotoRedaction:
    """The boxes to draw over one photo and whether they are all there yet."""

    boxes: tuple[RedactBox, ...] = ()
    pending: bool = False


def styles_for(
    actions: PrivacyValues, surface: Surface, *, faces_on: bool, plates_on: bool
) -> dict[Kind, Style]:
    """The subjects drawn over on ``surface`` with their styles; a subject on ``show``, or whose feature is off,
    is left out.

    Raises:
        PrivacyRowError: an action is not one of the three.
    """
    on = {'face': faces_on, 'plate': plates_on}
    styles: dict[Kind, Style] = {}
    for subject in _SUBJECTS:
        style = style_of(effective_action(actions, subject, surface))
        if style is not None and on[subject]:
            styles[subject] = style
    return styles


async def surface_styles(
    session: AsyncSession, project: uuid.UUID, surface: Surface = 'in_app'
) -> dict[Kind, Style]:
    """The styles of ``surface`` for the project (inside its ``project_tx``). A project with no privacy row draws
    nothing over anything; the library settings are read only when an action asks for a style."""
    row = await privacy_policies.read_policy(session, project)
    actions = PrivacyValues() if row is None else row.actions
    if all(style_of(effective_action(actions, s, surface)) is None for s in _SUBJECTS):
        return {}
    values = await settings.read_values(session, project)
    return styles_for(
        actions,
        surface,
        faces_on=faces_on(values),
        plates_on=effective_mode(None if row is None else row.plate_mode) != 'off',
    )


def ledger_kinds(styles: Mapping[Kind, Style], *, video: bool) -> tuple[str, ...]:
    """The ledger rows that must be settled before the boxes of ``styles`` on one photo or video are all there."""
    kinds: list[str] = []
    if 'face' in styles:
        kinds.append(FACE_KIND)
    if 'plate' in styles:
        kinds.extend((VIDEO_PLATE_KIND,) if video else PHOTO_PLATE_KINDS)
    return tuple(kinds)


def is_settled(states: Mapping[str, str], kinds: Sequence[str]) -> bool:
    """Whether every ledger row of ``kinds`` has finished."""
    return all(states.get(kind) in SETTLED for kind in kinds)


def _wire(kind: Kind, style: Style, box: Box) -> RedactBox:
    return RedactBox(kind=kind, style=style, box=[round(v, 6) for v in box])


def _exact(kind: Kind, style: Style, boxes: Sequence[Box]) -> list[RedactBox]:
    """Boxes detected on the picture itself, grown by the margin of a picture."""
    out: list[RedactBox] = []
    for box in boxes:
        held = grown(box, PHOTO_MARGIN)
        if held is not None:
            out.append(_wire(kind, style, held))
    return out


async def redact_for_photos(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    styles: Mapping[Kind, Style],
) -> dict[int, PhotoRedaction]:
    """The boxes and the pending flag of each photo or video among ``keys`` for ``styles`` (inside the caller's
    ``project_tx``); no statement runs for empty ``styles``, and a key is always in the answer."""
    wanted = sorted(set(keys))
    if not wanted or not styles:
        return {k: PhotoRedaction() for k in wanted}
    videos = await reads.video_rows(session, project, wanted)
    stills = [k for k in wanted if k not in videos]
    states = await reads.ledger_states(
        session,
        project,
        wanted,
        sorted({*ledger_kinds(styles, video=False), *ledger_kinds(styles, video=bool(videos))}),
    )
    boxes: dict[int, list[RedactBox]] = {k: [] for k in wanted}
    pending = {
        k: not is_settled(states.get(k, {}), ledger_kinds(styles, video=k in videos))
        for k in wanted
    }
    if 'face' in styles:
        faces = await reads.photo_faces(session, project, stills) if stills else {}
        faces_on_posters = (
            await reads.poster_faces(session, project, list(videos)) if videos else {}
        )
        for key, found in {**faces, **faces_on_posters}.items():
            boxes[key].extend(_exact('face', styles['face'], found))
    if 'plate' in styles:
        if stills:
            for key, found in (
                await reads.photo_plates(session, project, stills, VEHICLE_CLASSES)
            ).items():
                boxes[key].extend(_exact('plate', styles['plate'], found))
        if videos:
            await _poster_plates(session, project, videos, styles, boxes, pending)
    return {k: PhotoRedaction(tuple(boxes[k]), pending[k]) for k in wanted}


async def redact_for_frames(
    session: AsyncSession,
    project: uuid.UUID,
    frames: Sequence[reads.Frame],
    styles: Mapping[Kind, Style],
) -> dict[reads.Frame, PhotoRedaction]:
    """The boxes and the pending flag of each sampled frame of a video among ``frames`` (photo key and time: the
    kept still of a frame is the picture), for ``styles`` (inside the caller's ``project_tx``). The frame's own
    faces are boxes found on the picture; a vehicle's plate is placed as on a poster. A frame of a video the library
    does not hold is pending; no statement runs for empty ``styles``, and a frame is always in the answer."""
    wanted = sorted(set(frames))
    if not wanted or not styles:
        return {f: PhotoRedaction() for f in wanted}
    keys = sorted({k for k, _ in wanted})
    videos = await reads.video_rows(session, project, keys)
    kinds = ledger_kinds(styles, video=True)
    states = await reads.ledger_states(session, project, keys, kinds)
    known = [f for f in wanted if f[0] in videos]
    boxes: dict[reads.Frame, list[RedactBox]] = {f: [] for f in wanted}
    pending = {f: f not in known or not is_settled(states.get(f[0], {}), kinds) for f in wanted}
    if 'face' in styles and known:
        for frame, found in (await reads.frame_faces_at(session, project, known)).items():
            boxes[frame].extend(_exact('face', styles['face'], found))
    if 'plate' in styles and known:
        await _frame_plates(session, project, known, videos, styles, boxes, pending)
    return {f: PhotoRedaction(tuple(boxes[f]), pending[f]) for f in wanted}


async def _frame_plates(
    session: AsyncSession,
    project: uuid.UUID,
    frames: Sequence[reads.Frame],
    videos: Mapping[int, reads.VideoRow],
    styles: Mapping[Kind, Style],
    boxes: dict[reads.Frame, list[RedactBox]],
    pending: dict[reads.Frame, bool],
) -> None:
    """Add the plate boxes at each frame's time; a frame whose tracks lack their per-sample boxes is pending."""
    tracks = await reads.frame_tracks_at(session, project, frames, VEHICLE_CLASSES)
    found = await reads.best_stills(
        session,
        project,
        [r.best_still_box_key for rows in tracks.values() for r in rows if r.best_still_box_key],
    )
    for frame in frames:
        vehicles = reads.vehicle_tracks_of(tracks.get(frame, []), found)
        if has_no_samples(vehicles):
            pending[frame] = True
        samples = track_samples(
            [], vehicles, frame_px=videos[frame[0]].frame_px, search_min_px=PLATE_VEHICLE_MIN_PX
        )
        boxes[frame].extend(
            _wire(kind, style, box) for kind, style, box in boxes_at(samples, frame[1], styles)
        )


async def _poster_plates(
    session: AsyncSession,
    project: uuid.UUID,
    videos: Mapping[int, reads.VideoRow],
    styles: Mapping[Kind, Style],
    boxes: dict[int, list[RedactBox]],
    pending: dict[int, bool],
) -> None:
    """Add the plate boxes of each video's poster frame; a video whose tracks lack their per-sample boxes is pending."""
    rows = await reads.poster_tracks(session, project, list(videos), VEHICLE_CLASSES)
    found = await reads.best_stills(
        session, project, [r.best_still_box_key for r in rows if r.best_still_box_key is not None]
    )
    for key, video in videos.items():
        tracks = reads.vehicle_tracks_of([r for r in rows if r.photo_key == key], found)
        if has_no_samples(tracks):
            pending[key] = True
        if video.poster_t_s is None:
            continue
        samples = track_samples(
            [], tracks, frame_px=video.frame_px, search_min_px=PLATE_VEHICLE_MIN_PX
        )
        boxes[key].extend(
            _wire(kind, style, box)
            for kind, style, box in boxes_at(samples, video.poster_t_s, styles)
        )
