"""The one function every send of a picture or a video calls: is there a burned copy, and is it ready (plan 15
section 4.10).

:func:`copy_for` answers for one photo and one kind of send, in this order (fail closed: no path sends the original or
an unburned rendition while a redaction applies):

1. every style is ``show``: the caller sends as today (:class:`Unredacted`);
2. the analysis that finds the boxes has not settled: :class:`Pending` ``waiting_for_analysis``, **before** the boxes
   are looked at, because an unsettled photo may simply have no boxes yet; no copy is started;
3. no box of a styled subject: the caller sends as today;
4. the copy of this key (:mod:`src.db.repos.outbound_copies`, Q14): ready is :class:`Ready` (``used_at`` moved at most
   once an hour); missing is inserted ``pending`` and the job ``privacy_redact`` is started, in the caller's
   transaction through an outbox, so a second caller joins it; pending is :class:`Pending`; failed is :class:`Failed`.
   A copy that has been pending or failed for more than :data:`~src.domain.redaction.RETRY_AFTER_S` is started again
   (a job that died without ending its row must not leave the key stuck).

The key is the photo, the privacy-setting revision, the styles, the box revision (:func:`src.domain.redaction.box_digest`)
and the recipe; a change of any of them is a new key and an old copy is never served again.

A video (:func:`video_copy_for`) is the same, with the per-sample track boxes of the whole video (Q13, every page) in
the box revision (:func:`src.domain.video_burn.video_box_digest`), the job ``privacy_video_burn`` and the copy's
ledger stamp (Q18). A byte-range request of a video copy then checks only :func:`video_file_current`: the row is
ready, of the current privacy revision and styles and of the video's current ledger stamp. What a share sends of a video
is chosen by :func:`video_send_for` (the burned copy, the original, or the share copy). That is sound because every writer
that can add a box to a video is a ledger-tracked pass (``tests/privacy/test_video_box_writers.py``); a box only
removed leaves a copy that covers more than is stored, never less.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config.library_plates import PLATE_VEHICLE_MIN_PX, VEHICLE_CLASSES
from src.config.plate_text import effective_mode
from src.db.repos import (
    outbound_copies as copies,
    photo_reads,
    privacy_policies,
    redact_box_reads as reads,
)
from src.db.session import async_session_factory, project_tx
from src.domain.privacy_display import PrivacyValues
from src.domain.redaction import (
    FAILURE_RENDER,
    PENDING_ANALYSIS,
    PENDING_RENDER,
    REDACTION_VERSION,
    RETRY_AFTER_S,
    Covered,
    Send,
    Styles,
    box_digest,
    parse_styles,
    styles,
)
from src.domain.redaction_track import FaceBox, VehicleTrack, has_no_samples, track_samples
from src.domain.video_burn import BURN_RECIPE, ledger_stamp, video_box_digest
from src.domain.wire_ids import to_wire
from src.services.jobs.service import Outbox, start_job
from src.services.library import settings
from src.services.library.people.face_switch import faces_on
from src.services.privacy.redact_boxes import is_settled, ledger_kinds, redact_for_photos


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import PhotoSource
    from src.domain.redaction_track import BestStill, Kind, Style, TrackSamples
    from src.schemas.curation.privacy_display import RedactBox

JOB_KIND: Final = 'privacy_redact'
VIDEO_JOB_KIND: Final = 'privacy_video_burn'
REQUESTER: Final = 'outbound'
MAX_COPIES: Final = 200
"""The most copy keys one ``privacy_redact`` job takes (a page of a share asks once for as many as this)."""
PICTURES: Final = 'pictures'
VIDEO: Final = 'video'


@dataclass(frozen=True)
class Unredacted:
    """No redaction applies: send as today."""


@dataclass(frozen=True)
class Pending:
    """No copy can be sent yet (``reason`` is ``waiting_for_analysis`` or ``rendering``)."""

    reason: str


@dataclass(frozen=True)
class Failed:
    """The copy could not be made (``reason`` is one of the ``FAILURE_*`` values of :mod:`src.domain.redaction`)."""

    reason: str


@dataclass(frozen=True)
class Ready:
    """The copy is made: its files are under ``copy_id``."""

    copy_id: uuid.UUID


Copy = Unredacted | Pending | Failed | Ready
UNREDACTED: Final = Unredacted()
WAITING: Final = (Pending, Failed)
"""The answers that say a picture cannot be sent now."""


def content_id(photo: PhotoSource) -> str:
    """What says the photo's pixels are the same file: its SHA-256, else the hash and size the scan keeps for a photo
    not hashed yet (a file edited in place changes either)."""
    return photo.content_sha256 or f'{photo.imohash}:{photo.size_bytes}'


def covered(boxes: tuple[RedactBox, ...]) -> list[Covered]:
    return [Covered(b.kind, b.style, (b.box[0], b.box[1], b.box[2], b.box[3])) for b in boxes]


async def send_styles(session: AsyncSession, project: uuid.UUID, sends: Send) -> tuple[Styles, int]:
    """The styles of ``sends`` for the project and the revision of the privacy row they were read at (0 with no
    row). A subject of a switched-off feature stays ``show`` (inside ``project_tx``)."""
    row = await privacy_policies.read_policy(session, project)
    actions = PrivacyValues() if row is None else row.actions
    revision = 0 if row is None else row.revision
    wanted = styles(actions, sends)
    if wanted.is_show:
        return wanted, revision
    library = await settings.read_values(session, project)
    plates_on = effective_mode(None if row is None else row.plate_mode) != 'off'
    return wanted.only(faces_on=faces_on(library), plates_on=plates_on), revision


async def _start(
    session: AsyncSession,
    project: uuid.UUID,
    row: copies.CopyRow,
    outbox: Outbox,
    attempt: int | None,
    photo: PhotoSource,
) -> None:
    suffix = '' if attempt is None else f':{attempt}'
    video = row.part == VIDEO
    await start_job(
        session,
        VIDEO_JOB_KIND if video else JOB_KIND,
        project,
        params={'copy_keys': [row.copy_key], **({'image_id': photo.image_id} if video else {})},
        idempotency_key=f'outbound:{to_wire(row.copy_id)}{suffix}',
        requested_by=REQUESTER,
        outbox=outbox,
    )


async def _serve(
    session: AsyncSession,
    project: uuid.UUID,
    photo: PhotoSource,
    found: tuple[copies.CopyRow, bool],
    outbox: Outbox,
) -> Copy:
    """What the copy of a key is: ready (``used_at`` moved), started (a new row, or one whose last attempt is more
    than an hour old), pending or failed."""
    row, created = found
    if row.state == 'ready':
        await copies.touch_used(session, project, row.copy_key)
        return Ready(row.copy_id)
    if created:
        await _start(session, project, row, outbox, None, photo)
        return Pending(PENDING_RENDER)
    attempt = await copies.restart(session, project, row.copy_key, after_s=RETRY_AFTER_S)
    if attempt is not None:
        await _start(session, project, row, outbox, attempt, photo)
        return Pending(PENDING_RENDER)
    if row.state == 'failed' and row.reason is not None:
        return Failed(row.reason)
    return Pending(PENDING_RENDER)


async def copy_for(
    session: AsyncSession,
    project: uuid.UUID,
    photo: PhotoSource,
    sends: Send,
    outbox: Outbox,
) -> Copy:
    """The copy ``sends`` may use for ``photo`` (inside the caller's ``project_tx``; the caller sends ``outbox`` after
    the commit)."""
    wanted, revision = await send_styles(session, project, sends)
    if wanted.is_show:
        return UNREDACTED
    found = (await redact_for_photos(session, project, [photo.photo_key], wanted.by_kind()))[
        photo.photo_key
    ]
    if found.pending:
        return Pending(PENDING_ANALYSIS)
    if not found.boxes:
        return UNREDACTED
    made = await copies.get_or_create(
        session,
        project,
        photo_key=photo.photo_key,
        part=PICTURES,
        privacy_revision=revision,
        styles=wanted.text,
        box_digest=box_digest(
            content_id(photo), wanted.text, REDACTION_VERSION, covered(found.boxes)
        ),
        recipe=REDACTION_VERSION,
    )
    return await _serve(session, project, photo, made, outbox)


@dataclass(frozen=True)
class PageState:
    """The picture copies a page of photos needs now: the copy each photo that needs one has, and the copies still to
    be made (``pending``: photo key to copy key, a row this call made or one an earlier call left pending)."""

    copies: dict[int, Copy]
    pending: dict[int, int]
    made: tuple[int, ...]
    """The copy keys of the rows this call inserted (nobody has started a job for them)."""


async def page_state(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    sends: Send,
    *,
    create: bool,
) -> PageState:
    """The copy state of a page of photos for ``sends``, by photo key (inside the caller's ``project_tx``): one read of
    the boxes (Q11), one of the copies (Q17) and, with ``create``, one statement that makes the missing rows. A photo
    that needs no copy is not in ``copies``. A caller that makes the pictures itself (a zip job) takes ``pending`` and
    starts no job; :func:`page_copies` starts them."""
    wanted, revision = await send_styles(session, project, sends)
    if wanted.is_show or not photo_keys:
        return PageState({}, {}, ())
    sources = await photo_reads.photo_sources_by_key(session, project, list(photo_keys))
    found = await redact_for_photos(session, project, list(sources), wanted.by_kind())
    out: dict[int, Copy] = {}
    digests: dict[int, str] = {}
    for key, redaction in found.items():
        if redaction.pending:
            out[key] = Pending(PENDING_ANALYSIS)
        elif redaction.boxes:
            digests[key] = box_digest(
                content_id(sources[key]), wanted.text, REDACTION_VERSION, covered(redaction.boxes)
            )
    if not digests:
        return PageState(out, {}, ())
    states = await copies.copy_states(
        session,
        project,
        list(digests),
        part=PICTURES,
        privacy_revision=revision,
        styles=wanted.text,
        recipe=REDACTION_VERSION,
    )
    missing: list[tuple[int, str]] = []
    pending: dict[int, int] = {}
    for key, digest in digests.items():
        row = states.get((key, digest))
        if row is None:
            missing.append((key, digest))
        elif row.state == 'pending':
            pending[key] = row.copy_key
        out[key] = _of_row(row)
    made: list[copies.CopyRow] = []
    if missing and create:
        made = await copies.create_missing(
            session,
            project,
            missing,
            part=PICTURES,
            privacy_revision=revision,
            styles=wanted.text,
            recipe=REDACTION_VERSION,
        )
        pending.update({row.photo_key: row.copy_key for row in made})
    return PageState(out, pending, tuple(row.copy_key for row in made))


async def page_copies(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    sends: Send,
    outbox: Outbox,
) -> dict[int, Copy]:
    """The picture copy ``sends`` needs of each photo of a page (a share's list), by photo key (inside the caller's
    ``project_tx``; the caller sends ``outbox`` after the commit). A photo that needs no copy is not in the answer.
    The missing copies are asked for in jobs of at most :data:`MAX_COPIES` keys, the idempotency key the digest of the
    keys, so a second request for the same page joins the first. A failed copy is tried again when its own picture is
    asked for (:func:`copy_for`), not by a page."""
    state = await page_state(session, project, photo_keys, sends, create=True)
    if state.made:
        await _start_page(session, project, state.made, outbox)
    return state.copies


def _of_row(row: copies.CopyRow | None) -> Copy:
    """What a stored copy says to a sender; a copy with no row is being made."""
    if row is None or row.state == 'pending':
        return Pending(PENDING_RENDER)
    if row.state == 'ready':
        return Ready(row.copy_id)
    return Failed(row.reason or FAILURE_RENDER)


async def _start_page(
    session: AsyncSession, project: uuid.UUID, copy_keys: Sequence[int], outbox: Outbox
) -> None:
    for start in range(0, len(copy_keys), MAX_COPIES):
        keys = sorted(copy_keys[start : start + MAX_COPIES])
        digest = hashlib.sha256(','.join(map(str, keys)).encode()).hexdigest()
        await start_job(
            session,
            JOB_KIND,
            project,
            params={'copy_keys': keys},
            idempotency_key=f'outbound:page:{digest}',
            requested_by=REQUESTER,
            outbox=outbox,
        )


async def page_for(project: uuid.UUID, photo_keys: Sequence[int], sends: Send) -> dict[int, Copy]:
    """:func:`page_copies` in a transaction of its own, with the jobs it started sent after the commit."""
    outbox = Outbox()
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            found = await page_copies(session, project, photo_keys, sends, outbox)
        await outbox.send(session, project)
    return found


@dataclass(frozen=True)
class VideoKey:
    """A video's boxes for one styles text now: the box revision, the ledger stamp and the samples they hold."""

    digest: str
    stamp: str
    tracks: tuple[TrackSamples, ...]
    interval_s: float


def _end_of_page(times: list[float], faces: list[FaceBox]) -> float | None:
    """Where the next page of Q13 starts: the sampled frame after this page's last, or the time of the first face
    the cap left out (``None`` on the last page)."""
    until = times[reads.FRAMES_PER_PAGE] if len(times) > reads.FRAMES_PER_PAGE else None
    if len(faces) > reads.FACE_ROWS_CAP:
        cut = faces[-1].t_s
        until = cut if until is None else min(until, cut)
    return until


async def _samples(
    session: AsyncSession, project: uuid.UUID, photo_key: int, by_kind: Mapping[Kind, Style]
) -> tuple[float, list[TrackSamples]] | None:
    """Every covered track of the video over its whole length (Q13, page by page), with the sampling interval; ``None`` when the key is no video, a vehicle track lacks its per-sample boxes, or one frame
    alone holds more faces than a page reads (fail closed: no copy is made of what cannot be read whole)."""
    video = (await reads.video_rows(session, project, [photo_key])).get(photo_key)
    if video is None:
        return None
    faces: list[FaceBox] = []
    tracks: dict[int, reads.TrackRow] = {}
    from_s: float | None = 0.0
    while from_s is not None:
        times = await reads.frame_times(
            session, project, photo_key, from_s=from_s, cap=reads.FRAMES_PER_PAGE + 1
        )
        if not times:
            break
        page: list[FaceBox] = []
        if 'face' in by_kind:
            page = await reads.frame_faces(
                session, project, photo_key, from_s=from_s, to_s=times[-1],
                cap=reads.FACE_ROWS_CAP + 1,
            )  # fmt: skip
        if 'plate' in by_kind:
            for row in await reads.video_tracks(
                session, project, photo_key, VEHICLE_CLASSES, from_s=from_s, to_s=times[-1]
            ):
                tracks[row.track_no] = row
        until = _end_of_page(times, page)
        if until is not None and until <= from_s:
            return None
        faces += [f for f in page if until is None or f.t_s < until]
        from_s = until
    return await _assemble(session, project, video, faces, [tracks[k] for k in sorted(tracks)])


async def _assemble(
    session: AsyncSession,
    project: uuid.UUID,
    video: reads.VideoRow,
    faces: Sequence[FaceBox],
    rows: Sequence[reads.TrackRow],
    stills: Mapping[int, BestStill] | None = None,
) -> tuple[float, list[TrackSamples]] | None:
    """The covered tracks of one video from its face boxes and vehicle tracks, with the sampling interval; ``None``
    when a vehicle track lacks its per-sample boxes. ``stills`` are the best stills already read for a set of videos."""
    if stills is None:
        stills = await reads.best_stills(
            session,
            project,
            [r.best_still_box_key for r in rows if r.best_still_box_key is not None],
        )
    vehicles: list[VehicleTrack] = reads.vehicle_tracks_of(rows, stills)
    if has_no_samples(vehicles):
        return None
    found = track_samples(
        faces, vehicles, frame_px=video.frame_px, search_min_px=PLATE_VEHICLE_MIN_PX
    )
    return video.interval_s, found


async def _samples_many(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], by_kind: Mapping[Kind, Style]
) -> dict[int, tuple[float, list[TrackSamples]] | None]:
    """:func:`_samples` for many videos by set (Q13m, a slice of :data:`~reads.VIDEO_SLICE` videos per statement): a
    key that is no video, or whose boxes cannot be read whole, answers ``None``. A video longer than one page is read
    page by page, as :func:`_samples` does."""
    found: dict[int, tuple[float, list[TrackSamples]] | None] = dict.fromkeys(keys)
    videos = await reads.video_rows(session, project, keys)
    present = [k for k in keys if k in videos]
    for start in range(0, len(present), reads.VIDEO_SLICE):
        chunk = present[start : start + reads.VIDEO_SLICE]
        whole, longer = await reads.whole_videos(
            session,
            project,
            chunk,
            VEHICLE_CLASSES,
            faces='face' in by_kind,
            plates='plate' in by_kind,
        )
        stills = await reads.best_stills(
            session,
            project,
            [
                r.best_still_box_key
                for w in whole.values()
                for r in w.tracks
                if r.best_still_box_key is not None
            ],
        )
        for key, video in whole.items():
            found[key] = await _assemble(
                session, project, videos[key], video.faces, video.tracks, stills
            )
        for key in longer:
            found[key] = await _samples(session, project, key, by_kind)
    return found


async def video_key(
    session: AsyncSession, project: uuid.UUID, photo: PhotoSource, styles_text: str
) -> VideoKey | None:
    """The key a copy of the video ``photo`` for ``styles_text`` has now; ``None`` while the analyses that find its
    boxes have not settled, or its boxes cannot be read whole (inside the caller's ``project_tx``)."""
    by_kind = parse_styles(styles_text).by_kind()
    kinds = ledger_kinds(by_kind, video=True)
    states = await reads.ledger_states(session, project, [photo.photo_key], kinds)
    if not is_settled(states.get(photo.photo_key, {}), kinds):
        return None
    found = await _samples(session, project, photo.photo_key, by_kind)
    if found is None:
        return None
    interval_s, tracks = found
    stamp = ledger_stamp(await copies.ledger_rows(session, project, photo.photo_key))
    digest = video_box_digest(content_id(photo), styles_text, by_kind, interval_s, tracks)
    return VideoKey(digest, stamp, tuple(tracks), interval_s)


async def video_keys(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[PhotoSource], styles_text: str
) -> dict[int, VideoKey | None]:
    """:func:`video_key` for many videos by set: a constant number of statements per slice of
    :data:`~reads.VIDEO_SLICE` videos (the ledger states, Q13m, the best stills, Q18 for all of them), not one set per
    video. A video not settled or whose boxes cannot be read whole answers ``None``."""
    by_kind = parse_styles(styles_text).by_kind()
    kinds = ledger_kinds(by_kind, video=True)
    keys = [p.photo_key for p in photos]
    states = await reads.ledger_states(session, project, keys, kinds)
    settled = [p for p in photos if is_settled(states.get(p.photo_key, {}), kinds)]
    out: dict[int, VideoKey | None] = dict.fromkeys(keys)
    if not settled:
        return out
    samples = await _samples_many(session, project, [p.photo_key for p in settled], by_kind)
    stamps = await copies.ledger_rows_many(session, project, [p.photo_key for p in settled])
    for photo in settled:
        found = samples[photo.photo_key]
        if found is None:
            continue
        interval_s, tracks = found
        digest = video_box_digest(content_id(photo), styles_text, by_kind, interval_s, tracks)
        out[photo.photo_key] = VideoKey(
            digest, ledger_stamp(stamps.get(photo.photo_key, [])), tuple(tracks), interval_s
        )
    return out


async def _serve_many(
    session: AsyncSession,
    project: uuid.UUID,
    photos: Mapping[int, PhotoSource],
    rows: Mapping[int, tuple[copies.CopyRow, bool]],
    outbox: Outbox,
) -> dict[int, Copy]:
    """:func:`_serve` for many copies: the touch and the restart are one statement each; a job is started for each copy
    that needs one (a burn is one job per video)."""
    await copies.touch_used_many(
        session, project, [r.copy_key for r, _made in rows.values() if r.state == 'ready']
    )
    restarted = await copies.restart_many(
        session,
        project,
        [r.copy_key for r, made in rows.values() if not made and r.state != 'ready'],
        after_s=RETRY_AFTER_S,
    )
    out: dict[int, Copy] = {}
    for key, (row, made) in rows.items():
        if row.state == 'ready':
            out[key] = Ready(row.copy_id)
        elif made or row.copy_key in restarted:
            await _start(session, project, row, outbox, restarted.get(row.copy_key), photos[key])
            out[key] = Pending(PENDING_RENDER)
        elif row.state == 'failed' and row.reason is not None:
            out[key] = Failed(row.reason)
        else:
            out[key] = Pending(PENDING_RENDER)
    return out


async def video_sends_for(
    session: AsyncSession,
    project: uuid.UUID,
    photos: Sequence[PhotoSource],
    sends: Send,
    outbox: Outbox,
    *,
    original_may_go: bool,
) -> dict[int, Copy | Original]:
    """:func:`video_send_for` for the videos of a zip's slice, by photo key, reading by set (Q13m, Q17, Q18): the
    statements per slice do not grow with the number of videos. Every video gets a copy (the share copy where nothing is
    to be covered), as with ``whole`` in :func:`video_copy_for`."""
    if original_may_go and await original_allowed(session, project, sends):
        return dict.fromkeys((p.photo_key for p in photos), ORIGINAL)
    wanted, revision = await send_styles(session, project, sends)
    keyed = await video_keys(session, project, photos, wanted.text)
    out: dict[int, Copy | Original] = {
        k: Pending(PENDING_ANALYSIS) for k, v in keyed.items() if v is None
    }
    present = {p.photo_key: p for p in photos if keyed[p.photo_key] is not None}
    states = await copies.copy_states(
        session,
        project,
        list(present),
        part=VIDEO,
        privacy_revision=revision,
        styles=wanted.text,
        recipe=BURN_RECIPE,
    )
    rows: dict[int, tuple[copies.CopyRow, bool]] = {}
    missing: list[tuple[int, str, str]] = []
    for key in present:
        key_of = keyed[key]
        assert key_of is not None
        row = states.get((key, key_of.digest))
        if row is None:
            missing.append((key, key_of.digest, key_of.stamp))
        else:
            rows[key] = (row, False)
    for row in await copies.create_missing_videos(
        session,
        project,
        missing,
        privacy_revision=revision,
        styles=wanted.text,
        recipe=BURN_RECIPE,
    ):
        rows[row.photo_key] = (row, True)
    out.update(await _serve_many(session, project, present, rows, outbox))
    out.update({k: Pending(PENDING_RENDER) for k in present if k not in out})
    return out


async def video_copy_for(
    session: AsyncSession,
    project: uuid.UUID,
    photo: PhotoSource,
    sends: Send,
    outbox: Outbox,
    *,
    whole: bool = False,
) -> Copy:
    """The copy ``sends`` may use for the video ``photo``, by the rules of :func:`copy_for` (inside the caller's
    ``project_tx``; the caller sends ``outbox`` after the commit). With ``whole`` a video with nothing to cover still
    gets a copy, made by the job as a metadata-free stream copy (the share copy of plan 15 section 4.12); its key holds
    the styles the send needs now, so a copy made while a style was ``show`` is never the copy of ``blur``."""
    wanted, revision = await send_styles(session, project, sends)
    if wanted.is_show and not whole:
        return UNREDACTED
    key = await video_key(session, project, photo, wanted.text)
    if key is None:
        return Pending(PENDING_ANALYSIS)
    if not whole and not any(t.samples for t in key.tracks):
        return UNREDACTED
    made = await copies.get_or_create(
        session,
        project,
        photo_key=photo.photo_key,
        part=VIDEO,
        privacy_revision=revision,
        styles=wanted.text,
        box_digest=key.digest,
        recipe=BURN_RECIPE,
        ledger_stamp=key.stamp,
    )
    return await _serve(session, project, photo, made, outbox)


@dataclass(frozen=True)
class Original:
    """The video's own file may be sent: nothing is to be covered and the share's own rules let it go."""


ORIGINAL: Final = Original()


async def original_allowed(session: AsyncSession, project: uuid.UUID, sends: Send) -> bool:
    """Whether every style of ``sends`` is ``show`` now (the one condition of a video's own file leaving, beside the
    share's own rules; inside the caller's ``project_tx``)."""
    wanted, _revision = await send_styles(session, project, sends)
    return wanted.is_show


async def video_send_for(
    session: AsyncSession,
    project: uuid.UUID,
    photo: PhotoSource,
    sends: Send,
    outbox: Outbox,
    *,
    original_may_go: bool,
) -> Copy | Original:
    """What a share sends of the video ``photo`` (plan 15 section 4.12): the burned copy while a redaction applies
    (or pending, or failed), else the video's own file when ``original_may_go`` (the share's details choice, the
    location policy and the file's format) and every style is ``show``, else the share copy. A video that holds no box
    while a style is not ``show`` is sent as a share copy, not as the original: nothing here has to prove, at every
    byte range, that no box came since."""
    if original_may_go and await original_allowed(session, project, sends):
        return ORIGINAL
    return await video_copy_for(session, project, photo, sends, outbox, whole=True)


async def video_file_current(
    session: AsyncSession, project: uuid.UUID, photo_key: int, copy_id: uuid.UUID, sends: Send
) -> bool:
    """The byte-range check of a video copy named in a file URL: it is the video's, ready, of the current privacy
    revision, of the styles ``sends`` needs now and of the video's current ledger stamp (Q18; inside the caller's
    ``project_tx``)."""
    wanted, revision = await send_styles(session, project, sends)
    row = await copies.by_copy_id(session, project, copy_id)
    if row is None or row.photo_key != photo_key or row.part != VIDEO or row.state != 'ready':
        return False
    if row.privacy_revision != revision or row.styles != wanted.text:
        return False
    return row.ledger_stamp == ledger_stamp(await copies.ledger_rows(session, project, photo_key))


async def resolve_video(
    project: uuid.UUID, photo: PhotoSource, sends: Send, *, original_may_go: bool
) -> Copy | Original:
    """:func:`video_send_for` in a transaction of its own, with the job it started sent after the commit."""
    outbox = Outbox()
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            found = await video_send_for(
                session, project, photo, sends, outbox, original_may_go=original_may_go
            )
        await outbox.send(session, project)
    return found


async def resolve(project: uuid.UUID, photo: PhotoSource, sends: Send) -> Copy:
    """:func:`copy_for` in a transaction of its own, with the job it started sent after the commit."""
    outbox = Outbox()
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            copy = await copy_for(session, project, photo, sends, outbox)
        await outbox.send(session, project)
    return copy
