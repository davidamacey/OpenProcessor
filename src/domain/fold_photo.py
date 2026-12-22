"""The photo fold: a photo's capture data and its live photo and media claims, as its ``photo_state``.

Pure. Per field the newest live claim wins (:attr:`~src.domain.claims.Claim.order`); a withdraw
removes its target, so the older value comes back. The time and position of a ``capture_corrected``
claim override the capture row, a ``text_set`` claim overrides the file's title or caption, and the
flags (favourite, pick, hidden, archived, trashed) default to their column defaults. A photo whose newest live
``locked_set`` claim locks it is ``locked`` (with the claim's time as ``locked_at``) and ``hidden`` too, whatever
its ``hidden_set`` claims say; moving it out brings the ``hidden_set`` value back, because the two flags are
separate claims. The newest live
``stack_pick_set`` claim names the stack the photo is the chosen top of (``stack_pick_group``). A camera clock (:mod:`src.domain.camera_clock`) moves the time the file said, and a
``capture_corrected`` claim holds an absolute time, so a person's own time for the photo wins over the clock. ``revision`` is
the number of the photo's ``photo`` and ``media`` claims plus the withdraws naming them, so it only
grows and a rebuild reproduces it. The position is kept only as the project's ``location_policy``
allows (:func:`src.domain.location_policy.position_within`), whoever gave it: the file, a person, an import or
a track. The claim log keeps what was claimed. A photo with no capture row (the parser failed, the policy
blocked it) folds from ``None``: no time, so the undated bucket. ``utility_by_metadata`` is the rule of the
file (:mod:`src.domain.utility_metadata`) over the facts the writer loads: it changes only when the file name, the
size, the camera or the software does. ``trim`` is the newest live ``video_trim`` claim's span with the trim's
revision (:func:`trim_revision`). ``media_kind`` is the photo's own (``photos.media_kind``, carried in the
file facts): no claim changes it, and a rebuild reads it again.
"""

from __future__ import annotations

import dataclasses
from datetime import timedelta
from typing import TYPE_CHECKING

from src.domain.camera_clock import CAMERA_CLOCK_TIME_SOURCE
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import (
    CaptureCorrected,
    FlagSet,
    Payload,
    PickSet,
    StackPickSet,
    TextSet,
    VideoTrimSet,
)
from src.domain.fold_gallery_state import PhotoCaptureView, PhotoFileFacts, PhotoStateRow
from src.domain.location_policy import position_within
from src.domain.utility_metadata import utility_by_metadata


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from src.domain.claims import Claim

CORRECTED_TIME_SOURCE = 'user'
"""``time_source`` of a time a person corrected (the file's are the capture reader's)."""
READ_LOCATION_SOURCE = 'exif'
"""``location_source`` of a position read from the file."""


def _newest[P: Payload](
    live: Sequence[Claim], kind: ClaimKind, model: type[P], has: Callable[[P], bool]
) -> P | None:
    """The payload of the newest live claim of ``kind`` that sets what ``has`` asks for."""
    claim = deciding(
        c for c in live if c.kind is kind and isinstance(c.payload, model) and has(c.payload)
    )
    payload = None if claim is None else claim.payload
    return payload if isinstance(payload, model) else None


def _flag(live: Sequence[Claim], kind: ClaimKind) -> bool:
    found = _newest(live, kind, FlagSet, lambda _p: True)
    return False if found is None else found.value


def _locked_at(live: Sequence[Claim]) -> Claim | None:
    """The newest live ``locked_set`` claim when it locks; ``None`` when the photo is not locked."""
    newest = deciding(
        c for c in live if c.kind is ClaimKind.LOCKED_SET and isinstance(c.payload, FlagSet)
    )
    if newest is None or not isinstance(newest.payload, FlagSet):
        return None
    return newest if newest.payload.value else None


def _trashed_at(live: Sequence[Claim]) -> Claim | None:
    newest = deciding(c for c in live if c.kind in (ClaimKind.TRASHED, ClaimKind.UNTRASHED))
    return newest if newest is not None and newest.kind is ClaimKind.TRASHED else None


def trim_revision(claims: Sequence[Claim]) -> int:
    """The trim's revision: ``0`` while no ``video_trim`` claim is live, else the number of the photo's
    ``video_trim`` claims plus the withdraws that name one. It only grows while a trim stands, so an edit made
    against an older view is refused whether it set the trim or took it off."""
    trims = {c.claim_id for c in claims if c.kind is ClaimKind.VIDEO_TRIM}
    withdrawn = {c.withdraws_claim_id for c in claims if c.withdraws_claim_id in trims}
    return len(trims) + len(withdrawn) if trims - withdrawn else 0


def _trim(live: Sequence[Claim], claims: Sequence[Claim]) -> dict[str, float | int] | None:
    kept = _newest(live, ClaimKind.VIDEO_TRIM, VideoTrimSet, lambda _p: True)
    if kept is None:
        return None
    return {'start_s': kept.start_s, 'end_s': kept.end_s, 'revision': trim_revision(claims)}


def _text(stored: str | None) -> str | None:
    return stored or None


def _utility_by_metadata(file: PhotoFileFacts) -> bool:
    facts = dataclasses.asdict(file)
    del facts['media_kind']  # the rule reads the file's name, size, camera and software only
    return utility_by_metadata(**facts) is not None


def fold_photo(
    capture: PhotoCaptureView | None,
    claims: Sequence[Claim],
    file: PhotoFileFacts | None = None,
    clock: timedelta | None = None,
    *,
    location_policy: str,
) -> PhotoStateRow:
    """The ``photo_state`` values of one photo from its capture row, its claims (withdraws
    included, as :func:`src.db.repos.claims.load_photo_claims` loads them) and the facts of its file
    (``None``: no rule of the file applies). ``clock`` is the offset of the photo's camera for the raw time the file said
    (``None``: none applies); it moves the read time, and a person's own time for the photo then replaces it.
    ``location_policy`` is the project's, as stored now: the position is rounded or left out as it says."""
    base = capture or PhotoCaptureView()
    live = split_claims(claims).live
    taken_local, taken_utc, time_source = base.taken_local, base.taken_utc, base.time_source
    if clock is not None and taken_local is not None:
        taken_local, time_source = taken_local + clock, CAMERA_CLOCK_TIME_SOURCE
        taken_utc = None if taken_utc is None else taken_utc + clock
    time = _newest(
        live, ClaimKind.CAPTURE_CORRECTED, CaptureCorrected, lambda p: p.taken_local is not None
    )
    if time is not None and time.taken_local is not None:
        offset = time.offset_minutes if time.offset_minutes is not None else base.offset_minutes
        taken_local, time_source = time.taken_local, CORRECTED_TIME_SOURCE
        taken_utc = None if offset is None else taken_local - timedelta(minutes=offset)
    lat, lon = base.lat, base.lon
    location_source = None if lat is None else READ_LOCATION_SOURCE
    place = _newest(
        live, ClaimKind.CAPTURE_CORRECTED, CaptureCorrected, lambda p: p.lat is not None
    )
    if place is not None:
        lat, lon, location_source = place.lat, place.lon, place.location_source
    lat, lon = position_within(lat, lon, location_policy) or (None, None)
    title = _newest(live, ClaimKind.TEXT_SET, TextSet, lambda p: p.title is not None)
    caption = _newest(live, ClaimKind.TEXT_SET, TextSet, lambda p: p.caption is not None)
    pick = _newest(live, ClaimKind.PICK_SET, PickSet, lambda _p: True)
    stack_pick = _newest(live, ClaimKind.STACK_PICK_SET, StackPickSet, lambda _p: True)
    trashed = _trashed_at(live)
    locked = _locked_at(live)
    return PhotoStateRow(
        taken_local=taken_local,
        taken_utc=taken_utc,
        time_source=time_source,
        lat=lat,
        lon=lon,
        location_source=None if lat is None else location_source,
        favourite=_flag(live, ClaimKind.FAVOURITE_SET),
        pick='none' if pick is None else pick.value,
        hidden=locked is not None or _flag(live, ClaimKind.HIDDEN_SET),
        archived=_flag(live, ClaimKind.ARCHIVED_SET),
        trashed_at=None if trashed is None else trashed.at,
        title=base.title if title is None else _text(title.title),
        caption=base.caption if caption is None else _text(caption.caption),
        stack_pick_group=None if stack_pick is None else stack_pick.group_id,
        revision=len(claims),
        utility_by_metadata=file is not None and _utility_by_metadata(file),
        media_kind='photo' if file is None else file.media_kind,
        locked=locked is not None,
        locked_at=None if locked is None else locked.at,
        trim=_trim(live, claims),
    )
