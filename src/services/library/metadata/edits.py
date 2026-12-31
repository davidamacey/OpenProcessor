"""Capture-time and position edits of library photos: claims over what the file says.

Every write is lane GF's act path (:mod:`src.services.record.human`): one photo is one transaction
with the revision check (:func:`~src.services.record.human.run_gallery_one`), several are one
operation written in chunks of 1,000 and resumable
(:func:`~src.services.record.human.run_gallery_act`). The file's values stay in ``photo_capture``;
a correction is a ``capture_corrected`` claim and undo withdraws it, so a later edit of the same
field is kept. The edited photos' ``photo_state`` and word-search copy are refolded by the act.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.db.params import chunked
from src.db.repos.library_metadata import locked_effective_times
from src.domain.claim_builders_library_meta import place_corrected, time_corrected
from src.domain.location_policy import COARSE_DECIMALS
from src.services.curation.location_policy_store import read_location_policy
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_metadata import EffectiveTime
    from src.domain.claims import ClaimDraft

TAKEN_YEAR_MIN, TAKEN_YEAR_MAX = 1800, 2200
"""The years a person may set as a capture time; at the ends of the date range an offset cannot be applied."""


@dataclass(frozen=True)
class EditOutcome:
    """What an edit did. ``status`` is ``written`` or ``skipped`` (nothing to change); a one-photo
    edit of a photo that is gone is ``missing``. ``missing`` counts the photos a batch found gone."""

    status: Literal['written', 'skipped', 'missing']
    op_id: str | None
    written: int
    missing: int = 0


@dataclass(frozen=True)
class TimeChange:
    """One of: move the time by minutes, set the UTC offset (the wall clock stays), set the time."""

    shift_minutes: int | None = None
    set_offset_minutes: int | None = None
    set_taken_local: dt.datetime | None = None

    def __post_init__(self) -> None:
        given = [
            v
            for v in (self.shift_minutes, self.set_offset_minutes, self.set_taken_local)
            if v is not None
        ]
        if len(given) != 1:
            msg = 'a time change is one of shift_minutes, set_offset_minutes, set_taken_local'
            raise ValueError(msg)
        taken = self.set_taken_local
        if taken is not None and not TAKEN_YEAR_MIN <= taken.year <= TAKEN_YEAR_MAX:
            msg = f'a set time is between the years {TAKEN_YEAR_MIN} and {TAKEN_YEAR_MAX}'
            raise ValueError(msg)

    def params(self) -> dict[str, Any]:
        return {
            k: v if not isinstance(v, dt.datetime) else v.isoformat()
            for k, v in vars(self).items()
            if v is not None
        }


def new_time(
    change: TimeChange, now: EffectiveTime | None
) -> tuple[dt.datetime, int | None] | None:
    """The wall clock and offset a photo gets, or ``None`` when the change does not apply to it:
    a shift or an offset needs a time to start from; a shift that would leave the range of a date does
    not apply; the offset is kept as the photo has it, so a photo whose offset is unknown stays
    floating and no offset is invented."""
    local = None if now is None else now.taken_local
    offset = None if now is None else now.offset_minutes
    if change.set_taken_local is not None:
        return change.set_taken_local, offset
    if local is None:
        return None
    if change.shift_minutes is not None:
        try:
            return local + dt.timedelta(minutes=change.shift_minutes), offset
        except OverflowError:  # a file's time near year 1 or 9999
            return None
    return local, change.set_offset_minutes


def _time_claims(
    change: TimeChange, keys: Sequence[int], times: Mapping[int, EffectiveTime], op_id: str
) -> list[ClaimDraft]:
    drafts = []
    for key in keys:
        now = times.get(key)
        result = new_time(change, now)
        if result is None or (now is not None and result == (now.taken_local, now.offset_minutes)):
            continue
        drafts.append(
            time_corrected(key, taken_local=result[0], offset_minutes=result[1], op_id=op_id)
        )
    return drafts


def paged_builder_for[T](
    keys: Sequence[int],
    load: Callable[[AsyncSession, list[int]], Awaitable[T]],
    claims: Callable[[T, Sequence[int], str], list[ClaimDraft]],
) -> human.GalleryBuilderFor:
    """The act's builder, with what each chunk needs read once for the chunk. ``write_gallery_act``
    calls the builder once per chunk, in ascending key order, inside the chunk's transaction, and a
    resumed act builds a fresh one: each call here takes the next chunk of ``keys``, loads for it
    (``load`` may lock the chunk's photos first) and makes the claims of the photos the act saw."""
    pages = iter(list(chunked(sorted(set(keys)), 1, cap=human.CHUNK)))

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        loaded = await load(session, next(pages, []))
        return lambda seen: claims(loaded, sorted(seen.photos), op_id)

    return make


def time_builder_for(change: TimeChange, keys: Sequence[int]) -> human.GalleryBuilderFor:
    return paged_builder_for(
        keys,
        locked_effective_times,
        lambda times, page, op_id: _time_claims(change, page, times, op_id),
    )


def _one_outcome(one: human.GalleryOneResult) -> EditOutcome:
    op_id = None if one.op_id is None else str(one.op_id)
    match one.status:
        case 'written':
            return EditOutcome('written', op_id, 1)
        case 'skipped':
            return EditOutcome('skipped', op_id, 0)
        case 'missing':
            return EditOutcome('missing', op_id, 0, 1)
    msg = f'unknown act status {one.status!r}'
    raise ValueError(msg)


async def run_photo_edit(
    project: uuid.UUID,
    *,
    kind: str,
    params: Mapping[str, Any],
    photo_keys: Sequence[int],
    build_for: human.GalleryBuilderFor,
    expected_revision: int | None = None,
    op_id: uuid.UUID | None = None,
) -> EditOutcome:
    """Run one photo through ``run_gallery_one`` (revision checked), several through one operation.
    With ``op_id`` (an operation a job opened) the claims are written to it, a killed run resuming
    where it stopped (``write_gallery_act``), whatever the number of photos."""
    keys = sorted(set(photo_keys))
    if op_id is not None:
        act = await human.write_gallery_act(
            project, op_id, params=params, photo_keys=keys, build_for=build_for
        )
        return EditOutcome(
            'written' if act.written else 'skipped',
            str(act.op_id),
            act.written,
            len(act.missing.photo_keys),
        )
    if len(keys) == 1:
        one = await human.run_gallery_one(
            project,
            kind=kind,
            params=params,
            subjects=human.GallerySubjects(photo_keys=(keys[0],)),
            build_for=build_for,
            expected_revision=expected_revision,
        )
        return _one_outcome(one)
    if expected_revision is not None:
        msg = 'an expected revision belongs to an edit of one photo'
        raise ValueError(msg)
    act = await human.run_gallery_act(
        project, kind=kind, params=params, photo_keys=keys, build_for=build_for
    )
    return EditOutcome(
        'written' if act.written else 'skipped',
        str(act.op_id),
        act.written,
        len(act.missing.photo_keys),
    )


async def edit_capture_time(
    project: uuid.UUID,
    photo_keys: Sequence[int],
    change: TimeChange,
    *,
    expected_revision: int | None = None,
    op_id: uuid.UUID | None = None,
) -> EditOutcome:
    """Shift, re-offset or set the capture time of the photos (operation ``capture_edit``)."""
    return await run_photo_edit(
        project,
        kind='capture_edit',
        params=change.params(),
        photo_keys=photo_keys,
        build_for=time_builder_for(change, photo_keys),
        expected_revision=expected_revision,
        op_id=op_id,
    )


def apply_policy(
    policy: str, lat: float, lon: float, altitude_m: float | None
) -> tuple[float, float, float | None]:
    """The position a location policy lets be stored: refused under ``drop``, rounded to the coarse
    grid (no altitude) under ``store_coarse``."""
    if policy == 'drop':
        raise rejection(
            409, 'location_forbidden', "this project's location policy keeps no positions"
        )
    if policy == 'store_coarse':
        return round(lat, COARSE_DECIMALS), round(lon, COARSE_DECIMALS), None
    return lat, lon, altitude_m


async def policy_position(
    lat: float, lon: float, altitude_m: float | None
) -> tuple[float, float, float | None]:
    """:func:`apply_policy` with the bound project's current policy."""
    policy, _revision = await read_location_policy(fresh=True)
    return apply_policy(policy, lat, lon, altitude_m)


async def edit_location(
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    lat: float,
    lon: float,
    altitude_m: float | None = None,
    expected_revision: int | None = None,
    op_id: uuid.UUID | None = None,
) -> EditOutcome:
    """Put the photos at a position a person gave (operation ``location_edit``)."""
    lat, lon, altitude_m = await policy_position(lat, lon, altitude_m)
    params = {'lat': lat, 'lon': lon}

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        return lambda seen: [
            place_corrected(k, lat=lat, lon=lon, altitude_m=altitude_m, op_id=op_id)
            for k in sorted(seen.photos)
        ]

    return await run_photo_edit(
        project,
        kind='location_edit',
        params=params,
        photo_keys=photo_keys,
        build_for=make,
        expected_revision=expected_revision,
        op_id=op_id,
    )
