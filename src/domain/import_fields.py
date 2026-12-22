"""What a library import writes, field by field, and how a re-run tells a source change from a person's.

Pure (INTERFACE section 6, "Imports"). One item of an import carries the values its source holds for a
photo: a time, a position, a description, a favourite and archived mark, the albums. The service keeps, per
item, one SHA-256 per field of the values that import sent (``library_import_items.fields``). On a re-run a
field is written only when

1. its source value differs from the stored hash (the source changed since), and
2. the library does not already serve that value (nothing would change), and
3. the live claim that decides the field is the import's own, or there is none (a person's claim stands).

A field a person changed since is counted as kept (``kept_person_change``) and its stored hash stays, so the
next run reports it the same way. A second identical run finds every hash equal and writes nothing.

The time zone rule follows research note RN9c: Google Takeout gives an instant in UTC and never a zone. The
photo's own file offset is used when the library knows it; with none, the UTC wall clock is written with no
offset (the library then shows it as a floating time and leaves ``taken_utc`` empty), and the batch counts it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_layers import deciding, split_claims
from src.domain.claim_payloads import CaptureCorrected, FlagSet, TextSet


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from src.domain.claim_payloads import Payload
    from src.domain.claims import Claim

TIME: Final = 'time'
PLACE: Final = 'place'
CAPTION: Final = 'caption'
FAVOURITE: Final = 'favourite'
ARCHIVED: Final = 'archived'
ALBUMS: Final = 'albums'
TITLE: Final = 'title'
DESCRIPTION: Final = 'description'

TIME_TOLERANCE_S: Final = 1
"""Two times within this many seconds are the same time (EXIF keeps whole seconds)."""
PLACE_TOLERANCE_DEG: Final = 1e-4
"""About 11 m: a position within this of the served one is the same position."""
ZONE_MIN_MINUTES: Final = -12 * 60
ZONE_MAX_MINUTES: Final = 14 * 60
ZONE_STEP_MINUTES: Final = 15
"""Every time zone in use is a multiple of 15 minutes from UTC between -12:00 and +14:00."""


class Owner(StrEnum):
    """Who decides a field now: nobody (the file's value), this import, or somebody else."""

    NONE = 'none'
    IMPORT = 'import'
    OTHER = 'other'


class Verdict(StrEnum):
    SAME = 'same'
    """The stored hash equals the source's: nothing changed at the source."""
    SETTLED = 'settled'
    """The library already serves the source's value: remember it, write nothing."""
    WRITE = 'write'
    KEPT = 'kept'
    """A person decided the field since: their claim stands."""


def value_hash(value: Any) -> str:
    """SHA-256 of the canonical JSON of ``value`` (sorted keys, no spaces, UTF-8)."""
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def verdict(stored: str | None, source: str, *, served: bool, owner: Owner) -> Verdict:
    """What to do with one field of one item (see the module text for the three conditions)."""
    if stored == source:
        return Verdict.SAME
    if served:
        return Verdict.SETTLED
    if owner is Owner.OTHER:
        return Verdict.KEPT
    return Verdict.WRITE


def owner_of(
    claims: Iterable[Claim], kind: ClaimKind, sets: Callable[[Payload], bool], actor: str
) -> Owner:
    """Who decides the field the live claims of ``kind`` that ``sets`` set: the deciding claim (a person
    before an import, then the newest) is this import's when its actor is ``actor``."""
    live = split_claims(claims).live
    found = deciding(c for c in live if c.kind is kind and sets(c.payload))
    if found is None:
        return Owner.NONE
    return (
        Owner.IMPORT
        if found.actor_kind is ActorKind.IMPORT and found.actor == actor
        else Owner.OTHER
    )


def _sets_time(payload: Payload) -> bool:
    return isinstance(payload, CaptureCorrected) and payload.taken_local is not None


def _sets_place(payload: Payload) -> bool:
    return isinstance(payload, CaptureCorrected) and (payload.lat is not None or payload.place_held)


def _sets_caption(payload: Payload) -> bool:
    return isinstance(payload, TextSet) and payload.caption is not None


def _sets_flag(payload: Payload) -> bool:
    return isinstance(payload, FlagSet)


def photo_owners(claims: Sequence[Claim], actor: str) -> dict[str, Owner]:
    """The owner of each field of one photo from its photo and media claims (withdraws included)."""
    return {
        TIME: owner_of(claims, ClaimKind.CAPTURE_CORRECTED, _sets_time, actor),
        PLACE: owner_of(claims, ClaimKind.CAPTURE_CORRECTED, _sets_place, actor),
        CAPTION: owner_of(claims, ClaimKind.TEXT_SET, _sets_caption, actor),
        FAVOURITE: owner_of(claims, ClaimKind.FAVOURITE_SET, _sets_flag, actor),
        ARCHIVED: owner_of(claims, ClaimKind.ARCHIVED_SET, _sets_flag, actor),
    }


@dataclass(frozen=True)
class Served:
    """What the library serves for the photo now (``photo_state``): the file's values and every claim."""

    taken_local: dt.datetime | None = None
    taken_utc: dt.datetime | None = None
    lat: float | None = None
    lon: float | None = None
    caption: str | None = None
    favourite: bool = False
    archived: bool = False

    @property
    def offset_minutes(self) -> int | None:
        """The UTC offset the two times imply; ``None`` while the photo's offset is unknown."""
        if self.taken_local is None or self.taken_utc is None:
            return None
        return round((self.taken_local - self.taken_utc).total_seconds() / 60)


@dataclass(frozen=True)
class SourceValues:
    """What one source says about one photo; a field that is ``None`` was not in the source."""

    taken_local: dt.datetime | None = None
    offset_minutes: int | None = None
    taken_utc: dt.datetime | None = None
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    place_is_estimate: bool = False
    description: str | None = None
    favourite: bool | None = None
    archived: bool | None = None


@dataclass(frozen=True)
class TimeWish:
    taken_local: dt.datetime
    offset_minutes: int | None


def utc_wall(instant: dt.datetime) -> dt.datetime:
    """``instant`` as a UTC wall clock with no zone: an aware time is converted, a naive one is taken as UTC."""
    if instant.tzinfo is None:
        return instant
    return instant.astimezone(dt.UTC).replace(tzinfo=None)


def _plausible_zone(minutes: float) -> bool:
    """``minutes`` is a whole time zone: a multiple of 15 minutes (a minute of slack) in the real range."""
    step = round(minutes / ZONE_STEP_MINUTES) * ZONE_STEP_MINUTES
    return abs(minutes - step) <= 1 and ZONE_MIN_MINUTES <= step <= ZONE_MAX_MINUTES


def wanted_time(source: SourceValues, served: Served) -> TimeWish | bool | None:
    """The time to write, or ``None`` when the source gives none, or ``False`` when the library already
    serves it. The source's local time is taken as it is. A UTC instant is turned into the photo's own
    wall clock by the offset the library knows; with a wall clock and no offset the instant must be
    explainable by a time zone, else it wins; with no time at all it is written as a floating wall clock."""
    if source.taken_local is not None:
        return _local_wish(source.taken_local, source.offset_minutes, served)
    if source.taken_utc is None:
        return None
    naive = utc_wall(source.taken_utc)
    offset = served.offset_minutes
    if offset is not None and served.taken_local is not None:
        return _local_wish(naive + dt.timedelta(minutes=offset), offset, served)
    if served.taken_local is not None:
        gap = (served.taken_local - naive).total_seconds() / 60
        if _plausible_zone(gap):
            return False
    return TimeWish(naive, None)


def _local_wish(local: dt.datetime, offset: int | None, served: Served) -> TimeWish | bool:
    if (
        served.taken_local is not None
        and abs((served.taken_local - local).total_seconds()) <= TIME_TOLERANCE_S
    ):
        return False
    return TimeWish(local, offset)


def floating(wish: TimeWish) -> bool:
    """A time written with no offset: the library cannot say what instant it is."""
    return wish.offset_minutes is None


def wanted_place(source: SourceValues, served: Served) -> tuple[float, float] | bool | None:
    """The position to write, ``None`` when the source gives none, ``False`` when the library serves it.
    A position the source estimated never replaces one the library has; one the camera wrote replaces a
    position that is more than :data:`PLACE_TOLERANCE_DEG` away."""
    if source.latitude is None or source.longitude is None:
        return None
    if served.lat is not None and served.lon is not None:
        if source.place_is_estimate:
            return False
        near = (
            abs(served.lat - source.latitude) <= PLACE_TOLERANCE_DEG
            and abs(served.lon - source.longitude) <= PLACE_TOLERANCE_DEG
        )
        if near:
            return False
    return (source.latitude, source.longitude)


@dataclass(frozen=True)
class FieldPlan:
    """What one photo's claims will be, and the hashes to store."""

    time: TimeWish | None = None
    place: tuple[float, float, float | None] | None = None
    caption: str | None = None
    favourite: bool | None = None
    archived: bool | None = None
    fields: Mapping[str, str] | None = None
    """The hashes to store: the stored ones, with every field now written or settled."""
    written: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()
    floating: bool = False

    @property
    def writes(self) -> bool:
        return bool(self.written)


def plan_photo(
    source: SourceValues,
    stored: Mapping[str, str],
    served: Served,
    owners: Mapping[str, Owner],
) -> FieldPlan:
    """The fields of one photo item to write now, the ones a person's claim keeps, and the hashes to store.

    ``stored`` is the item's ``fields`` from the last run (empty for a new item)."""
    hashes = dict(stored)
    written: list[str] = []
    kept: list[str] = []
    out: dict[str, Any] = {}

    def settle(name: str, source_hash: str, *, served_now: bool, owner: Owner) -> bool:
        """Apply the verdict of one field; ``True`` when it is to be written."""
        found = verdict(stored.get(name), source_hash, served=served_now, owner=owner)
        if found is Verdict.WRITE:
            hashes[name] = source_hash
            written.append(name)
            return True
        if found is Verdict.SETTLED:
            hashes[name] = source_hash
        elif found is Verdict.KEPT:
            kept.append(name)
        return False

    time = wanted_time(source, served)
    if time is not None and settle(
        TIME, _time_hash(source), served_now=time is False, owner=owners.get(TIME, Owner.NONE)
    ):
        out[TIME] = time
    place = wanted_place(source, served)
    if place is not None and settle(
        PLACE, _place_hash(source), served_now=place is False, owner=owners.get(PLACE, Owner.NONE)
    ):
        out[PLACE] = (place[0], place[1], source.altitude_m) if isinstance(place, tuple) else None
    text = (source.description or '').strip() or None
    if text is not None and settle(
        CAPTION,
        value_hash(text),
        served_now=text == served.caption,
        owner=owners.get(CAPTION, Owner.NONE),
    ):
        out[CAPTION] = text
    for name, wanted, now in (
        (FAVOURITE, source.favourite, served.favourite),
        (ARCHIVED, source.archived, served.archived),
    ):
        if wanted is None:
            continue
        if settle(
            name, value_hash(wanted), served_now=wanted == now, owner=owners.get(name, Owner.NONE)
        ):
            out[name] = wanted
    return FieldPlan(
        time=out.get(TIME),
        place=out.get(PLACE),
        caption=out.get(CAPTION),
        favourite=out.get(FAVOURITE),
        archived=out.get(ARCHIVED),
        fields=hashes,
        written=tuple(written),
        kept=tuple(kept),
        floating=isinstance(out.get(TIME), TimeWish) and floating(out[TIME]),
    )


def _time_hash(source: SourceValues) -> str:
    if source.taken_local is not None:
        return value_hash(['local', source.taken_local.isoformat(), source.offset_minutes])
    stamp = None if source.taken_utc is None else utc_wall(source.taken_utc).isoformat()
    return value_hash(['utc', stamp])


def _place_hash(source: SourceValues) -> str:
    return value_hash(
        [
            round(source.latitude or 0.0, 6),
            round(source.longitude or 0.0, 6),
            source.place_is_estimate,
        ]
    )
