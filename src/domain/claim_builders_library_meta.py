"""What a person decided about a photo's time, place, title or caption, as the claims to append.

Pure (INTERFACE 3.1). A correction is a claim over what the file says: the file's values stay in
``photo_capture`` and the fold (:mod:`src.domain.fold_photo`) picks the newest live claim per field.
The undo of any of them is :func:`src.domain.claim_builders.withdraw_claim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders import HUMAN_ACTOR
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import CaptureCorrected, Payload, TextSet
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    import datetime as dt
    from typing import Literal


def _draft(kind: ClaimKind, photo_key: int, payload: Payload, op_id: str | None) -> ClaimDraft:
    subject = Subject(SubjectKind.MEDIA, photo_key=photo_key)
    return ClaimDraft(ActorKind.HUMAN, HUMAN_ACTOR, op_id, kind, subject, payload)


def time_corrected(
    photo_key: int, *, taken_local: dt.datetime, offset_minutes: int | None, op_id: str | None
) -> ClaimDraft:
    """The wall-clock time of a photo (no zone) and the UTC offset it was taken at. ``None`` is a
    photo whose offset is unknown: the fold then leaves ``taken_utc`` empty."""
    payload = CaptureCorrected(
        taken_local=taken_local, offset_minutes=offset_minutes, location_source='user'
    )
    return _draft(ClaimKind.CAPTURE_CORRECTED, photo_key, payload, op_id)


def place_corrected(
    photo_key: int,
    *,
    lat: float,
    lon: float,
    altitude_m: float | None = None,
    source: Literal['user', 'gpx', 'track'] = 'user',
    op_id: str | None,
) -> ClaimDraft:
    """A position a person typed or a track gave."""
    payload = CaptureCorrected(lat=lat, lon=lon, altitude_m=altitude_m, location_source=source)
    return _draft(ClaimKind.CAPTURE_CORRECTED, photo_key, payload, op_id)


def text_set(
    photo_key: int, *, title: str | None = None, caption: str | None = None, op_id: str | None
) -> ClaimDraft:
    """A title and/or caption; ``None`` leaves a field alone, an empty string clears it."""
    return _draft(ClaimKind.TEXT_SET, photo_key, TextSet(title=title, caption=caption), op_id)
