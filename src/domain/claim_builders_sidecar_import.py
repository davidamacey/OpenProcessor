"""The claims an OpenProcessor sidecar becomes in the library that imports it.

Pure (INTERFACE 3.1). The sidecar holds what a person decided in another library: a time, a place, a
title and a caption. Here they are claims of the ``import`` actor, below a person's own decision
(rank 1 against 2) and above the file's values, so the fold serves them as the photo's effective
values, a person's later edit beats them, and the undo of their operation withdraws them. Keywords
are tagged through the keyword service (they are entity edges, not photo claims).
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import CaptureCorrected, Payload, TextSet
from src.domain.claims import ClaimDraft, Subject


if TYPE_CHECKING:
    from collections.abc import Mapping

IMPORT_ACTOR: Final = 'import:sidecar'
"""The ``actor`` of every claim made from an exported sidecar."""


def _draft(kind: ClaimKind, photo_key: int, payload: Payload, op_id: str | None) -> ClaimDraft:
    subject = Subject(SubjectKind.MEDIA, photo_key=photo_key)
    return ClaimDraft(ActorKind.IMPORT, IMPORT_ACTOR, op_id, kind, subject, payload)


def _capture(edits: Mapping[str, Any]) -> CaptureCorrected | None:
    """One correction of the time and the position the sidecar carried, or ``None`` for neither."""
    taken = edits.get('taken_local')
    lat, lon = edits.get('lat'), edits.get('lon')
    placed = lat is not None and lon is not None
    if taken is None and not placed:
        return None
    return CaptureCorrected(
        taken_local=None if taken is None else dt.datetime.fromisoformat(taken),
        offset_minutes=None if taken is None else edits.get('offset_minutes'),
        lat=lat if placed else None,
        lon=lon if placed else None,
        altitude_m=edits.get('altitude_m') if placed else None,
        location_source='user',
    )


def exported_edit_claims(
    photo_key: int, edits: Mapping[str, Any], *, op_id: str | None
) -> list[ClaimDraft]:
    """The claims of one photo's ``exported_edits`` (the capture reader's block): one capture
    correction and one text claim, each only when the sidecar carried it."""
    drafts: list[ClaimDraft] = []
    capture = _capture(edits)
    if capture is not None:
        drafts.append(_draft(ClaimKind.CAPTURE_CORRECTED, photo_key, capture, op_id))
    title, caption = edits.get('title'), edits.get('caption')
    if title is not None or caption is not None:
        text = TextSet(title=title, caption=caption)
        drafts.append(_draft(ClaimKind.TEXT_SET, photo_key, text, op_id))
    return drafts
