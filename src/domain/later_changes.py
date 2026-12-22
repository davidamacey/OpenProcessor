"""A person's later change wins over a queued act.

An act a job writes can land long after it was asked (it waits up to a day for a worker), and its claims
are then the newest of the photo, which the fold takes as the person's last word. So the act writes nothing
over what the person changed in between: photo by photo and field by field, the drafts for a field with a
newer decision are dropped. Pure: the newer claims are read by
:func:`src.db.repos.claims.changed_since_asked`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from src.domain.claim_kinds import ActorKind, ClaimKind
from src.domain.claim_payloads import CaptureCorrected, TextSet


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.claims import Claim, ClaimDraft

_ONE_FIELD = {
    ClaimKind.FAVOURITE_SET: 'favourite',
    ClaimKind.PICK_SET: 'pick',
    ClaimKind.HIDDEN_SET: 'hidden',
    ClaimKind.ARCHIVED_SET: 'archived',
    ClaimKind.LOCKED_SET: 'locked',
    ClaimKind.TRASHED: 'trashed',
    ClaimKind.UNTRASHED: 'trashed',
    ClaimKind.MEMBER_ADDED: 'member',
    ClaimKind.MEMBER_REMOVED: 'member',
}

CHANGE_KINDS = (*_ONE_FIELD, ClaimKind.TEXT_SET, ClaimKind.CAPTURE_CORRECTED)
"""The claim kinds a later decision is read from, and the only drafts it can drop."""

_PAYLOAD_KEYS = {
    'title': ('title',),
    'caption': ('caption',),
    'time': ('taken_local', 'offset_minutes'),
    'place': ('lat', 'lon', 'altitude_m'),
}

type _Field = tuple[int | None, str, int | None]
"""``(photo_key, field, entity_key)``: the entity only for a membership."""


def is_queued_change(draft: ClaimDraft) -> bool:
    """A person's draft on a photo that a later decision could stand above."""
    return (
        draft.actor_kind is ActorKind.HUMAN
        and draft.kind in CHANGE_KINDS
        and draft.subject.photo_key is not None
    )


def _fields(claim: Claim | ClaimDraft) -> list[_Field]:
    photo = claim.subject.photo_key
    payload = claim.payload
    if isinstance(payload, TextSet):
        names = [n for n in ('title', 'caption') if getattr(payload, n) is not None]
    elif isinstance(payload, CaptureCorrected):
        names = ['time'] if payload.taken_local is not None else []
        if payload.lat is not None or payload.place_held:
            names.append('place')
    else:
        names = [_ONE_FIELD[claim.kind]]
    entity = claim.subject.entity_key
    return [(photo, name, entity) for name in names]


def _kept(draft: ClaimDraft, changed: set[_Field]) -> ClaimDraft | None:
    """``draft`` without its changed fields, ``None`` when nothing of it is left."""
    fields = _fields(draft)
    lost = [
        name
        for _, name, _ in fields
        if (draft.subject.photo_key, name, draft.subject.entity_key) in changed
    ]
    if not lost:
        return draft
    if len(lost) == len(fields):
        return None
    # a claim of two fields, one of them changed since: the other is still the person's wish
    cleared = dict.fromkeys(key for name in lost for key in _PAYLOAD_KEYS[name])
    return replace(draft, payload=draft.payload.model_copy(update=cleared))


def without_changed(drafts: Sequence[ClaimDraft], later: Sequence[Claim]) -> list[ClaimDraft]:
    """The drafts that do not overwrite a decision in ``later``."""
    changed = {field for claim in later for field in _fields(claim)}
    out: list[ClaimDraft] = []
    for draft in drafts:
        kept = _kept(draft, changed) if is_queued_change(draft) else draft
        if kept is not None:
            out.append(kept)
    return out
