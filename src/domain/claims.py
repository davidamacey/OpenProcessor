"""A claim row and the subject it addresses (15a sections 2.2 and 3.4).

A claim is one human decision, appended and never changed. It names its subject by the photo's
key and the item's wire id with the geometry the person saw, so it finds its subject again after
every machine result was rebuilt. Time and ids are inputs: nothing here reads a clock.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from src.domain.claim_kinds import KINDS, ActorKind, ClaimKind, SubjectKind, actor_rank
from src.domain.claim_payloads import PAYLOAD_MODELS, Box4, Payload


_CHECK_TIME = datetime(1970, 1, 1, tzinfo=UTC)
CARRIABLE_DECIDERS = frozenset({ActorKind.HUMAN, ActorKind.IMPORT})
"""The deciders a combine can carry from a source (the ``claims.carried_actor_kind`` CHECK): a
source claim of the combine's own is carried with no decider, as the combine's."""


class ClaimError(ValueError):
    """A claim that cannot be a row (a writer's bug; the row is never written)."""


def _check_carried(actor_kind: ActorKind, carried: ActorKind | None) -> None:
    if carried is None:
        return
    if actor_kind is not ActorKind.COMBINE or carried not in CARRIABLE_DECIDERS:
        msg = f'a {actor_kind.value} claim cannot carry the decider {carried.value}'
        raise ClaimError(msg)


@dataclass(frozen=True)
class Subject:
    """What a claim is about. ``bbox`` is the item or box geometry the person saw, ``machine_bbox``
    the detector's box at the time, ``frame`` the photo's decode frame when it was made."""

    kind: SubjectKind
    photo_key: int | None = None
    crop_id: str | None = None
    box_id: str | None = None
    bbox: Box4 | None = None
    machine_bbox: Box4 | None = None
    frame: int | None = None
    pair_id: str | None = None
    video_key: int | None = None
    entity_key: int | None = None
    """The entity a claim is about (an album, keyword or person), or the person a face claim names."""
    face_id: str | None = None
    """The face's wire id, like ``crop_id``."""

    def __post_init__(self) -> None:
        if self.kind in _GALLERY_RULES:
            self._check_gallery()
            return
        stray = [
            name
            for name in ('video_key', 'entity_key', 'face_id')
            if getattr(self, name) is not None
        ]
        if stray:
            msg = f'a {self.kind.value} subject takes no {stray}'
            raise ClaimError(msg)
        if self.kind in (SubjectKind.ITEM, SubjectKind.BOX):
            missing = [
                name
                for name in ('photo_key', 'crop_id', 'bbox', 'frame')
                if getattr(self, name) is None
            ]
            if missing:
                msg = f'a {self.kind.value} subject needs {missing}'
                raise ClaimError(msg)
        if self.kind is SubjectKind.BOX and self.box_id is None:
            msg = 'a box subject needs a box_id'
            raise ClaimError(msg)
        if self.kind is SubjectKind.PAIR and (self.pair_id is None or self.crop_id is None):
            msg = 'a pair subject needs both members'
            raise ClaimError(msg)

    def _check_gallery(self) -> None:
        required, allowed = _GALLERY_RULES[self.kind]
        present = {name for name in _SUBJECT_FIELDS if getattr(self, name) is not None}
        if self.kind is SubjectKind.MEDIA:
            if len(present & required) != 1:
                msg = 'a media subject is exactly one of a photo_key and a video_key'
                raise ClaimError(msg)
        elif missing := sorted(required - present):
            msg = f'a {self.kind.value} subject needs {missing}'
            raise ClaimError(msg)
        if forbidden := sorted(present - required - allowed):
            msg = f'a {self.kind.value} subject takes no {forbidden}'
            raise ClaimError(msg)


_SUBJECT_FIELDS = (
    'photo_key', 'crop_id', 'box_id', 'bbox', 'machine_bbox', 'frame', 'pair_id', 'video_key',
    'entity_key', 'face_id',
)  # fmt: skip
# (required, allowed besides) per gallery subject; every other field is refused. A media subject
# names exactly one of its two required fields (the check ``media_subject``). An entity claim may
# carry the photo it names (a member, a cover) and a face claim the person it names, so erasing the
# photo or the person deletes the claim.
_GALLERY_RULES: dict[SubjectKind, tuple[frozenset[str], frozenset[str]]] = {
    SubjectKind.PHOTO: (frozenset({'photo_key'}), frozenset()),
    SubjectKind.MEDIA: (frozenset({'photo_key', 'video_key'}), frozenset()),
    SubjectKind.ENTITY: (frozenset({'entity_key'}), frozenset({'photo_key'})),
    SubjectKind.FACE: (frozenset({'face_id', 'photo_key'}), frozenset({'entity_key'})),
}


@dataclass(frozen=True)
class Claim:
    claim_id: int
    """The rising id: the order of claims within one rank."""
    at: datetime
    actor_kind: ActorKind
    actor: str
    op_id: str | None
    kind: ClaimKind
    subject: Subject
    payload: Payload
    withdraws_claim_id: int | None = None
    carried_actor_kind: ActorKind | None = None
    """Who decided it in the source project, on a combine claim that carries a source decision
    (D-H); ``None`` on every other claim."""

    def __post_init__(self) -> None:
        info = KINDS[self.kind]
        if self.subject.kind is not info.subject_kind:
            msg = f'{self.kind.value} is about a {info.subject_kind.value}, not a {self.subject.kind.value}'
            raise ClaimError(msg)
        if not isinstance(self.payload, PAYLOAD_MODELS[self.kind]):
            msg = f'{self.kind.value} takes a {PAYLOAD_MODELS[self.kind].__name__} payload'
            raise ClaimError(msg)
        if (self.kind is ClaimKind.WITHDRAW) != (self.withdraws_claim_id is not None):
            msg = 'a withdraw names the claim it withdraws, and only a withdraw does'
            raise ClaimError(msg)
        _check_carried(self.actor_kind, self.carried_actor_kind)

    @property
    def decider(self) -> ActorKind:
        """Who decided it: the carried decider of a combine claim, else its own actor kind."""
        return self.carried_actor_kind or self.actor_kind

    @property
    def rank(self) -> int:
        return actor_rank(self.decider)

    @property
    def order(self) -> tuple[int, bool, int]:
        """Who made it before when: the sort key of every layer's deciding claim (B2). Within one
        rank a person acting in this project beats a decision carried in from another."""
        return (self.rank, self.actor_kind is ActorKind.HUMAN, self.claim_id)

    @property
    def import_id(self) -> str | None:
        """The import named by an import actor (``import:<id>``)."""
        if self.actor_kind is ActorKind.IMPORT and self.actor.startswith('import:'):
            return self.actor.removeprefix('import:')
        return None


@dataclass(frozen=True)
class ClaimDraft:
    """A claim before its row exists: what a write path decided to append. The repository gives it
    the rising ``claim_id`` and the time (:func:`commit`)."""

    actor_kind: ActorKind
    actor: str
    op_id: str | None
    kind: ClaimKind
    subject: Subject
    payload: Payload
    withdraws_claim_id: int | None = None
    carried_actor_kind: ActorKind | None = None

    def __post_init__(self) -> None:
        # The same checks as a stored claim: a draft that could not be a row never leaves a builder.
        commit(self, claim_id=0, at=_CHECK_TIME)


def commit(draft: ClaimDraft, *, claim_id: int, at: datetime) -> Claim:
    """The row a repository inserts for ``draft``."""
    return Claim(
        claim_id,
        at,
        draft.actor_kind,
        draft.actor,
        draft.op_id,
        draft.kind,
        draft.subject,
        draft.payload,
        draft.withdraws_claim_id,
        draft.carried_actor_kind,
    )


def operation_key(claim: Claim | ClaimDraft) -> tuple[object, ...]:
    """The identity ``uq_claims_op_subject`` gives a claim: operation, kind and the whole subject,
    in the index's column order. A chunk replayed after a crash meets the same keys and writes
    nothing twice (M4)."""
    s = claim.subject
    return (
        claim.op_id,
        claim.kind,
        s.photo_key,
        s.crop_id,
        s.box_id,
        s.face_id,
        s.pair_id,
        s.video_key,
        s.entity_key,
    )


def without_replays(existing: Iterable[Claim], drafts: Iterable[ClaimDraft]) -> list[ClaimDraft]:
    """The drafts whose operation key no live row of the log holds yet: what an
    ``INSERT ... ON CONFLICT DO NOTHING`` of the chunk would add."""
    held = {operation_key(c) for c in existing if c.kind is not ClaimKind.WITHDRAW and c.op_id}
    fresh: list[ClaimDraft] = []
    for draft in drafts:
        key = operation_key(draft)
        if draft.kind is ClaimKind.WITHDRAW or draft.op_id is None or key not in held:
            fresh.append(draft)
            held.add(key)
    return fresh
