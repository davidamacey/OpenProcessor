"""A project combine as claims (15a section 3.5, the carried decider of the coordinator's ruling).

A claim the combine copies from a source is written in the target as a claim of actor kind
``combine`` under the combine's operation of that source. It keeps who decided it in the source in
``carried_actor_kind`` (a person's decision stays a person's: it ranks with the people and the lock
rule protects it, but a person acting in the target still beats it, :attr:`Claim.order`). Its
``actor`` is ``combine:<job id>:<source slug>``; the combine's own claims (a conflict, a merge
record, a freeze it computes) say ``combine:<job id>``. Pure: nothing here reads or writes a row.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from src.domain.claim_builders import ItemView, human_draft
from src.domain.claim_kinds import (
    CLASS_DECIDING_KINDS,
    KINDS,
    ActorKind,
    ClaimKind,
    Layer,
    SubjectKind,
)
from src.domain.claim_layers import deciding, of_kinds, split_claims
from src.domain.claim_payloads import (
    CLASS_LABEL_SOURCES,
    AuditSampled,
    BoxCreated,
    CaptureCorrected,
    ClassSet,
    CombineConflict,
    HoldoutFrozen,
    ItemDrawn,
    MachineClass,
    Origin,
    Payload,
    ProbeDismissed,
    TextSet,
    VlmDismissed,
)
from src.domain.claims import CARRIABLE_DECIDERS, ClaimDraft, Subject
from src.domain.fold_class import hidden_by


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime
    from typing import Any

    from src.domain.claim_payloads import Box4
    from src.domain.claims import Claim

type Rename = Callable[[str, int | None], tuple[str, int | None] | None]
"""A source class name to ``(target name, target class id)``, or ``None`` when the class is
dropped (the claim that names it is not carried). Class identity is the name."""

type BorrowHint = Callable[[str, datetime], int | None]
"""A frozen class name and the freeze's time to the source's id of the class meant, for a freeze
that recorded none; ``None`` where the item does not say."""

_NOT_CARRIED = frozenset(
    {ClaimKind.WITHDRAW, ClaimKind.DUPLICATE_VERDICT, ClaimKind.HOLDOUT_FROZEN}
)


def carried_photo_values(
    photo_key: int,
    row: Mapping[str, Any],
    said: frozenset[str],
    *,
    job_id: str,
    source_slug: str,
    op_id: str,
) -> list[ClaimDraft]:
    """The claims of a copied photo's values a person set (``said``, see
    :mod:`src.domain.person_capture`), read from the capture row the target gets, so a position its
    location policy dropped is in no claim. A position is only marked as held by that row: no claim
    names a coordinate."""
    taken = row['taken_local'] if 'time' in said else None
    placed = 'place' in said and row['lat'] is not None
    payloads: list[tuple[ClaimKind, Payload]] = []
    if taken is not None or placed:
        corrected = CaptureCorrected(
            taken_local=taken,
            offset_minutes=None if taken is None else row['offset_minutes'],
            place_held=placed,
            location_source='user',
        )
        payloads.append((ClaimKind.CAPTURE_CORRECTED, corrected))
    texts = {k: row[k] or '' for k in ('title', 'caption') if k in said}
    if texts:
        payloads.append((ClaimKind.TEXT_SET, TextSet(**texts)))
    subject = Subject(SubjectKind.MEDIA, photo_key=photo_key)
    return [
        ClaimDraft(
            ActorKind.COMBINE,
            combine_actor(job_id, source_slug),
            op_id,
            kind,
            subject,
            payload,
            carried_actor_kind=ActorKind.HUMAN,
        )
        for kind, payload in payloads
    ]


def combine_actor(job_id: str, source_slug: str | None = None) -> str:
    """``combine:<job id>:<source slug>`` for a carried claim, ``combine:<job id>`` for the combine's
    own."""
    return f'combine:{job_id}' if source_slug is None else f'combine:{job_id}:{source_slug}'


def _carried_decider(claim: Claim) -> ActorKind | None:
    """Who decided the claim in the source, when that is a person or an import (a combine's own
    claim carries nothing)."""
    return claim.decider if claim.decider in CARRIABLE_DECIDERS else None


def _renamed(name: str | None, hint: int | None, rename: Rename) -> tuple[str, int | None] | None:
    return None if name is None else rename(name, hint)


def _carried_payload(payload: Payload, rename: Rename, job_id: str) -> Payload | None:
    """The payload the target gets: class names turned into the target's, a hint into the target's
    class id of the new name. ``None`` when the class it names is dropped."""
    if isinstance(payload, ClassSet):
        found = _renamed(payload.class_name, payload.class_id_hint, rename)
        if found is None:
            return None
        return payload.model_copy(
            update={'class_name': found[0], 'class_id_hint': found[1], 'via': 'combine'}
        )
    if isinstance(payload, VlmDismissed):
        found = _renamed(payload.class_name, payload.class_id_hint, rename)
        return None if found is None else VlmDismissed(class_name=found[0], class_id_hint=found[1])
    if isinstance(payload, ProbeDismissed):
        found = rename(payload.class_name, None)
        return None if found is None else payload.model_copy(update={'class_name': found[0]})
    if isinstance(payload, AuditSampled):
        found = rename(payload.label_name, None)
        return None if found is None else payload.model_copy(update={'label_name': found[0]})
    if isinstance(payload, HoldoutFrozen):
        return HoldoutFrozen(
            freeze_id=job_id, machine_class=_frozen_class(payload.machine_class, rename)
        )
    return payload


def _frozen_class(machine: MachineClass | None, rename: Rename) -> MachineClass | None:
    if machine is None:
        return None
    found = rename(machine.class_name, machine.class_id_hint)
    if found is None:
        return None
    return machine.model_copy(update={'class_name': found[0], 'class_id_hint': found[1]})


def _redraft(
    claim: Claim,
    payload: Payload,
    *,
    subject: Subject,
    job_id: str,
    source_slug: str,
    op_id: str,
) -> ClaimDraft:
    return ClaimDraft(
        ActorKind.COMBINE,
        combine_actor(job_id, source_slug),
        op_id,
        claim.kind,
        subject,
        payload,
        carried_actor_kind=_carried_decider(claim),
    )


def _moved_as_class_set(
    claim: Claim, class_name: str | None, class_id: int | None, label_source: str | None
) -> Claim | None:
    """A ``class_moved`` decider as the ``class_set`` of the (source) class it folded to, hinted
    with that class's id; the caller renames it like any class claim."""
    if class_name is None:
        return None
    payload = ClassSet(
        class_name=class_name,
        class_id_hint=class_id,
        label_source=label_source if label_source in CLASS_LABEL_SOURCES else 'human',
        via='combine',
        labeler='human' if claim.decider is ActorKind.HUMAN else 'import',
    )
    return replace(claim, kind=ClaimKind.CLASS_SET, payload=payload)


def _one_per_subject(claims: Sequence[Claim]) -> list[Claim]:
    """Per kind and subject the claim of highest source order, in source claim order."""
    best: dict[tuple[ClaimKind, str | None, str | None], Claim] = {}
    for claim in claims:
        key = (claim.kind, claim.subject.box_id, claim.subject.pair_id)
        held = best.get(key)
        if held is None or claim.order > held.order:
            best[key] = claim
    return sorted(best.values(), key=lambda c: c.claim_id)


def _deciding_clear(live: Sequence[Claim]) -> Claim | None:
    """The person's clear that decides the item's class. ``item_state.class_claim_id`` does not name
    it (the fold shows the machine class behind it), so it is found by the fold's rank."""
    top = deciding(of_kinds(live, CLASS_DECIDING_KINDS))
    return top if top is not None and top.kind is ClaimKind.CLASS_CLEARED else None


def cleared_answers(item_claims: Sequence[Claim]) -> frozenset[tuple[str, int]]:
    """``(source, analyser_id)`` of the machine results the item does not show because a person's deciding
    clear hid them. A merge copies rows without the clear, so it leaves these rows behind."""
    clear = _deciding_clear(split_claims(item_claims).live)
    return frozenset() if clear is None else hidden_by(clear)


def carry_item_claims(
    item_claims: Sequence[Claim],
    *,
    job_id: str,
    source_slug: str,
    op_id: str,
    photo_key: int,
    rename: Rename,
    borrow_hint: BorrowHint,
    class_claim_id: int | None,
    freeze: bool,
    class_name: str | None = None,
    class_id: int | None = None,
    label_source: str | None = None,
) -> list[ClaimDraft]:
    """The claims of one source item as drafts for the target, in source claim order.

    Per kind and subject the live claim of highest source order is kept. Dropped: withdraws and
    claims a withdraw names, duplicate verdicts, and every class-layer claim but the one that
    decides: the one ``class_claim_id`` (the source's ``item_state.class_claim_id``) names, or a
    person's clear that decides. A ``class_moved``
    decider is carried as a ``class_set`` of the class it folded to (``class_name`` and
    ``class_id``, with the item's ``label_source`` when that is a class label source, else ``'human'``). A
    ``holdout_frozen`` claim is carried last, with the job as its ``freeze_id``, only when ``freeze``.
    A claim that names a dropped class (``rename`` answers ``None``) is not carried.
    """
    live = split_claims(item_claims).live
    clear = _deciding_clear(live)
    class_claims = {class_claim_id, None if clear is None else clear.claim_id}
    kept = _one_per_subject(
        [
            c
            for c in live
            if c.kind not in _NOT_CARRIED
            and (KINDS[c.kind].layer is not Layer.CLASS or c.claim_id in class_claims)
        ]
    )
    drafts: list[ClaimDraft] = []
    for source in kept:
        claim = source
        if source.kind is ClaimKind.CLASS_MOVED:
            moved = _moved_as_class_set(source, class_name, class_id, label_source)
            if moved is None:
                continue
            claim = moved
        payload = _carried_payload(claim.payload, rename, job_id)
        if payload is None:
            continue
        subject = replace(claim.subject, photo_key=photo_key)
        drafts.append(
            _redraft(
                claim, payload, subject=subject, job_id=job_id, source_slug=source_slug, op_id=op_id
            )
        )
    if freeze:
        drafts.extend(
            _carried_freeze(
                live,
                lambda s: replace(s, photo_key=photo_key),
                job_id,
                source_slug,
                op_id,
                rename,
                borrow_hint,
            )
        )
    return drafts


def frozen_at(item_claims: Sequence[Claim]) -> datetime | None:
    """When the item was frozen into the test holdout: its first live freeze, the one the fold
    reads; ``None`` for an item that is not held out."""
    freezes = [c for c in split_claims(item_claims).live if c.kind is ClaimKind.HOLDOUT_FROZEN]
    return min(freezes, key=lambda c: c.claim_id).at if freezes else None


def _carried_freeze(
    live: Sequence[Claim],
    subject: Callable[[Subject], Subject],
    job_id: str,
    source_slug: str,
    op_id: str,
    rename: Rename,
    borrow_hint: BorrowHint,
) -> list[ClaimDraft]:
    frozen = [c for c in live if c.kind is ClaimKind.HOLDOUT_FROZEN]
    if not frozen:
        return []
    claim = max(frozen, key=lambda c: c.claim_id)
    payload = _carried_payload(_hinted_freeze(claim, borrow_hint), rename, job_id)
    assert payload is not None
    clear = _deciding_clear(live)
    if clear is not None and clear.claim_id > min(c.claim_id for c in frozen):
        # Cleared after the freeze, so the source shows no class. The carried freeze is newer than
        # the carried clear and decides over it: it records what the source shows.
        payload = payload.model_copy(update={'machine_class': None})
    return [
        _redraft(
            claim,
            payload,
            subject=subject(claim.subject),
            job_id=job_id,
            source_slug=source_slug,
            op_id=op_id,
        )
    ]


def _hinted_freeze(claim: Claim, borrow_hint: BorrowHint) -> Payload:
    """The freeze's payload, its class id filled in where it recorded none and the item says."""
    payload = claim.payload
    assert isinstance(payload, HoldoutFrozen)
    machine = payload.machine_class
    if machine is None or machine.class_id_hint is not None:
        return payload
    hint = borrow_hint(machine.class_name, claim.at)
    return payload.model_copy(
        update={'machine_class': machine.model_copy(update={'class_id_hint': hint})}
    )


def carry_freeze_onto(
    item_claims: Sequence[Claim],
    view: ItemView,
    *,
    job_id: str,
    source_slug: str,
    op_id: str,
    rename: Rename,
    borrow_hint: BorrowHint,
) -> list[ClaimDraft]:
    """The freeze of an incoming item re-pointed to the item the target already has (a duplicate
    merged or in conflict): an item held out in any source stays held out (``preserve_union``)."""
    live = split_claims(item_claims).live
    return _carried_freeze(
        live, lambda _: view.subject(), job_id, source_slug, op_id, rename, borrow_hint
    )


def carry_class_onto(
    claim: Claim,
    view: ItemView,
    *,
    job_id: str,
    source_slug: str,
    op_id: str,
    rename: Rename,
) -> list[ClaimDraft]:
    """The deciding class claim of an incoming item re-pointed to an item the target already has
    (the merge's ``take_incoming_label``). Empty when the claim is not a class or its class is
    dropped."""
    if claim.kind is not ClaimKind.CLASS_SET:
        return []
    payload = _carried_payload(claim.payload, rename, job_id)
    if payload is None:
        return []
    return [
        _redraft(
            claim,
            payload,
            subject=view.subject(),
            job_id=job_id,
            source_slug=source_slug,
            op_id=op_id,
        )
    ]


def combine_merge_record(
    view: ItemView, *, job_id: str, merged_origins: Sequence[str], op_id: str
) -> list[ClaimDraft]:
    """A duplicate merged into this item: a ``combine_conflict`` with no ``origins``, which the
    fold does not flag (D17), so the item keeps the record of where it merged from."""
    payload = CombineConflict(origins=(), merged_origins=tuple(merged_origins))
    return [
        human_draft(
            ClaimKind.COMBINE_CONFLICT,
            view,
            payload,
            op_id=op_id,
            actor_kind=ActorKind.COMBINE,
            actor=combine_actor(job_id),
        )
    ]


def combine_holdout_freeze(
    view: ItemView, *, job_id: str, machine_class: MachineClass | None, op_id: str
) -> list[ClaimDraft]:
    """An item the combine holds out itself (a ``test`` photo, or the recomputed cohort): one
    ``holdout_frozen`` claim of the combine's own actor, ``freeze_id`` the job's id."""
    payload = HoldoutFrozen(freeze_id=job_id, machine_class=machine_class)
    return [
        human_draft(
            ClaimKind.HOLDOUT_FROZEN,
            view,
            payload,
            op_id=op_id,
            actor_kind=ActorKind.COMBINE,
            actor=combine_actor(job_id),
        )
    ]


def combine_region_box(
    view: ItemView,
    *,
    actor: str,
    box_id: str,
    bbox: Box4,
    state: str,
    region_seq: int,
    op_id: str,
    decider: ActorKind | None = None,
) -> list[ClaimDraft]:
    """A box the combine brings to the target as a claim (``actor`` as :func:`combine_actor`).
    ``decider`` is who validated the box in the source (a person or an import): it ranks the
    box's claim as theirs in the target (D-H), so the lock rule protects it."""
    subject = Subject(
        SubjectKind.BOX,
        photo_key=view.photo_key,
        crop_id=view.crop_id,
        box_id=box_id,
        bbox=bbox,
        frame=view.frame,
    )
    payload = BoxCreated(item_bbox=view.bbox, bbox=bbox, state=state, region_seq=region_seq)
    draft = ClaimDraft(
        ActorKind.COMBINE,
        actor,
        op_id,
        ClaimKind.BOX_CREATED,
        subject,
        payload,
        carried_actor_kind=decider if decider in CARRIABLE_DECIDERS else None,
    )
    return [draft]


def combine_standalone_item(
    view: ItemView, *, actor: str, origin: Origin, op_id: str
) -> list[ClaimDraft]:
    """An item that has no detection in the target, drawn from its source's region."""
    payload = ItemDrawn(bbox=view.bbox, standalone_region=True, origin=origin)
    return [
        human_draft(
            ClaimKind.ITEM_DRAWN,
            view,
            payload,
            op_id=op_id,
            actor_kind=ActorKind.COMBINE,
            actor=actor,
        )
    ]
