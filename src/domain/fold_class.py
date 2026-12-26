"""Layer 2 of the fold: the effective class of an item (15a sections 4.2 and 4.3).

A person's class claim decides before any machine opinion; with no deciding claim the machine
class is the first present opinion in the project's precedence order. Every opinion stays a
row, so a different order is a re-fold, never a data change.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from src.domain.claim_kinds import CLASS_DECIDING_KINDS, ActorKind, ClaimKind
from src.domain.claim_layers import deciding, of_kinds, split_claims
from src.domain.claim_payloads import (
    ClassCleared,
    ClassSet,
    HiddenOpinion,
    HoldoutFrozen,
    MachineClass,
)
from src.domain.ingest_class_sources import (
    DETECTOR_CLASS_SOURCE,
    HUMAN_CLASS_SOURCE,
    LABEL_IMPORT_CLASS_SOURCE,
    OPEN_VOCAB_CLASS_SOURCE,
    OPEN_VOCAB_TARGET_CLASS_SOURCE,
    PROPAGATED_CLASS_SOURCE,
    VLM_CLASS_SOURCE,
)
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

    from src.domain.claim_layers import Split
    from src.domain.claims import Claim
    from src.domain.fold_state import FoldSettings
    from src.domain.results import (
        ClassOpinion,
        ClassRef,
        DetectionResult,
        ItemInputs,
        RegistrySnapshot,
    )

VLM_UNMATCHED = 'vlm_unmatched'
VLM_NEW_CLASS_PENDING = 'vlm_new_class_pending'
VLM_RECLASSIFIED = 'vlm_reclassified'
UNLABELED_PROPOSAL = 'unlabeled_proposal'

_VLM_WIRE_SOURCE = {
    'matched': VLM_CLASS_SOURCE,
    'reclassified': VLM_RECLASSIFIED,
    'unmatched': VLM_UNMATCHED,
    'new_class_pending': VLM_NEW_CLASS_PENDING,
}


@dataclass(frozen=True)
class ClassDecision:
    ref: ClassRef | None
    class_source: str | None
    label_source: str | None = None
    validated: bool = False
    unresolved: bool = False
    labeled_at: datetime | None = None
    confidence: float | None = None
    claim: Claim | None = None
    op_id: str | None = None
    opinion_source: str | None = None
    labeler: str | None = None
    detector: str | None = None
    detector_version: str | None = None
    suggestion: tuple[int | None, str | None] = (None, None)
    suggested_class: int | None = None
    """The class a name-only suggestion names, where the registry knows one: what a dismissal of
    its earlier name is read against."""
    by_freeze: bool = False


def chosen_detection(
    detections: tuple[DetectionResult, ...],
    hidden: frozenset[tuple[str, int]] = frozenset(),
    before: datetime | None = None,
) -> DetectionResult | None:
    """The detection that gives the item its machine box: the newest detector row; an
    open-vocabulary row only without a detector row; an import's only without either."""
    live = [
        d
        for d in detections
        if ('detection', d.analyser_id) not in hidden and (before is None or d.created_at <= before)
    ]
    for kind in ('detector', 'open_vocab', 'import'):
        group = [d for d in live if d.analyser_kind == kind]
        if group:
            return max(group, key=lambda d: d.created_at)
    return None


def vlm_opinion(inp: ItemInputs) -> ClassOpinion | None:
    """The live VLM opinion: the item's row of source ``vlm``, if any (an empty answer is one)."""
    return next((o for o in inp.opinions if o.source == VLM_CLASS_SOURCE), None)


def detection_source(det: DetectionResult, settings: FoldSettings) -> str:
    if det.analyser_kind == 'detector':
        return f'{settings.primary_detector_name}_proposal'
    if det.analyser_kind == 'open_vocab':
        return OPEN_VOCAB_CLASS_SOURCE
    return UNLABELED_PROPOSAL


def opinion_source(op: ClassOpinion) -> str:
    """The wire ``class_source`` an opinion shows."""
    if op.source == 'vlm':
        return _VLM_WIRE_SOURCE.get(op.outcome, VLM_CLASS_SOURCE)
    if op.source == 'classifier':
        return f'{op.analyser_name}_{"low_conf" if op.outcome == "low_conf" else "model"}'
    return {
        'open_vocab_target': OPEN_VOCAB_TARGET_CLASS_SOURCE,
        'import_suggestion': LABEL_IMPORT_CLASS_SOURCE,
        'assist_propagated': PROPAGATED_CLASS_SOURCE,
        'adopted_detector': DETECTOR_CLASS_SOURCE,
    }[op.source]


def _vlm_suggestion(
    op: ClassOpinion, ref: ClassRef | None, source: str
) -> tuple[int | None, str | None]:
    if source in (VLM_CLASS_SOURCE, VLM_RECLASSIFIED) and ref is not None:
        return ref.class_id, ref.name
    if source == VLM_NEW_CLASS_PENDING:
        return None, op.proposed_class or None
    return None, None


def _target_suggestion(
    target: ClassOpinion, ref: ClassRef | None, vlm: ClassOpinion, registry: RegistrySnapshot
) -> tuple[str | None, int | None]:
    """The name a VLM answer suggests on an open-vocabulary target, and the class it matched: that
    class by the name it holds now, else the new class it proposed or the raw class it gave; no
    name when the answer is empty or agrees with the target (``ref``, the target's class). Both sides are compared as
    classes where the registry can tell, so a rename between the two never reads as a
    disagreement."""
    answer = vlm.class_name or vlm.proposed_class or vlm.raw_class
    if not answer:
        return None, None
    matched = registry.resolve(vlm.class_name, vlm.class_id_hint) if vlm.class_name else None
    meant = matched or registry.class_of_label(answer)
    if ref is None or meant is None:
        same = normalize_class_name(answer) == normalize_class_name(target.class_name or '')
    else:
        same = meant.class_id == ref.class_id
    if same:
        return None, None
    if matched is None:
        return answer, None
    return matched.name, matched.class_id


def machine_class(
    inp: ItemInputs,
    settings: FoldSettings,
    registry: RegistrySnapshot,
    *,
    hidden: frozenset[tuple[str, int]] = frozenset(),
    before: datetime | None = None,
    precedence: tuple[str, ...] | None = None,
) -> ClassDecision:
    """The first present machine opinion of the precedence order, ignoring every result a
    person's clear hid (``hidden``: source and analyser of each, Q10).
    An opinion row without a class never displaces one with a class; an empty VLM answer is no
    opinion (M17). The classifier's answer names a class only while its name means one, held now or
    before a rename, as any label does; else it is a suggestion, and the next source decides."""
    order = settings.precedence if precedence is None else precedence
    opinions: dict[str, ClassOpinion] = {
        o.source: o
        for o in inp.opinions
        if (o.source, o.analyser_id) not in hidden and (before is None or o.created_at <= before)
    }
    for position, source in enumerate(order):
        if source == 'detection':
            det = chosen_detection(inp.detections, hidden, before)
            if det is not None:
                return ClassDecision(None, detection_source(det, settings))
            continue
        op = opinions.get(source)
        if op is None or op.outcome == 'empty':
            continue
        if op.class_name is None and op.outcome not in ('unmatched', 'new_class_pending'):
            continue
        ref = registry.resolve(op.class_name, op.class_id_hint) if op.class_name else None
        if source == 'classifier' and ref is None:
            continue
        wire = opinion_source(op)
        if op.outcome == 'new_class_pending':
            # Today the item keeps the class it had; only its source and suggestion change.
            below = machine_class(
                inp,
                settings,
                registry,
                hidden=hidden,
                before=before,
                precedence=order[position + 1 :],
            )
            return replace(
                below,
                class_source=wire,
                suggestion=_vlm_suggestion(op, None, wire),
                opinion_source=op.source,
                op_id=op.op_id,
            )
        suggestion = _vlm_suggestion(op, ref, wire)
        suggested_class = None
        vlm = opinions.get('vlm')
        if source == 'open_vocab_target' and vlm is not None:
            # The target class stays; the VLM's answer, whatever its outcome, is the name-only
            # suggestion unless it names the target's own class.
            name, suggested_class = _target_suggestion(op, ref, vlm, registry)
            suggestion = (None, name)
        return ClassDecision(
            ref,
            wire,
            unresolved=bool(op.class_name) and ref is None,
            confidence=op.confidence,
            op_id=op.op_id,
            opinion_source=op.source,
            suggestion=suggestion,
            suggested_class=suggested_class,
        )
    return ClassDecision(None, None)


def _from_claim(claim: Claim, registry: RegistrySnapshot) -> ClassDecision:
    payload = claim.payload
    assert isinstance(payload, ClassSet)
    ref = registry.resolve(payload.class_name, payload.class_id_hint)
    return ClassDecision(
        ref,
        HUMAN_CLASS_SOURCE if claim.decider is ActorKind.HUMAN else LABEL_IMPORT_CLASS_SOURCE,
        label_source=payload.label_source,
        validated=ref is not None,
        unresolved=ref is None,
        labeled_at=claim.at,
        claim=claim,
        op_id=claim.op_id,
        labeler=payload.labeler,
        detector=payload.profile.detector,
        detector_version=payload.profile.detector_version,
    )


def _frozen_class_claims(split: Split, freeze: Claim) -> list[Claim]:
    """Class claims written before the freeze and withdrawn after it: the freeze ignores that
    withdraw (M1), so they still count."""
    return [
        c
        for c in split.withdrawn
        if c.kind in CLASS_DECIDING_KINDS
        and c.claim_id < freeze.claim_id
        and split.withdraw_of[c.claim_id].claim_id > freeze.claim_id
    ]


def _bound_by_freeze(layer: list[Claim], freeze: Claim) -> list[Claim]:
    """Question 3: the plan binds machines and undo to the frozen class and lets a person's newer
    claim decide, but says nothing of an import. Today an import is refused on a held-out item
    (``item_labels.human_owned``) unless the class is the import's own to correct, so an import
    or combine class claim made after the freeze counts only in that case."""
    settled = [c for c in layer if c.claim_id < freeze.claim_id or c.actor_kind is ActorKind.HUMAN]
    base = deciding(settled)
    own_import = (
        base is not None
        and base.kind is ClaimKind.CLASS_SET
        and base.actor_kind is ActorKind.IMPORT
    )
    later = [c for c in layer if c not in settled]
    return settled + (later if own_import else [])


def hidden_by(clear: Claim) -> frozenset[tuple[str, int]]:
    """``(source, analyser_id)`` of the machine results a person's clear hid."""
    payload = clear.payload
    assert isinstance(payload, ClassCleared)
    return frozenset((h.source, h.analyser_id) for h in payload.hidden)


def present_opinions(inp: ItemInputs) -> tuple[HiddenOpinion, ...]:
    """Every machine result present now, as a clear records it: what the person cleared."""
    pairs: set[tuple[str, int]] = {(o.source, o.analyser_id) for o in inp.opinions}
    pairs |= {('detection', d.analyser_id) for d in inp.detections}
    return tuple(HiddenOpinion(source=src, analyser_id=aid) for src, aid in sorted(pairs))


def decide_class(
    inp: ItemInputs, split: Split, registry: RegistrySnapshot, settings: FoldSettings
) -> ClassDecision:
    """Layer 2. The deciding claim among ``class_set``, ``class_cleared`` and ``class_moved``;
    otherwise the frozen class (while held out) or the machine class. ``validated`` here is
    "a resolved class_set decides"; the fold clears it while the item is excluded (M2)."""
    layer = of_kinds(split.live, CLASS_DECIDING_KINDS)
    # The class is frozen as it was at the first live freeze; a later freeze changes nothing.
    freezes = of_kinds(split.live, {ClaimKind.HOLDOUT_FROZEN})
    freeze = min(freezes, key=lambda c: c.claim_id, default=None)
    if freeze is not None:
        layer = _bound_by_freeze(layer + _frozen_class_claims(split, freeze), freeze)
    top = deciding(layer)
    if freeze is not None and (
        top is None or (top.kind is not ClaimKind.CLASS_SET and top.claim_id < freeze.claim_id)
    ):
        # A clear or a move older than the freeze left the class the freeze recorded.
        return _frozen(inp, freeze, registry, settings)
    # Machine results that arrive after a freeze never relabel the frozen item (R3).
    before = None if freeze is None else freeze.at
    if top is None or top.kind is ClaimKind.CLASS_MOVED:
        return machine_class(inp, settings, registry, before=before)
    if top.kind is ClaimKind.CLASS_CLEARED:
        return machine_class(inp, settings, registry, hidden=hidden_by(top), before=before)
    return _from_claim(top, registry)


def _frozen(
    inp: ItemInputs, freeze: Claim, registry: RegistrySnapshot, settings: FoldSettings
) -> ClassDecision:
    payload = freeze.payload
    assert isinstance(payload, HoldoutFrozen)
    mc = payload.machine_class
    det = chosen_detection(inp.detections)
    if mc is None:
        return ClassDecision(
            None, None if det is None else detection_source(det, settings), by_freeze=True
        )
    hint = mc.class_id_hint
    if hint is None:
        said = ((o.class_name, o.class_id_hint, o.created_at) for o in inp.opinions)
        hint = borrowed_hint(said, mc.class_name, registry, freeze.at)
    ref = registry.resolve(mc.class_name, hint)
    suggestion: tuple[int | None, str | None] = (
        (ref.class_id, ref.name)
        if ref is not None and mc.source in (VLM_CLASS_SOURCE, VLM_RECLASSIFIED)
        else (None, None)
    )
    vlm = next((o for o in inp.opinions if o.source == 'vlm' and o.proposed_class), None)
    if mc.source in (OPEN_VOCAB_TARGET_CLASS_SOURCE, VLM_NEW_CLASS_PENDING) and vlm is not None:
        suggestion = (None, vlm.proposed_class)
    return ClassDecision(
        ref,
        mc.source,
        unresolved=ref is None,
        confidence=mc.confidence,
        suggestion=suggestion,
        by_freeze=True,
    )


def borrowed_hint(
    said: Iterable[tuple[str | None, int | None, datetime]],
    class_name: str,
    registry: RegistrySnapshot,
    frozen_at: datetime,
) -> int | None:
    """The id for a freeze that recorded none (written before it could): the one the item's own
    opinions of that name carry, if they agree. ``said`` is each opinion's class name, id and
    time. An opinion written after the freeze does not count, and neither does the id of the class
    that holds the name now: it may be from after the name passed to that class (an opinion
    replaced in place keeps the time of its first write). Such a newer class may since have let the
    name go (retired, renamed or merged), so the id is borrowed only when its class is the one
    class, the present holder aside, that has or had the name. Where the name can mean only one
    class, the resolver finds it without a borrowed id."""
    key = normalize_class_name(class_name)
    holder = registry.active_named(class_name)
    hints = {
        hint
        for name, hint, at in said
        if hint is not None
        and at <= frozen_at
        and (holder is None or hint != holder.class_id)
        and normalize_class_name(name or '') == key
    }
    others = {
        c.class_id
        for c in registry.ever_named(class_name)
        if holder is None or c.class_id != holder.class_id
    }
    return hints.pop() if len(hints) == 1 and others == hints else None


def freeze_machine_class(
    inp: ItemInputs, registry: RegistrySnapshot, settings: FoldSettings
) -> MachineClass | None:
    """The machine class the item shows now under any class claim: what a holdout freeze records
    so that the item keeps it (``None``: frozen with no class, M1). A person's clear hides what
    came before it, so the freeze records what is left."""
    split = split_claims(inp.claims)
    top = deciding(of_kinds(split.live, CLASS_DECIDING_KINDS))
    hidden = (
        hidden_by(top) if top is not None and top.kind is ClaimKind.CLASS_CLEARED else frozenset()
    )
    pick = machine_class(inp, settings, registry, hidden=hidden)
    if pick.ref is None or pick.class_source is None:
        return None
    return MachineClass(
        class_name=pick.ref.name,
        class_id_hint=pick.ref.class_id,
        source=pick.class_source,
        confidence=pick.confidence,
    )


def opinion_decides(
    inp: ItemInputs, opinion: ClassOpinion, registry: RegistrySnapshot, settings: FoldSettings
) -> bool:
    """Whether ``opinion``, written in place of the item's row of its source, would give the item
    its class: no deciding claim, holdout freeze, clear that hides its (source, analyser) pair or
    present opinion of a source ranked above it keeps the class. A writer that counts what it
    labeled asks this first, so an opinion nobody would see is neither written nor counted."""
    trial = replace(
        inp, opinions=(*(o for o in inp.opinions if o.source != opinion.source), opinion)
    )
    decision = decide_class(trial, split_claims(trial.claims), registry, settings)
    return decision.opinion_source == opinion.source
