"""What a duplicate photo's items do against the items the target already holds (D7, D17).

The page transaction hands over the target's items of the photo as :class:`~src.services.record.human.Seen`
(the fold of the committed record) and the source photo; :func:`decide` says, per item that copies,
whether it is added (``union``), merged into an existing item or in conflict with it, and
:func:`merge_writes` turns a merge or a conflict into the claims and result rows on the EXISTING
item: the incoming item is never created. Every merge leaves a record on the item (D17); a conflict
is the one case the fold flags for the person.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.db.repos.results import ResultWrite
from src.domain.claim_builders_combine import (
    carry_class_onto,
    carry_freeze_onto,
    cleared_answers,
    combine_merge_record,
)
from src.domain.claim_builders_import import combine_conflict
from src.domain.claim_kinds import ClaimKind
from src.services.projects.combine.dedup import MergeDecision
from src.services.projects.combine.item_copy import item_results
from src.services.projects.combine.page_plan import merge_plan, probe_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from src.domain.claim_builders_combine import BorrowHint, Rename
    from src.domain.claims import ClaimDraft
    from src.services.projects.combine.page_plan import Action
    from src.services.projects.combine.source import SourceItem
    from src.services.record.human import Seen


@dataclass
class MergeWrites:
    claims: list[ClaimDraft] = field(default_factory=list)
    results: list[ResultWrite] = field(default_factory=list)


def origin_of(slug: str, crop_id: str) -> str:
    """How a conflict or merge record names an item: ``<source project>:<crop id>``."""
    return f'{slug}:{crop_id}'


def decide(
    incoming: Sequence[SourceItem],
    existing: Sequence[Seen],
    actions: Mapping[str, Action],
    *,
    iou_min: float,
    replayed: bool,
) -> dict[str, MergeDecision]:
    """One decision per ``copy`` item of a duplicate photo, by source crop id.

    ``replayed``: this photo's page was already written (a lost checkpoint). Its union items now
    stand in the target, so an incoming item whose crop id the target holds is a ``union`` again and
    is left out of the probes, and the rest is decided against the items other sources made."""
    present = {s.view.crop_id for s in existing}
    if replayed:
        mine = {i.keys.crop_id for i in incoming}
        fresh = [i for i in incoming if i.keys.crop_id not in present]
        others = [s for s in existing if s.view.crop_id not in mine]
        decisions = _plan(fresh, others, actions, iou_min)
        decisions.update(
            {
                i.keys.crop_id: MergeDecision(-1, 'union')
                for i in incoming
                if i.keys.crop_id in present and actions[i.keys.crop_id].kind == 'copy'
            }
        )
        return decisions
    return _plan(incoming, existing, actions, iou_min)


def _plan(
    incoming: Sequence[SourceItem],
    existing: Sequence[Seen],
    actions: Mapping[str, Action],
    iou_min: float,
) -> dict[str, MergeDecision]:
    probes = [
        probe_of(s.state.bbox, s.state.class_name, s.state.label_source, s.state.class_source)
        for s in existing
    ]
    return merge_plan(probes, incoming, actions, iou_min=iou_min)


def merge_writes(
    item: SourceItem,
    decision: MergeDecision,
    held: Seen,
    *,
    job_id: uuid.UUID,
    source_slug: str,
    held_origin: str,
    op_id: uuid.UUID,
    rename: Rename,
    borrow_hint: BorrowHint,
    freeze: bool,
) -> MergeWrites:
    """The claims and rows of one ``merge`` or ``conflict`` of ``item`` into ``held`` (the existing
    item). A ``merge`` that takes the incoming label carries a person's or an import's class claim
    as a claim and a machine label as its opinion rows; every merge leaves its record. An item of the frozen test
    holdout takes no opinion rows: they keep the source's time, so the fold would read them as made before the
    freeze. With
    ``freeze`` an item held out in the source is held out in the target too, whatever the
    decision."""
    out = MergeWrites()
    incoming = origin_of(source_slug, item.keys.crop_id)
    if freeze and not held.state.holdout:
        out.claims += carry_freeze_onto(
            item.claims,
            held.view,
            job_id=str(job_id),
            source_slug=source_slug,
            op_id=str(op_id),
            rename=rename,
            borrow_hint=borrow_hint,
        )
    if decision.kind == 'conflict':
        out.claims += combine_conflict(
            held.view,
            job_id=str(job_id),
            origins=(held_origin, incoming),
            merged_origins=(),
            op_id=str(op_id),
        )
        return out
    if decision.take_incoming_label:
        decided = next((c for c in item.claims if c.claim_id == item.state.class_claim_id), None)
        if decided is not None:
            if decided.kind is ClaimKind.CLASS_SET:
                out.claims += carry_class_onto(
                    decided,
                    held.view,
                    job_id=str(job_id),
                    source_slug=source_slug,
                    op_id=str(op_id),
                    rename=rename,
                )
        elif not held.state.holdout:
            results = item_results(item, rename, op_id, chosen=None, texts=False, freeze=freeze)
            cleared = cleared_answers(item.claims)
            opinions = [
                r
                for r in results.get('class_opinions', [])
                if (r['source'], r['analyser_id']) not in cleared
            ]
            if opinions:
                out.results.append(
                    ResultWrite('class_opinions', [{**r, 'item_key': held.key} for r in opinions])
                )
    out.claims += combine_merge_record(
        held.view, job_id=str(job_id), merged_origins=(incoming,), op_id=str(op_id)
    )
    return out


__all__ = ['MergeWrites', 'decide', 'merge_writes', 'origin_of']
