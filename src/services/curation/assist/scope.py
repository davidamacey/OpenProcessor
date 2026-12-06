"""Resolve an assist run's target to members, then to the sample the VLM sees.

A cluster target is a filter on the stored ``cluster_uid`` of the serving partition. The
run records the resolved member ids and a digest, so staleness is measured as membership
overlap (:func:`membership_overlap`), never by trusting the cluster across a new partition.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from src.domain.assist_sampling import MAX_ASSIST_ITEMS, representative_size, stratified_sample
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import parse_dashed, parse_wire, to_wire
from src.services.curation.assist import member_reads
from src.services.curation.assist.box_rows import read_item_boxes
from src.services.curation.assist.class_locks import split_by_class_lock
from src.services.curation.assist.models import (
    AssistRunRequest,
    AssistTarget,
    BoxesTarget,
    ClusterTarget,
    CropsTarget,
    FilterTarget,
    SkippedCounts,
)
from src.services.curation.item_selection import MAX_SELECTION_SCAN
from src.services.curation.region_verify import box_is_owned
from src.services.rejections import rejection


@dataclass
class ScopeResolution:
    members: list[str]
    """Visible members of the target, in a stable order."""
    digest: str
    skipped: SkippedCounts
    sampled_ids: list[str]
    seed: int
    box_ids: dict[str, list[str]] | None = None
    """For a boxes target: the valid named box ids per item."""
    class_locked_ids: set[str] = field(default_factory=set)
    """Sampled members whose class an automated writer may not touch."""


def membership_digest(ids: list[str]) -> str:
    """``sha256:`` over the sorted ids: equal members, equal digest."""
    return 'sha256:' + hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def membership_overlap(before: list[str], now: list[str]) -> dict[str, Any]:
    """How much two member lists share: ``{count, overlap, jaccard, changed}``.
    ``changed`` is any difference at all."""
    a, b = set(before), set(now)
    union = len(a | b)
    shared = len(a & b)
    return {
        'count': len(b),
        'overlap': shared,
        'jaccard': (shared / union) if union else 1.0,
        'changed': a != b,
    }


def scope_filter(target: ClusterTarget | FilterTarget) -> ItemFilter:
    if isinstance(target, ClusterTarget):
        return ItemFilter(cluster_uids=[target.cluster_uid])
    return target.filter


def proposal_scope(target: AssistTarget) -> ItemFilter | None:
    """The cluster a run's proposal is about: the cluster target itself, or the
    context a selection of crops was made in; ``None`` for a bare selection or a filter."""
    if isinstance(target, ClusterTarget):
        return scope_filter(target)
    if isinstance(target, CropsTarget) and target.context is not None:
        return ItemFilter(cluster_uids=[target.context.cluster_uid])
    return None


async def filter_members(flt: ItemFilter, *, label: str) -> tuple[list[str], SkippedCounts]:
    """The visible members of ``flt`` and what the run leaves out. Refuses 404 ``not_found`` (the
    filter selects nothing), 422 ``assist_too_large`` or ``invalid_request``."""
    try:
        found = await member_reads.filter_members(flt)
    except member_reads.TooManyMembersError:
        raise rejection(
            422, 'assist_too_large', f'{label} matches more than {MAX_SELECTION_SCAN} items'
        ) from None
    except member_reads.CountTimedOutError as exc:
        raise rejection(422, 'assist_too_large', f'{label}: {exc}') from exc
    except ValueError as exc:
        raise rejection(422, 'invalid_request', str(exc)) from exc
    if found.named == 0:
        raise rejection(404, 'not_found', f'{label} selects no items')
    return found.ids, SkippedCounts(holdout=found.holdout, excluded=found.excluded)


async def _crop_members(target: CropsTarget) -> tuple[list[str], SkippedCounts]:
    found = await member_reads.crop_members(list(dict.fromkeys(target.crop_ids)))
    return found.ids, SkippedCounts(
        holdout=found.holdout, excluded=found.excluded, not_found=found.not_found
    )


async def _box_members(
    target: BoxesTarget,
) -> tuple[list[str], SkippedCounts, dict[str, list[str]]]:
    wanted: dict[str, list[str]] = {}
    for ref in target.boxes:
        ids = wanted.setdefault(_wire(ref.crop_id), [])
        if ref.box_id not in ids:
            ids.append(ref.box_id)
    found = await member_reads.crop_members(list(wanted))
    boxes = await read_item_boxes(list(found.keys.values()))
    valid: dict[str, list[str]] = {}
    box_not_found = box_locked = 0
    for crop_id in found.ids:
        stored = {b.box_id: b for b in boxes.get(found.keys[crop_id], [])}
        valid[crop_id] = [b for b in wanted[crop_id] if b in stored]
        box_not_found += len(wanted[crop_id]) - len(valid[crop_id])
        box_locked += sum(1 for b in valid[crop_id] if box_is_owned(stored[b]))
    skipped = SkippedCounts(
        not_found=found.not_found,
        holdout=found.holdout,
        excluded=found.excluded,
        box_not_found=box_not_found,
        box_locked=box_locked,
    )
    return found.ids, skipped, valid


def _wire(raw: str) -> str:
    """The wire id of ``raw`` when it is a UUID in either form; anything else names no item."""
    parsed = parse_wire(raw) or parse_dashed(raw)
    return raw if parsed is None else to_wire(parsed)


def _sample(request: AssistRunRequest, ids: list[str]) -> list[str]:
    sample = request.sample
    if sample.mode == 'all':
        if len(ids) > MAX_ASSIST_ITEMS:
            raise rejection(
                422,
                'assist_too_large',
                f'{len(ids)} items exceed the {MAX_ASSIST_ITEMS} an assist run sends to the VLM; '
                'use a representative sample, a narrower scope, or the auto-label job',
                limit=MAX_ASSIST_ITEMS,
            )
        return ids
    k = representative_size(len(ids), size=sample.size)
    return stratified_sample({'': ids}, k, seed=sample.seed)


async def resolve_scope(request: AssistRunRequest) -> ScopeResolution:
    """The members, skipped counts, digest and sample of ``request``'s target.
    Raises a structured refusal: 404 ``not_found`` (an empty cluster), 422
    ``assist_too_large`` or ``invalid_request``."""
    target = request.target
    box_ids: dict[str, list[str]] | None = None
    if isinstance(target, BoxesTarget):
        members, skipped, box_ids = await _box_members(target)
    elif isinstance(target, CropsTarget):
        members, skipped = await _crop_members(target)
    else:
        label = (
            f'cluster {target.cluster_uid}' if isinstance(target, ClusterTarget) else 'the filter'
        )
        members, skipped = await filter_members(scope_filter(target), label=label)
    sampled = _sample(request, members)
    _open, locked = await split_by_class_lock(sampled)
    skipped.class_locked = len(locked)
    return ScopeResolution(
        members=members,
        digest=membership_digest(members),
        skipped=skipped,
        sampled_ids=sampled,
        seed=request.sample.seed,
        box_ids=box_ids,
        class_locked_ids=set(locked),
    )


__all__ = [
    'ScopeResolution',
    'filter_members',
    'membership_digest',
    'membership_overlap',
    'proposal_scope',
    'resolve_scope',
    'scope_filter',
]
