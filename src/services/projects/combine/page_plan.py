"""What a combine does with one source page, decided without reading or writing a row (D7, D12).

The page transaction (:mod:`.record_copy`) and the preview both ask these functions, so what the
preview counts is what the run does. :func:`split_page` sorts the photos of a page by what the
target already holds, :func:`item_actions` decides each item by its class name through the
mapping, :func:`merge_plan` decides what a duplicate photo's items do against the items the target
has, and :func:`counts_of` turns the three into the report keys (a page redone after a lost
checkpoint is counted by the same functions).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from src.services.detection.geometry import crop_id as derived_crop_id
from src.services.near_duplicates.content_key import content_image_id
from src.services.projects.combine.dedup import MergeDecision, Probe, decide_merges, trust_rank


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from src.services.projects.combine.mapping import CombineMapping
    from src.services.projects.combine.source import SourceItem, SourcePhoto

type ActionKind = Literal['copy', 'region', 'skip']


@dataclass(frozen=True)
class Action:
    """What one source item becomes: a target item (``copy``, of ``target_class`` or unclassed), a
    region box on an item (``region``), or nothing (``skip``)."""

    kind: ActionKind
    target_class: str | None = None


@dataclass(frozen=True)
class Matched:
    """A source photo the target holds the bytes of: the held photo's key and, for a replayed page,
    whether this source created that photo (it then counts as copied, not as a duplicate)."""

    photo: SourcePhoto
    target_key: int
    copied_here: bool = False


@dataclass(frozen=True)
class PagePlan:
    new: tuple[SourcePhoto, ...]
    """Photos the target does not hold: stored now."""
    duplicate: tuple[Matched, ...]
    """Photos whose bytes an earlier source (or an earlier page) stored: their items merge."""
    replayed: tuple[Matched, ...]
    """Photos this source already wrote on a page whose checkpoint was lost: nothing is written."""
    failed: tuple[SourcePhoto, ...]
    """Photos whose image id and whose SHA-256 id both name other bytes in the target."""
    origins: Mapping[str, str] = field(default_factory=dict)
    """For a photo of ``new`` that took the SHA-256 id: its id now, to the id the source gave it."""
    held: tuple[Matched, ...] = ()
    """Photos another copy job already brought from this source: nothing is written, and they count
    as duplicates whose items merged."""


def taken_content_id(photo: SourcePhoto) -> str:
    """The id a photo takes in the target when its own ``image_id`` names other bytes there."""
    return content_image_id(photo.content_sha256.hex())


def _rederived_crop_id(item: SourceItem, old_id: str, new_id: str) -> str:
    """The crop id of ``item`` under ``new_id``: ingest's id of the same box when the source's id is
    that, else a hash of the new id and the source's crop id (detector and drawn items keep their
    own text out of reach of the id)."""
    crop = item.keys.crop_id
    if is_box(item.state.bbox) and crop == derived_crop_id(old_id, item.state.bbox):
        return derived_crop_id(new_id, item.state.bbox)
    return sha256(f'{new_id}|{crop}'.encode()).hexdigest()[:32]


def _with_content_id(photo: SourcePhoto) -> SourcePhoto:
    new_id = taken_content_id(photo)
    items = tuple(
        replace(i, keys=replace(i.keys, crop_id=_rederived_crop_id(i, photo.image_id, new_id)))
        for i in photo.items
    )
    return replace(photo, image_id=new_id, items=items)


def split_page(
    photos: Sequence[SourcePhoto],
    *,
    held: Mapping[bytes, tuple[int, str]],
    combined: Collection[tuple[int, str, str]],
    taken_ids: Collection[str],
    source_slug: str,
    earlier_sources: Collection[str] = (),
    other_jobs: Collection[tuple[int, str, str]] = (),
) -> PagePlan:
    """Sort a page's photos. ``held``: the target's photos by SHA-256 (``photos_by_sha256``);
    ``combined``: the ``(target photo key, origin slug, origin image id)`` rows of the held
    photos (``combined_origins``); ``taken_ids``: the image ids the target holds for other bytes (the SHA-256 ids of the photos
    whose own id is taken too: :func:`taken_content_id`). A new photo whose id is taken gets the
    SHA-256 id and crop ids derived from it (``origins`` keeps the source's id); it fails only
    when that id is taken too;
    ``earlier_sources``: the slugs listed before this source (the creator of a held photo is the
    earliest source that has a row for it); ``other_jobs``: the rows of ``combined`` another job
    wrote (two parts of a send may name the same photo)."""
    new: list[SourcePhoto] = []
    duplicate: list[Matched] = []
    replayed: list[Matched] = []
    failed: list[SourcePhoto] = []
    brought: list[Matched] = []
    origins: dict[str, str] = {}
    for photo in photos:
        found = held.get(photo.content_sha256)
        if found is None:
            if photo.image_id not in taken_ids:
                new.append(photo)
            elif taken_content_id(photo) in taken_ids:
                failed.append(photo)
            else:
                renamed = _with_content_id(photo)
                origins[renamed.image_id] = photo.image_id
                new.append(renamed)
            continue
        key = found[0]
        row = (key, source_slug, photo.image_id)
        if row in other_jobs:
            brought.append(Matched(photo, key))
        elif row in combined:
            by_earlier = any(k == key and slug in earlier_sources for k, slug, _ in combined)
            # the earlier run stored it under the SHA-256 id, so its items are the ones with re-derived crop ids
            stored = _with_content_id(photo) if found[1] == taken_content_id(photo) else photo
            replayed.append(Matched(stored, key, copied_here=not by_earlier))
        else:
            duplicate.append(Matched(photo, key))
    return PagePlan(
        tuple(new), tuple(duplicate), tuple(replayed), tuple(failed), origins, tuple(brought)
    )


def is_box(value: object) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) == 4
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    )


def item_actions(
    photos: Sequence[SourcePhoto], mapping: CombineMapping, source_slug: str
) -> dict[str, Action]:
    """One action per item of the photos, by source ``crop_id``: the mapping of the item's class
    name (an item with no class is copied unclassed; a class no row maps, or a skipped one,
    drops its items), and a box that is not four numbers is skipped."""
    targets = mapping.per_source.get(source_slug, {})
    actions: dict[str, Action] = {}
    for photo in photos:
        for item in photo.items:
            crop = item.keys.crop_id
            if not is_box(item.state.bbox):
                actions[crop] = Action('skip')
            elif item.class_name is None:
                actions[crop] = Action('copy')
            elif (target := targets.get(item.class_name)) is None or target.kind == 'skip':
                actions[crop] = Action('skip')
            elif target.kind == 'region':
                actions[crop] = Action('region', target.class_name)
            else:
                actions[crop] = Action('copy', target.class_name)
    return actions


def probe_of(
    bbox: Sequence[float],
    class_name: str | None,
    label_source: str | None,
    class_source: str | None,
) -> Probe:
    """One box as the merge rules see it: its class NAME and the trust of its label."""
    x1, y1, x2, y2 = bbox
    rank = trust_rank(
        {'class_name': class_name, 'label_source': label_source, 'class_source': class_source}
    )
    return Probe((x1, y1, x2, y2), class_name, rank)


def merge_plan(
    existing: Sequence[Probe],
    incoming: Sequence[SourceItem],
    actions: Mapping[str, Action],
    *,
    iou_min: float,
) -> dict[str, MergeDecision]:
    """What each ``copy`` item of a duplicate photo does against the target's items of that photo
    (``existing``, built with :func:`probe_of` from the target's fold): ``union`` (added),
    ``merge`` (same class or one unclassed) or ``conflict``. Keyed by source ``crop_id``."""
    items = [i for i in incoming if actions[i.keys.crop_id].kind == 'copy']
    probes = [
        probe_of(
            i.state.bbox,
            actions[i.keys.crop_id].target_class,
            i.state.label_source,
            i.state.class_source,
        )
        for i in items
    ]
    decisions = decide_merges(existing, probes, iou_min=iou_min)
    return {items[d.incoming].keys.crop_id: d for d in decisions}


def counts_of(
    plan: PagePlan, actions: Mapping[str, Action], merges: Mapping[str, MergeDecision]
) -> Counter[str]:
    """The report keys of a page: photos copied, duplicate and failed, and the page's items by what
    became of them. ``merges`` holds a decision for every ``copy`` item of a duplicate (or replayed
    duplicate) photo. Region counters are the region copy's."""
    counts: Counter[str] = Counter()
    counts['images_failed'] += len(plan.failed)
    merged = [m for m in (*plan.duplicate, *plan.replayed) if not m.copied_here]
    copied = [*plan.new, *(m.photo for m in plan.replayed if m.copied_here)]
    counts['images_copied'] += len(copied)
    counts['images_duplicate'] += len(merged) + len(plan.held)
    for photo in copied:
        for item in photo.items:
            action = actions[item.keys.crop_id]
            if action.kind == 'copy':
                counts['items_copied'] += 1
            elif action.kind == 'skip':
                counts['items_skipped'] += 1
    for match in merged:
        for item in match.photo.items:
            action = actions[item.keys.crop_id]
            if action.kind == 'skip':
                counts['items_skipped'] += 1
            elif action.kind == 'copy':
                counts[_ITEM_KEY[merges[item.keys.crop_id].kind]] += 1
    for match in plan.held:
        for item in match.photo.items:
            action = actions[item.keys.crop_id]
            if action.kind == 'skip':
                counts['items_skipped'] += 1
            elif action.kind == 'copy':
                counts['items_merged'] += 1
    return counts


_ITEM_KEY = {'union': 'items_copied', 'merge': 'items_merged', 'conflict': 'items_conflicts'}

__all__ = [
    'Action',
    'Matched',
    'PagePlan',
    'counts_of',
    'is_box',
    'item_actions',
    'merge_plan',
    'probe_of',
    'split_page',
    'taken_content_id',
]
