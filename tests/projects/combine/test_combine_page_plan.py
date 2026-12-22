"""What a combine does with one source page, decided by pure functions: which photos are new,
duplicate, replayed or failed (D7, D12), what each item becomes, what a duplicate's items do
against the target's, and the report keys of all three."""

from __future__ import annotations

from dataclasses import replace

from src.services.detection.geometry import crop_id as derived_crop_id
from src.services.near_duplicates.content_key import content_image_id
from src.services.projects.combine.dedup import MergeDecision
from src.services.projects.combine.page_plan import (
    Action,
    counts_of,
    item_actions,
    merge_plan,
    probe_of,
    split_page,
    taken_content_id,
)

from .source_fakes import crop, item, mapping, photo


def replace_crop(source_item, crop_id):
    return replace(source_item, keys=replace(source_item.keys, crop_id=crop_id))


def _as_first_stored(photo_with_taken_id):
    """The photo as a first run stores it when its id is taken: the SHA-256 id and crop ids derived from it."""
    [renamed] = _split([photo_with_taken_id], taken_ids={photo_with_taken_id.image_id}).new
    return renamed


def _split(photos, **kw):
    args = {'held': {}, 'combined': set(), 'taken_ids': set(), 'source_slug': 'b'}
    return split_page(photos, **{**args, **kw})


def test_a_photo_the_target_does_not_hold_is_new() -> None:
    plan = _split([photo(1), photo(2)])
    assert [p.photo_key for p in plan.new] == [1, 2]
    assert (plan.duplicate, plan.replayed, plan.failed) == ((), (), ())


def test_a_photo_whose_bytes_the_target_holds_is_a_duplicate_of_that_photo() -> None:
    one = photo(1)
    plan = _split([one, photo(2)], held={one.content_sha256: (70, 'x' * 32)})
    assert [(m.photo.photo_key, m.target_key) for m in plan.duplicate] == [(1, 70)]
    assert [p.photo_key for p in plan.new] == [2]


def test_a_photo_whose_id_names_other_bytes_gets_the_sha256_id_and_is_new() -> None:
    one = photo(1, item(1, cls='car'))
    plan = _split([one, photo(2)], taken_ids={one.image_id})
    assert plan.failed == ()
    renamed, other = plan.new
    assert renamed.image_id == content_image_id(one.content_sha256.hex())
    assert renamed.image_id != one.image_id
    assert renamed.photo_key == 1
    assert other.image_id == photo(2).image_id
    assert plan.origins == {renamed.image_id: one.image_id}


def test_a_taken_id_photo_has_every_crop_id_derived_again_from_the_new_id() -> None:
    bbox = (0.1, 0.1, 0.5, 0.5)
    one = photo(1, item(1, cls='car', bbox=bbox), item(2, cls='car', bbox=(0.2, 0.2, 0.6, 0.6)))
    on_box = replace_crop(one.items[0], derived_crop_id(one.image_id, bbox))
    one = replace(one, items=(on_box, one.items[1]))
    plan = _split([one], taken_ids={one.image_id})
    (renamed,) = plan.new
    first, second = renamed.items
    assert first.keys.crop_id == derived_crop_id(renamed.image_id, bbox)
    assert second.keys.crop_id not in {crop(2), one.items[1].keys.crop_id}
    assert len({first.keys.crop_id, second.keys.crop_id}) == 2
    again = _split([one], taken_ids={one.image_id}).new[0]
    assert [i.keys.crop_id for i in again.items] == [i.keys.crop_id for i in renamed.items]
    assert first.keys.item_key == 1  # only the crop id changes


def test_a_photo_whose_id_names_other_bytes_fails_and_is_not_copied() -> None:
    one = photo(1)
    both = {one.image_id, taken_content_id(one)}
    plan = _split([one, photo(2)], taken_ids=both)
    assert [p.photo_key for p in plan.failed] == [1]
    assert [p.photo_key for p in plan.new] == [2]
    assert plan.origins == {}


def test_a_replayed_taken_id_photo_is_found_by_its_source_id() -> None:
    one = photo(1)
    held = {one.content_sha256: (70, taken_content_id(one))}
    plan = _split([one], held=held, combined={(70, 'b', one.image_id)}, taken_ids={one.image_id})
    assert [m.target_key for m in plan.replayed] == [70]
    assert plan.new == ()


def test_a_replayed_taken_id_photo_carries_the_crop_ids_its_first_run_stored() -> None:
    one = photo(1, item(1, cls='car'))
    held = {one.content_sha256: (70, taken_content_id(one))}
    plan = _split([one], held=held, combined={(70, 'b', one.image_id)}, taken_ids={one.image_id})
    [match] = plan.replayed
    assert match.photo.image_id == taken_content_id(one)
    assert [i.keys.crop_id for i in match.photo.items] != [i.keys.crop_id for i in one.items]
    assert [i.keys.crop_id for i in match.photo.items] == [
        i.keys.crop_id for i in _as_first_stored(one).items
    ]


def test_a_photo_this_source_already_wrote_is_replayed_not_merged_again() -> None:
    one = photo(1)
    held = {one.content_sha256: (70, 'x' * 32)}
    plan = _split([one], held=held, combined={(70, 'b', one.image_id)})
    assert [(m.photo.photo_key, m.target_key) for m in plan.replayed] == [(1, 70)]
    assert not plan.duplicate


def test_another_sources_row_does_not_make_a_photo_a_replay() -> None:
    one = photo(1)
    held = {one.content_sha256: (70, 'x' * 32)}
    plan = _split([one], held=held, combined={(70, 'a', 'f' * 32)})
    assert [m.target_key for m in plan.duplicate] == [70]
    assert not plan.replayed


def test_a_replayed_photo_an_earlier_source_created_counts_as_a_duplicate() -> None:
    one, two = photo(1), photo(2)
    held = {one.content_sha256: (70, 'x' * 32), two.content_sha256: (71, 'y' * 32)}
    combined = {
        (70, 'a', 'f' * 32),
        (70, 'b', one.image_id),  # source a created 70; b merged into it
        (71, 'b', two.image_id),  # b created 71
    }
    plan = _split([one, two], held=held, combined=combined, earlier_sources={'a'})
    assert {m.photo.photo_key: m.copied_here for m in plan.replayed} == {1: False, 2: True}


def test_a_photo_another_job_brought_from_this_source_is_held_and_counts_as_a_duplicate() -> None:
    one, two = photo(1, item(1, cls='car'), item(2, cls='bus')), photo(2, item(3, cls='car'))
    held = {one.content_sha256: (70, 'x' * 32), two.content_sha256: (71, 'y' * 32)}
    theirs, ours = (70, 'b', one.image_id), (71, 'b', two.image_id)
    plan = _split([one, two], held=held, combined={theirs, ours}, other_jobs={theirs})
    assert [(m.photo.photo_key, m.target_key) for m in plan.held] == [(1, 70)]
    assert [m.photo.photo_key for m in plan.replayed] == [2]
    assert not plan.duplicate
    actions = {i.keys.crop_id: Action('copy', 'car') for p in (one, two) for i in p.items}
    actions[one.items[1].keys.crop_id] = Action('skip')
    assert dict(counts_of(plan, actions, {})) == {
        'images_failed': 0,
        'images_copied': 1,
        'images_duplicate': 1,
        'items_copied': 1,
        'items_merged': 1,
        'items_skipped': 1,
    }


def test_every_item_is_decided_by_its_class_name_through_the_mapping() -> None:
    items = (
        item(1, cls='car'),
        item(2, cls='bus'),
        item(3, cls='wheel'),
        item(4, cls='ghost'),
        item(5),
        item(6, cls='car', bbox=(0.1, 0.2)),
        item(7, cls='car', bbox=None),
    )
    actions = item_actions(
        [photo(1, *items)], mapping('b', car='truck', bus=None, wheel='@wheel'), 'b'
    )
    assert actions == {
        crop(1): Action('copy', 'truck'),
        crop(2): Action('skip'),
        crop(3): Action('region', 'wheel'),
        crop(4): Action('skip'),  # no row names the class
        crop(5): Action('copy'),  # no class: copied unclassed
        crop(6): Action('skip'),  # a box that is not four numbers
        crop(7): Action('skip'),
    }


def _existing(*boxes):
    return [probe_of(b, cls, label, label) for b, cls, label in boxes]


def test_a_duplicate_photos_items_union_merge_or_conflict_against_the_targets() -> None:
    items = (
        item(1, cls='car', bbox=(0.1, 0.1, 0.5, 0.5), label_source='human', class_source='human'),
        item(2, cls='car', bbox=(0.6, 0.6, 0.9, 0.9)),
        item(3, cls='bus', bbox=(0.0, 0.0, 0.05, 0.05)),
        item(4, cls='car', bbox=(0.0, 0.0, 0.05, 0.05)),
        item(5, cls='ghost'),
    )
    mp = mapping('b', car='car', bus='bus', ghost=None)
    actions = item_actions([photo(1, *items)], mp, 'b')
    existing = _existing(
        (
            (0.1, 0.1, 0.5, 0.5),
            'car',
            'vlm',
        ),  # same class as 1, and the incoming one is more trusted
        ((0.0, 0.0, 0.05, 0.05), 'truck', 'human'),  # a different class from 3
    )
    plan = merge_plan(existing, items, actions, iou_min=0.9)
    assert plan[crop(1)] == MergeDecision(0, 'merge', 0, take_incoming_label=True)
    assert plan[crop(2)].kind == 'union'
    assert plan[crop(3)].kind == 'conflict'
    assert plan[crop(4)].kind == 'union'  # the box the bus already claimed
    assert crop(5) not in plan  # a skipped item is not decided


def test_a_tie_keeps_the_existing_label_which_is_the_first_sources() -> None:
    items = (item(1, cls='car', label_source='human', class_source='human'),)
    actions = item_actions([photo(1, *items)], mapping('b', car='car'), 'b')
    existing = _existing(((0.1, 0.1, 0.5, 0.5), 'car', 'human'))
    [decision] = merge_plan(existing, items, actions, iou_min=0.9).values()
    assert decision.kind == 'merge'
    assert not decision.take_incoming_label


def test_the_report_keys_of_a_page() -> None:
    new = photo(1, item(1, cls='car'), item(2, cls='bus'), item(3, cls='wheel'))
    dup = photo(2, item(4, cls='car'), item(5, cls='car'), item(6, cls='car'), item(7, cls='bus'))
    bad = photo(3, item(8, cls='car'))
    replayed_copy = photo(4, item(9, cls='car'))
    replayed_dup = photo(5, item(10, cls='car'))
    held = {
        dup.content_sha256: (70, 'x' * 32),
        replayed_copy.content_sha256: (71, 'x' * 32),
        replayed_dup.content_sha256: (72, 'x' * 32),
    }
    combined = {
        (71, 'b', replayed_copy.image_id),
        (72, 'a', 'f' * 32),
        (72, 'b', replayed_dup.image_id),
    }
    page = [new, dup, bad, replayed_copy, replayed_dup]
    plan = _split(
        page,
        held=held,
        combined=combined,
        taken_ids={bad.image_id, taken_content_id(bad)},
        earlier_sources={'a'},
    )
    actions = item_actions(page, mapping('b', car='car', bus=None, wheel='@wheel'), 'b')
    merges = {
        crop(4): MergeDecision(0, 'union'),
        crop(5): MergeDecision(1, 'merge', 0),
        crop(6): MergeDecision(2, 'conflict', 1),
        crop(10): MergeDecision(0, 'merge', 0),
    }
    assert dict(counts_of(plan, actions, merges)) == {
        'images_copied': 2,  # new, and the replayed one this source created
        'images_duplicate': 2,
        'images_failed': 1,
        'items_copied': 3,  # new's car, the replayed copy's car, dup's union
        'items_skipped': 2,  # new's bus, dup's bus
        'items_merged': 2,  # dup's merge, replayed dup's merge
        'items_conflicts': 1,
    }
