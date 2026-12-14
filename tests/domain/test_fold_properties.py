"""Property tests of the fold, each named after the review finding it guards (15a appendix A).

``hypothesis`` is not installed in the project venv, so the generators are seeded and the seeds
are fixed: a failure names its seed and reproduces. Every test here runs the pure fold only."""

from __future__ import annotations

import contextlib
import dataclasses
import random
from datetime import timedelta
from typing import Any

import pytest

from src.domain import (
    claim_builders as cb,
    claim_builders_combine as cbc,
    claim_builders_import as cbi,
    claim_builders_region as cbr,
)
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_match import DetectionRef, match_items
from src.domain.claims import commit, without_replays
from src.domain.fold import fold_item, moved_placement
from src.domain.fold_class import present_opinions
from src.domain.region_boxes import RegionBox
from src.domain.region_edit_rules import BoxEdit, boxes_with_status
from src.domain.results import ItemRow, RegistryClass, RegistrySnapshot
from tests.domain.fold_support import (
    BOX,
    CROP,
    FRAME,
    PHOTO,
    REGISTRY,
    SETTINGS,
    VIEW,
    Log,
    RefusedError,
    detection,
    folded,
    inputs,
    machine_box,
    opinion,
    t,
)
from tests.domain.fold_world import FoldWorld
from tests.domain.world_acts import HUMAN_ACTS, random_act


SEEDS = range(400)
# Run counts of the seeded histories that meet each test's precondition (asserted at collection).
EXPECTED_PINNED = 351
EXPECTED_UNDO = 345
EXPECTED_REBUILD = 98
HUMAN_ONLY = tuple(a for a in HUMAN_ACTS if a != 'region_write')
CLASS_NAMES = ('car', 'truck', 'bus', 'van')


def human_world(seed: int, length: int = 6) -> FoldWorld:
    rng = random.Random(seed)
    world = FoldWorld('van' if seed % 2 else None)
    for _ in range(length):
        act = random_act(rng, machine_share=0.0)
        if act[0] not in HUMAN_ONLY:
            continue
        # a refused act (422 today) is simply not part of the history
        with contextlib.suppress(RefusedError):
            world.apply(act)
    return world


def machine_writes(world: FoldWorld, seed: int, count: int = 6) -> None:
    rng = random.Random(seed * 7919)
    for _ in range(count):
        act = random_act(rng, machine_share=1.0)
        if act[0] == 'region_write':
            box = RegionBox(box_id=f'b9{rng.randrange(9)}', bbox_norm=BOX, state='proposed')
            world.region_write_with([box], bump_seq=False)
            continue
        if act[0] == 'import_label':
            continue
        world.apply(act)


def comparable(fold):
    """The folded item without what only grows or moves with every write."""
    state = dataclasses.replace(
        fold.state, geometry_revision=0, region_revision=0, updated_at=t(0), rank=1
    )
    return state, fold.boxes


# ---- B1 -----------------------------------------------------------------------------------
PINNED_SEEDS = [seed for seed in SEEDS if human_world(seed).fold().state.geometry_pinned]
assert len(PINNED_SEEDS) == EXPECTED_PINNED, 'the seeded histories no longer pin the box as often'


@pytest.mark.parametrize('seed', PINNED_SEEDS)
def test_pin_survives_machine_writes_b1(seed: int) -> None:
    world = human_world(seed)
    before = world.fold().state
    assert before.geometry_pinned
    machine_writes(world, seed)
    after = world.fold().state
    assert after.bbox == before.bbox  # the box the person saw, whatever re-detected
    if before.class_claim_id is not None or before.holdout:
        assert (after.class_id, after.class_source, after.class_validated, after.class_name) == (
            before.class_id,
            before.class_source,
            before.class_validated,
            before.class_name,
        )


MOVED = (0.12, 0.10, 0.52, 0.50)


def _box_after_redetect(log: Log) -> tuple[bool, tuple[float, ...]]:
    state = folded(inputs(log.claims, detections=[detection(bbox=MOVED, at=500)])).state
    return state.geometry_pinned, state.bbox


@pytest.mark.parametrize(
    'drafts',
    [
        cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o'),
        cb.holdout_freeze(VIEW, freeze_id='f', machine_class=None, op_id='o'),
        cb.exclude(VIEW, reason='not_an_object', op_id='o'),
        cbr.put_regions(
            VIEW, [], [BoxEdit(bbox=(0.2, 0.2, 0.3, 0.3))], box_seq=0, region_seq=0, op_id='o'
        ).drafts,
        cbr.set_geometry(VIEW, (0.1, 0.1, 0.5, 0.5), region_seq=0, op_id='o'),
        cbi.import_label(VIEW, import_id='i', class_name='car', class_id_hint=1, op_id='o'),
    ],
)
def test_what_locks_the_item_pins_its_box_q11(drafts) -> None:
    log = Log()
    log.add(drafts)
    pinned, box = _box_after_redetect(log)
    assert pinned
    assert box == BOX  # a person's box was drawn against the crop they saw


@pytest.mark.parametrize(
    'drafts',
    [
        cb.clear_class(VIEW, hidden=[], op_id='o'),
        cb.review_dismiss(VIEW),
        cb.vlm_dismiss(VIEW, class_name='car', class_id_hint=1),
        cb.probe_dismiss(VIEW, class_name='car', probe_analyser_id=1),
        cb.flag_new_class(VIEW, note=None),
        cb.move_to_cluster(VIEW, partition_id='p', cluster_uid='u', op_id='o'),
        cb.exclude(VIEW, reason='blurry', op_id='o'),
    ],
)
def test_clears_dismissals_flags_moves_and_other_exclusions_do_not_pin_q11(drafts) -> None:
    log = Log()
    log.add(drafts)
    pinned, box = _box_after_redetect(log)
    assert not pinned
    assert box == MOVED  # the box follows the detector, as today


def test_a_redetect_overlapping_a_claimed_item_does_not_move_it_b1() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='o1'))
    shifted = (0.12, 0.10, 0.52, 0.50)
    before = folded(inputs(log.claims)).state
    after = folded(inputs(log.claims, detections=[detection(bbox=shifted, at=50)])).state
    assert before.bbox == after.bbox == BOX
    assert match_items(FRAME, [DetectionRef('new', shifted)], log.claims).matched == {CROP: 'new'}


# ---- B2 -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    'order', [(0, 1, 2), (2, 1, 0), (1, 2, 0), (1, 0, 2), (0, 2, 1), (2, 0, 1)]
)
def test_human_outranks_import_and_combine_b2(order: tuple[int, ...]) -> None:
    makers = [
        lambda: cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='h'),
        lambda: cbi.import_label(
            VIEW, import_id='i1', class_name='car', class_id_hint=1, op_id='i'
        ),
        lambda: cbc.carry_class_onto(
            commit(
                cbi.import_label(
                    VIEW, import_id='i0', class_name='bus', class_id_hint=3, op_id='s'
                )[0],
                claim_id=1,
                at=t(1),
            ),
            VIEW,
            job_id='j1',
            source_slug='src',
            op_id='c',
            rename=lambda name: (name, 3),
        ),
    ]
    log = Log()
    for index in order:
        log.add(makers[index]())
    fold = folded(inputs(log.claims))
    assert (fold.state.class_name, fold.state.class_source) == ('truck', 'human')
    assert {c.kind for c in fold.conflicts} == {'locked_conflict', 'combine_conflict'}
    assert len(fold.conflicts) == 2


def test_the_newest_wins_inside_a_rank_b2() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='a'))
    log.add(cb.label(VIEW, class_name='bus', class_id_hint=3, op_id='b'))
    assert folded(inputs(log.claims)).state.class_name == 'bus'


# ---- B3 -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    'status', ['detected', 'false_positive', 'verify_rejected', 'no_region_visible']
)
@pytest.mark.parametrize('seed', range(30))
def test_whole_set_status_expands_b3(status: str, seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randrange(1, 4)
    states = [rng.choice(['proposed', 'proposed', 'accepted', 'rejected']) for _ in range(n)]
    boxes = [
        machine_box(
            f'b{i + 1}',
            (0.1 * i, 0.1 * i, 0.1 * i + 0.08, 0.1 * i + 0.08),
            state=s,
            seq=1,
            rejection_reason='region_visible_elsewhere' if s == 'rejected' else None,
        )
        for i, s in enumerate(states)
    ]
    base = folded(inputs(boxes=boxes))
    shown_boxes = [
        RegionBox(b.box_id, b.bbox, b.state, rejection_reason=b.rejection_reason)
        for b in base.boxes
    ]
    try:
        expected = boxes_with_status(status, shown_boxes)
    except Exception:
        return
    log = Log()
    write = cbr.set_region_status(
        VIEW, shown_boxes, status, box_seq=len(boxes), region_seq=1, op_id='o'
    )
    log.add(write.drafts)
    machine_boxes = tuple(boxes)
    after = folded(inputs(log.claims, boxes=machine_boxes))
    assert [(b.box_id, b.state) for b in after.boxes] == [(b.box_id, b.state) for b in expected]
    assert after.state.region_validated is True
    # a machine box of a later run stays a result and is not shown in a closed set
    later = [*machine_boxes, machine_box('b50', (0.7, 0.7, 0.8, 0.8), seq=2)]
    closed = folded(inputs(log.claims, boxes=later))
    assert [b.box_id for b in closed.boxes] == [b.box_id for b in after.boxes]
    if status == 'no_region_visible':
        assert after.state.region_status == 'no_region_visible'
        assert after.boxes == ()


def test_partial_review_is_not_validated_b3() -> None:
    boxes = [machine_box('b1', (0.1, 0.1, 0.2, 0.2)), machine_box('b2', (0.5, 0.5, 0.6, 0.6))]
    base = folded(inputs(boxes=boxes))
    shown = [RegionBox(b.box_id, b.bbox, b.state) for b in base.boxes]
    log = Log()
    log.add(
        cbr.patch_box(
            VIEW, shown, 'b1', state='accepted', box_seq=2, region_seq=1, op_id='o'
        ).drafts
    )
    state = folded(inputs(log.claims, boxes=boxes)).state
    assert state.region_validated is False
    # a later machine run is still shown while the set is open
    newer = [*boxes, machine_box('b3', (0.7, 0.1, 0.8, 0.2), seq=2)]
    assert 'b3' in [b.box_id for b in folded(inputs(log.claims, boxes=newer)).boxes]


def test_box_deleted_never_creates_a_box_b3() -> None:
    log = Log()
    shown = [RegionBox('b1', (0.1, 0.1, 0.2, 0.2), 'proposed')]
    log.add(cbr.put_regions(VIEW, shown, [], box_seq=1, region_seq=1, op_id='o').drafts)
    state = folded(inputs(log.claims)).state  # no machine boxes at all
    assert state.region_count == 0
    assert folded(inputs(log.claims)).boxes == ()


# ---- B4 -----------------------------------------------------------------------------------
def _undo_choice(seed: int) -> tuple[FoldWorld, list[Any], random.Random] | None:
    """The history and the claims withdrawn for ``seed``; ``None`` when it has too few claims to pick
    from or keeps a freeze (which holds a withdrawn class claim on purpose, M1 tests it apart)."""
    rng = random.Random(seed)
    world = human_world(seed, length=7)
    claims = [c for c in world.log.claims if c.kind is not ClaimKind.WITHDRAW]
    if len(claims) < 2:
        return None
    chosen = rng.sample(claims, rng.randrange(1, len(claims) + 1))
    if any(
        c.kind is ClaimKind.HOLDOUT_FROZEN
        for c in world.log.claims
        if c.claim_id not in {x.claim_id for x in chosen}
    ):
        return None
    return world, chosen, rng


UNDO_SEEDS = [seed for seed in SEEDS if _undo_choice(seed) is not None]
assert len(UNDO_SEEDS) == EXPECTED_UNDO, 'the seeded undo histories changed'


@pytest.mark.parametrize('seed', UNDO_SEEDS)
def test_undo_of_any_subset_in_any_chunking_equals_the_fold_without_those_claims_b4(
    seed: int,
) -> None:
    choice = _undo_choice(seed)
    assert choice is not None
    world, chosen, rng = choice
    # the withdraws land in random chunks; the item is folded after every chunk
    log = Log(list(world.log.claims), clock=world.log.clock)
    pending = list(chosen)
    rng.shuffle(pending)
    results = []
    while pending:
        size = rng.randrange(1, 4)
        chunk, pending = pending[:size], pending[size:]
        log.add([cb.withdraw(claim.claim_id, VIEW, op_id='undo') for claim in chunk])
        results.append(
            fold_item(
                dataclasses.replace(world.inputs(), claims=tuple(log.claims)), REGISTRY, SETTINGS
            )
        )
    without = [c for c in world.log.claims if c.claim_id not in {x.claim_id for x in chosen}]
    want = fold_item(dataclasses.replace(world.inputs(), claims=tuple(without)), REGISTRY, SETTINGS)
    last = results[-1]
    assert (want is None) == (last is None)
    if want is not None and last is not None:
        assert comparable(last) == comparable(want)


# ---- M2 -----------------------------------------------------------------------------------
@pytest.mark.parametrize('seed', SEEDS)
def test_excluded_is_never_validated_m2(seed: int) -> None:
    world = human_world(seed, length=8)
    state = world.fold().state
    assert not (state.excluded and state.class_validated)


def test_restore_is_the_one_way_back_m2() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='l'))
    log.add(cb.exclude(VIEW, reason='blurry', op_id='e'))
    excluded = folded(inputs(log.claims)).state
    assert excluded.excluded
    assert excluded.class_validated is False
    log.add(cb.restore(VIEW, op_id='r'))
    restored = folded(inputs(log.claims)).state
    assert restored.excluded is False
    assert restored.class_validated is True  # computed from the class claim, no stored prior


# ---- M4 -----------------------------------------------------------------------------------
@pytest.mark.parametrize('seed', range(60))
def test_duplicate_chunk_replay_adds_nothing_m4(seed: int) -> None:
    rng = random.Random(seed)
    log = Log()
    drafts = cb.label(VIEW, class_name=rng.choice(CLASS_NAMES), class_id_hint=None, op_id='op')
    drafts += cb.exclude(VIEW, reason='blurry', op_id='op')
    log.add(without_replays(log.claims, drafts))
    first = folded(inputs(log.claims))
    assert without_replays(log.claims, drafts) == []  # the replay of the whole chunk
    log.add(without_replays(log.claims, drafts))
    assert len(log.claims) == 2
    assert comparable(folded(inputs(log.claims))) == comparable(first)
    # a later step-back undo still clears the item whole
    history = [cb.LiveOperation('op', 'label', tuple(c.claim_id for c in log.claims))]
    log.add(cb.unlabel(VIEW, history, hidden=[], op_id='undo'))
    assert folded(inputs(log.claims)).state.excluded is False


# ---- M1 -----------------------------------------------------------------------------------
def _freeze(log: Log, world_inputs, op: str = 'f'):
    from src.domain.fold_class import freeze_machine_class

    machine = freeze_machine_class(world_inputs, REGISTRY, SETTINGS)
    return log.add(cb.holdout_freeze(VIEW, freeze_id='f1', machine_class=machine, op_id=op))


def test_holdout_freezes_the_class_m1() -> None:
    opinions = [opinion('classifier', 'car', outcome='model')]
    log = Log()
    _freeze(log, inputs(log.claims, opinions=opinions))
    later = [*opinions, opinion('vlm', 'bus', at=500)]
    state = folded(inputs(log.claims, opinions=later)).state
    assert (state.class_name, state.holdout) == ('car', True)  # a later opinion cannot relabel it


def test_a_freeze_with_no_class_gets_none_from_later_opinions_m1() -> None:
    log = Log()
    _freeze(log, inputs(log.claims))
    state = folded(inputs(log.claims, opinions=[opinion('vlm', 'bus', at=500)])).state
    assert state.class_id is None


def test_a_withdraw_written_after_the_freeze_of_an_older_class_claim_changes_nothing_m1() -> None:
    log = Log()
    (label,) = log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='l'))
    _freeze(log, inputs(log.claims))
    log.add([cb.withdraw(label.claim_id, VIEW, op_id='u')])
    assert folded(inputs(log.claims)).state.class_name == 'truck'  # kept_holdout


def test_a_persons_newer_claim_still_decides_a_frozen_item_m1() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='l'))
    _freeze(log, inputs(log.claims))
    log.add(cb.label(VIEW, class_name='bus', class_id_hint=3, op_id='l2'))
    assert folded(inputs(log.claims)).state.class_name == 'bus'


def test_withdrawing_the_freeze_lets_the_undo_through_m1() -> None:
    log = Log()
    (label,) = log.add(cb.label(VIEW, class_name='truck', class_id_hint=2, op_id='l'))
    (freeze,) = _freeze(log, inputs(log.claims))
    log.add([cb.withdraw(label.claim_id, VIEW, op_id='u')])
    log.add(cb.forget_holdout_freeze(VIEW, [freeze.claim_id], op_id='x'))
    state = folded(
        inputs(log.claims, opinions=[opinion('classifier', 'car', outcome='model')])
    ).state
    assert (state.class_name, state.holdout) == ('car', False)


# ---- M17 ----------------------------------------------------------------------------------
def test_a_clear_hides_the_analysers_it_saw_not_the_time_before_it_m17_q10() -> None:
    old = opinion('classifier', 'car', at=1, outcome='model', analyser_id=10)
    log = Log(clock=10)
    log.add(cb.clear_class(VIEW, hidden=present_opinions(inputs(opinions=[old])), op_id='c'))
    assert folded(inputs(log.claims, opinions=[old])).state.class_name is None
    other = opinion('vlm', 'bus', at=100, analyser_id=20)
    assert folded(inputs(log.claims, opinions=[old, other])).state.class_name == 'bus'
    newer_model = opinion('classifier', 'truck', at=100, outcome='model', analyser_id=11)
    assert folded(inputs(log.claims, opinions=[newer_model])).state.class_name == 'truck'


def test_an_empty_vlm_answer_keeps_the_class_m17() -> None:
    world = FoldWorld(None)
    world.apply(('vlm', 'matched', 'truck'))
    world.apply(('vlm', 'empty', 'car'))
    assert world.fold().state.class_name == 'truck'


def test_an_unresolved_class_keeps_the_lock_m17() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='gone', class_id_hint=9, op_id='l'))
    state = folded(
        inputs(log.claims, opinions=[opinion('classifier', 'car', outcome='model')])
    ).state
    assert state.class_unresolved is True
    assert state.class_id is None
    assert state.class_validated is False
    assert state.label_locked is True  # fail closed: no machine class takes its place
    assert state.class_source == 'human'


# ---- M20 / M21 ----------------------------------------------------------------------------
def test_class_resolution_follows_merge_and_rename_m20() -> None:
    log = Log()
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='l'))
    merged = RegistrySnapshot(
        (RegistryClass(1, 'car', active=False, merged_into=2), RegistryClass(2, 'auto'))
    )
    assert folded(inputs(log.claims), merged).state.class_id == 2
    renamed = RegistrySnapshot((RegistryClass(1, 'lorry'), RegistryClass(5, 'car')))
    assert folded(inputs(log.claims), renamed).state.class_id == 5


def test_old_move_not_placed_m21() -> None:
    log = Log()
    log.add(cb.move_to_cluster(VIEW, partition_id='p1', cluster_uid='u1', op_id='m'))
    state = folded(inputs(log.claims)).state
    assert moved_placement(state, 'p1') == ('p1', 'u1')
    assert moved_placement(state, 'p2') is None  # a new partition serves: membership decides


# ---- order independence and rebuild --------------------------------------------------------
@pytest.mark.parametrize('seed', range(120))
def test_machine_results_order_independence(seed: int) -> None:
    rng = random.Random(seed)
    world = human_world(seed, length=5)
    machine_writes(world, seed, count=5)
    base = world.inputs()
    expect = fold_item(base, REGISTRY, SETTINGS)
    for _ in range(4):
        shuffled = dataclasses.replace(
            base,
            detections=tuple(rng.sample(base.detections, len(base.detections))),
            opinions=tuple(rng.sample(base.opinions, len(base.opinions))),
            boxes=tuple(rng.sample(base.boxes, len(base.boxes))),
            claims=tuple(rng.sample(base.claims, len(base.claims))),
        )
        assert fold_item(shuffled, REGISTRY, SETTINGS) == expect


def _rebuild_world(seed: int) -> FoldWorld:
    world = human_world(seed, length=5)
    machine_writes(world, seed, count=5)
    return world


# A frozen class is recorded in the claim, compared in the M1 tests.
REBUILD_SEEDS = [seed for seed in range(120) if not _rebuild_world(seed).fold().state.holdout]
assert len(REBUILD_SEEDS) == EXPECTED_REBUILD, 'the seeded rebuild histories changed'


@pytest.mark.parametrize('seed', REBUILD_SEEDS)
def test_fold_of_a_rebuilt_result_set_equals_the_incremental_one(seed: int) -> None:
    world = _rebuild_world(seed)
    incremental = world.fold()
    # empty every rebuildable result and run the analysers again, in another order and later
    rebuilt = dataclasses.replace(
        world.inputs(),
        detections=tuple(
            dataclasses.replace(d, created_at=d.created_at + timedelta(seconds=1000))
            for d in reversed(world.inputs().detections)
        ),
        opinions=tuple(
            dataclasses.replace(o, created_at=o.created_at + timedelta(seconds=1000))
            for o in reversed(world.inputs().opinions)
        ),
    )
    again = fold_item(rebuilt, REGISTRY, SETTINGS)
    assert again is not None
    assert comparable(again) == comparable(incremental)


def test_rerun_of_the_same_analysers_after_a_clear_leaves_it_cleared_q10() -> None:
    old = opinion('classifier', 'car', at=1, outcome='model', analyser_id=10)
    log = Log(clock=10)
    log.add(cb.clear_class(VIEW, hidden=present_opinions(inputs(opinions=[old])), op_id='c'))
    before = folded(inputs(log.claims, opinions=[old])).state
    rerun = dataclasses.replace(old, created_at=t(500))  # emptied and run again, same analyser
    after = folded(inputs(log.claims, opinions=[rerun])).state
    assert after.class_name == before.class_name is None


def test_fold_is_none_without_a_detection_or_an_asserting_claim() -> None:
    log = Log()
    log.add(cb.review_dismiss(VIEW))
    row = ItemRow(crop_id=CROP, photo_key=PHOTO, created_at=t(0))
    assert fold_item(inputs(log.claims, detections=[], item=row), REGISTRY, SETTINGS) is None
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='l'))
    created = fold_item(inputs(log.claims, detections=[], item=row), REGISTRY, SETTINGS)
    assert created is not None
    assert created.state.bbox == BOX  # an item made from its claims


@pytest.mark.parametrize('status', ['verify_rejected', 'false_positive', 'no_region_visible'])
def test_a_verdict_over_no_box_keeps_the_status_the_person_gave_q7(status: str) -> None:
    log = Log()
    log.add(cbr.set_region_status(VIEW, [], status, box_seq=0, region_seq=0, op_id='o').drafts)
    state = folded(inputs(log.claims)).state
    assert state.region_status == status
    assert state.region_validated is True


def test_a_plain_label_clears_needs_new_class_q1() -> None:
    log = Log()
    log.add(cb.flag_new_class(VIEW, note='a boat'))
    assert folded(inputs(log.claims)).state.needs_new_class is True
    log.add(cb.label(VIEW, class_name='car', class_id_hint=1, op_id='l'))
    assert folded(inputs(log.claims)).state.needs_new_class is False
