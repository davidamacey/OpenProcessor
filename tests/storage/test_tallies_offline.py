"""``tally_deltas``: the signed summary rows of a state change (15b section 6.2), pure and offline.

The strongest check is the replay: random sequences of item and box changes, summed through
``tally_deltas``, equal a recount of the final rows written in this file with no code of the module
under test (the SQL rebuild of ``sum_compact`` is the same idea at database scale).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

import pytest

from src.domain import review_tabs, tallies
from src.domain.tallies import (
    BoxChange,
    CaptureChange,
    Changes,
    ItemChange,
    PhotoGone,
    TallyContext,
    class_key,
    tally_deltas,
)


CONTEXT = TallyContext({7: 'upload', 8: 'folder'})


def row(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict.fromkeys(tallies.COUNTED_ITEM_COLUMNS)
    base.update(
        photo_key=7, excluded=False, holdout=False, class_validated=False, region_validated=False,
        region_count=0, region_rejected_count=0, needs_new_class=False, audit_sample=False,
        vlm_class_empty=False,
    )  # fmt: skip
    return {**base, **over}


def as_dict(deltas: list[tallies.Delta]) -> dict[tuple[int, tuple[tuple[str, Any], ...]], tuple]:
    return {(d.kind, d.key): (d.n, d.m) for d in deltas}


def of_kind(deltas: list[tallies.Delta], kind: int) -> list[tallies.Delta]:
    return [d for d in deltas if d.kind == kind]


def test_the_class_key_maps_no_class_to_the_sentinel_and_keeps_a_class_id() -> None:
    assert class_key(None) == tallies.NO_CLASS == -1
    assert class_key(0) == 0
    assert class_key(12) == 12


def test_an_inserted_item_counts_in_every_key_it_belongs_to_and_nothing_leaves() -> None:
    deltas = tally_deltas(Changes(items=[ItemChange(None, row())]), CONTEXT)
    assert all(d.n > 0 for d in of_kind(deltas, tallies.KIND_ITEMS))
    items = of_kind(deltas, tallies.KIND_ITEMS)
    assert [dict(d.key)['source'] for d in items] == ['upload']
    assert dict(items[0].key)['class_id'] == -1
    # the unlabeled item shows on the card of its photo: one item, none labeled, one unlabeled
    (counts,) = of_kind(deltas, tallies.KIND_PHOTO_COUNTS)
    assert (counts.n, counts.m) == (1, (0, 0, 1, 0))


def test_a_deleted_item_takes_back_exactly_what_it_counted() -> None:
    made = tally_deltas(Changes(items=[ItemChange(None, row(class_id=3))]), CONTEXT)
    gone = tally_deltas(Changes(items=[ItemChange(row(class_id=3), None)]), CONTEXT)
    assert {
        k: (-n, None if m is None else tuple(-x for x in m)) for k, (n, m) in as_dict(made).items()
    } == as_dict(gone)


def test_a_label_moves_one_item_from_the_unlabeled_key_to_the_class_key() -> None:
    old, new = row(), row(class_id=3, class_source='human', class_validated=True)
    deltas = tally_deltas(Changes(items=[ItemChange(old, new)]), CONTEXT)
    by_key = as_dict(of_kind(deltas, tallies.KIND_ITEMS))
    plus = [k for k, (n, _) in by_key.items() if n == 1]
    minus = [k for k, (n, _) in by_key.items() if n == -1]
    assert dict(plus[0][1])['class_id'] == 3
    assert dict(plus[0][1])['class_validated'] is True
    assert dict(minus[0][1])['class_id'] == -1
    (counts,) = of_kind(deltas, tallies.KIND_PHOTO_COUNTS)
    assert (counts.n, counts.m) == (0, (1, 1, -1, 0))  # labeled +1, validated +1, unlabeled -1


def test_a_write_that_changes_no_counted_value_emits_nothing() -> None:
    same = row(class_id=3)
    assert tally_deltas(Changes(items=[ItemChange(same, dict(same))]), CONTEXT) == []
    # a column no summary reads does not either
    touched = {**same, 'updated_at': 'later', 'detector_class_name': 'car'}
    assert tally_deltas(Changes(items=[ItemChange(same, touched)]), CONTEXT) == []


def test_excluding_an_item_removes_it_from_the_card_numbers_but_not_from_the_totals() -> None:
    deltas = tally_deltas(
        Changes(items=[ItemChange(row(class_id=3), row(class_id=3, excluded=True))]), CONTEXT
    )
    (counts,) = of_kind(deltas, tallies.KIND_PHOTO_COUNTS)
    assert (counts.n, counts.m) == (-1, (-1, 0, 0, 0))
    totals = as_dict(of_kind(deltas, tallies.KIND_ITEMS))
    assert sorted(n for n, _ in totals.values()) == [-1, 1]  # the same item, now under excluded


def test_freezing_an_item_into_the_holdout_moves_it_to_the_holdout_count() -> None:
    deltas = tally_deltas(Changes(items=[ItemChange(row(), row(holdout=True))]), CONTEXT)
    (counts,) = of_kind(deltas, tallies.KIND_PHOTO_COUNTS)
    assert (counts.n, counts.m) == (-1, (0, 0, -1, 1))


def test_review_tabs_follow_the_item_between_them() -> None:
    machine = row(class_id=3, class_source='yolo_model')
    labeled = row(class_id=3, class_source='human', class_validated=True)
    deltas = tally_deltas(Changes(items=[ItemChange(machine, labeled)]), CONTEXT)
    tabs = {dict(d.key)['tab']: d.n for d in of_kind(deltas, tallies.KIND_REVIEW)}
    assert tabs == {'check_machine': -1}  # confirmed by a person: it leaves the queue
    unlabeled = tally_deltas(Changes(items=[ItemChange(None, row())]), CONTEXT)
    assert {dict(d.key)['tab'] for d in of_kind(unlabeled, tallies.KIND_REVIEW)} == {'to_label'}


def test_a_review_tab_count_is_keyed_by_class_and_holdout() -> None:
    deltas = tally_deltas(
        Changes(items=[ItemChange(None, row(class_id=3, class_source='x', holdout=True))]), CONTEXT
    )
    (key,) = [d.key for d in of_kind(deltas, tallies.KIND_REVIEW)]
    assert dict(key) == {'tab': 'check_machine', 'class_id': 3, 'holdout': True}


def test_the_region_totals_key_on_status_validation_and_verifier_with_empty_for_none() -> None:
    deltas = tally_deltas(Changes(items=[ItemChange(None, row(region_status='detected'))]), CONTEXT)
    (key,) = [d.key for d in of_kind(deltas, tallies.KIND_REGION)]
    assert dict(key) == {
        'class_id': -1, 'region_status': 'detected', 'region_validated': False, 'region_verifier': '',
    }  # fmt: skip


def test_box_rows_count_by_detector_and_state() -> None:
    old = {'detector': None, 'state': 'proposed'}
    new = {'detector': 'yolo', 'state': 'accepted'}
    deltas = tally_deltas(Changes(boxes=[BoxChange(old, new)]), CONTEXT)
    assert as_dict(deltas) == {
        (tallies.KIND_BOX, (('detector', ''), ('state', 'proposed'))): (-1, None),
        (tallies.KIND_BOX, (('detector', 'yolo'), ('state', 'accepted'))): (1, None),
    }


def test_a_new_photo_counts_once_as_not_located_under_its_source() -> None:
    deltas = tally_deltas(Changes(photos_added=[7]), CONTEXT)
    assert as_dict(deltas) == {
        (tallies.KIND_PHOTOS, (('source', 'upload'), ('located', False))): (1, None)
    }


def test_a_position_moves_the_located_count_once_and_an_unchanged_one_nothing() -> None:
    moved = tally_deltas(Changes(captures=[CaptureChange(7, False, True)]), CONTEXT)
    assert as_dict(moved) == {
        (tallies.KIND_PHOTOS, (('source', 'upload'), ('located', False))): (-1, None),
        (tallies.KIND_PHOTOS, (('source', 'upload'), ('located', True))): (1, None),
    }
    assert tally_deltas(Changes(captures=[CaptureChange(7, True, True)]), CONTEXT) == []


def test_an_erased_photo_leaves_the_photo_totals_under_the_position_it_had() -> None:
    deltas = tally_deltas(Changes(photos_gone=[PhotoGone(8, True)]), CONTEXT)
    assert as_dict(deltas) == {
        (tallies.KIND_PHOTOS, (('source', 'folder'), ('located', True))): (-1, None)
    }


def test_a_photo_the_context_does_not_know_fails_closed_naming_it() -> None:
    with pytest.raises(LookupError, match='photo 99'):
        tally_deltas(Changes(photos_added=[99]), CONTEXT)


def test_the_order_of_the_rows_does_not_depend_on_the_order_of_the_changes() -> None:
    a = ItemChange(None, row(class_id=1, class_source='x'))
    b = ItemChange(row(class_id=2), None)
    assert tally_deltas(Changes(items=[a, b]), CONTEXT) == tally_deltas(
        Changes(items=[b, a]), CONTEXT
    )


# --- replay: the deltas equal a recount ------------------------------------------------------------


def _recount(rows: list[dict[str, Any]]) -> Counter[tuple[int, tuple[tuple[str, Any], ...]]]:
    """The expected summary of final item rows, written without ``tally_deltas``."""
    out: Counter[tuple[int, tuple[tuple[str, Any], ...]]] = Counter()
    for r in rows:
        source = CONTEXT.photo_sources[r['photo_key']]
        cls = -1 if r['class_id'] is None else r['class_id']
        out[
            (1, (('source', source), ('class_id', cls), ('class_source', r['class_source'] or ''),
                 ('label_source', r['label_source'] or ''), ('class_validated', r['class_validated']),
                 ('excluded', r['excluded']), ('holdout', r['holdout'])))
        ] += 1  # fmt: skip
        for tab in review_tabs.TALLIED_TABS:
            if review_tabs.matches(tab, r):
                out[(2, (('tab', tab), ('class_id', cls), ('holdout', r['holdout'])))] += 1
        out[
            (3, (('class_id', cls), ('region_status', r['region_status'] or ''),
                 ('region_validated', r['region_validated']),
                 ('region_verifier', r['region_verifier'] or '')))
        ] += 1  # fmt: skip
    return out


def _random_row(rng: random.Random) -> dict[str, Any]:
    return row(
        photo_key=rng.choice([7, 8]),
        class_id=rng.choice([None, 1, 2]),
        class_source=rng.choice(
            [None, 'human', 'yolo_model', 'vlm', 'vlm_unmatched', 'external_label']
        ),
        label_source=rng.choice([None, 'human']),
        class_validated=rng.random() < 0.3,
        excluded=rng.random() < 0.15,
        holdout=rng.random() < 0.15,
        review_dismissed_at=rng.choice([None, 'then']),
        needs_new_class=rng.random() < 0.1,
        audit_sample=rng.random() < 0.1,
        vlm_confidence=rng.choice([None, 'low', 'medium', 'high']),
        vlm_class_empty=rng.random() < 0.1,
        region_status=rng.choice([None, 'detected', 'verify_rejected', 'no_region_visible']),
        region_validated=rng.random() < 0.3,
        region_count=rng.randint(0, 2),
        region_rejected_count=rng.randint(0, 2),
    )


@pytest.mark.parametrize('seed', range(25))
def test_the_sum_of_the_deltas_of_any_change_sequence_equals_a_recount_of_the_final_rows(
    seed: int,
) -> None:
    rng = random.Random(seed)
    live: dict[int, dict[str, Any]] = {}
    summed: Counter[tuple[int, tuple[tuple[str, Any], ...]]] = Counter()
    for _ in range(60):
        key = rng.randint(1, 8)
        old = live.get(key)
        new = None if (old is not None and rng.random() < 0.2) else _random_row(rng)
        for d in tally_deltas(Changes(items=[ItemChange(old, new)]), CONTEXT):
            if d.kind in (1, 2, 3):
                summed[(d.kind, d.key)] += d.n
        if new is None:
            live.pop(key)
        else:
            live[key] = new
    summed = Counter({k: v for k, v in summed.items() if v})
    assert summed == _recount(list(live.values()))
