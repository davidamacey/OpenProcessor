"""The cluster kinds 7 to 10 of ``tally_deltas`` (15b section 6.2, lane S6a): an item row that changes counts
out of and into the clusters the context says it is a member of, and an item placed after its state row
was written counts into its new cluster. Pure and offline.

The definitions are the partition fill's (``sum_cluster_sql.fill_statements``): live is not excluded and not
held out, kind 7 counts every member in ``n_all``, kinds 8 to 10 count live members only.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from src.domain import review_tabs, tallies
from src.domain.tallies import (
    Changes,
    DupGroup,
    ItemChange,
    Membership,
    Placed,
    TallyContext,
    tally_deltas,
)


PART = uuid.UUID(int=1)
CLUSTER = uuid.UUID(int=2)
OTHER = uuid.UUID(int=3)
RUN = uuid.UUID(int=4)
GROUP = uuid.UUID(int=5)
T1 = datetime(2026, 1, 1, tzinfo=UTC)
T2 = datetime(2026, 1, 2, tzinfo=UTC)
ITEM = 11


def row(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict.fromkeys(tallies.COUNTED_ITEM_COLUMNS)
    base.update(
        photo_key=7, excluded=False, holdout=False, class_validated=False, region_validated=False,
        region_count=0, region_rejected_count=0, needs_new_class=False, audit_sample=False,
        vlm_class_empty=False, detector_class_name='car', updated_at=T1,
    )  # fmt: skip
    return {**base, **over}


def context(*, score: float | None = 0.9, dup: bool = False) -> TallyContext:
    return TallyContext(
        {7: 'upload'},
        {ITEM: [Membership(PART, CLUSTER, score)]},
        {ITEM: DupGroup(RUN, GROUP)} if dup else {},
    )


def cluster(
    kind: int, deltas: list[tallies.Delta]
) -> dict[tuple[tuple[str, Any], ...], tallies.Delta]:
    return {d.key: d for d in deltas if d.kind == kind}


def base_key(detector: str = 'car') -> tuple[tuple[str, Any], ...]:
    return (('partition_id', PART), ('cluster_uid', CLUSTER), ('detector_class_name', detector))


def test_a_label_moves_the_item_between_the_classes_of_its_cluster() -> None:
    old, new = row(class_id=None), row(class_id=3, class_validated=True, updated_at=T2)

    deltas = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context())

    seven = cluster(tallies.KIND_CLUSTER, deltas)[base_key()]
    # n_live and n_all do not move; one more labelled, one more validated; the newest change is T2
    assert (seven.n, seven.m) == (0, (0, 1, 1, 0))
    assert seven.max_updated == T2
    classes = cluster(tallies.KIND_CLUSTER_CLASS, deltas)
    assert {k: d.n for k, d in classes.items()} == {
        (*base_key(), ('class_id', -1)): -1,
        (*base_key(), ('class_id', 3)): 1,
    }


def test_an_exclusion_takes_the_item_out_of_every_live_count_but_not_out_of_n_all() -> None:
    old = row(class_id=3, detector_confidence=0.5)
    new = row(class_id=3, detector_confidence=0.5, excluded=True, updated_at=T2)

    deltas = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context(dup=True))

    seven = cluster(tallies.KIND_CLUSTER, deltas)[base_key()]
    assert (seven.n, seven.m) == (-1, (0, -1, 0, -1))
    assert seven.conf_sum == pytest.approx(-0.5)
    assert (
        seven.max_updated is None
    )  # an excluded row is not live: it cannot move the newest change
    assert {k: d.n for k, d in cluster(tallies.KIND_CLUSTER_CLASS, deltas).items()} == {
        (*base_key(), ('class_id', 3)): -1
    }
    assert {d.key[-1][1]: d.n for d in tallies_of(deltas, tallies.KIND_CLUSTER_DUP)} == {GROUP: -1}
    assert all(d.n == -1 for d in deltas if d.kind == tallies.KIND_CLUSTER_REVIEW)


def tallies_of(deltas: list[tallies.Delta], kind: int) -> list[tallies.Delta]:
    return [d for d in deltas if d.kind == kind]


def test_a_placement_counts_the_item_in_its_new_cluster_and_in_the_tabs_it_matches() -> None:
    placed = Placed(ITEM, row(class_id=None), [Membership(PART, CLUSTER, 0.4)])

    deltas = tally_deltas(Changes(placed=[placed]), TallyContext({}))

    seven = cluster(tallies.KIND_CLUSTER, deltas)[base_key()]
    assert (seven.n, seven.m) == (1, (1, 0, 0, 0))
    assert seven.max_updated == T1
    tabs = {d.key[-1][1]: d.n for d in tallies_of(deltas, tallies.KIND_CLUSTER_REVIEW)}
    assert tabs == {
        tab: 1
        for tab in review_tabs.COUNTED_TABS
        if review_tabs.cluster_matches(tab, row(class_id=None), 0.4)
    }
    assert (
        'outliers' in tabs
    )  # the tab that reads the membership score: 0.4 is at or below the outlier bound


def test_an_item_without_a_membership_or_without_an_item_key_emits_no_cluster_row() -> None:
    changes = Changes(items=[ItemChange(row(), row(class_id=3), ITEM)])
    assert not [d for d in tally_deltas(changes, TallyContext({7: 'upload'})) if d.kind >= 7]
    keyless = Changes(items=[ItemChange(row(), row(class_id=3))])
    assert not [d for d in tally_deltas(keyless, context()) if d.kind >= 7]


def test_the_score_of_the_membership_decides_the_outlier_tab() -> None:
    old, new = row(), row(class_id=3)

    near = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context(score=0.95))
    far = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context(score=0.2))
    unscored = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context(score=None))

    def tab_deltas(deltas: list[tallies.Delta]) -> set[str]:
        return {d.key[-1][1] for d in deltas if d.kind == tallies.KIND_CLUSTER_REVIEW}

    # the item stays outside the outlier tab at 0.95 and inside it at 0.2 (the tab is "open", and the
    # new row is as open as the old one, so only the tabs the label changes move; the outlier tab stays
    # silent because old and new are both in it)
    assert 'outliers' not in tab_deltas(near)
    assert 'outliers' not in tab_deltas(far)
    assert 'outliers' not in tab_deltas(unscored)
    placed_far = tally_deltas(
        Changes(placed=[Placed(ITEM, new, [Membership(PART, CLUSTER, 0.2)])]), TallyContext({})
    )
    placed_near = tally_deltas(
        Changes(placed=[Placed(ITEM, new, [Membership(PART, CLUSTER, 0.95)])]), TallyContext({})
    )
    placed_none = tally_deltas(
        Changes(placed=[Placed(ITEM, new, [Membership(PART, CLUSTER, None)])]), TallyContext({})
    )
    assert 'outliers' in tab_deltas(placed_far)
    assert 'outliers' not in tab_deltas(placed_near)
    assert 'outliers' not in tab_deltas(placed_none)  # an unscored member is never an outlier


def test_a_change_that_leaves_every_cluster_count_alone_emits_only_the_newest_change() -> None:
    old = row(class_id=3, updated_at=T1)
    new = row(class_id=3, region_status='detected', updated_at=T2)

    deltas = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context())

    assert [d.kind for d in deltas if d.kind >= 7] == [tallies.KIND_CLUSTER]
    (seven,) = [d for d in deltas if d.kind == tallies.KIND_CLUSTER]
    assert (seven.n, seven.m) == (0, (0, 0, 0, 0))
    assert seven.max_updated == T2


def test_a_deleted_item_leaves_its_clusters_and_a_new_one_enters() -> None:
    gone = tally_deltas(Changes(items=[ItemChange(row(class_id=3), None, ITEM)]), context())
    made = tally_deltas(Changes(items=[ItemChange(None, row(class_id=3), ITEM)]), context())

    leave = cluster(tallies.KIND_CLUSTER, gone)[base_key()]
    enter = cluster(tallies.KIND_CLUSTER, made)[base_key()]
    assert (leave.n, leave.m) == (-1, (-1, -1, 0, 0))
    assert (enter.n, enter.m) == (1, (1, 1, 0, 0))


def test_the_detector_class_is_part_of_every_cluster_key() -> None:
    old, new = row(detector_class_name='car'), row(detector_class_name='truck', updated_at=T2)

    deltas = tally_deltas(Changes(items=[ItemChange(old, new, ITEM)]), context())

    sevens = cluster(tallies.KIND_CLUSTER, deltas)
    assert {k[-1][1]: d.n for k, d in sevens.items()} == {'car': -1, 'truck': 1}
