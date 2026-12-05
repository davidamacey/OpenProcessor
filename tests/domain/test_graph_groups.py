"""The social groups of the memories knowledge graph (``src/domain/graph_groups.py``, plan section 7.6).

Pure rules around the Leiden call: the graph the call gets, the final clusters it returns, the gathering and keep
rules, the carry-over of a group's identity by member overlap, and the relation rows of a kept group. The
community detection itself (seeded, deterministic) is tested in ``tests/library/test_graph_groups_stage.py``.
"""

from __future__ import annotations

import datetime as dt

from src.domain import graph_groups as groups
from src.domain.graph_model import SYMMETRIC


RULES = groups.GroupRules(min_person_days=3, min_days=3, min_span_days=60, max_size=8)
DAY0 = dt.datetime.fromisoformat('2026-01-01T10:00')


def _at(event: int, person: int, day: int) -> groups.Presence:
    start = DAY0 + dt.timedelta(days=day)
    return groups.Presence(person, event, start, start + dt.timedelta(hours=3))


def _presence(
    gatherings: dict[int, tuple[int, tuple[int, ...]]],
) -> dict[int, list[groups.Presence]]:
    """``{event: (day, persons)}`` as the ``present_at`` rows of each person."""
    out: dict[int, list[groups.Presence]] = {}
    for event, (day, persons) in gatherings.items():
        for person in persons:
            out.setdefault(person, []).append(_at(event, person, day))
    return out


def test_the_graph_has_one_edge_per_pair_between_persons_present_often_enough() -> None:
    pairs = [(1, 2, 2.0), (2, 1, 2.0), (2, 3, 1.5), (3, 2, 1.5), (3, 4, 0.5), (4, 3, 0.5)]
    days = {1: 5, 2: 5, 3: 4, 4: 2}
    edges = groups.graph_edges(pairs, days, excluded=frozenset(), min_person_days=3)
    assert edges == [('1', '2', 2.0), ('2', '3', 1.5)]


def test_an_excluded_person_is_never_a_node() -> None:
    pairs = [(1, 2, 1.0), (2, 1, 1.0), (2, 3, 1.0), (3, 2, 1.0), (1, 3, 1.0), (3, 1, 1.0)]
    days = {1: 9, 2: 9, 3: 9}
    edges = groups.graph_edges(pairs, days, excluded=frozenset({3}), min_person_days=3)
    assert edges == [('1', '2', 1.0)]


def test_the_edges_come_in_one_fixed_order_whatever_the_order_read() -> None:
    pairs = [(5, 4, 1.0), (4, 5, 1.0), (1, 2, 1.0), (2, 1, 1.0)]
    days = {1: 9, 2: 9, 4: 9, 5: 9}
    forward = groups.graph_edges(pairs, days, excluded=frozenset(), min_person_days=3)
    backward = groups.graph_edges(pairs[::-1], days, excluded=frozenset(), min_person_days=3)
    assert forward == backward == [('1', '2', 1.0), ('4', '5', 1.0)]


def test_a_zero_weight_pair_is_no_edge() -> None:
    edges = groups.graph_edges([(1, 2, 0.0)], {1: 9, 2: 9}, excluded=frozenset(), min_person_days=3)
    assert edges == []


def test_final_clusters_keep_two_to_the_largest_size_and_drop_the_rest() -> None:
    rows = [
        ('1', 0, 0, True),
        ('2', 0, 0, True),
        ('3', 1, 0, True),  # alone
        *[(str(10 + i), 2, 0, True) for i in range(9)],  # nine: over the size
        *[(str(30 + i), 3, 1, True) for i in range(8)],  # exactly eight, found at level 1
    ]
    found = groups.final_clusters(rows, max_size=8)
    assert [c.members for c in found] == [
        frozenset({1, 2}),
        frozenset(range(30, 38)),
    ]
    assert [c.level for c in found] == [0, 1]


def test_a_node_that_is_not_the_final_entry_of_its_cluster_is_ignored() -> None:
    rows = [('1', 0, 0, False), ('2', 0, 0, False), ('1', 5, 1, True), ('2', 5, 1, True)]
    [cluster] = groups.final_clusters(rows, max_size=8)
    assert cluster.members == frozenset({1, 2})
    assert cluster.level == 1


def test_the_final_clusters_come_in_the_order_of_their_lowest_member() -> None:
    rows = [('9', 0, 0, True), ('8', 0, 0, True), ('2', 1, 0, True), ('3', 1, 0, True)]
    assert [min(c.members) for c in groups.final_clusters(rows, max_size=8)] == [2, 8]


def test_a_gathering_needs_two_thirds_of_the_members_and_never_fewer_than_two() -> None:
    present = _presence(
        {
            100: (0, (1, 2, 3)),  # all three
            101: (10, (1, 2)),  # two of three: exactly two thirds
            102: (20, (1,)),  # one of three
            103: (30, (1, 2, 3, 7)),  # an outsider does not count against the members
        }
    )
    group = groups.assess(groups.Cluster(frozenset({1, 2, 3}), 0), present)
    assert [g.event for g in group.gatherings] == [100, 101, 103]
    assert [sorted(g.present) for g in group.gatherings] == [[1, 2, 3], [1, 2], [1, 2, 3]]


def test_a_pair_gathers_only_when_both_are_there() -> None:
    present = _presence({1: (0, (1, 2)), 2: (5, (1,)), 3: (9, (2,))})
    group = groups.assess(groups.Cluster(frozenset({1, 2}), 0), present)
    assert [g.event for g in group.gatherings] == [1]


def test_a_wedding_sized_event_is_one_more_gathering_day_for_each_circle() -> None:
    # two circles of three that each meet on their own days; one event with both circles and 20 guests
    own = {e: (7 * e, (1, 2, 3)) for e in range(10, 14)} | {
        e: (7 * e, (4, 5, 6)) for e in range(20, 24)
    }
    wedding = {99: (400, tuple(range(1, 7)))}
    present = _presence(own | wedding)
    a = groups.assess(groups.Cluster(frozenset({1, 2, 3}), 0), present)
    b = groups.assess(groups.Cluster(frozenset({4, 5, 6}), 0), present)
    assert [g.event for g in a.gatherings] == [10, 11, 12, 13, 99]
    assert [g.event for g in b.gatherings] == [20, 21, 22, 23, 99]
    # the wedding is one more gathering day for each circle, not a reason to put the six together
    assert a.n_days == b.n_days == 5


def test_days_and_span_count_distinct_local_days_of_the_gatherings() -> None:
    present = _presence({1: (0, (1, 2)), 2: (0, (1, 2)), 3: (45, (1, 2)), 4: (90, (1, 2))})
    group = groups.assess(groups.Cluster(frozenset({1, 2}), 0), present)
    assert group.n_days == 3
    assert len(group.gatherings) == 4
    assert group.first == dt.date(2026, 1, 1)
    assert group.last == dt.date(2026, 4, 1)
    assert groups.keeps(group, RULES, excluded=frozenset())


def test_a_group_that_met_too_few_days_or_too_close_together_is_not_kept() -> None:
    few = groups.assess(
        groups.Cluster(frozenset({1, 2}), 0), _presence({1: (0, (1, 2)), 2: (90, (1, 2))})
    )
    close = groups.assess(
        groups.Cluster(frozenset({1, 2}), 0),
        _presence({1: (0, (1, 2)), 2: (10, (1, 2)), 3: (20, (1, 2))}),
    )
    assert not groups.keeps(few, RULES, excluded=frozenset())
    assert not groups.keeps(close, RULES, excluded=frozenset())


def test_a_group_with_an_excluded_member_is_not_kept() -> None:
    present = _presence({e: (40 * e, (1, 2, 3)) for e in range(1, 6)})
    group = groups.assess(groups.Cluster(frozenset({1, 2, 3}), 0), present)
    assert groups.keeps(group, RULES, excluded=frozenset({9}))
    assert not groups.keeps(group, RULES, excluded=frozenset({3}))


def test_carry_over_keeps_the_entity_at_jaccard_point_six_and_makes_a_new_one_at_point_three() -> (
    None
):
    stored = {50: frozenset({1, 2, 3, 4})}
    # {1,2,3} against {1,2,3,4}: 3/4 = 0.75 ; {1,2,3} vs stored {1,2,3,4,5}: 3/5 = 0.6
    assert groups.carry_over(stored, [frozenset({1, 2, 3})]) == {0: 50}
    assert groups.carry_over({50: frozenset({1, 2, 3, 4, 5})}, [frozenset({1, 2, 3})]) == {0: 50}
    # {1,2,3} against {1,2,6,7,8}: 2/6 = 0.33
    assert groups.carry_over({50: frozenset({1, 2, 6, 7, 8})}, [frozenset({1, 2, 3})]) == {}
    # at exactly one half the identity is carried
    assert groups.carry_over({50: frozenset({1, 2, 3, 4})}, [frozenset({1, 2})]) == {0: 50}


def test_carry_over_takes_the_best_match_first_and_each_group_once() -> None:
    stored = {50: frozenset({1, 2, 3}), 51: frozenset({1, 2, 3, 4})}
    wanted = [frozenset({1, 2, 3, 4}), frozenset({1, 2, 3})]
    assert groups.carry_over(stored, wanted) == {0: 51, 1: 50}
    # one stored group cannot continue two clusters
    assert groups.carry_over(
        {50: frozenset({1, 2, 3})}, [frozenset({1, 2, 3}), frozenset({1, 2})]
    ) == {0: 50}


def test_carry_over_breaks_a_tie_by_the_lower_stored_key() -> None:
    stored = {52: frozenset({1, 2}), 51: frozenset({1, 2})}
    assert groups.carry_over(stored, [frozenset({1, 2})]) == {0: 51}


def test_a_group_keeps_its_identity_when_its_membership_barely_changes() -> None:
    before = {50: frozenset({1, 2, 3, 4, 5, 6})}
    after = [frozenset({1, 2, 3, 4, 5, 7})]  # one member swapped: 5/7
    assert groups.carry_over(before, after) == {0: 50}


def test_the_member_rows_carry_the_share_of_gatherings_each_member_was_at() -> None:
    present = _presence(
        {
            1: (0, (1, 2, 3)),
            2: (40, (1, 2, 3)),
            3: (80, (1, 2)),
            4: (120, (1, 2)),
        }
    )
    group = groups.assess(groups.Cluster(frozenset({1, 2, 3}), 0), present)
    rows = {r.dst_key: r for r in groups.member_relations(77, group)}
    assert set(rows) == {1, 2, 3}
    assert all(r.src_key == 77 and r.relation == 'member' for r in rows.values())
    assert rows[1].weight == 1.0
    assert rows[1].n_events == 4
    assert rows[1].n_days == 4
    assert rows[3].weight == 0.5
    assert rows[3].n_events == 2
    assert rows[3].support == (1, 2)
    assert rows[3].first_at == DAY0
    assert rows[3].last_at == DAY0 + dt.timedelta(days=40, hours=3)


def test_the_gathered_at_rows_name_the_event_and_the_share_of_members_there() -> None:
    present = _presence({1: (0, (1, 2, 3)), 2: (40, (1, 2))})
    group = groups.assess(groups.Cluster(frozenset({1, 2, 3}), 0), present)
    rows = groups.gathered_relations(77, group)
    assert [(r.dst_key, round(r.weight, 3)) for r in rows] == [(1, 1.0), (2, 0.667)]
    assert rows[0].src_key == 77
    assert rows[0].relation == 'gathered_at'
    assert rows[0].support == (1,)
    assert rows[0].n_events == 1
    assert rows[0].n_days == 1
    assert rows[0].first_at == DAY0


def test_neither_relation_is_symmetric() -> None:
    assert groups.MEMBER not in SYMMETRIC
    assert groups.GATHERED_AT not in SYMMETRIC


def test_the_machine_label_names_the_size() -> None:
    assert groups.machine_name(3) == 'Group of 3'
