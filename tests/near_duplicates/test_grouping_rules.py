"""The pure grouping rules: components, decisions, the size guard, representatives, lineage.

Members are integer keys (``photo_key``, ``item_key``); 1, 2, 3 read as a, b, c.
"""

from __future__ import annotations

import uuid

import numpy as np
import pytest

from src.db.repos.near_dup import StoredGroup
from src.domain import near_dup as rules
from src.services.near_duplicates.grouping import with_lineage


def _edges(*pairs: tuple[int, int, float]) -> list[tuple[int, int, float]]:
    return list(pairs)


def test_components_are_transitive_and_sorted() -> None:
    eff = rules.effective_edges(_edges((3, 2, 0.99), (1, 2, 0.99), (24, 25, 0.995)), 0.98)
    assert rules.connected_components(eff) == [[1, 2, 3], [24, 25]]


def test_an_edge_below_the_cut_does_not_link() -> None:
    eff = rules.effective_edges(_edges((1, 2, 0.979), (2, 3, 0.98)), 0.98)
    assert rules.connected_components(eff) == [[2, 3]]


def test_the_result_does_not_depend_on_edge_order() -> None:
    edges = _edges((1, 2, 0.99), (2, 3, 0.985), (4, 5, 0.99), (3, 4, 0.97))
    forward = rules.group_members(rules.effective_edges(edges, 0.98), 1000)
    backward = rules.group_members(rules.effective_edges(edges[::-1], 0.98), 1000)
    assert forward == backward


def test_different_removes_an_edge_and_same_adds_one() -> None:
    edges = _edges((1, 2, 0.99), (3, 4, 0.5))
    decisions = {(1, 2): 'different', (3, 4): 'same'}
    eff = rules.effective_edges(edges, 0.98, decisions)
    assert rules.connected_components(eff) == [[3, 4]]


def test_a_decision_given_in_either_order_binds() -> None:
    eff = rules.effective_edges(_edges((1, 2, 0.99)), 0.98, {(2, 1): 'different'})
    assert eff == {}


def test_an_oversized_component_is_split_by_complete_linkage() -> None:
    # a chain a-b-c-d-e: every neighbour pair links, so one component of five.
    chain = _edges((1, 2, 0.99), (2, 3, 0.99), (3, 4, 0.99), (4, 5, 0.99))
    eff = rules.effective_edges(chain, 0.98)
    whole = rules.group_members(eff, 1000)
    assert whole.groups == [[1, 2, 3, 4, 5]]
    assert whole.oversized_split == 0
    split = rules.group_members(eff, 3)
    assert split.oversized_split == 1
    # complete linkage: members of one group are all directly linked; a chain only gives pairs.
    assert all(len(g) == 2 for g in split.groups)
    assert all(rules.order_pair(g[0], g[1]) in eff for g in split.groups)


def test_a_clique_within_the_guard_is_kept_whole_when_split() -> None:
    clique = [(a, b, 0.99) for a, b in ((1, 2), (1, 3), (2, 3), (4, 5))]
    eff = rules.effective_edges(clique, 0.98)
    assert rules.group_members(eff, 3).groups == [[1, 2, 3], [4, 5]]


def test_the_representative_is_the_most_central_and_ties_go_to_the_smaller_id() -> None:
    mat = np.array([[1, 0], [0.9, 0.1], [0.99, 0.01]], dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    group = rules.describe_group([1, 2, 3], mat, {(1, 2): 0.99, (1, 3): 0.99})
    assert group.representative == 3
    same = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (3, 1))
    assert rules.describe_group([24, 25, 26], same, {}).representative == 24
    assert group.cosine_to_rep[3] == pytest.approx(1.0)
    assert group.min_cosine_to_rep < 1.0


def _group(*members: int) -> rules.Group:
    return rules.Group(tuple(members), members[0], dict.fromkeys(members, 1.0), 1.0, 1.0)


def test_lineage_is_carried_at_jaccard_one_half_and_used_once() -> None:
    l1, l2 = uuid.uuid4(), uuid.uuid4()
    parent = [
        StoredGroup(l1, 1, (1, 2, 3, 4), {}, 1.0, 1.0),
        StoredGroup(l2, 24, (24, 25), {}, 1.0, 1.0),
    ]
    new = [_group(1, 2, 3), _group(1, 17), _group(24, 25, 26), _group(13, 14)]
    fresh = [uuid.uuid4() for _ in new]
    written = with_lineage(new, parent, fresh)
    assert written[0].lineage_id == l1  # 3/4
    assert written[1].lineage_id == fresh[1]  # 1/5, and L1 is taken
    assert written[2].lineage_id == l2  # 2/3
    assert written[3].lineage_id == fresh[3]
