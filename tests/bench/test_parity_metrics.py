"""Parity metrics on synthetic boxes, vectors, labellings and strings (pure logic, no stack)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.bench import parity_metrics as pm


# ---------------------------------------------------------------- boxes


def test_iou_known_values() -> None:
    a = np.array([[0.0, 0.0, 0.5, 0.5]], dtype=np.float32)
    b = np.array([[0.0, 0.0, 0.5, 0.5], [0.25, 0.0, 0.75, 0.5], [0.6, 0.6, 0.9, 0.9]], np.float32)
    iou = pm.box_iou(a, b)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(1 / 3)
    assert iou[0, 2] == 0.0


def test_match_boxes_is_greedy_within_class() -> None:
    ref = np.array([[0.0, 0.0, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]], np.float32)
    cand = np.array([[0.01, 0.0, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]], np.float32)
    pairs, miss_ref, miss_cand = pm.match_boxes(ref, ['a', 'b'], cand, ['a', 'b'])
    assert sorted(pairs) == [(0, 0), (1, 1)]
    assert not miss_ref
    assert not miss_cand


def test_match_boxes_never_crosses_classes() -> None:
    box = np.array([[0.1, 0.1, 0.6, 0.6]], np.float32)
    pairs, miss_ref, miss_cand = pm.match_boxes(box, ['cat'], box, ['dog'])
    assert pairs == []
    assert miss_ref == [0]
    assert miss_cand == [0]


def test_match_boxes_takes_the_best_overlap_first() -> None:
    ref = np.array([[0.0, 0.0, 0.5, 0.5]], np.float32)
    cand = np.array([[0.0, 0.0, 0.4, 0.5], [0.0, 0.0, 0.5, 0.5]], np.float32)
    pairs, _, miss_cand = pm.match_boxes(ref, ['a'], cand, ['a', 'a'])
    assert pairs == [(0, 1)]
    assert miss_cand == [0]


# ---------------------------------------------------------------- vectors


# ---------------------------------------------------------------- clusters


def test_ari_is_label_permutation_invariant() -> None:
    a = np.array([0, 0, 1, 1, 2, 2, 2])
    perm = np.array([5, 5, 3, 3, 9, 9, 9])
    assert pm.adjusted_rand_index(a, perm) == pytest.approx(1.0)


def test_ari_penalises_a_split_cluster() -> None:
    a = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    b = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    assert pm.adjusted_rand_index(a, b) < 0.5


def test_ari_known_value() -> None:
    a = np.array([0, 0, 1, 1])
    b = np.array([0, 0, 1, 2])
    assert pm.adjusted_rand_index(a, b) == pytest.approx(0.5714285714)


def test_purity_weighted_by_cluster_size() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1])
    truth = np.array(['a', 'a', 'a', 'b', 'c', 'd'])
    assert pm.purity(labels, truth) == pytest.approx((3 + 1) / 6)


# ---------------------------------------------------------------- strings and labels


def test_cosine_ignores_vector_length() -> None:
    a = np.array([[2.0, 0.0], [3.0, 4.0]])
    b = np.array([[0.5, 0.0], [4.0, 3.0]])
    assert pm.cosine_rows(a, b).tolist() == pytest.approx([1.0, 0.96])
