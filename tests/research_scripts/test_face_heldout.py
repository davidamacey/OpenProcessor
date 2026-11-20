"""Held-out face-identity protocol (scripts/research/face_grouping/heldout.py): expected values worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage

from scripts.research.face_grouping import heldout as ho, same_photo as sp


def unit(*degrees: float) -> np.ndarray:
    a = np.radians(np.array(degrees))
    return np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float32)


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(
        len(set(zip(a.tolist(), b.tolist(), strict=True)))
        == len(set(a.tolist()))
        == len(set(b.tolist()))
    )


# ------------------------------------------------------------------ the split


def test_no_identity_is_on_both_sides_and_the_same_seed_gives_the_same_split():
    identity = np.array([f'p{i % 40}' for i in range(400)])
    a, b = ho.fit_mask(identity, 0), ho.fit_mask(identity, 0)
    assert np.array_equal(a, b)
    assert not set(identity[a]) & set(identity[~a])
    assert len(set(identity[a])) == 20
    assert not np.array_equal(a, ho.fit_mask(identity, 1))


# ------------------------------------------------------------------ the merge


def test_merge_equals_scipy_average_linkage_cut_without_the_constraint():
    rng = np.random.default_rng(3)
    centres = rng.normal(size=(6, 16))
    x = np.concatenate([c + 0.9 * rng.normal(size=(25, 16)) for c in centres])
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    for floor in (0.1, 0.3, 0.45):
        ours = ho.merge_average(x, floor)
        tree = linkage(x.astype(np.float64), method='average', metric='cosine')
        theirs = fcluster(tree, t=1.0 - floor, criterion='distance')
        assert same_partition(ours, theirs), floor


def test_two_faces_of_one_photo_are_never_merged_when_the_rule_is_on():
    x = unit(0, 1, 2, 3)  # four near-identical faces
    photo = np.array([0, 0, 1, 2])  # rows 0 and 1 share a photo
    off = ho.merge_average(x, 0.45)
    on = ho.merge_average(x, 0.45, photo)
    assert len(set(off.tolist())) == 1
    assert on[0] != on[1]
    # the block is permanent: the group holding row 0 and the group holding row 1 never join later
    assert len(set(on.tolist())) == 2


def test_the_block_holds_through_a_chain_of_merges():
    x = unit(0, 2, 4, 6, 8)
    photo = np.array([0, 1, 2, 3, 0])  # first and last share a photo
    on = ho.merge_average(x, 0.45, photo)
    assert on[0] != on[4]


def test_merge_of_nothing_and_of_one_face():
    assert len(ho.merge_average(np.zeros((0, 4), dtype=np.float32), 0.45)) == 0
    assert ho.merge_average(unit(0), 0.45).tolist() == [0]


# ------------------------------------------------------------------ the scoring


def test_a_hand_made_table_gives_known_precision_and_recall():
    # 10 new faces: 4 automatic (3 correct), 2 questions (1 correct), 4 unassigned; 8 eligible.
    auto = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    question = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=bool)
    correct = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    eligible = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 0], dtype=bool)
    row = ho.score_assignments(auto, question, correct, eligible)
    assert row['automatic'] == 4
    assert row['automatic_correct'] == 3
    assert row['precision'] == pytest.approx(0.75)
    assert row['eligible'] == 8
    assert row['recall_automatic'] == pytest.approx(3 / 8)
    assert row['recall_reviewed'] == pytest.approx(4 / 8)
    assert row['questions'] == 2
    assert row['questions_answered_yes'] == 1
    lo, hi = row['precision_wilson95']
    assert lo < 0.75 < hi


def test_wilson_interval_matches_the_textbook_value():
    lo, hi = ho.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)
    assert ho.wilson(0, 0) == (0.0, 1.0)


def test_the_bar_needs_precision_its_lower_bound_and_recall():
    base = {
        'automatic': 1000,
        'eligible': 100,
        'precision': 0.995,
        'precision_wilson95': (0.99, 0.998),
        'recall_reviewed': 0.95,
    }
    assert ho.meets_bar(base)
    assert not ho.meets_bar({**base, 'precision_wilson95': (0.98, 0.998)})
    assert not ho.meets_bar({**base, 'recall_reviewed': 0.89})
    assert not ho.meets_bar({**base, 'precision': 0.985})


def test_paired_bootstrap_gives_the_known_difference_and_a_tight_interval_for_equal_arms():
    n = 400
    num_a = np.zeros(n)
    num_a[:200] = 1  # 0.5
    num_b = np.zeros(n)
    num_b[:300] = 1  # 0.75
    den = np.ones(n)
    res = ho.paired_bootstrap(num_a, den, num_b, den, n_boot=1000)
    assert res['diff'] == pytest.approx(0.25)
    assert res['lo'] < 0.25 < res['hi']
    same = ho.paired_bootstrap(num_a, den, num_a, den, n_boot=1000)
    assert (same['diff'], same['lo'], same['hi']) == (0, 0, 0)


# ------------------------------------------------------------------ the assignment protocol


def test_reference_rows_are_farthest_first_and_at_most_the_limit():
    x = unit(0, 1, 2, 40, 80)
    rows = np.arange(5)
    got = ho.reference_rows(x, rows, 3)
    assert len(got) == 3
    assert {3, 4} <= set(got.tolist())  # the two far ends are kept before a near-duplicate
    assert ho.reference_rows(x, rows, None).tolist() == rows.tolist()
    assert ho.reference_rows(x, rows, 10).tolist() == rows.tolist()


def test_assignment_separates_automatic_question_and_unassigned_by_the_bands():
    rng = np.random.default_rng(0)
    library = np.concatenate([unit(*(a + rng.normal(0, 1, 40))) for a in (0, 180)])
    identity = np.repeat([0, 1], 40)
    persons = ho.library_persons(library, identity, 0.45)
    assert sorted(persons.identity.tolist()) == [0, 1]
    # cos 5deg = .996 (automatic), cos 68deg = .375 (question), cos 80deg = .17 to the nearer person (unassigned)
    new = unit(5, 68, 100)
    who, score = ho.best_person(new, library, persons, 10)
    assert persons.identity[who].tolist() == [0, 0, 1]
    assert score[0] > 0.45
    assert 0.30 <= score[1] < 0.45
    assert score[2] < 0.30


def test_half_report_runs_end_to_end_and_counts_match():
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(30, 32))
    x = np.concatenate([c + 0.35 * rng.normal(size=(20, 32)) for c in centres])
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    identity = np.repeat(np.arange(30), 20)
    rep = ho.half_report(x, identity, 0, 0.45, 0.30)
    one = rep['by_limit']['20']
    assert one['new_faces'] == 300
    assert one['automatic'] > 0
    assert one['precision'] == pytest.approx(1.0)
    assert rep['by_limit']['10']['new_faces'] == 300
    assert rep['batch_one_shot']['bcubed_precision'] > 0.99


def test_fit_automatic_picks_the_lowest_grid_value_that_meets_the_bar():
    rng = np.random.default_rng(2)
    centres = rng.normal(size=(40, 32))
    x = np.concatenate([c + 0.3 * rng.normal(size=(25, 32)) for c in centres])
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    identity = np.repeat(np.arange(40), 25)
    fit = ho.fit_automatic(x, identity, 0)
    assert [r['auto_cosine'] for r in fit['grid']] == list(ho.GRID)
    first_ok = next(r['auto_cosine'] for r in fit['grid'] if r['ok'])
    assert fit['fitted_auto_cosine'] == first_ok
    assert all(not r['ok'] for r in fit['grid'] if r['auto_cosine'] < first_ok)
    assert first_ok > 0.30  # at 0.30 the noisy centres of this set still merge people


def test_fit_automatic_finds_nothing_when_labels_are_unrelated_to_the_vectors():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(600, 8))
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    identity = rng.integers(0, 50, size=600)
    assert ho.fit_automatic(x, identity, 0)['fitted_auto_cosine'] is None


def test_band_counts_find_groups_that_a_question_could_join():
    # two pairs at 0 and 8 degrees (cos .99), the pair centres 55 degrees apart (cos .57 -> joined at 0.30, not at 0.45)
    x = unit(0, 1, 56, 57, 180, 181)
    counts = ho.band_counts(x, 0.80, 0.30)
    assert counts['faces'] == 6
    assert counts['groups_at_auto'] == 3
    assert counts['groups_at_review'] == 2
    assert counts['faces_in_question_band_groups'] == 4
    assert counts['question_merges'] == 1


# ------------------------------------------------------------------ several people in one photo (widerface)


def test_box_iou_and_the_quality_gate():
    a = np.array([[0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]])
    b = np.array([[0.0, 0.0, 0.5, 0.5], [0.25, 0.0, 0.75, 0.5]])
    assert sp.box_iou(a, b).tolist() == pytest.approx([1.0, 1 / 3])
    score = np.array([0.9, 0.6, 0.9])
    box = np.array([[0, 0, 0.1, 0.1], [0, 0, 0.1, 0.1], [0, 0, 0.01, 0.01]])
    gate = sp.gate_mask(score, box, np.full(3, 1000), np.full(3, 1000))
    assert gate.tolist() == [True, False, False]  # 100 px ok; score .6 fails; 10 px fails


def test_same_photo_pairs_in_one_group_are_counted_per_pair():
    group = np.array([0, 0, 0, 1, 1])
    photo = np.array([5, 5, 6, 7, 7])
    assert sp.same_photo_in_one_group(group, photo) == 2  # rows 0-1 and rows 3-4


def test_the_rule_gives_zero_same_photo_merges_where_the_thresholds_alone_give_some():
    # photo 0 holds two faces 3 degrees apart (cos .9986); photo 1 holds one more of the same look
    x = unit(0, 3, 6, 90, 93)
    photo = np.array([0, 0, 1, 2, 2])
    box = np.array(
        [
            [0.0, 0.0, 0.2, 0.2],
            [0.5, 0.5, 0.7, 0.7],
            [0, 0, 0.2, 0.2],
            [0, 0, 0.2, 0.2],
            [0.5, 0.5, 0.7, 0.7],
        ]
    )
    res = sp.count_faces(x, photo, box, (0.45,))
    assert res['raw_pairs']['at_0.45'] == 2  # one pair in photo 0, one in photo 2
    assert res['raw_pairs']['at_0.45_overlapping'] == 0
    assert res['merged_at_0.45']['rule_off'] == 2
    assert res['merged_at_0.45']['rule_on'] == 0
    assert res['photos_with_two_or_more'] == 2
