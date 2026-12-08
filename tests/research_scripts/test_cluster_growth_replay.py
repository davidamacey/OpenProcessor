"""The three ways of updating a growing project's clusters and the measures that score them.

Every expected value is worked out beside the test. The vectors are small hand-made blobs.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.research.cluster_diag import gate_sim as gs, growth_replay as gr, streaming as st


DIM = 8


def _blobs(per_class: int, classes: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors around ``classes`` orthogonal axes, and the class name of each."""
    rng = np.random.default_rng(seed)
    parts = [np.eye(DIM)[c] + 0.05 * rng.standard_normal((per_class, DIM)) for c in range(classes)]
    x = np.concatenate(parts)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32), np.repeat(['a', 'b', 'c'][:classes], per_class)


def _by_axis(x: np.ndarray, _seed: int) -> np.ndarray:
    """A fit that finds the blobs: the cluster of a row is its strongest axis."""
    return np.asarray(x[:, :3].argmax(axis=1), dtype=np.int64)


def _scramble(x: np.ndarray, seed: int) -> np.ndarray:
    """A fit that ignores the vectors, so anything it re-fits visibly moves."""
    return np.asarray(np.random.default_rng(seed).integers(0, 4, len(x)), dtype=np.int64)


def _no_split(_members: np.ndarray, _path: str) -> list[np.ndarray]:
    return []


def _replay(way: str, fit: gr.Fit, factor: float = 1.5, per_class: int = 30, batches: int = 5):
    x, truth = _blobs(per_class)
    plan = gr.batch_plan(truth, 'random', batches)
    return gr.replay(x, truth, plan, way, fit, 0, factor, _no_split, keep_history=True), plan


def _unchanged_after(history: list[np.ndarray], plan: list[np.ndarray]) -> bool:
    """Every object placed in an earlier batch is in the same cluster after each later batch."""
    for t in range(1, len(plan)):
        before = np.concatenate(plan[:t])
        if not np.array_equal(history[t][before], history[t - 1][before]):
            return False
    return True


# ---- the plan of batches


def test_random_batches_cover_every_object_once_in_ten_equal_parts() -> None:
    plan = gr.batch_plan(np.repeat(['a', 'b'], 50), 'random')
    assert [len(p) for p in plan] == [10] * 10
    assert sorted(np.concatenate(plan).tolist()) == list(range(100))


def test_by_class_batches_bring_new_kinds_late() -> None:
    truth = np.repeat(['a', 'b', 'c', 'd'], 25)
    plan = gr.batch_plan(truth, 'by_class')
    seen = [set(truth[p].tolist()) for p in plan]
    assert seen[0] == {'a'}
    assert seen[-1] == {'d'}
    assert max(max(truth[p]) for p in plan[:5]) <= 'b'


def test_the_large_batch_is_ten_times_the_others_and_takes_the_remainder() -> None:
    plan = gr.batch_plan(np.repeat(['a'], 200), 'large_batch')
    unit = 200 // 19  # 10
    assert [len(p) for p in plan] == [unit] * 5 + [200 - 9 * unit] + [unit] * 4
    assert len(plan[5]) >= 10 * unit
    assert sorted(np.concatenate(plan).tolist()) == list(range(200))


# ---- way B: grow only


def test_a_far_object_opens_a_cluster_and_a_near_one_joins_the_nearest() -> None:
    x, _ = _blobs(10)
    fitted = [*range(5), *range(10, 15), *range(20, 25)]  # five of each of the three classes
    protos, ids = st.prototypes_from_labels(x[fitted], _by_axis(x[fitted], 0))
    assert protos.size == 3
    far = np.zeros((1, DIM), dtype=np.float32)
    far[0, 6] = 1.0
    got = st.place(protos, np.concatenate([far, x[5:6]]), 5.0)
    assert got[0] == 3  # the far object opened the fourth cluster
    assert got[1] == ids[0]  # the sixth object of the first class joined the first class's cluster
    assert protos.counts[ids[0]] == 6
    assert protos.counts[3] == 1


def test_a_cluster_spread_is_one_minus_the_sum_norm_over_the_count() -> None:
    x, _ = _blobs(20, classes=1)
    protos, _ = st.prototypes_from_labels(x, np.zeros(len(x), dtype=np.int64))
    centroid = x.sum(axis=0) / np.linalg.norm(x.sum(axis=0))
    assert protos.pool_spread() == pytest.approx(float(np.mean(1.0 - x @ centroid)), abs=1e-6)


def test_way_b_never_changes_the_cluster_of_an_object_already_placed() -> None:
    result, plan = _replay('B', _by_axis)
    assert _unchanged_after(result['history'], plan)
    assert result['summary']['disruption'] == 0
    assert result['summary']['clusters'] >= 3


def test_way_b_fits_only_the_first_batch() -> None:
    fitted: list[int] = []

    def counting(x: np.ndarray, seed: int) -> np.ndarray:
        fitted.append(len(x))
        return _by_axis(x, seed)

    x, truth = _blobs(30)
    plan = gr.batch_plan(truth, 'random', 5)
    gr.replay(x, truth, plan, 'B', counting, 0, 1.5, _no_split)
    assert fitted == [len(plan[0])]


# ---- way C: grow and tidy


def test_tidy_leaves_every_member_of_a_looked_at_cluster_where_it_was() -> None:
    x, _ = _blobs(10)
    protos, ids = st.prototypes_from_labels(x, _by_axis(x, 0))
    looked = {int(ids[0])}
    ids_in = ids.copy()
    out = st.tidy(protos, ids_in, x, looked, lambda rows: _scramble(rows, 1))
    kept = ids == ids[0]
    assert np.array_equal(out[kept], ids[kept])
    assert (out[~kept] >= protos.size - len(np.unique(out[~kept]))).all()
    assert not protos.alive[np.unique(ids[~kept])].any()
    assert protos.alive[ids[0]]


def test_way_c_leaves_every_member_of_a_looked_at_cluster_in_place() -> None:
    result, plan = _replay('C', _scramble, factor=0.2)
    assert _unchanged_after(result['history'], plan)
    assert result['summary']['disruption'] == 0


def test_way_c_does_fit_again_what_nobody_has_looked_at() -> None:
    result, _ = _replay('C', _scramble, factor=0.2)
    grown, _ = _replay('B', _scramble, factor=0.2)
    assert result['summary']['clusters'] != grown['summary']['clusters']


# ---- way A: fit everything again, carry identities over, pin the anchored ones


def test_the_pin_puts_every_member_of_an_anchored_identity_back() -> None:
    prev = np.array([0] * 6 + [1] * 6)
    labels = np.array([0, 1] * 6)  # a fit that cuts across both identities
    uid, pinned, next_uid = st.refit_and_carry(prev, labels, {0}, 2)
    assert (uid[:6] == 0).all()  # the anchored identity kept all six
    assert pinned == 6  # none of them was matched, so all six had to be put back
    assert (uid[6:] >= 2).all()
    assert next_uid == 4


def test_without_an_anchor_the_identity_dissolves_and_nothing_is_pinned() -> None:
    prev = np.array([0] * 6 + [1] * 6)
    labels = np.array([0, 1] * 6)
    uid, pinned, _ = st.refit_and_carry(prev, labels, set(), 2)
    assert pinned == 0
    assert (uid != prev).all()


def test_an_identical_refit_keeps_every_identity_and_pins_nothing() -> None:
    prev = np.array([0] * 4 + [1] * 4)
    uid, pinned, next_uid = st.refit_and_carry(prev, np.array([5] * 4 + [3] * 4), {0, 1}, 2)
    assert uid.tolist() == prev.tolist()
    assert (pinned, next_uid) == (0, 2)


def test_a_new_object_gets_a_new_identity_when_it_opens_a_cluster() -> None:
    prev = np.array([0, 0, 0, 0, -1])
    uid, _, next_uid = st.refit_and_carry(prev, np.array([0, 0, 0, 0, 1]), {0}, 1)
    assert uid.tolist() == [0, 0, 0, 0, 1]
    assert next_uid == 2


# ---- the measures


def test_a_tiny_stream_gives_the_expected_decisions_purity_and_in_class_share() -> None:
    x, _ = _blobs(150, classes=1)
    truth = np.array(['a'] * 150)
    plan = [np.arange(75), np.arange(75, 150)]
    result = gr.replay(
        x, truth, plan, 'B', lambda r, _s: np.zeros(len(r), dtype=np.int64), 0, 50.0, _no_split
    )
    first = gs.required_sample(75, gs.THETA, gs.ALPHA_STAGE, 0)
    second = gs.required_sample(150, gs.THETA, gs.ALPHA_STAGE, 0)
    expected = first + max(0, second - first)  # the first round's answers are reused in the second
    s = result['summary']
    assert s['decisions'] == expected
    assert s['work'] == expected / 150
    assert (s['purity'], s['in_class'], s['label_accuracy'], s['unlabelled']) == (1.0, 1.0, 1.0, 0)
    assert s['clusters'] == 1


def test_a_mixed_cluster_is_asked_whole_and_scores_half() -> None:
    x = np.tile(np.eye(DIM, dtype=np.float32)[0], (10, 1))
    truth = np.array(['a'] * 5 + ['b'] * 5)
    result = gr.replay(
        x,
        truth,
        [np.arange(10)],
        'B',
        lambda r, _s: np.zeros(len(r), dtype=np.int64),
        0,
        1.0,
        _no_split,
    )
    s = result['summary']
    assert s['work'] == 1.0  # ten objects in one node are too few to prove purity: all asked
    assert (s['purity'], s['in_class']) == (0.5, 0.5)  # the plurality class of a tie is 'a'


def test_every_object_is_labelled_after_the_last_batch_in_every_way() -> None:
    for way in gr.WAYS:
        result, _ = _replay(way, _by_axis)
        assert result['summary']['unlabelled'] == 0
        assert result['summary']['label_accuracy'] >= 0.95


def test_moved_in_looked_counts_only_objects_that_changed_cluster_in_a_looked_cluster() -> None:
    prev = np.array([0, 0, 1, 1, -1])
    now = np.array([0, 2, 1, 1, 3])
    assert gr.moved_in_looked(prev, now, {0}) == 1  # object 1 left cluster 0
    assert gr.moved_in_looked(prev, now, {1}) == 0
    assert gr.moved_in_looked(prev, now, {0, 1}) == 1  # the new object is not a move


def test_end_flags_use_the_plurality_truth_and_the_class_the_person_named() -> None:
    ident = np.array([0, 0, 0, 1, 1])
    truth = np.array(['a', 'a', 'b', 'b', 'b'])
    pure, in_class, names = gr.end_flags(ident, truth, {2: 'b', 3: 'b', 0: 'a', 1: 'a'})
    assert pure.tolist() == [True, True, False, True, True]
    assert names == {0: 'a', 1: 'b'}
    assert in_class.tolist() == [True, True, False, True, True]
    _, none_named, names = gr.end_flags(ident, truth, {})
    assert names == {0: None, 1: None}
    assert not none_named.any()


def test_wilson_interval_of_a_known_rate() -> None:
    lo, hi = gr.wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    assert all(np.isnan(v) for v in gr.wilson(0, 0))


def test_paired_bootstrap_interval_covers_the_mean_and_is_seeded() -> None:
    diff = np.concatenate([np.ones(60), np.zeros(40)])
    a = gr.paired_bootstrap(diff, resamples=2000)
    assert a == gr.paired_bootstrap(diff, resamples=2000)
    assert a['mean'] == 0.6
    assert a['lo'] < 0.6 < a['hi']
    assert gr.paired_bootstrap(np.zeros(50), resamples=200) == {'mean': 0.0, 'lo': 0.0, 'hi': 0.0}


def test_steadiness_is_one_for_the_same_partition_and_lower_for_unrelated_ones() -> None:
    same = np.repeat(np.arange(4), 10)
    assert gr.steadiness([same, same + 7]) == 1.0
    other = np.tile(np.arange(4), 10)
    assert gr.steadiness([same, other]) < 0.2


def test_the_cut_factor_fitted_on_a_set_follows_the_registered_rule() -> None:
    table = {
        1.0: {'work': 0.50, 'in_class': 0.90},
        1.5: {'work': 0.60, 'in_class': 0.95},  # over the baseline's work: excluded
        2.0: {'work': 0.55, 'in_class': 0.80},
        3.0: {'work': 0.54, 'in_class': 0.80},
    }
    assert gr.choose_factor(table, 0.55) == 1.0
    table[1.0]['in_class'] = 0.70
    assert gr.choose_factor(table, 0.55) == 3.0  # equal in_class: the lower work
    assert gr.choose_factor(table, 0.10) == 1.0  # none qualifies: the lowest work


def test_the_roll_up_fails_a_way_for_any_failed_test_in_any_cell() -> None:
    ok = {'passes': {'disruption': True, 'purity': True, 'in_class': True, 'work': True}}
    bad = {'passes': {'disruption': True, 'purity': False, 'in_class': True, 'work': True}}
    cells = {
        's|random|B|kmeans|x|f1': ok,
        's|by_class|B|kmeans|x|f1': bad,
        's|random|C|kmeans|x|f1': ok,
    }
    ways = gr.roll_up(cells, {})['ways']
    assert ways['B'] == {'cells': 2, 'fails': ['purity'], 'passes_replay_bar': False}
    assert ways['C']['passes_replay_bar'] is True


# ---- determinism and the product's fit


def test_a_replay_gives_identical_output_twice() -> None:
    for way in gr.WAYS:
        first, _ = _replay(way, _scramble, factor=0.5)
        second, _ = _replay(way, _scramble, factor=0.5)
        assert first['summary'] == second['summary']
        assert np.array_equal(first['final'], second['final'])


def test_the_k_rule_is_todays() -> None:
    assert [gr.k_for(n) for n in (1, 5, 6, 60, 3072, 3073, 100_000)] == [1, 1, 1, 10, 512, 512, 512]


def test_the_replay_kmeans_equals_the_products_ivf_fit() -> None:
    pytest.importorskip('tritonclient')
    from src.services.clustering import run as product

    assert (gr.IVF_CLUSTERS, gr.IVF_MIN_PER_CLUSTER, gr.IVF_TRAIN_CAP, gr.IVF_NITER) == (
        product.IVF_DEFAULT_N_CLUSTERS,
        product.IVF_MIN_VECTORS_PER_CLUSTER,
        product.IVF_MAX_TRAIN_SAMPLE,
        product.IVF_NITER,
    )
    x = np.random.default_rng(3).standard_normal((600, 16)).astype(np.float32)
    x = product.unit_rows(x)
    expected = product.fit_pool('ivf', x, {}, 42).labels
    assert np.array_equal(gr.fit_kmeans(x, 42), expected)


def test_emeans_in_cosine_mode_finds_the_blobs() -> None:
    pytest.importorskip('faiss.contrib.e_means')
    x, truth = _blobs(100)
    labels = gr.fit_emeans(x, 0)
    k = gr.k_for(len(x))
    assert labels.shape == (len(x),)
    assert 1 <= len(np.unique(labels)) <= k
    for cls in 'abc':  # every cluster is made of one class
        for cid in np.unique(labels[truth == cls]):
            assert set(truth[labels == cid].tolist()) == {cls}
