"""Run R4: the capture-time chain, burst grouping, purity, completeness and gap counts on hand-built rows."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.research.near_dup import bursts, sweep, window_counts


def test_chain_breaks_where_the_gap_is_above_the_window_and_not_before() -> None:
    # Gaps 1, 3 and 9 seconds (photos at 0, 1, 4, 13), window 5: the 9 s gap breaks, the 1 s and 3 s do not.
    labels, unplaced = bursts.chain_by_time([0.0, 1.0, 4.0, 13.0], ['a'] * 4, 5.0)
    assert labels.tolist() == [0, 0, 0, 1]
    assert unplaced == 0


def test_gap_equal_to_the_window_joins() -> None:
    labels, _ = bursts.chain_by_time([0.0, 5.0], ['a', 'a'], 5.0)
    assert labels[0] == labels[1]


def test_a_chain_never_crosses_cameras() -> None:
    labels, _ = bursts.chain_by_time([0.0, 1.0], ['a', 'b'], 5.0)
    assert labels[0] != labels[1]


def test_photo_with_no_time_is_unplaced_and_joins_nothing() -> None:
    labels, unplaced = bursts.chain_by_time([0.0, None, 1.0], ['a'] * 3, 5.0)
    assert unplaced == 1
    assert labels[0] == labels[2]
    assert labels[1] not in (labels[0], labels[2])


def test_parse_time_reads_exif_and_refuses_garbage() -> None:
    assert bursts.parse_time('2016:01:06 13:21:55-08:00') == bursts.parse_time(
        '2016:01:06 13:21:55'
    )
    later = bursts.parse_time('2016:01:06 13:21:56')
    earlier = bursts.parse_time('2016:01:06 13:21:55')
    assert later is not None
    assert earlier is not None
    assert later - earlier == 1.0
    assert bursts.parse_time('-') is None
    assert bursts.parse_time('0000:00:00 00:00:00') is None


def test_purity_and_completeness_of_a_pure_and_a_mixed_group() -> None:
    # Group 0: 3 photos of burst A (purity 1). Group 1: 2 of burst B + 2 with no burst id (purity 0.5).
    # Burst A is whole (completeness 1); burst B has 3 photos, 2 in its largest group (2/3).
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 2])
    truth = ['A', 'A', 'A', 'B', 'B', None, None, 'B']
    m = bursts.purity_completeness(labels, truth)
    assert m['groups'] == 2
    assert m['purity']['mean'] == pytest.approx(0.75)
    assert m['purity_photo_weighted'] == pytest.approx(5 / 7)
    assert m['pure_groups'] == 1
    assert m['completeness']['mean'] == pytest.approx((1 + 2 / 3) / 2)
    assert m['complete_bursts'] == 1


def test_group_in_chains_joins_similar_photos_of_one_chain_only() -> None:
    x = np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32)
    # photos 0 and 1 share a chain; photo 2 is identical but in another chain
    groups = bursts.group_in_chains(x, np.array([0, 0, 1]), 0.9)
    assert groups[0] == groups[1] != groups[2]


def test_score_counts_unplaced_and_uses_the_window() -> None:
    items: list[dict] = [
        {'time': 0.0, 'camera': 'a', 'burst': 'A'},
        {'time': 1.0, 'camera': 'a', 'burst': 'A'},
        {'time': 30.0, 'camera': 'a', 'burst': None},
        {'time': None, 'camera': 'a', 'burst': 'A'},
    ]
    x = np.ones((4, 2), dtype=np.float32)
    res = bursts.score(items, x, (2.0,), (0.9,))
    assert res['unplaced'] == 1
    time_only = res['windows']['2.0']['time_only']
    assert time_only['groups'] == 1
    assert time_only['purity']['mean'] == 1.0
    assert time_only['completeness']['mean'] == pytest.approx(2 / 3)


def test_gap_shares_on_two_bursts() -> None:
    rows = [
        {'path': 'p1', 'time': 0.0, 'camera': 'a'},
        {'path': 'p2', 'time': 1.0, 'camera': 'a'},
        {'path': 'p3', 'time': 9.0, 'camera': 'a'},
        {'path': 'p4', 'time': 100.0, 'camera': 'a'},
    ]
    burst_of = {'p1': 'A', 'p2': 'A', 'p3': 'A'}
    res = window_counts.gap_shares(rows, burst_of, (2.0, 10.0))
    assert res['burst_photos'] == 3
    w2, w10 = res['windows']['2.0'], res['windows']['10.0']
    assert w2['burst_photos_within_of_burst_previous'] == 1
    assert w10['burst_photos_within_of_burst_previous'] == 2
    assert w10['chains_holding_a_burst'] == 1
    assert w10['chains_holding_a_burst_and_other_photos'] == 0


def test_confirm_cuts_reports_the_bars_per_cut() -> None:
    # One family of an original and a copy at cosine 0.95: joins at 0.92, not at 0.98 (control).
    a = np.array([1.0, 0.0])
    b = np.array([0.95, np.sqrt(1 - 0.95**2)])
    rows = [
        {'path': 'o', 'family': 0, 'transform': 'orig', 'source': 's'},
        *({'path': t, 'family': 0, 'transform': t, 'source': 's'} for t in sweep.RECALL_BARS),
    ]
    x = np.stack([a, *([b] * len(sweep.RECALL_BARS))]).astype(np.float32)
    res = sweep.confirm_cuts(x, rows, [0.92, 0.97], 50)
    assert res['control_0.98']['pooled_recall']['recall'] == 0.0
    assert res['cuts']['0.92']['metrics']['pooled_recall']['recall'] == 1.0
    assert res['cuts']['0.92']['passes_all_bars']
    assert not res['cuts']['0.97']['passes_all_bars']
