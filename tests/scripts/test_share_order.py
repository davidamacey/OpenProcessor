"""The partner timeline is judged newest first by capture time, ties in any order (lane c15-kit7)."""

from __future__ import annotations

from scripts.bench import _share_judge as judge


def test_the_partner_order_is_newest_first_undated_last_and_ties_may_swap() -> None:
    taken = {
        'old': '2015:01:02 10:00:00',
        'new': '2024:05:06 11:00:00',
        'tie_a': '2020:03:04 12:00:00',
        'tie_b': '2020:03:04 12:00:00',
        'none': None,
    }
    expected = judge.newest_first(taken)
    assert expected[0] == 'new'
    assert expected[-2:] == ['old', 'none']
    swapped = ['new', 'tie_b', 'tie_a', 'old', 'none']
    assert judge.timeline_difference(swapped, expected, taken)['same_order'] is True
    oldest_first = ['old', 'tie_a', 'tie_b', 'new', 'none']
    assert judge.timeline_difference(oldest_first, expected, taken)['same_order'] is False
