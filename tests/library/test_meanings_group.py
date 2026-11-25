"""Group mode without a database: the judge of an event from its mean vector and the count of its photos
that match alone. The same rule on stored rows, and the detail answers, are in
``test_meanings_build_db.py``."""

from __future__ import annotations

import numpy as np
import pytest

from src.db.repos.meaning_reads import EventMean
from src.services.library.meanings.group import MIN_PHOTOS, GroupMeaning, judge


MEANING = 900
EVENT = 1


def _hiking(group: float = 0.3, min_share: float = 0.5) -> GroupMeaning:
    return GroupMeaning(
        MEANING, np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), group, min_share
    )


def _mean(n: int, *, toward: float = 0.88) -> EventMean:
    """The mean vector of ``n`` photos: ``toward`` is its cosine to the meaning's phrase."""
    vector = np.asarray([toward, float(np.sqrt(1 - toward**2)), 0.0, 0.0], dtype=np.float32)
    return EventMean(EVENT, n, vector)


def test_twelve_of_twenty_matching_alone_with_a_high_mean_matches_at_half() -> None:
    got = judge({EVENT: _mean(20)}, {(EVENT, MEANING): 12}, [_hiking()])
    assert set(got) == {(EVENT, MEANING)}
    score, share = got[(EVENT, MEANING)]
    assert score == pytest.approx(0.88, abs=1e-3)
    assert share == pytest.approx(0.6)


def test_the_same_mean_with_six_matching_alone_does_not_match() -> None:
    assert judge({EVENT: _mean(20)}, {(EVENT, MEANING): 6}, [_hiking()]) == {}


def test_a_share_exactly_at_min_share_matches() -> None:
    assert judge({EVENT: _mean(20)}, {(EVENT, MEANING): 10}, [_hiking()]) != {}


def test_a_mean_below_the_group_threshold_does_not_match_whatever_the_share() -> None:
    assert judge({EVENT: _mean(20, toward=0.2)}, {(EVENT, MEANING): 20}, [_hiking()]) == {}


def test_an_event_of_fewer_than_five_photos_is_not_judged() -> None:
    assert MIN_PHOTOS == 5
    assert judge({EVENT: _mean(4)}, {(EVENT, MEANING): 4}, [_hiking()]) == {}
    assert judge({EVENT: _mean(5)}, {(EVENT, MEANING): 5}, [_hiking()]) != {}


def test_an_event_with_no_match_alone_in_the_counts_has_a_share_of_zero() -> None:
    assert judge({EVENT: _mean(20)}, {}, [_hiking()]) == {}


def test_each_event_and_meaning_is_judged_by_itself() -> None:
    other = GroupMeaning(901, np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), 0.3, 0.5)
    means = {1: _mean(20), 2: _mean(20)}
    alone = {(1, MEANING): 12, (2, MEANING): 2, (2, 901): 15}
    got = judge(means, alone, [_hiking(), other])
    assert set(got) == {(1, MEANING), (2, 901)}
