"""The rules of the assist loop's review queues: the mix of the random share, the blind sample, the
decision rules and the metrics a person's answers give (pure)."""

from __future__ import annotations

import pytest

from src.domain import assist_loop_review as rv
from src.domain.assist_loop_metrics import ACTIVE_CAP_MS, ReviewSums, loop_metrics


def _labels(**kw: int) -> dict[str, int]:
    return {
        'items_propagated': 900,
        'items_direct': 100,
        'crops_spent': 50,
        'wall_s': 1800,
        'audit_sampled': 0,
        'audit_agreed': 0,
        **kw,
    }


def test_the_random_cut_is_five_percent_of_the_buckets() -> None:
    assert rv.RANDOM_CUT == 3277
    assert abs(rv.RANDOM_CUT / rv.BUCKETS - 0.05) < 0.0001


def test_the_salts_are_stable_for_a_seed_and_differ_by_purpose() -> None:
    assert rv.flag_salt(7) == rv.flag_salt(7)
    assert len({rv.flag_salt(7), rv.order_salt(7, 'verify'), rv.order_salt(7, 'blind_audit')}) == 3
    assert rv.order_salt(7, 'verify') != rv.order_salt(8, 'verify')


@pytest.mark.parametrize(
    ('labels', 'sample'),
    [(0, 0), (10, 10), (30, 30), (1000, 30), (3000, 30), (3001, 31), (100_000, 1000)],
)
def test_the_blind_sample_is_at_least_thirty_and_about_one_percent(
    labels: int, sample: int
) -> None:
    assert rv.blind_sample_size(labels) == sample


def test_a_page_mixes_one_random_row_for_every_twenty_priority_rows() -> None:
    priority = [f'p{i}' for i in range(100)]
    random = [f'r{i}' for i in range(10)]

    page = rv.mix_page(priority, random, 42)

    assert [s for s, _ in page.rows].count('random') == 2
    assert page.used_priority == 40
    assert page.used_random == 2
    assert page.rows[20] == ('random', 'r0')
    assert page.rows[41] == ('random', 'r1')


def test_the_credit_carries_over_so_small_pages_still_serve_the_random_share() -> None:
    priority = [f'p{i}' for i in range(200)]
    random = [f'r{i}' for i in range(20)]
    served: list[tuple[str, str]] = []
    credit = p = r = 0
    for _ in range(40):
        page = rv.mix_page(priority[p:], random[r:], 5, credit)
        served += page.rows
        p, r, credit = p + page.used_priority, r + page.used_random, page.credit

    assert len(served) == 200
    # a random row after every 20 priority rows: 9 whole cycles of 21 rows fit in 200
    assert [s for s, _ in served].count('random') == 9


def test_the_same_inputs_give_the_same_page() -> None:
    priority, random = list('abcdefghij'), list('wxyz')

    assert rv.mix_page(priority, random, 6, 90) == rv.mix_page(priority, random, 6, 90)


def test_a_dry_stream_is_filled_from_the_other() -> None:
    only_random = rv.mix_page([], ['r0', 'r1', 'r2'], 2)
    only_priority = rv.mix_page(['p0', 'p1'], [], 5)

    assert [s for s, _ in only_random.rows] == ['random', 'random']
    assert only_random.used_random == 2
    assert [s for s, _ in only_priority.rows] == ['priority', 'priority']


@pytest.mark.parametrize(
    ('queue', 'decision', 'name', 'error'),
    [
        ('verify', 'accept', None, False),
        ('verify', 'accept', 'Car', False),
        ('verify', 'correct', 'truck', False),
        ('verify', 'correct', None, True),
        ('verify', 'correct', '  ', True),
        ('verify', 'reject', None, False),
        ('verify', 'reject', 'car', True),
        ('verify', 'skip', 'car', True),
        ('blind_audit', 'accept', None, True),
        ('blind_audit', 'correct', 'car', False),
        ('blind_audit', 'correct', None, True),
        ('blind_audit', 'reject', None, False),
        ('blind_audit', 'skip', None, False),
    ],
)
def test_a_decision_body_is_checked_against_its_queue(queue, decision, name, error) -> None:
    assert (rv.decision_error(queue, decision, name) is not None) is error


def test_class_identity_is_the_normalised_name() -> None:
    assert rv.same_class('Pickup Truck', 'pickup_truck')
    assert not rv.same_class('car', 'truck')
    assert not rv.same_class(None, 'car')


def test_no_blind_audit_answer_means_no_precision_not_zero() -> None:
    got = loop_metrics(**_labels(), review=ReviewSums(reviewed_items=12, counted_ms=60_000))

    assert got.precision_vs_human is None
    assert got.reviewed_items == 12


def test_precision_is_the_agreed_share_with_its_wilson_interval() -> None:
    got = loop_metrics(
        **_labels(), review=ReviewSums(reviewed_items=40, blind_answered=40, blind_agreed=38)
    )

    p = got.precision_vs_human
    assert p is not None
    assert (p.n, p.agreed, p.estimate) == (40, 38, 0.95)
    assert 0.83 < p.wilson_low < 0.95 < p.wilson_high <= 1.0


def test_review_minutes_per_hundred_labels() -> None:
    # 1000 labels, 10 minutes of counted review time: 1 minute per 100 labels
    got = loop_metrics(**_labels(), review=ReviewSums(reviewed_items=50, counted_ms=600_000))

    assert got.review_minutes_per_100_labels == 1.0


def test_review_minutes_are_none_without_labels_or_without_review() -> None:
    assert loop_metrics(**_labels(), review=ReviewSums()).review_minutes_per_100_labels is None
    none = loop_metrics(
        **_labels(items_propagated=0, items_direct=0),
        review=ReviewSums(reviewed_items=3, counted_ms=9000),
    )
    assert none.review_minutes_per_100_labels is None


def test_a_decision_counts_two_minutes_at_most() -> None:
    assert ACTIVE_CAP_MS == 120_000
