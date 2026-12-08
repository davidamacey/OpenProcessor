"""Choosing the photos of a memory: diversity, a quota per chapter, people coverage, a safe cover."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

from src.domain.memory_scoring import (
    Candidate,
    Offer,
    Person,
    QualityWeights,
    Weights,
    anniversary,
    importance,
    photo_quality,
    pick_offers,
    prominence,
    quality_top_k,
    recently_shown,
    score,
    sharpness_quality,
    terms_of,
    weighed,
)
from src.domain.memory_selection import Shot, chapters_of, cover_of, mmr_pick, quotas, select
from src.schemas.curation.memories_profile import MemoriesProfileBody


START = dt.datetime(2024, 6, 1, 9, 0, tzinfo=dt.UTC)
W = Weights(1, 1, 0.5, 1, 1, 1, 1)
YEARS = (1, 2, 5, 10)


def shot(key: int, minutes: float, q: float = 0.5, **kw: object) -> Shot:
    return Shot(key, START + dt.timedelta(minutes=minutes), q, **kw)  # type: ignore[arg-type]


def test_quotas_follow_the_square_root_of_the_chapter_size() -> None:
    assert quotas([100, 25, 4], 12) == [7, 4, 1]
    assert sum(quotas([30, 30, 30], 10)) == 10
    assert quotas([2, 50], 24)[0] >= 1
    assert quotas([3, 3], 100) == [3, 3]
    assert quotas([], 5) == []


def test_chapters_split_at_the_big_gaps_and_a_short_pool_is_one() -> None:
    day1 = [shot(i, i * 5) for i in range(8)]
    day2 = [shot(100 + i, 24 * 60 + i * 5) for i in range(8)]
    parts = chapters_of(day1 + day2, 6)
    assert [len(p) for p in parts] == [8, 8]
    assert len(chapters_of(day1[:5], 6)) == 1
    assert chapters_of([], 6) == []
    assert len(chapters_of(day1 + day2, 1)) == 1


def test_mmr_skips_a_near_copy_for_a_different_moment() -> None:
    same = np.array([1.0, 0.0])
    other = np.array([0.0, 1.0])
    pool = [
        shot(1, 0, 0.9, vector=same),
        shot(2, 1, 0.89, vector=same),
        shot(3, 300, 0.6, vector=other),
    ]
    assert [s.photo_key for s in mmr_pick(pool, 2, 0.5)] == [1, 3]
    assert [s.photo_key for s in mmr_pick(pool, 2, 0.0)] == [1, 2]


def test_a_sharpness_weight_prefers_the_sharper_of_two_near_equal_photos() -> None:
    grainy = shot(1, 0, 0.60, sharpness=0.2)
    sharp = shot(2, 300, 0.58, sharpness=0.9)
    assert [s.photo_key for s in mmr_pick([grainy, sharp], 1, 0.5)] == [1]
    assert [s.photo_key for s in mmr_pick([grainy, sharp], 1, 0.5, sharpness_weight=0.5)] == [2]


def test_a_sharpness_weight_does_not_beat_a_clearly_better_photo() -> None:
    better = shot(1, 0, 0.9, sharpness=0.5)
    sharper = shot(2, 300, 0.5, sharpness=0.9)
    assert [s.photo_key for s in mmr_pick([better, sharper], 1, 0.5, sharpness_weight=0.5)] == [1]


def test_select_hands_the_sharpness_weight_to_the_choice_inside_each_chapter() -> None:
    pool = [shot(1, 0, 0.60, sharpness=0.2), shot(2, 300, 0.58, sharpness=0.9)]
    plain = select(pool, total=1, diversity=0.5, max_chapters=3)
    weighed_ = select(pool, total=1, diversity=0.5, max_chapters=3, sharpness_weight=0.5)
    assert [p.shot.photo_key for p in plain.picks] == [1]
    assert [p.shot.photo_key for p in weighed_.picks] == [2]


def test_the_people_a_pool_holds_are_all_in_the_choice() -> None:
    pool = [shot(i, i * 60, 0.9 - i * 0.01, people=frozenset({1})) for i in range(10)]
    pool.append(shot(99, 700, 0.1, people=frozenset({2})))
    chosen = select(pool, total=4, diversity=0.5, max_chapters=3, important=frozenset({1, 2}))
    keys = {p.shot.photo_key for p in chosen.picks}
    assert 99 in keys
    assert len(keys) == 4


def test_an_important_person_with_no_shot_in_the_pool_changes_nothing() -> None:
    pool = [shot(i, i * 60) for i in range(6)]
    chosen = select(pool, total=3, diversity=0.5, max_chapters=3, important=frozenset({7}))
    assert len(chosen.picks) == 3


def test_the_cover_keeps_its_faces_inside_the_safe_area() -> None:
    edge = shot(1, 0, 0.95, faces=((0.0, 0.2, 0.2, 0.6),))
    inside = shot(2, 10, 0.5, faces=((0.4, 0.3, 0.6, 0.6),))
    assert cover_of([edge, inside]) is inside
    assert cover_of([edge]) is edge


def test_the_cover_prefers_a_favourite_then_landscape() -> None:
    plain = shot(1, 0, 0.9)
    loved = shot(2, 10, 0.2, favourite=True)
    assert cover_of([plain, loved]) is loved
    tall = shot(3, 0, 0.80)
    wide = shot(4, 10, 0.75, landscape=True)
    assert cover_of([tall, wide]) is wide


def test_a_hazy_frame_with_nobody_in_it_is_never_the_cover() -> None:
    hazy = shot(1, 0, 0.95, look=0.2)
    clear = shot(2, 10, 0.4, look=0.7)
    assert cover_of([hazy, clear]) is clear
    person = shot(3, 20, 0.3, look=0.2, faces=((0.4, 0.3, 0.6, 0.6),))
    assert cover_of([hazy, person]) is person
    loved = shot(4, 30, 0.1, look=0.2, favourite=True)
    assert cover_of([hazy, loved]) is loved


def test_a_cover_another_memory_has_is_passed_over_while_a_clear_frame_is_left() -> None:
    best = shot(1, 0, 0.9, look=0.8)
    other = shot(2, 10, 0.5, look=0.7)
    assert cover_of([best, other], avoid={1}) is other
    assert cover_of([best], avoid={1}) is best, 'a memory with one clear frame keeps it'
    hazy = shot(3, 20, 0.99, look=0.2)
    assert cover_of([best, hazy], avoid={1}) is best, 'clear beats exclusive'


def test_select_passes_the_covers_of_other_memories_to_the_cover_choice() -> None:
    pool = [shot(i, i * 400, 0.9 - i / 50, look=0.8) for i in range(8)]
    plain = select(pool, total=6, diversity=0.3, max_chapters=2)
    taken = plain.cover.shot.photo_key
    again = select(pool, total=6, diversity=0.3, max_chapters=2, avoid_covers={taken})
    assert again.cover.shot.photo_key != taken


def test_a_selection_is_chronological_with_one_cover_and_reasons() -> None:
    pool = [shot(i, (i % 8) * 5 + (i // 8) * 1500, 0.1 + 0.05 * (i % 8)) for i in range(16)]
    chosen = select(pool, total=8, diversity=0.5, max_chapters=4)
    assert chosen.chapters == 2
    times = [(p.chapter, p.shot.taken) for p in chosen.picks]
    assert times == sorted(times)
    assert [p.role for p in chosen.picks].count('cover') == 1
    assert all(p.reasons for p in chosen.picks)
    assert chosen.cover.role == 'cover'


def test_the_weight_of_a_show_less_photo_lowers_its_chance() -> None:
    pool = [shot(1, 0, 0.9, weight=0.2), shot(2, 400, 0.5)]
    assert [s.photo_key for s in mmr_pick(pool, 1, 0.5)] == [2]


def score_of(c: Candidate) -> float:
    return score(c, W, shown_days=30, anniversary_years=YEARS)


def test_the_score_grows_with_size_people_and_anniversaries_and_falls_with_repeats() -> None:
    base = Candidate(n_eligible=20)
    assert score_of(Candidate(n_eligible=200)) > score_of(base)
    named = Candidate(n_eligible=20, people=[Person(300, named=True)])
    assert score_of(named) > score_of(Candidate(n_eligible=20, people=[Person(300, named=False)]))
    assert score_of(Candidate(n_eligible=20, years_ago=5)) > score_of(base)
    assert score_of(Candidate(n_eligible=20, days_since_seen=1)) < score_of(base)
    assert score_of(Candidate(n_eligible=20, show_less_penalty=2)) < score_of(base)


CASES = [
    Candidate(n_eligible=20),
    Candidate(n_eligible=200),
    Candidate(
        n_eligible=20, people=[Person(300, named=True), Person(12, named=False, with_me=True)]
    ),
    Candidate(n_eligible=20, years_ago=5),
    Candidate(n_eligible=37, novelty=1.0, occasion=1.0, top_quality=[0.9, 0.4, 0.7]),
    Candidate(n_eligible=20, days_since_seen=1, n_dismissed_of_kind=1),
    Candidate(n_eligible=20, show_less_penalty=2),
]


def _by_hand(c: Candidate, years: tuple[int, ...]) -> float:
    """``S`` as the formula of the module docstring writes it, term by term."""
    return (
        W.size * math.log(c.n_eligible)
        + W.people * importance(c.people)
        + W.novelty * c.novelty
        + W.occasion * c.occasion
        + W.quality * quality_top_k(c.top_quality)
        + W.anniversary * (1.0 if c.years_ago in years else 0.0)
        - W.recently_shown * recently_shown(c.days_since_seen, c.n_dismissed_of_kind, 30)
        - c.show_less_penalty
    )


def test_the_score_is_the_weighted_sum_of_its_named_terms_with_the_same_numbers() -> None:
    for c in CASES:
        terms = terms_of(c, shown_days=30, anniversary_years=YEARS)
        assert tuple(terms) == (
            'size', 'people', 'novelty', 'occasion', 'quality', 'anniversary', 'recently_shown',
            'show_less',
        )  # fmt: skip
        assert score_of(c) == _by_hand(c, YEARS) == weighed(terms, W)


def test_the_anniversary_years_are_the_profiles() -> None:
    two = Candidate(n_eligible=20, years_ago=2)
    assert anniversary(2, YEARS) == 1.0
    assert anniversary(2, (1, 5, 10)) == 0.0
    assert anniversary(None, YEARS) == 0.0
    assert score_of(two) > score_of(Candidate(n_eligible=20))
    assert score(two, W, shown_days=30, anniversary_years=(1, 5, 10)) == score_of(
        Candidate(n_eligible=20)
    )
    assert tuple(MemoriesProfileBody().lifecycle.anniversary_years) == YEARS


def test_recently_shown_fades() -> None:
    assert recently_shown(0, 0, 30) == 1.0
    assert recently_shown(60, 0, 30) == 0.0
    assert recently_shown(None, 2, 30) == 1.0


def test_offers_are_one_per_kind_best_first_and_not_the_same_photos_again() -> None:
    a = Offer('a', 'trip', 3.0, frozenset(range(10)))
    b = Offer('b', 'trip', 2.9, frozenset(range(100, 110)))
    c = Offer('c', 'event', 2.0, frozenset(range(3, 13)))
    d = Offer('d', 'person', 1.0, frozenset(range(200, 210)))
    chosen = pick_offers([d, c, b, a], [], limit=3, max_overlap=0.5)
    assert [o.key for o in chosen] == ['a', 'd']
    saved = frozenset(range(200, 210))
    assert [o.key for o in pick_offers([a, d], [saved], limit=3, max_overlap=0.5)] == ['a']
    assert pick_offers([a], [], limit=0, max_overlap=0.5) == []


def test_photo_quality_blends_sharpness_prominence_and_the_hearts() -> None:
    w = QualityWeights(0.45, 0.3, 0.15, 0.1)
    best = photo_quality(1.0, 1.0, favourite=True, picked=True, w=w)
    assert best == 1.0
    assert photo_quality(0.0, 0.0, favourite=False, picked=False, w=w) == 0.0
    assert sharpness_quality(None, 30.0, None) == 0.5
    assert sharpness_quality(120.0, 30.0, 0.0) == 1.0
    assert sharpness_quality(120.0, 30.0, 0.5) == 0.75
    assert prominence(0.0, 1.0) == 0.0
    assert prominence(0.25, 1.0) == 1.0
