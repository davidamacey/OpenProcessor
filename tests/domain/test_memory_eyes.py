"""A memory's cover and best shots avoid closed eyes while an open-eyed alternative of similar quality exists, and a
smile can raise a photo's quality by a weight the profile sets (plan 17 CQ9; owner decisions of 12 Dec)."""

from __future__ import annotations

import datetime as dt

from src.domain.memory_scoring import QualityWeights, photo_quality
from src.domain.memory_selection import Shot, cover_of, select


T0 = dt.datetime(2024, 5, 1, 12, 0, tzinfo=dt.UTC)
FACE = ((0.4, 0.4, 0.6, 0.6),)


def shot(key: int, q: float, *, closed: bool = False, **kw: object) -> Shot:
    return Shot(
        key,
        T0 + dt.timedelta(minutes=key),
        q,
        faces=FACE,
        eyes_closed=closed,
        **kw,  # type: ignore[arg-type]
    )


def test_the_cover_is_the_open_eyed_photo_when_its_quality_is_similar() -> None:
    blinked, open_ = shot(1, 0.90, closed=True), shot(2, 0.85)
    assert cover_of([blinked, open_]) is open_


def test_a_much_better_closed_eyed_photo_still_covers() -> None:
    blinked, open_ = shot(1, 0.90, closed=True), shot(2, 0.30)
    assert cover_of([blinked, open_]) is blinked


def test_a_favourite_with_closed_eyes_is_not_replaced_by_a_photo_that_is_not_one() -> None:
    loved, open_ = shot(1, 0.60, closed=True, favourite=True), shot(2, 0.60)
    assert cover_of([loved, open_]) is loved


def test_when_every_candidate_blinked_the_best_covers() -> None:
    a, b = shot(1, 0.9, closed=True), shot(2, 0.8, closed=True)
    assert cover_of([b, a]) is a


def test_the_best_shot_of_a_part_avoids_closed_eyes_too() -> None:
    pool = [shot(1, 0.90, closed=True), shot(2, 0.86), shot(3, 0.2)]
    picks = select(pool, total=3, diversity=0.0, max_chapters=1).picks
    top = [p for p in picks if any(r.label == 'Best of its part' for r in p.reasons)]
    assert [p.shot.photo_key for p in top] == [2]


def test_a_smile_weight_of_zero_leaves_every_score_as_it_was() -> None:
    w = QualityWeights(0.15, 0.30, 0.15, 0.10, 0.40)
    plain = photo_quality(0.7, 0.5, favourite=True, picked=False, w=w, look=0.6)
    assert photo_quality(0.7, 0.5, favourite=True, picked=False, w=w, look=0.6, smile=1.0) == plain
    assert w.smile == 0.0


def test_a_smile_weight_raises_the_quality_of_a_smiling_photo() -> None:
    w = QualityWeights(0.15, 0.30, 0.15, 0.10, 0.40, smile=0.2)
    base = photo_quality(0.7, 0.5, favourite=False, picked=False, w=w, smile=0.0)
    assert photo_quality(0.7, 0.5, favourite=False, picked=False, w=w, smile=1.0) > base
    assert photo_quality(1.0, 1.0, favourite=True, picked=True, w=w, look=1.0, smile=1.0) == 1.0
