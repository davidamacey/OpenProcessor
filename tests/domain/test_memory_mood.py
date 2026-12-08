"""The mood of a memory: a meaning's mood, then the holiday table, then the kind's default."""

from __future__ import annotations

import pytest

from src.domain.memory_mood import DEFAULT_MOODS, Mood, mood_of
from src.schemas.curation.library_create import MemoryKind


def test_every_memory_kind_has_a_mood() -> None:
    kinds = set(MemoryKind.__args__)  # type: ignore[attr-defined]  # a Literal
    assert set(DEFAULT_MOODS) == kinds
    assert {mood_of(k) for k in kinds} <= {'calm', 'warm', 'upbeat'}


def test_a_holiday_overrides_the_default() -> None:
    assert mood_of('holiday') == 'warm'
    assert mood_of('holiday', holiday='  New Year ') == 'upbeat'
    assert mood_of('holiday', holiday='Some local feast') == 'warm'


def test_a_meanings_mood_wins_over_the_holiday_and_the_default() -> None:
    assert mood_of('event', meaning_moods=[(0.3, 'calm')], holiday='Halloween') == 'calm'


def test_the_best_scoring_meaning_with_a_mood_decides() -> None:
    moods: list[tuple[float, Mood | None]] = [(0.2, 'upbeat'), (0.5, None), (0.4, 'calm')]
    assert mood_of('theme', meaning_moods=moods) == 'calm'
    assert mood_of('theme', meaning_moods=[(0.9, None)]) == DEFAULT_MOODS['theme']


def test_an_unknown_kind_is_refused() -> None:
    with pytest.raises(KeyError):
        mood_of('nothing')
