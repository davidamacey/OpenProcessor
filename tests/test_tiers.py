"""The tier rule of ``tests/_tiers.py``: a test of a tier marker is deselected unless ``-m`` asks for the marker."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from _tiers import asked_for, deselect_unless_asked


class _Item:
    def __init__(self, name: str, *markers: str) -> None:
        self.name = name
        self._markers = set(markers)

    def get_closest_marker(self, name: str) -> object | None:
        return object() if name in self._markers else None


def _config(expression: str, deselected: list[Any]) -> Any:
    return SimpleNamespace(
        getoption=lambda option: expression if option == 'markexpr' else None,
        hook=SimpleNamespace(pytest_deselected=lambda items: deselected.extend(items)),
    )


@pytest.mark.parametrize(
    ('expression', 'asked'),
    [
        ('export', True),
        ('export and not slow', True),
        ('not live and export', True),
        ('not export', False),
        ('not live and not families and not db and not native and not differential', False),
        ('', False),
        ('exports', False),
        ('events_server', False),
    ],
)
def test_a_marker_is_asked_for_only_when_the_expression_names_it_without_not(
    expression: str, asked: bool
) -> None:
    assert asked_for(expression, 'export') is asked


def test_the_tier_tests_leave_the_run_as_deselected_not_skipped() -> None:
    items = [_Item('a', 'export'), _Item('b'), _Item('c', 'export', 'slow')]
    dropped: list[Any] = []
    deselect_unless_asked(_config('not live', dropped), items, 'export')
    assert [i.name for i in items] == ['b']
    assert [i.name for i in dropped] == ['a', 'c']


def test_the_tier_tests_stay_when_the_expression_asks_for_them() -> None:
    items = [_Item('a', 'export'), _Item('b')]
    dropped: list[Any] = []
    deselect_unless_asked(_config('export', dropped), items, 'export')
    assert [i.name for i in items] == ['a', 'b']
    assert dropped == []


def test_another_tier_marker_is_left_alone() -> None:
    items = [_Item('a', 'image'), _Item('b', 'export')]
    dropped: list[Any] = []
    deselect_unless_asked(_config('', dropped), items, 'export')
    assert [i.name for i in items] == ['a']
