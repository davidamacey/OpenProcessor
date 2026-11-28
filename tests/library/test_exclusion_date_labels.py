"""The served words of a date rule write a date month first, like every other served date."""

from __future__ import annotations

from typing import Any

import pytest

from src.services.library import exclusions


def _label(kind: str, subject: dict[str, Any]) -> str:
    row = {'subject_kind': kind, 'subject': subject, 'entity_id': None}
    return exclusions._served(row, None, {})[1]


def test_a_date_range_names_both_days_month_first() -> None:
    label = _label('date_range', {'from': '2019-06-01', 'to': '2019-06-30'})
    assert label == 'June 1, 2019 to June 30, 2019'


@pytest.mark.parametrize(
    ('subject', 'words'),
    [
        ({'month': 6, 'day': 14, 'span_days': 0}, 'June 14 every year'),
        ({'month': 6, 'day': 14, 'span_days': 3}, 'June 14 every year and the 3 days after'),
    ],
)
def test_an_annual_date_names_the_month_first(subject: dict[str, Any], words: str) -> None:
    assert _label('annual_date', subject) == words
