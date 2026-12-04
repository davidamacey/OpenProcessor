"""Watermark evidence in stored text (chapter 12): a stock agency's name, and nothing else."""

from __future__ import annotations

import re

import pytest

from src.domain.print_watermark import STOCK_AGENCIES, watermark_pattern


PATTERN = re.compile(watermark_pattern(), re.IGNORECASE)


@pytest.mark.parametrize(
    'line',
    [
        'shutterstock',
        'SHUTTERSTOCK.COM',
        'Getty Images',
        'gettyimages',
        '© iStock',
        'alamy stock photo',
        'dreamstime.com',
        'Adobe Stock | 123456',
        '123RF',
        'Depositphotos',
    ],
)
def test_a_line_naming_a_stock_agency_is_evidence(line: str) -> None:
    assert PATTERN.search(line)


@pytest.mark.parametrize(
    'line',
    ['Welcome to Lisbon', 'EXIT', 'Café do Largo', 'stock exchange', 'Images of the city', '2019'],
)
def test_ordinary_text_in_a_photo_is_not_evidence(line: str) -> None:
    assert not PATTERN.search(line)


def test_every_listed_agency_matches_its_own_name() -> None:
    for name in STOCK_AGENCIES:
        assert PATTERN.search(name), name
