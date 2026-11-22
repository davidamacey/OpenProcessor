"""Searchable per-item text: stored lines/tokens, the wire key, ``?item_text=``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from curation.crops_route_fakes import BASE, Scripted, refusing_client, scripted_client
from src.services.detection.region_text import OcrLine


if TYPE_CHECKING:
    import pytest


LINES = [
    OcrLine('ABC-1234', (0.30, 0.60, 0.55, 0.70), 0.93),
    OcrLine('Smith Motors', (0.28, 0.72, 0.58, 0.76), 0.81),
    OcrLine('F150', (0.10, 0.20, 0.20, 0.26), 0.66),
    OcrLine('~~', (0.5, 0.5, 0.6, 0.6), 0.9),
    OcrLine('blurry', (0.7, 0.1, 0.8, 0.2), 0.3),
]


def test_an_item_text_with_no_letter_or_digit_is_a_400_before_any_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = refusing_client(monkeypatch).get(f'{BASE}/crops', params={'item_text': ' -- '})
    assert r.status_code == 400, r.text
    assert 'item_text must contain a letter or digit' in r.json()['detail']


def test_no_item_text_param_is_no_item_text_constraint(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Scripted()
    r = scripted_client(monkeypatch, script).get(f'{BASE}/crops')
    assert r.status_code == 200, r.text
    assert script.page_calls[-1]['filter'].item_text is None
