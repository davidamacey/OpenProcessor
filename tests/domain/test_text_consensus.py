"""The reader consensus lives in the domain and runs on plain values (15a Q12)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.domain import text_consensus as tc
from src.services.detection import region_text


@dataclass(frozen=True)
class _Ocr:
    text: str | None
    raw: str
    confidence: float | None = 0.8
    char_min: float | None = None


class _Rules:
    """Rejects readings that contain a question mark."""

    def invalid_reason(self, text: str | None) -> str | None:
        return 'placeholder' if text and '?' in text else None


READER = tc.Reader('rec', '1')
NORMALIZER = tc.TextNormalizer(uppercase=True, charset='[A-Z0-9]')


def _resolve(mode: str, vlm: str | None, ocr: _Ocr | None) -> dict:
    return tc.resolve_region_text(
        mode,
        vlm_text=vlm,
        vlm_confidence='high' if vlm else None,
        vlm_engine='vlm-1',
        ocr=ocr,
        ocr_reader=READER,
        normalizer=NORMALIZER,
        confusables={'O': '0'},
        rules=_Rules(),
    )


@pytest.mark.parametrize(
    ('mode', 'vlm', 'ocr', 'choice', 'source', 'text'),
    [
        ('vlm', 'AB1', _Ocr('AB1', 'AB1'), tc.TEXT_CHOICE_AGREE, tc.TEXT_SOURCE_VLM, 'AB1'),
        ('vlm', 'AB1', _Ocr('AB2', 'AB2'), tc.TEXT_CHOICE_VLM_PREFERRED, 'vlm', 'AB1'),
        ('ocr', 'AB1', _Ocr('AB2', 'AB2'), tc.TEXT_CHOICE_OCR_MODE, 'ocr', 'AB2'),
        ('vlm_then_ocr', '??', _Ocr('AB2', 'AB2'), tc.TEXT_CHOICE_VLM_INVALID, 'ocr', 'AB2'),
        ('both', 'AB1', None, tc.TEXT_CHOICE_VLM_ONLY, 'vlm', 'AB1'),
        ('both', None, _Ocr('AB2', 'AB2'), tc.TEXT_CHOICE_OCR_ONLY, 'ocr', 'AB2'),
        ('both', '??', _Ocr('X?', 'X?'), tc.TEXT_CHOICE_NONE, None, None),
    ],
)
def test_the_chosen_reading_follows_the_mode_and_the_rules(
    mode: str, vlm: str | None, ocr: _Ocr | None, choice: str, source: str | None, text: str | None
) -> None:
    out = _resolve(mode, vlm, ocr)
    assert out.get('text_choice') == choice
    assert out.get('text_source') == source
    assert out.get('text') == text


def test_a_text_free_mode_resolves_to_nothing() -> None:
    assert _resolve('none', 'AB1', _Ocr('AB1', 'AB1')) == {}


def test_an_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown text_reader'):
        _resolve('sideways', 'AB1', None)


def test_the_consensus_exists_once() -> None:
    assert not hasattr(region_text, 'resolve_region_text')
    imported = {
        node.module
        for node in ast.walk(ast.parse(Path(tc.__file__).read_text()))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any(m.startswith(('src.services', 'src.db', 'src.routers')) for m in imported)
