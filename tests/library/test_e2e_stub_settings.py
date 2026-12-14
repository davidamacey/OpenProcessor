"""A hand-written settings payload of the stubbed e2e suite carries the search-language fields the page reads.

The Settings screen maps over ``search_languages`` and ``search_language_options``, so a stub that serves
``/library/settings`` without them crashes the page instead of showing the served defaults. The check reads the
stubs' syntax trees: a dict literal with the key ``questions`` is a library-settings payload.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


STUBS = Path(__file__).resolve().parents[2] / 'frontend' / 'e2e' / 'stubbed' / 'library'
SEARCH_FIELDS = frozenset({'search_languages', 'search_language_options', 'search_translation'})


def _settings_payloads() -> list[tuple[str, int, set[str]]]:
    found = []
    for path in sorted(STUBS.glob('*.py')):
        text = path.read_text(encoding='utf-8')
        if 'questions' not in text or 'vlm_titles' not in text:  # the keys are literal strings
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.Dict):
                continue
            keys = {
                k.value
                for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            if 'questions' in keys and 'vlm_titles' in keys:
                found.append((path.name, node.lineno, keys))
    return found


def test_the_stubs_hold_hand_written_settings_payloads() -> None:
    assert _settings_payloads()


@pytest.mark.parametrize(
    ('stub', 'line', 'keys'), _settings_payloads(), ids=lambda v: v if isinstance(v, str) else ''
)
def test_every_payload_has_the_search_language_fields(stub: str, line: int, keys: set[str]) -> None:
    assert keys >= SEARCH_FIELDS, f'{stub}:{line} lacks {sorted(SEARCH_FIELDS - keys)}'
