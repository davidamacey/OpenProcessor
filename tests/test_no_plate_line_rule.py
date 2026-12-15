"""Plate settings never limit copy text or the word search (plan 15b, owner decision of 12 December 2026).

A guard over ``src/`` outside the released migrations: no module names a rule that holds a copy-text line back for
lying on a plate box, hides plate text from the word search, or passes a plate flag to it. It keeps that rule from
coming back by a side door.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from _scan import sources, text as source_text


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
MIGRATIONS = SRC / 'db' / 'migrations'
GONE_NAMES = (
    'line_on_box',
    'LINE_ON_BOX',
    'lines_hidden',
    'plate_text_searchable',
    'op_search_doc',
    'op_search_query',
    'search_plates',
    'PLATE_TEXT_WEIGHT',
    'scrub_marked_lines',
    'remove_lines_on_boxes',
    'drop_overlapping_lines',
)
GONE_FILES = ('src/db/repos/line_on_box.py', 'src/services/curation/plate_text_scrub.py')


def _sources() -> list[Path]:
    return [p for p in sources(SRC) if MIGRATIONS not in p.parents]


@pytest.mark.parametrize('name', GONE_NAMES)
def test_no_module_outside_the_migrations_names_the_removed_rule(name: str) -> None:
    pattern = re.compile(rf'\b{re.escape(name)}\b')
    found = [str(p.relative_to(ROOT)) for p in _sources() if pattern.search(source_text(p))]
    assert found == []


@pytest.mark.parametrize('path', GONE_FILES)
def test_the_removed_modules_do_not_exist(path: str) -> None:
    assert not (ROOT / path).exists()
