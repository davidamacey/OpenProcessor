"""Guard for decision R3: a library text query never uses the OR form (docs/research/hybrid_search_eval.md)."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LIBRARY_TEXT_FILES = [
    ROOT / 'src/services/library/search.py',
    ROOT / 'src/db/repos/library_search_reads.py',
    *sorted((ROOT / 'src/db/queries/library_filter').glob('*.py')),
]
BARE_TO_TSQUERY = re.compile(r'(?<![A-Za-z_])to_tsquery\s*\(')
OR_JOIN = re.compile(r"""['"]\s*\|\s*['"]""")


def find_violations(text: str) -> list[str]:
    found = []
    if BARE_TO_TSQUERY.search(text):
        found.append('to_tsquery')
    if OR_JOIN.search(text) and 'tsquery' in text:
        found.append('or-joined terms')
    return found


def test_guard_sees_the_files() -> None:
    assert len(LIBRARY_TEXT_FILES) > 5
    assert all(p.exists() for p in LIBRARY_TEXT_FILES)


def test_library_text_queries_use_the_and_form() -> None:
    bad = {
        str(p.relative_to(ROOT)): v
        for p in LIBRARY_TEXT_FILES
        if (v := find_violations(p.read_text()))
    }
    assert not bad, bad


def test_guard_catches_or_form() -> None:
    assert find_violations('q = "to_tsquery(\'simple\', :q)"') == ['to_tsquery']
    assert find_violations("tsquery = ' | '.join(words)") == ['or-joined terms']
    assert find_violations("websearch_to_tsquery('simple', :q)") == []
