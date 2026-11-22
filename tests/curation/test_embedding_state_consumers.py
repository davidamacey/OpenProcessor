"""No consumer builds its own ``exists`` clause on the item embedding field: a second hand-written
clause is how consumers drift apart."""

from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

_EXISTS_ON_ITEM_VECTOR = re.compile(
    r"""['"]exists['"]\s*:\s*\{\s*['"]field['"]\s*:\s*"""
    r"""(?:[\w.]*EMBEDDING_FIELD|['"]pe_embedding['"])"""
)


def test_nothing_outside_embedding_state_builds_its_own_exists_on_the_item_vector() -> None:
    offenders = []
    for root in ('src', 'scripts'):
        for path in sorted((REPO_ROOT / root).rglob('*.py')):
            if path.name == 'embedding_state.py':
                continue
            if _EXISTS_ON_ITEM_VECTOR.search(path.read_text()):
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []
