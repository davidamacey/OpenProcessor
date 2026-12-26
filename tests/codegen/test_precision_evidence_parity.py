"""The Python check of the precision evidence takes and refuses the documents the engine's reader does.

The cases are one file, read here and by ``engine/crates/frame_engine/src/models/accuracy/tests.rs``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.codegen import _precision_rows as rules


GOLDEN = (
    Path(__file__).resolve().parents[2]
    / 'engine/crates/frame_engine/tests/golden/precision_evidence_cases.json'
)
CASES: dict[str, Any] = json.loads(GOLDEN.read_text(encoding='utf-8'))


def _parent(doc: Any, pointer: str) -> tuple[Any, Any]:
    """The container a JSON pointer's last segment is in, and that segment as its index or key."""
    *way, last = pointer.lstrip('/').split('/')
    at = doc
    for part in way:
        at = at[int(part)] if isinstance(at, list) else at[part]
    return at, int(last) if isinstance(at, list) else last


def _document(case: dict[str, Any]) -> dict[str, Any]:
    doc: dict[str, Any] = copy.deepcopy(CASES['base'])
    for op in case['patch']:
        if 'set' in op:
            at, key = _parent(doc, op['set'])
            at[key] = copy.deepcopy(op['value'])
        elif 'remove' in op:
            at, key = _parent(doc, op['remove'])
            del at[key]
        else:
            at, key = _parent(doc, op['copy'])
            at.append(copy.deepcopy(at[key]))
    return doc


@pytest.mark.parametrize('case', CASES['cases'], ids=[c['name'] for c in CASES['cases']])
def test_a_document_is_taken_or_refused_as_the_case_says(case: dict[str, Any]) -> None:
    problems = rules.file_problems(_document(case))
    if case['accept']:
        assert problems == []
    else:
        assert problems
        assert case.get('says', '') in ' | '.join(problems)
