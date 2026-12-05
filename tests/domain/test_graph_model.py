"""The fixed vocabulary of the memories knowledge graph (``src/domain/graph_model.py``).

Every later stage of the graph build reads these names, so the tests pin them.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from src.domain import graph_model as model
from src.domain.graph_model import StageResult


def test_the_relation_vocabulary_is_the_planned_one() -> None:
    assert model.RELATIONS == (
        'present_at',
        'with',
        'at',
        'within',
        'member',
        'gathered_at',
        'celebrates',
        'birthday_of',
        'about',
    )
    assert model.BASES == ('located', 'estimated', 'timezone', 'inferred', 'setting')
    assert model.PLACE_KINDS == ('locality', 'admin1', 'country', 'home', 'work', 'frequent')
    assert model.AWAY_EVIDENCE == ('located', 'estimated', 'timezone')


def test_a_stage_result_counts_what_a_diff_did() -> None:
    result = StageResult(written=3, deleted=1, unchanged=7)
    assert result == StageResult(3, 1, 7)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.written = 4  # type: ignore[misc]  # the point of the test


def test_the_module_imports_only_the_standard_library() -> None:
    tree = ast.parse(Path(model.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split('.')[0])
    assert imported <= {'__future__', 'dataclasses', 'typing'}
