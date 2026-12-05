"""The fixed vocabulary of the memories knowledge graph (``src/domain/graph_model.py``).

Every later stage of the graph build reads these names, so the tests pin them.
"""

from __future__ import annotations

import ast
from pathlib import Path

from src.domain import graph_model as model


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


def test_the_module_imports_only_the_standard_library() -> None:
    tree = ast.parse(Path(model.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split('.')[0])
    assert imported <= {'__future__', 'typing'}
