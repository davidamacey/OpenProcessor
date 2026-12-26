"""A test double of a class registry entry has every field of the real one.

A double that keeps only the fields the code read on the day it was written fails, or passes without
checking anything, once the code reads another. A test uses a real entry (``class_entry`` in
``tests/_class_registry_fake.py``, or ``InMemoryRegistry``); a hand-kept one has every field of
``RegistryClassEntry``.

A double is a class, or a ``SimpleNamespace``, under ``tests/`` that holds ``class_name`` and nothing a
class entry (stored or served) does not have. A row of an item or a box holds more, so it is not one.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from _scan import REPO_ROOT, parsed, spelling

from src.domain.class_registry import RegistryClassEntry
from src.routers.curation._class_models import ClassEntry


if TYPE_CHECKING:
    from collections.abc import Iterator


ENTRY_FIELDS = frozenset(RegistryClassEntry.model_fields)
CLASS_SHAPE = ENTRY_FIELDS | frozenset(ClassEntry.model_fields)


def _class_attributes(node: ast.ClassDef) -> set[str]:
    """The names a class declares, assigns in its body, or sets on ``self`` in ``__init__``."""
    names: set[str] = set()
    for statement in node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            names.add(statement.target.id)
        elif isinstance(statement, ast.Assign):
            names.update(t.id for t in statement.targets if isinstance(t, ast.Name))
        elif isinstance(statement, ast.FunctionDef) and statement.name == '__init__':
            names.update(
                sub.attr
                for sub in ast.walk(statement)
                if isinstance(sub, ast.Attribute)
                and isinstance(sub.ctx, ast.Store)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == 'self'
            )
    return names


def _shapes(tree: ast.Module) -> Iterator[tuple[int, set[str]]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            yield node.lineno, _class_attributes(node)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
            if name == 'SimpleNamespace':
                yield node.lineno, {k.arg for k in node.keywords if k.arg}


def incomplete_doubles(tree: ast.Module) -> list[tuple[int, list[str]]]:
    """``(line, the fields it lacks)`` of every class-entry double that lacks one."""
    return sorted(
        (line, sorted(ENTRY_FIELDS - names))
        for line, names in _shapes(tree)
        if 'class_name' in names and names <= CLASS_SHAPE and ENTRY_FIELDS - names
    )


def test_a_planted_double_is_found_with_what_it_lacks() -> None:
    planted = (
        'class _Entry:\n'
        '    def __init__(self, class_id, class_name):\n'
        '        self.class_id, self.class_name, self.deprecated = class_id, class_name, False\n'
        '@dataclass\n'
        'class _Cls:\n'
        '    class_id: int\n'
        '    class_name: str\n'
        "row = SimpleNamespace(class_name='car', group='region')\n"
    )
    found = dict(incomplete_doubles(ast.parse(planted)))
    assert set(found) == {1, 5, 8}
    assert {'merged_into', 'former_names'} <= set(found[1])
    assert 'class_id' in found[8]


def test_rows_and_complete_doubles_are_not_flagged() -> None:
    every_field = ', '.join(f'{name}=None' for name in sorted(ENTRY_FIELDS))
    planted = (
        f'entry = SimpleNamespace({every_field})\n'
        "item = SimpleNamespace(class_id=1, class_name='car', crop_id='c1')\n"
        "profile = SimpleNamespace(region_class_name='wheel')\n"
    )
    assert incomplete_doubles(ast.parse(planted)) == []


def test_no_class_entry_double_in_the_tests_lacks_a_field() -> None:
    offenders = [
        f'{path.relative_to(REPO_ROOT)}:{line} lacks {", ".join(missing)}'
        for path in spelling('class_name', 'tests')
        for line, missing in incomplete_doubles(parsed(path))
    ]
    assert offenders == [], (
        'use class_entry() or InMemoryRegistry (tests/_class_registry_fake.py):\n'
        + '\n'.join(offenders)
    )
