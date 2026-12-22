"""What changed inside a Python file, by function: the finer half of ``affected_db_tests.py``.

Two versions are compared as syntax trees, so a comment, a docstring or a moved line is no change.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class Change:
    functions: frozenset[str]
    """``name`` or ``Class.name`` of each function whose signature or body differs, or that is gone."""
    added: bool
    """A function is new."""
    module_level: bool
    """Code outside the functions differs: a constant, a class field, a decorator, or a cached function (it
    runs for the first caller of a process only, so no record says who else depends on it)."""


@dataclass
class _Parts:
    functions: dict[str, str] = field(default_factory=dict)
    decorators: dict[str, str] = field(default_factory=dict)
    rest: list[str] = field(default_factory=list)


def _is_docstring(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)


def _dump(nodes: Sequence[ast.AST]) -> str:
    for node in nodes:
        for inner in ast.walk(node):
            body = getattr(inner, 'body', None)
            if isinstance(body, list):
                body[:] = [stmt for stmt in body if not _is_docstring(stmt)]
    return '\n'.join(ast.dump(node) for node in nodes)


def _take(body: list[ast.stmt], prefix: str, parts: _Parts) -> None:
    for stmt in body:
        if isinstance(stmt, ast.Import | ast.ImportFrom) or _is_docstring(stmt):
            continue  # what an import brings in is used by code that changed too
        if isinstance(stmt, ast.ClassDef):
            parts.rest.append(_dump([*stmt.bases, *stmt.decorator_list]))
            _take(stmt.body, f'{prefix}{stmt.name}.', parts)
        elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            decorators = _dump(stmt.decorator_list)
            if 'cache' in decorators:
                parts.rest.append(_dump([stmt]))
                continue
            name = f'{prefix}{stmt.name}'
            stmt.decorator_list = []
            # a property and its setter share one name
            parts.functions[name] = parts.functions.get(name, '') + _dump([stmt])
            parts.decorators[name] = parts.decorators.get(name, '') + decorators
        else:
            parts.rest.append(_dump([stmt]))


def _split(source: str) -> _Parts:
    parts = _Parts()
    _take(ast.parse(source).body, '', parts)
    return parts


def compare(old: str, new: str) -> Change:
    before, after = _split(old), _split(new)
    both = before.functions.keys() & after.functions.keys()
    return Change(
        frozenset(n for n, code in before.functions.items() if after.functions.get(n) != code),
        added=len(after.functions) > len(both),
        module_level=before.rest != after.rest
        or any(before.decorators[name] != after.decorators[name] for name in both),
    )
