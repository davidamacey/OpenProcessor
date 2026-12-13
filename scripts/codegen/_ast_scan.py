"""Shared helpers of the guards that read tracked Python files with ``ast`` (see ``_baseline.py``)."""

from __future__ import annotations

import ast
import subprocess
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


def tracked_files(repo_root: Path) -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z'], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.split('\0') if p]


def docstring_ids(tree: ast.AST) -> set[int]:
    """``id()`` of every docstring constant in the module."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                found.add(id(body[0].value))
    return found


def string_text(node: ast.expr) -> str | None:
    """The text of a string constant or an f-string (``{}`` for each formatted value)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return ''.join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else '{}'
            for part in node.values
        )
    return None


def import_origins(tree: ast.AST, module: str = '') -> dict[str, str]:
    """Local name -> dotted origin from the module's imports (also those under ``TYPE_CHECKING``).

    ``module`` is the dotted name of the file itself, to resolve relative imports."""
    names: dict[str, str] = {}
    package = module.split('.')[:-1] if module else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names[alias.asname or alias.name.split('.')[0]] = (
                    alias.name if alias.asname else alias.name.split('.')[0]
                )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1] if node.level > 1 else package
                prefix = '.'.join([*base, *([node.module] if node.module else [])])
            else:
                prefix = node.module or ''
            if not prefix:
                continue
            for alias in node.names:
                names[alias.asname or alias.name] = f'{prefix}.{alias.name}'
    return names


def dotted(node: ast.expr, origins: dict[str, str]) -> str | None:
    """The dotted origin of ``name`` or ``name.a.b``, ``None`` for anything else."""
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in origins:
        return None
    return '.'.join([origins[node.id], *reversed(attrs)])
