"""Second pass of ``check_vulture.py``: top-level names that nothing refers to.

vulture matches names globally, so it misses three kinds of dead code: a name that
only ``__all__`` or a package re-export mentions (both count as a use), and a name
that another, unrelated symbol also carries (a parameter, an attribute). This pass
resolves each reference to the module that defines the name:

* ``from <module> import name`` in a file that uses the imported name (a facade or
  ``__init__.py`` that only re-exports it, and an ``__all__`` entry, are not uses); the module
  path must be the defining module, its package, a facade that re-exports the name, or a
  sys.path import by file stem;
* ``<module alias>.name`` where the alias is an imported module;
* a load of ``name`` inside the defining module, outside the definition itself;
* a string that holds ``name`` as a word (string dispatch, dotted task names), but not
  a docstring and not ``__all__``;
* a name read off ``_`` in ``vulture_whitelist.py`` (a reviewed false positive): ``_.name`` exempts
  that name everywhere, ``_.module.name`` only the name defined in ``module.py``.

Skipped: decorated definitions (routes, tasks, fixtures, hooks), dunder names, ``test_*``
functions (pytest collects them by name), the module
logger (declared in every module by convention; an unused one is no defect) and SQLAlchemy
tables (the declarative metaclass registers the class; ``create_all`` and Alembic read it
from the registry).
"""

from __future__ import annotations

import ast
import functools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan


WHITELIST_NAME = 'vulture_whitelist.py'
#: Alembic reads the names a revision module defines; its references still count.
SKIPPED_DIRS = ('src/db/migrations',)
_WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


@dataclass
class _Module:
    path: str
    dotted: str
    defs: dict[str, tuple[int, int]] = field(default_factory=dict)
    loads: list[tuple[str, int]] = field(default_factory=list)
    imports: list[tuple[str, str]] = field(default_factory=list)
    reexports: list[tuple[str, str]] = field(default_factory=list)
    _imported: list[tuple[str, str, str]] = field(default_factory=list)
    attributes: list[tuple[str, str]] = field(default_factory=list)
    words: set[str] = field(default_factory=set)
    is_init: bool = False


def _dotted(path: str) -> str:
    parts = path[:-3].split('/')
    if parts[-1] == '__init__':
        parts = parts[:-1]
    return '.'.join(parts)


def _chain(node: ast.expr) -> str | None:
    names: list[str] = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    names.append(node.id)
    return '.'.join(reversed(names))


def _span(node: ast.stmt) -> tuple[int, int]:
    return node.lineno, node.end_lineno or node.lineno


_LOGGER_NAMES = frozenset({'logger', 'log', 'LOG', 'LOGGER'})


def _is_table(node: ast.ClassDef) -> bool:
    declared = any(
        isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == '__tablename__' for t in stmt.targets)
        for stmt in node.body
    )
    return declared or any(isinstance(b, ast.Name) and b.id == 'Base' for b in node.bases)


def _definitions(tree: ast.Module) -> dict[str, tuple[int, int]]:
    defs: dict[str, tuple[int, int]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if not stmt.decorator_list and not (isinstance(stmt, ast.ClassDef) and _is_table(stmt)):
                defs[stmt.name] = _span(stmt)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    defs[target.id] = _span(stmt)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defs[stmt.target.id] = _span(stmt)
    return {
        n: s
        for n, s in defs.items()
        if n not in _LOGGER_NAMES
        and not n.startswith('test_')
        and not (n.startswith('__') and n.endswith('__'))
    }


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def _all_ids(tree: ast.Module) -> set[int]:
    ids: set[int] = set()
    for stmt in tree.body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else []
        if isinstance(stmt, ast.AnnAssign | ast.AugAssign):
            targets = [stmt.target]
        if any(isinstance(t, ast.Name) and t.id == '__all__' for t in targets):
            ids.update(id(n) for n in ast.walk(stmt))
    return ids


def _all_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for stmt in tree.body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else []
        if isinstance(stmt, ast.AnnAssign | ast.AugAssign):
            targets = [stmt.target]
        if any(isinstance(t, ast.Name) and t.id == '__all__' for t in targets):
            names.update(
                n.value
                for n in ast.walk(stmt)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            )
    return names


def _resolve(module: _Module, node: ast.ImportFrom) -> str:
    base = node.module or ''
    if not node.level:
        return base
    parts = module.dotted.split('.')
    if not module.is_init:
        parts = parts[:-1]
    parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
    return '.'.join([*parts, *([base] if base else [])])


def _scan(path: str, source: str) -> _Module | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    module = _Module(path, _dotted(path), is_init=path.endswith('/__init__.py'))
    module.defs = _definitions(tree)
    skip_strings = _docstring_ids(tree) | _all_ids(tree)
    exported = _all_names(tree)
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            module.loads.append((node.id, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            target = _resolve(module, node)
            for alias in node.names:
                if (alias.asname or alias.name) in exported:
                    module.reexports.append((target, alias.name))
                module._imported.append((target, alias.name, alias.asname or alias.name))
                aliases[alias.asname or alias.name] = f'{target}.{alias.name}'
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split('.')[0]] = (
                    alias.name if alias.asname else alias.name.split('.')[0]
                )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip_strings
        ):
            module.words.update(_WORD.findall(node.value))
    loaded = {name for name, _ in module.loads} | module.words
    module.imports = [(t, n) for t, n, local in module._imported if local in loaded]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = _chain(node.value)
            if chain is not None:
                head, _, rest = chain.partition('.')
                resolved = aliases.get(head, head)
                module.attributes.append((f'{resolved}.{rest}' if rest else resolved, node.attr))
    return module


def _path_names(path: str, home: str) -> bool:
    """``path`` (an import source or an attribute base) names the module ``home``, its package, or
    (a sys.path import) its file stem."""
    if path in (home, home.rpartition('.')[0]):
        return True
    return path.rpartition('.')[2] == home.rpartition('.')[2]


def _whitelisted(modules: list[_Module]) -> set[str]:
    """``name`` for ``_.name`` and ``module.name`` for ``_.module.name``."""
    return {
        attr if target == '_' else f'{target.removeprefix("_.")}.{attr}'
        for module in modules
        if module.path.endswith(WHITELIST_NAME)
        for target, attr in module.attributes
        if target == '_' or target.startswith('_.')
    }


def _scan_file(root: Path, rel: str) -> _Module | None:
    return _scan(rel, (root / rel).read_text(encoding='utf-8'))


def unreferenced(root: Path, targets: tuple[str, ...], excluded: str) -> dict[str, int]:
    """``path::unreferenced name`` -> 1 for every top-level name nothing refers to."""
    rels = [
        rel
        for target in targets
        for file in sorted((root / target).rglob('*.py'))
        if not (rel := file.relative_to(root).as_posix()).startswith(excluded)
    ]
    modules: list[_Module] = []
    for scanned in _ast_scan.map_files(functools.partial(_scan_file, root), rels):
        if scanned is not None:
            if scanned.path.startswith(SKIPPED_DIRS):
                scanned.defs = {}
            modules.append(scanned)
    reviewed = _whitelisted(modules)
    index = _Index(modules)
    found: dict[str, int] = {}
    for owner in modules:
        if owner.path.endswith(WHITELIST_NAME):
            continue
        loaded: dict[str, list[int]] = {}
        for load, line in owner.loads:
            loaded.setdefault(load, []).append(line)
        for name, (start, end) in owner.defs.items():
            stem = owner.dotted.rpartition('.')[2]
            if name in reviewed or f'{stem}.{name}' in reviewed or name in index.words:
                continue
            if any(not start <= line <= end for line in loaded.get(name, ())):
                continue
            if index.referenced(name, owner):
                continue
            found[f'{owner.path}::unreferenced {name}'] = 1
    return found


class _Index:
    """Every import, re-export and attribute read of the scanned trees, keyed by the name it reads."""

    def __init__(self, modules: list[_Module]) -> None:
        self.words: set[str] = set()
        self.imports: dict[str, list[str]] = {}
        self.attributes: dict[str, list[str]] = {}
        self.reexports: dict[str, list[tuple[str, str]]] = {}
        for module in modules:
            self.words |= module.words
            for source, name in module.imports:
                self.imports.setdefault(name, []).append(source)
            for target, attr in module.attributes:
                self.attributes.setdefault(attr, []).append(target)
            for target, name in module.reexports:
                self.reexports.setdefault(name, []).append((module.dotted, target))

    def referenced(self, name: str, owner: _Module) -> bool:
        """Is ``name`` read through its module, or through a facade that re-exports it?"""
        homes = [owner.dotted]
        homes += [
            f for f, target in self.reexports.get(name, ()) if _path_names(target, owner.dotted)
        ]
        return any(
            _path_names(path, home)
            for home in homes
            for path in (*self.imports.get(name, ()), *self.attributes.get(name, ()))
        )
