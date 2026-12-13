"""A released revision is self-contained: it imports no application code from outside ``src.db.migrations``.

Alembic's documentation recommends "to at least ensure the definition of a table is self-contained within the migration
script" (https://alembic.sqlalchemy.org/en/latest/ops.html, ``Operations.execute``): an imported module changes with the
application while an install that ran the revision keeps the schema it made, and a fresh install builds a schema the
release never had (v0.8.0 grew closed lists that revisions 0004, 0019 and 0031 built from the live models).

The checksum of ``released_revisions.txt`` covers the revision, the ``src.db.migrations`` modules it reaches and the
``.sql`` files beside them. It cannot see anything read from outside, so this test fails on:

* an import of ``src.*`` (or ``scripts.*``) code outside ``src.db.migrations`` in the revision or a module it reaches,
  unless the import is inside ``if TYPE_CHECKING:`` or listed in :data:`ALLOWED` with its reason;
* a dynamic import (``importlib.import_module``, ``__import__``) of such a module;
* a file path that is not built from ``__file__`` or that climbs out of the directory with ``parents``.

The values a revision needs are written out in its package (``values.py``, ``access.py``, ``backup_policy.py``,
``job_states.py``), the statement generators and SQL files are copies of the v0.7.0 ones (``schema_0019g/size_counters.py``,
``schema_0039/phone_marks.py``, ``schema_0022/search_copy.py``, ``schema_0011/txt_search_v070.sql``).
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest

from scripts.db import released_revisions as released


if TYPE_CHECKING:
    from pathlib import Path


INSIDE = 'src.db.migrations'
OUTSIDE_ROOTS = ('src', 'scripts')
READ_CALLS = frozenset({'read_text', 'read_bytes', 'open'})

ALLOWED: dict[tuple[str, str], str] = {
    ('src/db/migrations/vector_owner.py', 'src.config.database'): (
        'how the runner reaches the database today (connect timeout, host, password file, pooler): connection '
        'plumbing that must follow the deployment, not a definition of any table, index or function'
    ),
    ('src/db/migrations/vector_owner.py', 'src.db.engine'): (
        'database_url builds the connection URL of the op_vector login from the runner settings: the same '
        'connection plumbing, nothing a revision creates'
    ),
}
"""``(file, imported module)`` -> why a released revision may import it. Keep this short: a list, pattern, bound,
generator or file a revision needs is written out in its package instead."""


def _is_type_checking(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING') or (
        isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'
    )


def _outside(module: str) -> bool:
    root = module.split('.', maxsplit=1)[0]
    return root in OUTSIDE_ROOTS and module != INSIDE and not module.startswith(f'{INSIDE}.')


def _runtime_nodes(tree: ast.AST):
    """Every node that runs: the body of ``if TYPE_CHECKING:`` is only seen by type checkers."""
    stack = [tree]
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(node, ast.If) and _is_type_checking(node) and child in node.body:
                continue
            stack.append(child)


def violations(source: str, name: str) -> list[str]:
    """What breaks the rule in one module's source; ``name`` is its path relative to the repository."""
    found: list[str] = []
    for node in _runtime_nodes(ast.parse(source, filename=name)):
        if isinstance(node, ast.Import):
            found.extend(
                f'{name}:{node.lineno} imports {alias.name}'
                for alias in node.names
                if _outside(alias.name) and (name, alias.name) not in ALLOWED
            )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if node.level == 0 and _outside(module) and (name, module) not in ALLOWED:
                found.append(f'{name}:{node.lineno} imports from {module}')
        elif isinstance(node, ast.Attribute) and node.attr == 'parents':
            found.append(f'{name}:{node.lineno} climbs out of its directory with .parents')
        elif isinstance(node, ast.Call):
            found.extend(_call_problems(node, source, name))
    return found


def _call_problems(node: ast.Call, source: str, name: str) -> list[str]:
    func = ast.unparse(node.func)
    segment = ast.get_source_segment(source, node) or ''
    if func in {'importlib.import_module', 'import_module', '__import__'}:
        arg = node.args[0] if node.args else None
        target = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None
        if target is None or _outside(target):
            return [f'{name}:{node.lineno} imports {target or "a computed module"} at run time']
    if func in {'Path', 'PurePath', 'pathlib.Path'} and '__file__' not in segment:
        return [f'{name}:{node.lineno} builds a path that is not relative to __file__: {segment}']
    if func.rsplit('.', 1)[-1] in READ_CALLS and isinstance(node.func, ast.Name):
        return [f'{name}:{node.lineno} opens a file the rule cannot place: {segment}']
    return []


def _closure() -> list[Path]:
    paths = {
        path
        for revision in released.read_released()
        for path in released.files_of(revision)
        if path.suffix == '.py'
    }
    return sorted(paths)


def test_a_released_revision_reads_nothing_from_live_application_code() -> None:
    found = [
        problem
        for path in _closure()
        for problem in violations(
            path.read_text(encoding='utf-8'), path.relative_to(released.REPO_ROOT).as_posix()
        )
    ]
    assert not found, (
        'a released revision must be self-contained: write the value, statement or file into its own package '
        '(or, for plumbing that must follow the deployment, add it to ALLOWED with its reason):\n'
        + '\n'.join(found)
    )


def test_every_allowed_import_is_used_by_a_released_revision() -> None:
    reached = {path.relative_to(released.REPO_ROOT).as_posix() for path in _closure()}
    unused = sorted(key for key in ALLOWED if key[0] not in reached)
    assert not unused, f'the allow-list names modules no released revision reaches: {unused}'
    for (name, module), reason in ALLOWED.items():
        source = (released.REPO_ROOT / name).read_text(encoding='utf-8')
        assert f'from {module} import' in source or f'import {module}' in source, (name, module)
        assert len(reason) > 40, f'say why {name} may import {module}'


@pytest.mark.parametrize(
    'source',
    [
        'from src.db.models.library import PLAYABLE_MODES\n',
        'from src.domain import access\n',
        'import src.config.database\n',
        'from scripts.db import migrate\n',
        'import importlib\nx = importlib.import_module("src.db.models.photos")\n',
        'import importlib\nx = importlib.import_module(name)\n',
        'from pathlib import Path\nSQL = Path(__file__).resolve().parents[2] / "sql" / "x.sql"\n',
        'from pathlib import Path\nSQL = Path("/etc/x.sql")\n',
    ],
)
def test_the_scan_refuses_what_the_rule_forbids(source: str) -> None:
    assert violations(source, 'src/db/migrations/versions/0099_example.py')


@pytest.mark.parametrize(
    'source',
    [
        'from src.db.migrations.schema_0010.ddl import closed_set\n',
        'from src.db.migrations import concurrent\n',
        'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from src.config.database import DatabaseSettings\n',
        'from pathlib import Path\nSQL = Path(__file__).with_name("x.sql")\n',
        'import importlib\nx = importlib.import_module("src.db.migrations.versions.0007_region_text")\n',
    ],
)
def test_the_scan_accepts_what_the_rule_allows(source: str) -> None:
    assert not violations(source, 'src/db/migrations/versions/0099_example.py')
