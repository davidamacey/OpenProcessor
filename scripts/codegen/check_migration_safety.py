#!/usr/bin/env python3
"""An unreleased migration may not hold a lock on a live table unnoticed, nor drop what the running API still reads.

``db-migrate`` runs while the previous API and its workers may still serve, so each of these is counted per revision
and must stand in the baseline with the reason it is safe:

* ``index``: ``CREATE INDEX`` without ``CONCURRENTLY`` blocks every write for as long as the build takes
  (https://www.postgresql.org/docs/18/sql-createindex.html#SQL-CREATEINDEX-CONCURRENTLY).
* ``drop``: ``DROP TABLE`` or ``DROP COLUMN``. First release the code that no longer reads it, then drop.
* ``rename``: ``RENAME TO`` or ``RENAME COLUMN``, for the same reason.
* ``not-null``: a column added ``NOT NULL`` without a default, ``SET NOT NULL``, or a changed column type: a scan or a
  rewrite of the whole table under an exclusive lock (https://www.postgresql.org/docs/18/sql-altertable.html#SQL-ALTERTABLE-NOTES).
* ``constraint``: a foreign key or check added to an existing table without ``NOT VALID``.
* ``no-lock-timeout``: a revision that alters or drops an existing table and never sets ``lock_timeout``: its wait for
  the lock stops every query that comes after it.

A table the same revision creates is exempt: nothing uses it yet. A released revision is not read: it is frozen by its
checksum (``scripts/db/released_revisions.py``), so when a release ships its lines here are stale, ``--tighten``.

The SQL is read from the string literals of the revision file and its ``schema_NNNN`` package, without the docstrings
and whatever only the downgrade uses. It cannot see SQL that a loop or a helper of
another revision's package builds, nor how large a table is: a clean run means none of these is spelled out.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterator


sys.path.insert(0, str(Path(__file__).resolve().parent))

import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]


MIGRATIONS: Final = 'src/db/migrations'
BASELINE = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'migration_safety.txt'

_I = re.IGNORECASE
_NAME = r'"?([\w.]+)"?'
_COMMENT = re.compile(r'--[^\n]*|/\*.*?\*/', re.DOTALL)
_DOWN = re.compile(r'(^|_)down(_|grade|$)', _I)
_CREATE_TABLE = re.compile(rf'\bCREATE\s+(?:\w+\s+)*TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?{_NAME}', _I)
_ALTER_TABLE = re.compile(rf'\bALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?{_NAME}', _I)
_INDEX = re.compile(
    rf'\bCREATE\s+(?:UNIQUE\s+)?INDEX\s+(?!CONCURRENTLY\b)(?:.*?)\bON\s+(?:ONLY\s+)?{_NAME}',
    _I | re.DOTALL,
)
_DROP_TABLE = re.compile(rf'\bDROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?{_NAME}', _I)
_DROP_COLUMN = re.compile(r'\bDROP\s+COLUMN\b', _I)
_RENAME = re.compile(r'\bRENAME\s+(?:COLUMN\b|TO\b)', _I)
_ADD_COLUMN = re.compile(
    r'\bADD\s+COLUMN\s+(.*?)(?=,\s*(?:ADD|ALTER|DROP|VALIDATE)\b|$)', _I | re.DOTALL
)
_SET_NOT_NULL = re.compile(r'\bSET\s+NOT\s+NULL\b', _I)
_ALTER_TYPE = re.compile(r'\bALTER\s+(?:COLUMN\s+)?"?\w+"?\s+(?:SET\s+DATA\s+)?TYPE\b', _I)
_ADD_CONSTRAINT = re.compile(
    r'\bADD\s+(?:CONSTRAINT\s+"?\w+"?\s+)?(?:FOREIGN\s+KEY|CHECK)\b.*', _I | re.DOTALL
)
_NOT_VALID = re.compile(r'\bNOT\s+VALID\b', _I)

#: Alembic operations that do the same as the SQL above -> (rule, position of the table name)
_OPERATIONS: Final = {
    'create_index': ('index', 1),
    'drop_table': ('drop', 0),
    'drop_column': ('drop', 0),
    'rename_table': ('rename', 0),
    'create_foreign_key': ('constraint', 1),
    'create_check_constraint': ('constraint', 1),
}


def _names_of(node: ast.AST) -> set[str]:
    """The names a function definition or an assignment at module level defines."""
    if isinstance(node, ast.FunctionDef):
        return {node.name}
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    return {t.id for t in targets if isinstance(t, ast.Name)}


def _uses(node: ast.AST) -> set[str]:
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return used | {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def _upgrade_nodes(trees: list[ast.AST]) -> Iterator[ast.AST]:
    """Every node of the modules but docstrings, other bare strings, and the definitions only the downgrade uses."""
    top = [n for tree in trees for n in ast.iter_child_nodes(tree)]
    down = {name for n in top for name in _names_of(n) if _DOWN.search(name)}
    while True:
        by_down = {u for n in top if _names_of(n) & down for u in _uses(n)}
        by_up = {u for n in top if not _names_of(n) & down for u in _uses(n)}
        more = {name for n in top for name in _names_of(n)} & (by_down - by_up) - down
        if not more:
            break
        down |= more
    todo = [n for n in top if not _names_of(n) & down]
    while todo:
        node = todo.pop(0)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        yield node
        if not isinstance(node, ast.JoinedStr):
            todo = [*ast.iter_child_nodes(node), *todo]


def _statements(node: ast.AST) -> list[str]:
    """The SQL statements a string literal spells; a value put into an f-string reads as ``_``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value
    elif isinstance(node, ast.JoinedStr):
        text = ''.join(
            str(part.value) if isinstance(part, ast.Constant) else ' _ ' for part in node.values
        )
    else:
        return []
    return [s for s in _COMMENT.sub(' ', text).split(';') if s.strip()]


def _table(name: str) -> str:
    return name.lower().removeprefix('public.')


def _sql_findings(statement: str, new: set[str]) -> list[str]:
    found = ['index' for m in _INDEX.finditer(statement) if _table(m[1]) not in new]
    found += ['drop' for m in _DROP_TABLE.finditer(statement) if _table(m[1]) not in new]
    altered = _ALTER_TABLE.search(statement)
    if altered is not None and _table(altered[1]) in new:
        return found
    found += ['drop'] * len(_DROP_COLUMN.findall(statement))
    found += ['rename'] * len(_RENAME.findall(statement))
    for column in _ADD_COLUMN.findall(statement):
        if re.search(r'\bNOT\s+NULL\b', column, _I) and not re.search(
            r'\bDEFAULT\b|\bGENERATED\b', column, _I
        ):
            found.append('not-null')
    found += ['not-null'] * (
        len(_SET_NOT_NULL.findall(statement)) + len(_ALTER_TYPE.findall(statement))
    )
    if (added := _ADD_CONSTRAINT.search(statement)) and not _NOT_VALID.search(added[0]):
        found.append('constraint')
    return found


def _constant(call: ast.Call, position: int) -> str:
    arg = call.args[position] if len(call.args) > position else None
    return _table(arg.value) if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else ''


def _is_true(call: ast.Call, keyword: str) -> bool:
    return any(
        k.arg == keyword and isinstance(k.value, ast.Constant) and k.value.value is True
        for k in call.keywords
    )


def _operation_findings(call: ast.Call, new: set[str]) -> list[str]:
    name = call.func.attr if isinstance(call.func, ast.Attribute) else ''
    if name not in _OPERATIONS:
        return []
    rule, position = _OPERATIONS[name]
    if _constant(call, position) in new or _is_true(call, 'postgresql_concurrently'):
        return []
    return [rule]


def findings_of(trees: list[ast.AST]) -> dict[str, int]:
    """Rule -> count for the modules of one revision."""
    nodes = list(_upgrade_nodes(trees))
    calls = [n for n in nodes if isinstance(n, ast.Call)]
    statements = [s for n in nodes for s in _statements(n)]
    new = {_table(m[1]) for s in statements for m in _CREATE_TABLE.finditer(s)}
    new |= {_constant(c, 0) for c in calls if ast.unparse(c.func) in {'Table', 'op.create_table'}}
    new.discard('')
    rules = [rule for s in statements for rule in _sql_findings(s, new)]
    rules += [rule for c in calls for rule in _operation_findings(c, new)]
    locks = bool(rules) or any(
        _table(m[1]) not in new for s in statements for m in _ALTER_TABLE.finditer(s)
    )
    if locks and not any('lock_timeout' in s for s in statements):
        rules.append('no-lock-timeout')
    return {rule: rules.count(rule) for rule in set(rules)}


def scan(root: Path) -> tuple[dict[str, int], list[str]]:
    """``({'<revision>::<rule>': count}, unreadable files)`` for every revision that is not released."""
    migrations = root / MIGRATIONS
    released = {
        line.split()[0]
        for line in (migrations / 'released_revisions.txt').read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.startswith('#')
    }
    found: dict[str, int] = {}
    broken: list[str] = []
    revisions = sorted((migrations / 'versions').glob('*.py'))
    if not revisions:
        broken.append(f'{MIGRATIONS}/versions')
    for revision in revisions:
        if revision.stem in released:
            continue
        package = migrations / f'schema_{revision.stem.split("_")[0]}'
        trees: list[ast.AST] = []
        for path in (revision, *sorted(package.rglob('*.py'))):
            try:
                trees.append(ast.parse(path.read_text(encoding='utf-8')))
            except (SyntaxError, UnicodeDecodeError):
                broken.append(path.relative_to(root).as_posix())
        for rule, count in findings_of(trees).items():
            found[f'{revision.stem}::{rule}'] = count
    return found, broken


def main(argv: list[str] | None = None) -> int:
    status: int = _baseline.run_scan_ratchet(
        argv,
        doc=__doc__,
        baseline_path=BASELINE,
        repo_root=REPO_ROOT,
        scan=scan,
        unit='risky operation(s)',
        unreadable='no revision here or not valid Python',
        failure=(
            'a migration locks a live table or drops what the running API reads: use CONCURRENTLY, NOT VALID, a '
            'default,\ndrop one release later and SET LOCAL lock_timeout; or add a baseline line with why it is safe'
        ),
    )
    return status


if __name__ == '__main__':
    raise SystemExit(main())
