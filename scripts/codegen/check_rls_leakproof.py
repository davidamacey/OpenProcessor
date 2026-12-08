#!/usr/bin/env python3
"""Pre-commit guard: no SQL qual under ``src/db`` that row-level security keeps from an index.

Every project-owned table has row-level security forced. A policy qual is a security barrier, and
PostgreSQL pushes a user qual below it, or lets it be an index condition, only when every function
and operator in it is ``LEAKPROOF``
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html, https://www.postgresql.org/docs/18/sql-createfunction.html).
A qual that is not becomes a filter over a scan. Two shapes did that in this tree:

* ``timestamp +/- interval`` and ``make_interval(...)`` over a column or an outer alias: the
  arithmetic is not leakproof. Compute the bounds once (a ``MATERIALIZED`` CTE, a select list read
  by plain comparisons, or bound parameters) and compare the column to them. ``now() - interval``
  has no column in it and is not flagged.
* A row comparison keyset ``(a, b) > (:a, :b)``: the planner checks the comparison operator of each
  column pair, so it is an index condition only if every column's type has leakproof ordering
  operators. On PostgreSQL 18 ``bigint``, ``integer``, ``timestamp``, ``timestamptz``, ``date``,
  ``uuid``, ``real``, ``double precision``, ``boolean``, ``text`` and ``xid8`` do, ``numeric`` does not
  (``tests/db/test_leakproof_operators.py`` reads the catalog). A keyset over more columns than the
  index holds can also be estimated at a single row, which turns a ``LIMIT`` page into a scan of
  the table (the clean-up page after a cursor). Write a page after a cursor as
  ``a >= :a AND (a > :a OR b > :b)`` over the index's own columns so the leading columns are an
  index range and the rest is the exact position (``src/db/queries/keyset.py``).

Read with ``ast``: the string constants of a module (an f-string's text with ``{}`` for its
values), never a docstring or a comment, and ``tuple_(..) < tuple_(..)`` comparisons of
SQLAlchemy. A use that is safe (a table with no policy, or every column of a leakproof type, its plan test naming the index) lives
in ``baselines/rls_leakproof.txt`` (``path (shape)<TAB>count<TAB>reason``) and the baseline only
shrinks (see ``_baseline.py``). Migrations (DDL and ``SECURITY DEFINER`` bodies, which bypass the
policy) and the ORM models are out of scope.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'rls_leakproof.txt'

SCOPE = ('src/db/',)
OUT_OF_SCOPE = ('src/db/migrations/', 'src/db/models/')

SHAPE_ROW = 'row comparison'
SHAPE_INTERVAL = 'interval arithmetic'

_OPERAND = r'[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?'
_ROW_COMPARE = re.compile(
    rf'\(\s*{_OPERAND}(?:\s*,\s*{_OPERAND})+\s*\)\s*(?:<=|>=|<|>)\s*\('  # (a, b) > (...)
    r'|\(\s*\{\}\s*\)\s*(?:<=|>=|<|>|\{\})\s*\(\s*\{\}\s*\)'  # a built one: ({}) {} ({})
    rf'|\bROW\(\s*{_OPERAND}(?:\s*,\s*{_OPERAND})+\s*\)\s*(?:<=|>=|<|>)'
)
_INTERVAL_RHS = (
    r"(?:make_interval\s*\(|make_timestamp\s*\(|interval\s*'|CAST\s*\(\s*[:{][^)]*\s+AS\s+interval)"
)
# a column or alias.column, then +/-, then an interval: ``seen_at - make_interval(..)``
_COLUMN_ARITHMETIC = re.compile(rf'(?<![\w.:])({_OPERAND})\s*[-+]\s*{_INTERVAL_RHS}', re.IGNORECASE)
# ``<expr>) +/- interval``: read back to the opening parenthesis to see whether a column is inside
_CALL_ARITHMETIC = re.compile(rf'\)\s*[-+]\s*{_INTERVAL_RHS}', re.IGNORECASE)
_KEYWORDS = frozenset({'now', 'current_timestamp', 'clock_timestamp', 'statement_timestamp'})
_COLUMN_TOKEN = re.compile(r'(?<![\w.:{])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?(?![\w(])')
_NOT_COLUMNS = frozenset(
    {'AS', 'CAST', 'timestamp', 'timestamptz', 'date', 'double', 'precision', 'text', 'interval'}
    | _KEYWORDS
)


def tracked_files(repo_root: Path) -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z'], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.split('\0') if p]


def _docstrings(tree: ast.AST) -> set[int]:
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


def _text(node: ast.expr) -> str | None:
    """The text of a string constant or an f-string (``{}`` for each formatted value)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return ''.join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else '{}'
            for part in node.values
        )
    return None


def _column_inside(text: str, close: int) -> bool:
    """Whether the parenthesised expression closing at ``text[close]`` holds a column reference."""
    depth = 0
    for i in range(close, -1, -1):
        if text[i] == ')':
            depth += 1
        elif text[i] == '(':
            depth -= 1
            if depth == 0:
                inside = re.sub(r"'[^']*'", '', text[i + 1 : close])
                return any(
                    m.group(0) not in _NOT_COLUMNS and not m.group(0).isdigit()
                    for m in _COLUMN_TOKEN.finditer(inside)
                    if not m.group(0).startswith(':')
                )
    return False


def _aliased(text: str, start: int) -> bool:
    """Whether the interval expression that starts at ``text[start]`` ends in ``AS name``: a value
    computed in a select list (a CTE or a lateral subquery whose output a qual then compares as a
    plain column), not a qual."""
    paren = text.find('(', start)
    quote = text.find("'", start)
    if paren != -1 and (quote == -1 or paren < quote):
        depth = 0
        for i in range(paren, len(text)):
            depth += (text[i] == '(') - (text[i] == ')')
            if depth == 0:
                end = i + 1
                break
        else:
            return False
    else:
        close = text.find("'", quote + 1)
        end = len(text) if close == -1 else close + 1
    return re.match(r'\s+AS\s+\w', text[end:], re.IGNORECASE) is not None


def _interval_hits(text: str) -> int:
    hits = 0
    for m in _COLUMN_ARITHMETIC.finditer(text):
        if m.group(1).lower() not in _KEYWORDS and not _aliased(text, m.end(1)):
            hits += 1
    for m in _CALL_ARITHMETIC.finditer(text):
        if _column_inside(text, m.start()) and not _aliased(text, m.start() + 1):
            hits += 1
    return hits


def _tuple_compare(node: ast.Compare) -> bool:
    """``tuple_(a, b) < tuple_(x, y)`` of SQLAlchemy."""

    def is_tuple(side: ast.expr) -> bool:
        if not isinstance(side, ast.Call):
            return False
        func = side.func
        return (isinstance(func, ast.Name) and func.id == 'tuple_') or (
            isinstance(func, ast.Attribute) and func.attr == 'tuple_'
        )

    return all(isinstance(op, ast.Lt | ast.LtE | ast.Gt | ast.GtE) for op in node.ops) and (
        is_tuple(node.left) or any(is_tuple(c) for c in node.comparators)
    )


def count_shapes(source: str, filename: str = '<src>') -> dict[str, int]:
    """``{shape: uses}`` of one module's source."""
    tree = ast.parse(source, filename=filename)
    skip = _docstrings(tree)
    # an f-string's constant parts are strings of their own inside the JoinedStr: read the whole
    inside_joined = {
        id(part) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for part in n.values
    }
    rows = intervals = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and _tuple_compare(node):
            rows += 1
        if not isinstance(node, ast.Constant | ast.JoinedStr):
            continue
        if id(node) in skip or id(node) in inside_joined:
            continue
        text = _text(node)
        if text is None:
            continue
        rows += len(_ROW_COMPARE.findall(text))
        intervals += _interval_hits(text)
    return {k: v for k, v in ((SHAPE_ROW, rows), (SHAPE_INTERVAL, intervals)) if v}


def scan(repo_root: Path, files: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Return ``({"path (shape)": uses}, unreadable files)``."""
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in files if files is not None else tracked_files(repo_root):
        if not (rel.endswith('.py') and rel.startswith(SCOPE)) or rel.startswith(OUT_OF_SCOPE):
            continue
        try:
            shapes = count_shapes((repo_root / rel).read_text(encoding='utf-8'), rel)
        except (SyntaxError, UnicodeDecodeError, OSError):
            broken.append(rel)
            continue
        for shape, n in shapes.items():
            found[f'{rel} ({shape})'] = n
    return found, broken


def main(argv: list[str] | None = None) -> int:
    return int(
        _baseline.run_scan_ratchet(
            argv,
            doc=__doc__,
            baseline_path=BASELINE_PATH,
            repo_root=REPO_ROOT,
            scan=scan,
            unit='use(s)',
            unreadable='cannot be parsed, so its SQL quals are unchecked',
            failure=(
                'a SQL qual that row-level security keeps from an index. Under row-level security '
                'PostgreSQL uses a qual as an index condition only if every function and operator '
                'in it is leakproof (docs/performance/rls_and_query_plans.md). Bind the interval '
                'bounds as parameters or compute them in a MATERIALIZED CTE, and write a keyset as '
                '`a >= :a AND (a > :a OR b > :b)`; if the use is safe (no policy on the table, or '
                'every column of a leakproof type, tests/db/test_leakproof_operators.py, and a plan test) add it to '
                'baselines/rls_leakproof.txt with that reason.'
            ),
        )
    )


if __name__ == '__main__':
    sys.exit(main())
