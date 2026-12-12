#!/usr/bin/env python3
"""Pre-commit guard: SQL, statement execution and connections live in ``src/db`` (plan 18 section 3.3).

Five rules, read with ``ast`` (a name is resolved through the module's imports, so
``PIL.ImageDraw.text`` is not ``sqlalchemy.text``):

1. ``text``: a call of ``sqlalchemy.text`` and any ``.exec_driver_sql(`` outside ``src/db``.
2. ``execute``: ``.execute(``, ``.scalars(``, ``.scalar(`` or ``.stream(`` outside ``src/db``, in a
   module that imports ``sqlalchemy``, ``psycopg`` or ``src.db``, unless the first argument is the
   result of a call into ``src.db`` (a service passes its session to a repository: legal).
3. ``core builder``: a call of ``sqlalchemy.select``, ``insert``, ``update``, ``delete`` (also from
   ``sqlalchemy.dialects.postgresql``), ``sqlalchemy.func.<x>`` or ``sqlalchemy.literal_column``
   outside ``src/db``.
4. ``connection``: ``psycopg.connect``, ``psycopg.AsyncConnection.connect``, ``create_engine``,
   ``create_async_engine``, a ``psycopg_pool`` pool or an ``asyncpg`` connection or pool anywhere
   but ``src/db/engine.py``. ``src/db/schema_upgrade.py`` is allow-listed in the baseline with its
   reason: bootstrap and migration connections run before ``engine.py``'s roles exist.
5. ``offset``: ``OFFSET`` in a statement, or ``.offset(`` of a builder, other than the
   ``OFFSET 0`` planner fence, anywhere under ``src``: page by keyset (``src/db/queries/keyset.py``).

Scope: ``src`` without ``src/static`` and ``scripts/curation`` (product worker entry points).
Tooling under ``scripts/bench``, ``scripts/validation`` and ``scripts/research`` opens superuser
connections on purpose: ``--tooling`` reports its counts and never fails on them.

Today's sites live in ``baselines/sql_layer.txt`` (``path (rule)<TAB>count<TAB>reason``) and the
baseline only shrinks (see ``_baseline.py``); the lanes that move a site delete its line.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan
import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'sql_layer.txt'

PRODUCT_SCOPE = ('src/', 'scripts/curation/')
VENDORED = ('src/static/',)
TOOLING_SCOPE = ('scripts/bench/', 'scripts/validation/', 'scripts/research/')
DB_LAYER = 'src/db/'
ENGINE_MODULE = 'src/db/engine.py'

RULE_TEXT = 'text'
RULE_EXECUTE = 'execute'
RULE_BUILDER = 'core builder'
RULE_CONNECTION = 'connection'
RULE_OFFSET = 'offset'

_EXECUTE_ATTRS = frozenset({'execute', 'scalars', 'scalar', 'stream'})
_DB_MODULES = ('sqlalchemy', 'psycopg', 'src.db')
_BUILDERS = frozenset({'select', 'insert', 'update', 'delete', 'literal_column'})
_CONNECTIONS = frozenset(
    {
        'psycopg.connect',
        'psycopg.Connection.connect',
        'psycopg.AsyncConnection.connect',
        'sqlalchemy.create_engine',
        'sqlalchemy.ext.asyncio.create_async_engine',
        'psycopg_pool.ConnectionPool',
        'psycopg_pool.AsyncConnectionPool',
        'psycopg_pool.NullConnectionPool',
        'psycopg_pool.AsyncNullConnectionPool',
        'asyncpg.connect',
        'asyncpg.create_pool',
    }
)
# ``OFFSET :x``, ``OFFSET %s``, ``OFFSET $1``, ``OFFSET {n}``, ``OFFSET 20``; never ``OFFSET 0`` or prose
_OFFSET = re.compile(r'\bOFFSET\s+(?:(?!0\b)\d+|[:$%{])', re.IGNORECASE)


def _origins(tree: ast.AST) -> dict[str, str]:
    """Local name -> dotted origin, from the module's imports (also those under ``TYPE_CHECKING``)."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names[alias.asname or alias.name.split('.')[0]] = (
                    alias.name if alias.asname else alias.name.split('.')[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for alias in node.names:
                names[alias.asname or alias.name] = f'{node.module}.{alias.name}'
    return names


def _dotted(node: ast.expr, origins: dict[str, str]) -> str | None:
    """The dotted origin of ``name`` or ``name.a.b``, ``None`` for anything else (a call, a subscript)."""
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in origins:
        return None
    return '.'.join([origins[node.id], *reversed(attrs)])


def _is_builder(dotted: str) -> bool:
    if not dotted.startswith('sqlalchemy.'):
        return False
    parts = dotted.split('.')
    return (
        parts[-1] in _BUILDERS
        or 'func' in parts[1:-1]
        or (parts[-1] != 'func' and parts[-2:-1] == ['func'])
    )


def _is_zero(arg: ast.expr) -> bool:
    """The ``OFFSET 0`` fence: the constant ``0`` or ``literal_column('0')``."""
    if isinstance(arg, ast.Call) and len(arg.args) == 1 and not arg.keywords:
        arg = arg.args[0]
    return isinstance(arg, ast.Constant) and arg.value in (0, '0')


def _calls_into_db(arg: ast.expr, origins: dict[str, str]) -> bool:
    if not isinstance(arg, ast.Call):
        return False
    dotted = _dotted(arg.func, origins)
    return dotted is not None and (dotted == 'src.db' or dotted.startswith('src.db.'))


def count_rules(source: str, rel: str) -> dict[str, int]:
    """``{rule: sites}`` of one module's source; the rules that apply to ``rel`` only."""
    tree = ast.parse(source, filename=rel)
    origins = _origins(tree)
    in_db = rel.startswith(DB_LAYER)
    touches_db = any(o == m or o.startswith(f'{m}.') for o in origins.values() for m in _DB_MODULES)
    skip = _ast_scan.docstring_ids(tree)
    inside_joined = {
        id(p) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for p in n.values
    }
    found = dict.fromkeys((RULE_TEXT, RULE_EXECUTE, RULE_BUILDER, RULE_CONNECTION, RULE_OFFSET), 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant | ast.JoinedStr):
            text = _ast_scan.string_text(node)
            if text and id(node) not in skip and id(node) not in inside_joined:
                found[RULE_OFFSET] += len(_OFFSET.findall(text))
        if not isinstance(node, ast.Call):
            continue
        dotted = _dotted(node.func, origins)
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if attr == 'offset' and not (node.args and _is_zero(node.args[0])):
            found[RULE_OFFSET] += 1
        if rel != ENGINE_MODULE and dotted in _CONNECTIONS:
            found[RULE_CONNECTION] += 1
        if in_db or (dotted is None and attr is None):
            continue
        if attr == 'exec_driver_sql' or (
            dotted is not None and dotted.startswith('sqlalchemy.') and dotted.endswith('.text')
        ):
            found[RULE_TEXT] += 1
        elif dotted is not None and _is_builder(dotted):
            found[RULE_BUILDER] += 1
        elif (
            attr in _EXECUTE_ATTRS
            and touches_db
            and not (node.args and _calls_into_db(node.args[0], origins))
        ):
            found[RULE_EXECUTE] += 1
    return {k: v for k, v in found.items() if v}


def in_product_scope(rel: str) -> bool:
    return rel.endswith('.py') and rel.startswith(PRODUCT_SCOPE) and not rel.startswith(VENDORED)


def scan(repo_root: Path, files: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Return ``({"path (rule)": sites}, unreadable files)`` over the product scope."""
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in files if files is not None else _ast_scan.tracked_files(repo_root):
        if not in_product_scope(rel):
            continue
        try:
            counts = count_rules((repo_root / rel).read_text(encoding='utf-8'), rel)
        except (SyntaxError, UnicodeDecodeError, OSError):
            broken.append(rel)
            continue
        for rule, n in counts.items():
            found[f'{rel} ({rule})'] = n
    return found, broken


def tooling_report(repo_root: Path) -> dict[str, int]:
    """Sites per rule in the tooling scripts: reported, never counted against the baseline."""
    totals: dict[str, int] = {}
    for rel in _ast_scan.tracked_files(repo_root):
        if not (rel.endswith('.py') and rel.startswith(TOOLING_SCOPE)):
            continue
        try:
            counts = count_rules((repo_root / rel).read_text(encoding='utf-8'), rel)
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for rule, n in counts.items():
            totals[rule] = totals.get(rule, 0) + n
    return totals


def main(argv: list[str] | None = None) -> int:
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--tooling', action='store_true')
    probe.add_argument('--root', type=Path, default=REPO_ROOT)
    known, rest = probe.parse_known_args(argv)
    if known.tooling:
        for rule, n in sorted(tooling_report(known.root).items()):
            sys.stdout.write(f'tooling {rule}: {n}\n')
        return 0
    return int(
        _baseline.run_scan_ratchet(
            [*rest, '--root', str(known.root)],
            doc=__doc__,
            baseline_path=BASELINE_PATH,
            repo_root=REPO_ROOT,
            scan=scan,
            unit='site(s)',
            unreadable='cannot be parsed, so its SQL sites are unchecked',
            failure=(
                'SQL, statement execution or a connection outside the database layer, or an '
                'OFFSET page (plan 18 section 3.3). Put the statement in a repository or query '
                'module under src/db and call it; open connections only through src/db/engine.py; '
                'page by keyset (src/db/queries/keyset.py). Never add a line to '
                'baselines/sql_layer.txt to hide a new site.'
            ),
        )
    )


if __name__ == '__main__':
    sys.exit(main())
