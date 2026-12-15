#!/usr/bin/env python3
"""Pre-commit guard: every SQL site of ``src/db`` is named by a plan test (plan 18 section 10.4).

A *site* is a public top-level function or constant of a module under ``src/db/repos`` or
``src/db/queries`` that holds a SQL statement: a string constant with a SQL verb, or a call of
``sqlalchemy.select``, ``insert``, ``update``, ``delete`` or ``text``. It is *named by a test* when
a Python file under ``tests/db`` imports or reads ``module.name`` (``from src.db.repos.items import
fn``, ``items.fn`` after ``from src.db.repos import items``); a reference through a module that
re-exports the name counts. A private helper or constant is reached through its public site; a
constant used only through a helper is a known false negative, so this guard reports and ratchets
while the exact coverage is the report of the ``COVERAGE_SINK`` of ``tests/db/_app_plan.py``.

A *utility statement* (``CREATE``, ``ALTER``, ``DROP``, ``TRUNCATE``, ``GRANT``, ``REVOKE``: PostgreSQL's ``EXPLAIN``
accepts only ``SELECT``, ``INSERT``, ``UPDATE``, ``DELETE``, ``MERGE``, ``VALUES``, ``EXECUTE``, ``DECLARE`` and
``CREATE TABLE AS``/``CREATE MATERIALIZED VIEW AS``) has no plan to test. It is recognised by its leading keyword, never
by the file it is in, and a site that holds only utility statements is not a site; one that also holds a plannable
statement (a ``CREATE ... AS SELECT``, a ``SELECT`` next to a ``GRANT``) still is.

A second rule keeps the plans one kind: a ``tests/db`` module (a test file or a helper module) that runs ``EXPLAIN`` (a
string of its code holds the word; docstrings do not count) imports ``_site_plan``, the one helper that explains as the
application role. ``_site_plan.py`` and ``_app_plan.py`` (the role runner under it) are the two exceptions.

Findings per module live in ``baselines/plan_coverage.txt`` (``path<TAB>count<TAB>reason``)
and only shrink (see ``_baseline.py``).
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan
import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'plan_coverage.txt'

SITE_DIRS = ('src/db/repos/', 'src/db/queries/')
TEST_DIR = 'tests/db/'
_SQL_VERB = re.compile(r'\b(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|WITH)\b')
_BUILDERS = frozenset({'select', 'insert', 'update', 'delete', 'text'})
_UTILITY_START = re.compile(r'\s*(?:CREATE|ALTER|DROP|TRUNCATE|GRANT|REVOKE)\b', re.IGNORECASE)
_PLANNABLE = re.compile(r'\b(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|MERGE|VALUES)\b')
_MAX_HOPS = 5
_EXPLAIN_WORD = re.compile(r'\bEXPLAIN\b')
PLAN_HELPER = '_site_plan'
PLAN_HELPER_FILES = frozenset({'tests/db/_site_plan.py', 'tests/db/_app_plan.py'})


def module_name(rel: str) -> str:
    parts = rel.removesuffix('.py').split('/')
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def is_utility(text: str) -> bool:
    """Whether ``text`` is a utility statement EXPLAIN refuses: it starts with a utility keyword and holds no
    plannable statement (``CREATE TABLE ... AS SELECT`` is planned)."""
    return bool(_UTILITY_START.match(text)) and not _PLANNABLE.search(text)


def _holds_sql(node: ast.AST, origins: dict[str, str]) -> bool:
    texts = [
        _ast_scan.string_text(sub)
        for sub in ast.walk(node)
        if isinstance(sub, ast.Constant | ast.JoinedStr)
    ]
    # The literal parts of an f-string are visited too: they are not statements of their own.
    # Where a utility statement is built, a bare ``WITH`` is a clause of it (``WITH GRANT OPTION``), not a CTE.
    verb = _PLANNABLE if any(t and is_utility(t) for t in texts) else _SQL_VERB
    for sub in ast.walk(node):
        text = _ast_scan.string_text(sub) if isinstance(sub, ast.Constant | ast.JoinedStr) else None
        if text and verb.search(text) and not is_utility(text):
            return True
        if isinstance(sub, ast.Call):
            dotted = _ast_scan.dotted(sub.func, origins)
            if dotted and dotted.startswith('sqlalchemy') and dotted.split('.')[-1] in _BUILDERS:
                if _builds_utility(sub):
                    continue
                return True
    return False


def _builds_utility(call: ast.Call) -> bool:
    """A ``text(...)`` of a utility statement (its first argument is the statement)."""
    if not call.args:
        return False
    text = _ast_scan.string_text(call.args[0])
    return text is not None and is_utility(text)


def sites_of(source: str, rel: str) -> list[str]:
    """``module:name`` of every SQL site of one module."""
    tree = ast.parse(source, filename=rel)
    origins = _ast_scan.import_origins(tree, module_name(rel))
    found: list[str] = []
    for node in tree.body:
        names: list[str] = []
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        found.extend(
            f'{module_name(rel)}:{n}'
            for n in names
            if not n.startswith('_') and _holds_sql(node, origins)
        )
    return found


def _bindings(source: str, rel: str) -> dict[str, str]:
    """``name -> origin`` of the imports of one ``src/db`` module: the re-exports to follow."""
    own = module_name(rel) + ('.__init__' if rel.endswith('/__init__.py') else '')
    return dict(_ast_scan.import_origins(ast.parse(source, filename=rel), own))


def _references(source: str, rel: str) -> set[str]:
    """Every dotted ``module.name`` the test file imports or reads."""
    tree = ast.parse(source, filename=rel)
    origins = _ast_scan.import_origins(tree, module_name(rel))
    refs = set(origins.values())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _ast_scan.dotted(node, origins)
            if dotted:
                refs.add(dotted)
    return refs


def runs_explain_without_helper(source: str, rel: str) -> bool:
    """Whether a ``tests/db`` module holds an ``EXPLAIN`` string and does not import ``_site_plan``."""
    if rel in PLAN_HELPER_FILES:
        return False
    tree = ast.parse(source, filename=rel)
    skip = _ast_scan.docstring_ids(tree)
    explains = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or '']
            )
            if isinstance(node, ast.ImportFrom):
                modules += [f'{node.module}.{a.name}' for a in node.names]
            if any(m.split('.')[-1] == PLAN_HELPER for m in modules):
                return False
        elif isinstance(node, ast.Constant | ast.JoinedStr) and id(node) not in skip:
            text = _ast_scan.string_text(node)
            explains = explains or bool(text and _EXPLAIN_WORD.search(text))
    return explains


def _resolve(ref: str, reexports: dict[str, dict[str, str]]) -> str:
    """Follow ``module.name`` through modules that re-export ``name`` until a defining one."""
    for _ in range(_MAX_HOPS):
        module, _, name = ref.rpartition('.')
        target = reexports.get(module, {}).get(name)
        if target is None:
            break
        ref = target
    return ref


def scan(repo_root: Path, files: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Return ``({"path": uncovered sites}, unreadable files)``."""
    broken: list[str] = []
    sites: dict[str, list[str]] = {}
    reexports: dict[str, dict[str, str]] = {}
    refs: set[str] = set()
    plain: list[str] = []
    for rel in files if files is not None else _ast_scan.tracked_files(repo_root):
        if not rel.endswith('.py'):
            continue
        in_sites = rel.startswith(SITE_DIRS)
        in_tests = rel.startswith(TEST_DIR)
        in_db = rel.startswith('src/db/')
        if not (in_sites or in_tests or in_db):
            continue
        try:
            source = (repo_root / rel).read_text(encoding='utf-8')
            if in_sites:
                sites[rel] = sites_of(source, rel)
            if in_db:
                reexports[module_name(rel)] = _bindings(source, rel)
            if in_tests:
                refs |= _references(source, rel)
                if runs_explain_without_helper(source, rel):
                    plain.append(rel)
        except (SyntaxError, UnicodeDecodeError, OSError):
            broken.append(rel)
    named = {_resolve(r, reexports) for r in refs}
    found = {}
    for rel, names in sites.items():
        missing = [s for s in names if s.replace(':', '.') not in named]
        if missing:
            found[rel] = len(missing)
    found.update(dict.fromkeys(plain, 1))
    return found, broken


def main(argv: list[str] | None = None) -> int:
    return int(
        _baseline.run_scan_ratchet(
            argv,
            doc=__doc__,
            baseline_path=BASELINE_PATH,
            repo_root=REPO_ROOT,
            scan=scan,
            unit='finding(s)',
            unreadable='cannot be parsed, so its coverage is unchecked',
            failure=(
                'a SQL site of src/db that no test under tests/db names. Every statement has a '
                'plan test run as the application role (tests/db/_app_plan.py, app_explain); '
                'add one that imports the function or constant, never a line to '
                'baselines/plan_coverage.txt. A tests/db module that runs EXPLAIN imports tests/db/_site_plan.py '
                '(it explains as the application role), never its own explain helper.'
            ),
        )
    )


if __name__ == '__main__':
    sys.exit(main())
