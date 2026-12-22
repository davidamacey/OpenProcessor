#!/usr/bin/env python3
"""Which test files of the db tier can a change affect? (the Python twin of ``scripts/codegen/cargo_affected.py``)

The db tier takes many minutes, so a coding lane used to hand back with its database tests unrun and the merged
tree went red. ``make test-db-affected BASE=<ref>`` runs the files this script names, against the seed server.
The whole tier stays the merged tree's check (``make gate``).

Usage::

    scripts/test/affected_db_tests.py [--base REF | --files FILE...] [--format args|json] [--explain TEST_FILE]

``--base`` (default ``int/v080``) takes every file that differs between the merge base of REF and HEAD and the
working tree, uncommitted and untracked files included. The result on stdout: ``tests/`` for the whole tier, one
test file per line, or nothing when no db test can be affected. The reason goes to stderr.

The rules, in order; what is not known to be safe selects the whole tier:

1. ``WHOLE_TIER``: what every db test runs through (the migrations, the shared fixtures, the root conftest, the
   PostgreSQL image, the Python pins and the pytest settings).
2. ``NO_DB_EFFECT``: trees no db test reads (the web app, the phones, the engine, the documents).
3. A Python file affects each test file that reaches it in the import graph. An edge is an ``import`` anywhere in
   the file, function bodies included, a string that names a module (``monkeypatch.setattr('src.x.y', ...)``, a
   Celery ``include``) and a string that names a ``.py`` file (a script run by path). Importing ``a.b.c`` also runs
   ``a/__init__.py`` and ``a/b/__init__.py``. A test file also depends on every ``conftest.py`` above it, except
   that the root conftest is followed only as far as the modules it names (rule 1 covers its own edits): its
   autouse fixtures patch single attributes of ``src.app.factory`` and others, and following them further
   would tie every test to the whole application.
4. Any other file affects the Python files that name it in a string, by file name; when none does, the whole tier.
5. A deleted Python file affects the files that still name its module.

Only the standard library is used.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING


_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent / 'codegen')]

from _ast_scan import scan_sources
from _code_diff import Change, compare


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_TIMEOUT_S = 60
ROOT_CONFTEST = 'tests/conftest.py'
WHOLE = 'tests/'

WHOLE_TIER = (
    ROOT_CONFTEST,
    'tests/fixtures/',
    'src/db/migrations/',
    'alembic.ini',
    'docker/postgres/',
    'docker/test/compose.seed.yml',
    'requirements/',
    'pyproject.toml',
)
NO_DB_EFFECT = (
    'frontend/',
    'docs/',
    'docs-site/',
    'engine/',
    'phone/',
    'tests/parity/',
    '.github/',
    '.claude/',
)
READ_BY_NAME_ONLY = ('scripts/', 'docker/', 'contracts/', 'examples/')
"""Trees whose data files and shell scripts a db test uses only by naming them."""
MAPPED_TREES = ('src/', 'scripts/')
NO_DB_EFFECT_SUFFIXES = ('.md', '.png', '.jpg', '.svg', '.webp', '.gif')

NAME_TABLES = frozenset({'src/db/scope_allowlist.py', 'src/domain/outbound.py'})
"""Tables of module names that guards compare with the tree; they import none of what they name."""

_DOTTED = re.compile(r'^[A-Za-z_][\w]*(?:\.\w+)+(?::\w+)?$')
_FILE_NAME = re.compile(r'[\w.\-]+\.[A-Za-z0-9]+')
_DB_MARK = re.compile(r'\bmark\.db\b')


@dataclass(frozen=True)
class Facts:
    """What one Python file names, and whether it carries the db marker."""

    imported: frozenset[str]
    """The absolute dotted names of its ``import`` statements, the imported attribute included."""
    named: frozenset[str]
    """Its strings that look like a dotted name."""
    file_names: frozenset[str]
    db_marked: bool


def _runtime_nodes(tree: ast.Module) -> Iterator[ast.AST]:
    """Every node but the ones that do nothing at run time: a bare string (a docstring) and the body of
    ``if TYPE_CHECKING:``."""
    queue: deque[ast.AST] = deque([tree])
    while queue:
        node = queue.popleft()
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == 'TYPE_CHECKING'
        ):
            queue.extend(node.orelse)
            continue
        yield node
        queue.extend(ast.iter_child_nodes(node))


def read_facts(source: str, rel: str) -> Facts:
    package = PurePosixPath(rel).parent.parts
    imported: set[str] = set()
    strings: set[str] = set()
    file_names: set[str] = set()
    for node in _runtime_nodes(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                above = package[: len(package) - node.level + 1]
                base = '.'.join([*above, base] if base else above)
            imported.update(f'{base}.{alias.name}' if base else alias.name for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if len(text) < 200 and _DOTTED.match(text):
                strings.add(text.partition(':')[0])
            file_names.update(PurePosixPath(name).name for name in _FILE_NAME.findall(text))
    return Facts(
        frozenset(imported),
        frozenset(strings),
        frozenset(file_names),
        _DB_MARK.search(source) is not None,
    )


@dataclass
class Graph:
    """Who uses whom among the tracked Python files (paths from the repository root)."""

    facts: dict[str, Facts]
    importers: dict[str, set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._by_stem: dict[str, list[str]] = {}
        self._by_name: dict[str, list[str]] = {}
        for rel in self.facts:
            path = PurePosixPath(rel)
            self._by_stem.setdefault(path.stem, []).append(rel)
            self._by_name.setdefault(path.name, []).append(rel)
        self._tops = {PurePosixPath(rel).parts[0] for rel in self.facts}
        for rel in self.facts:
            for used in self._uses(rel):
                if used != rel and not (used.startswith('tests/') and not rel.startswith('tests/')):
                    self.importers.setdefault(used, set()).add(rel)

    def _module_files(self, dotted: str, root: str) -> list[str]:
        """The files that run when ``dotted`` is imported from the ``sys.path`` entry ``root``; a trailing
        attribute name is ignored."""
        files: list[str] = []
        parts = dotted.split('.')
        for end in range(1, len(parts) + 1):
            stem = '/'.join(([root] if root else []) + parts[:end])
            found = [f for f in (f'{stem}.py', f'{stem}/__init__.py') if f in self.facts]
            files += found
        return files

    def imported_files(self, dotted: str, rel: str) -> list[str]:
        """The files an ``import`` of ``dotted`` in ``rel`` runs; empty for an installed package."""
        for root in ('', 'tests'):
            if files := self._module_files(dotted, root):
                return files
        top = dotted.partition('.')[0]
        if rel.startswith('src/') or top in self._tops or top in sys.stdlib_module_names:
            return []
        # a script beside the importer, or in a folder the importer put on sys.path
        beside = self._module_files(dotted, str(PurePosixPath(rel).parent))
        return beside or self._by_stem.get(top, [])

    def named_files(self, dotted: str) -> list[str]:
        """The files of the module a string names; ``'models.id'`` (a column) names none."""
        for root in ('', 'tests'):
            files = self._module_files(dotted, root)
            if any(PurePosixPath(f).name != '__init__.py' for f in files):
                return files
        return []

    def _uses(self, rel: str) -> set[str]:
        facts = self.facts[rel]
        used: set[str] = set()
        for dotted in facts.imported:
            used.update(self.imported_files(dotted, rel))
        for dotted in () if rel in NAME_TABLES else facts.named:
            used.update(self.named_files(dotted))
        for name in facts.file_names:
            if name.endswith('.py') and name not in {'__init__.py', 'conftest.py'}:
                used.update(self._by_name.get(name, ()))
        # the packages this file sits in run before it
        parts = PurePosixPath(rel).parts
        for depth in range(1, len(parts)):
            init = '/'.join([*parts[:depth], '__init__.py'])
            if init in self.facts:
                used.add(init)
            conftest = '/'.join([*parts[:depth], 'conftest.py'])
            if parts[0] == 'tests' and conftest in self.facts:
                used.add(conftest)
        return used

    def dependents(self, start: str) -> dict[str, str]:
        """Every file that reaches ``start``, each with the file it reaches it through."""
        via = {start: ''}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for importer in sorted(self.importers.get(current, ())):
                if importer in via or importer == ROOT_CONFTEST:
                    continue
                via[importer] = current
                queue.append(importer)
        return via

    def importers_of(self, file: str) -> set[str]:
        """The files that import ``file``, through the packages that re-export it."""
        found: set[str] = set()
        queue = [file]
        while queue:
            for importer in self.importers.get(queue.pop(), ()):
                if importer not in found:
                    found.add(importer)
                    if PurePosixPath(importer).name == '__init__.py':
                        queue.append(importer)
        return found

    def users_in_tests(self, file: str, *, by_path_only: bool) -> set[str]:
        """The test files that use ``file`` themselves or through a test helper: a process a test starts is in
        no code map, so a file a test names by its path counts even when the map says nothing ran."""
        name = PurePosixPath(file).name
        direct = {
            rel
            for rel in self.importers.get(file, ())
            if rel.startswith('tests/')
            and rel != ROOT_CONFTEST
            and (not by_path_only or name in self.facts[rel].file_names)
        }
        return {rel for start in direct for rel in self.dependents(start)}


@dataclass(frozen=True)
class CodeMap:
    """What each db test file ran in the last recorded run (``tests/fixtures/db_code_map.py``)."""

    ran: dict[str, frozenset[str]]
    """``path::function`` names by test file."""

    def by_functions(self, names: set[str]) -> set[str]:
        return {test for test, ran in self.ran.items() if not names.isdisjoint(ran)}

    def by_files(self, files: set[str]) -> set[str]:
        return {
            test
            for test, ran in self.ran.items()
            if any(n.partition('::')[0] in files for n in ran)
        }


@dataclass
class Selection:
    whole: bool
    tests: dict[str, str]
    """The chosen test files, each with the changed file that chose it."""
    reason: str


def _under(rel: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel == p or (p.endswith('/') and rel.startswith(p)) for p in prefixes)


def _module_names(rel: str) -> set[str]:
    """The dotted names a (deleted) Python file was imported by."""
    parts = list(PurePosixPath(rel).with_suffix('').parts)
    if parts[-1] == '__init__':
        parts.pop()
    names = {'.'.join(parts)}
    if parts[0] == 'tests':
        names.add('.'.join(parts[1:]))
    return names


def suspects(rel: str, graph: Graph) -> set[str] | None:
    """The Python files a changed file makes suspect; ``None`` when that is not known."""
    if rel in graph.facts:
        return {rel}
    path = PurePosixPath(rel)
    if path.suffix == '.py':
        gone = _module_names(rel)
        return {
            other
            for other, facts in graph.facts.items()
            if path.name in facts.file_names
            or any(
                m == g or m.startswith(f'{g}.') for m in facts.imported | facts.named for g in gone
            )
        }
    readers = {other for other, facts in graph.facts.items() if path.name in facts.file_names}
    return readers or None


class Selector:
    def __init__(
        self,
        graph: Graph,
        code_map: CodeMap | None,
        old_source: Callable[[str], str | None],
        new_source: Callable[[str], str],
    ) -> None:
        self._graph = graph
        self._map = code_map
        self._old_source = old_source
        self._new_source = new_source
        self.db_tests = {
            rel
            for rel, facts in graph.facts.items()
            if facts.db_marked and PurePosixPath(rel).name.startswith('test_')
        }

    def select(self, changed: list[str]) -> Selection:
        for rel in changed:
            if _under(rel, WHOLE_TIER):
                return Selection(True, {}, f'{rel} is used by every db test')
        chosen: dict[str, str] = {}
        for rel in changed:
            if _under(rel, NO_DB_EFFECT) or rel.endswith(NO_DB_EFFECT_SUFFIXES):
                continue
            files = suspects(rel, self._graph)
            if files is None:
                if _under(rel, READ_BY_NAME_ONLY):
                    continue
                return Selection(
                    True, {}, f'no Python file names {rel}, so its readers are not known'
                )
            for file in files:
                for test in self._tests_of(file, edited=file == rel):
                    chosen.setdefault(test, rel)
        return Selection(
            False,
            chosen,
            f'{len(chosen)} of {len(self.db_tests)} db test files for {len(changed)} changed files'
            + (
                ''
                if self._map
                else ' (no code map yet: the import graph alone, which chooses too many)'
            ),
        )

    def _tests_of(self, file: str, *, edited: bool) -> set[str]:
        reached = self._graph.dependents(file).keys() & self.db_tests
        if self._map is None or not file.startswith(MAPPED_TREES):
            return reached
        old = self._old_source(file) if edited else None
        if edited and old is None:  # a new file: who uses it changed too, or names it in a test
            change = Change(frozenset(), added=True, module_level=False)
        elif old is None:  # a reader of a changed data file
            change = Change(frozenset(), added=True, module_level=True)
        else:
            change = compare(old, self._new_source(file))
        ran = self._map.by_functions({f'{file}::{name}' for name in change.functions})
        if change.added or change.module_level:
            ran |= self._map.by_files({file})
        if change.module_level:
            ran |= self._map.by_files(self._graph.importers_of(file))
        if change.functions or change.added or change.module_level:
            ran |= reached - self._map.ran.keys()  # a test file no recorded run has seen
            ran |= (
                self._graph.users_in_tests(file, by_path_only=not change.module_level)
                & self.db_tests
            )
        return ran & self.db_tests


def _git(*args: str) -> list[str]:
    done = subprocess.run(
        ['git', *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=GIT_TIMEOUT_S,
    )
    return [line for line in done.stdout.split('\0') if line]


def changed_files(commit: str) -> list[str]:
    """Every path of the working tree that differs from ``commit``, the old name of a rename included."""
    changed = set(_git('diff', '--name-only', '--no-renames', '-z', commit))
    changed.update(_git('ls-files', '--others', '--exclude-standard', '-z'))
    return sorted(changed)


def load_graph() -> Graph:
    listed = _git('ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', '*.py')
    present = sorted({rel for rel in listed if (REPO_ROOT / rel).is_file()})
    facts = dict(scan_sources(REPO_ROOT, present, read_facts))
    if unread := [rel for rel, fact in facts.items() if fact is None]:
        raise SystemExit(f'affected_db_tests: cannot parse {", ".join(unread)}')
    return Graph({rel: fact for rel, fact in facts.items() if fact is not None})


def default_map() -> Path:
    """In the main checkout's cache folder, which every worktree shares (``make test-db`` writes it)."""
    common = _git('rev-parse', '--path-format=absolute', '--git-common-dir')[0].strip()
    return Path(common).parent / '.claude' / 'cache' / 'db_code_map.json'


def load_map(path: Path) -> CodeMap | None:
    if not path.is_file():
        return None
    stored = json.loads(path.read_text(encoding='utf-8'))
    names = stored['functions']
    return CodeMap(
        {test: frozenset(names[i] for i in ran) for test, ran in stored['tests'].items()}
    )


def source_at(commit: str) -> Callable[[str], str | None]:
    def read(rel: str) -> str | None:
        done = subprocess.run(
            ['git', 'show', f'{commit}:{rel}'],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
        return done.stdout if done.returncode == 0 else None

    return read


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--base', default='int/v080', help='the ref the change started from')
    parser.add_argument('--code-map', type=Path, help='default: the shared cache folder')
    parser.add_argument('--json', action='store_true', help='each chosen file with what chose it')
    args = parser.parse_args(argv)
    base = _git('merge-base', args.base, 'HEAD')[0].strip()
    selector = Selector(
        load_graph(),
        load_map(args.code_map or default_map()),
        source_at(base),
        lambda rel: (REPO_ROOT / rel).read_text(encoding='utf-8'),
    )
    chosen = selector.select(changed_files(base))
    whole = 'the whole tier: ' if chosen.whole else ''
    print(f'affected_db_tests: {whole}{chosen.reason}', file=sys.stderr)
    if args.json:
        print(json.dumps({'whole': chosen.whole, 'tests': chosen.tests, 'reason': chosen.reason}))
    else:
        for line in [WHOLE] if chosen.whole else sorted(chosen.tests):
            print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
