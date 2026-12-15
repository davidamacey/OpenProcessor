"""The static statement inventory: one row per SQL site of ``src/``, ``scripts/curation/`` and the Rust crates.

Plan 18, section 4.1. Python's ``ast`` (https://docs.python.org/3/library/ast.html) finds, per site:

* ``text``: a string that is SQL (an f-string or ``str.format`` becomes a *template*, its holes marked with
  :data:`normalise.HOLE`) passed to ``text()`` or assigned to a name;
* ``driver``: such a string passed straight to ``exec_driver_sql`` or ``.execute`` (psycopg);
* ``core``: a root ``select``/``insert``/``update``/``delete`` builder call of SQLAlchemy;
* ``call_loop``: a function with no statement of its own that awaits a repository call handed the session inside a
  loop (one statement per pass);
* ``connection``: ``psycopg.connect``, ``create_engine``, ``create_async_engine``;
* ``sql_file``: ``src/db/sql/*.sql`` functions and the ``SECURITY DEFINER`` bodies of migrations;
* ``rust``: each ``Statement::new``, with the shipped binaries that link its crate (``cargo metadata``,
  https://doc.rust-lang.org/cargo/commands/cargo-metadata.html).

Excluded, by test: ``src/db/migrations/**`` except definer bodies, ``src/static/``, every other ``scripts/``.
Each flag is one rule in :data:`FLAGS` with a positive and a negative fixture in the tests.

Run: ``python -m scripts.bench.sqlaudit.inventory_static --out inventory_static.json`` (offline).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final, cast

from scripts.bench.sqlaudit import normalise as nm


REPO: Final = Path(__file__).resolve().parents[3]
PY_ROOTS: Final = ('src', 'scripts/curation')
EXCLUDED_PARTS: Final = ('src/db/migrations/', 'src/static/')
SHIPPED_BINARY_PACKAGES: Final = ('op_server', 'frame_engine')
REPOSITORY_LAYER: Final = ('src/db/repos/', 'src/db/queries/', 'src/db/sql/', 'src/db/migrations/')

_SQL_START: Final = re.compile(
    r'^\s*(?:SELECT\s+\S|WITH\s+\S+\s+AS\b|INSERT\s+INTO\b|UPDATE\s+\S+\s+SET\b|DELETE\s+FROM\b|'
    r'MERGE\s+INTO\b|EXPLAIN\b|COPY\s|LOCK\s+TABLE\b|SET\s+LOCAL\b|NOTIFY\s|LISTEN\s|TRUNCATE\s|REFRESH\s+MATERIALIZED\b)'
)
_BUILDERS: Final = frozenset({'select', 'insert', 'update', 'delete'})
_CONNECT_CALLS: Final = frozenset({'connect', 'create_engine', 'create_async_engine'})
_EXECUTORS: Final = frozenset({'exec_driver_sql', 'execute', 'executemany'})
_ROW_METHODS: Final = frozenset(
    {'execute', 'scalars', 'scalar', 'exec_driver_sql', 'fetchone', 'fetchall'}
)
_AGGREGATE: Final = re.compile(
    r'\b(?:count|max|min|sum|avg|bool_or|bool_and|exists)\s*\(', re.IGNORECASE
)
_PARAM_NOTE: Final = re.compile(r'param|65535|65,535|32767|bind', re.IGNORECASE)

FLAGS: Final = (
    'outside_repo',
    'offset',
    'select_star',
    'orm_entity_list',
    'public_id_join',
    'loop_site',
    'unbounded_list',
    'count_uncapped',
    'hand_keyset',
    'param_chunk',
    'hand_upsert',
)


@dataclass
class Site:
    site: str
    file_line: str
    kind: str
    text: str | None = None
    template: bool = (
        False  # holes spliced in by an f-string or format(); matched by pattern, not by key
    )
    flags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str | None:
        return nm.key(self.text) if self.text is not None else None


# --- text rules (flags over a statement string) --------------------------------------------------


def text_flags(text: str, path: str) -> set[str]:
    """The flags a statement string earns by itself."""
    found: set[str] = set()
    if re.search(r'\bOFFSET\s+(?!0\b)', text, re.IGNORECASE):
        found.add('offset')
    if re.search(r'\bSELECT\s+(?:DISTINCT\s+)?(?:\w+\.)?\*(?!\s*\))', text, re.IGNORECASE):
        found.add('select_star')
    if re.search(r'\bJOIN\b[^;]*?\bON\b[^()]*?\bpublic_id\b', text, re.IGNORECASE | re.DOTALL):
        found.add('public_id_join')
    if re.search(r'\(\s*[\w.]+\s*(?:,\s*[\w.]+\s*)+\)\s*[<>]=?\s*\(', text):
        found.add('hand_keyset')
    if re.search(
        r'ON\s+CONFLICT\b.*?\bDO\s+UPDATE\b', text, re.IGNORECASE | re.DOTALL
    ) and not path.endswith('upserts.py'):
        found.add('hand_upsert')
    if (
        re.match(r'\s*(?:WITH|SELECT)\b', text, re.IGNORECASE)
        and not re.search(r'\bLIMIT\b|\bFOR\s+UPDATE\b', text, re.IGNORECASE)
        and re.search(r'\bcount\s*\(', text, re.IGNORECASE)
        and re.search(r'\bFROM\b', text, re.IGNORECASE)
    ):
        found.add('count_uncapped')
    return found


def is_sql(text: str) -> bool:
    return bool(_SQL_START.match(text.replace(nm.HOLE, ' ')))


# --- python ast ----------------------------------------------------------------------------------


def _string_of(node: ast.AST) -> tuple[str, bool] | None:
    """The text of a string expression and whether it is a template (holes), or ``None`` if not a string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, False
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            inner = _string_of(value)
            parts.append(inner[0] if inner else nm.HOLE)
        return ''.join(parts), True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _string_of(node.left), _string_of(node.right)
        if left or right:
            return (left[0] if left else nm.HOLE) + (right[0] if right else nm.HOLE), True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {'format', 'join'}
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
        and node.func.attr == 'format'
    ):
        return re.sub(r'\{[^{}]*\}', nm.HOLE, node.func.value.value), True
    return None


def _callee(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _sqlalchemy_names(tree: ast.Module) -> tuple[dict[str, str], set[str]]:
    """Local names of the SQLAlchemy builders (alias to original) and of the sqlalchemy module itself."""
    builders: dict[str, str] = {}
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('sqlalchemy'):
            for alias in node.names:
                if alias.name in _BUILDERS:
                    builders[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith('sqlalchemy'):
                    modules.add(alias.asname or alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.module == 'sqlalchemy':
            continue
    return builders, modules


class _Scanner(ast.NodeVisitor):
    def __init__(self, path: str, module: str, source: str, tree: ast.Module) -> None:
        self.path = path
        self.module = module
        self.lines = source.splitlines()
        self.builders, self.sa_modules = _sqlalchemy_names(tree)
        self.sites: list[Site] = []
        self.scope: list[str] = []
        self.chunk_names = self._chunk_constants(tree)
        self._assigned: list[str | None] = [None]
        self._claimed: set[int] = set()
        self._in_builder = 0
        self.loop_names: list[set[str]] = []

    def _chunk_constants(self, tree: ast.Module) -> set[str]:
        found: set[str] = set()
        for node in tree.body:
            target = None
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                target = node.targets[0].id
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                target = node.target.id
            if target and re.search(r'CHUNK|BATCH', target, re.IGNORECASE):
                window = ' '.join(self.lines[max(node.lineno - 3, 0) : node.lineno])
                if _PARAM_NOTE.search(window):
                    found.add(target)
        return found

    # -- naming
    def _site_name(self) -> str:
        return f'{self.module}:{".".join(self.scope) if self.scope else self._assigned[-1] or "<module>"}'

    def _at(self, node: ast.AST) -> str:
        line: int = cast('Any', node).lineno  # only statements and expressions are passed
        return f'{self.path}:{line}'

    # -- structure
    def visit(self, node: ast.AST) -> None:
        """Dispatch by node type: the structure nodes here, everything else through ``generic_visit``."""
        if isinstance(node, ast.ClassDef):
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._function(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            self._assignment(node)
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return  # a docstring
        else:
            self.generic_visit(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        first = len(self.sites)
        self.generic_visit(node)
        self._finish_function(node, self.sites[first:])
        self.scope.pop()

    def _assignment(self, node: ast.Assign | ast.AnnAssign) -> None:
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        value = node.value
        if value is None:
            return
        name = target.id if isinstance(target, ast.Name) and not self.scope else None
        self._assigned.append(name)
        self.visit(value)
        self._assigned.pop()

    # -- sites
    def _string_site(self, node: ast.expr, kind: str) -> bool:
        got = _string_of(node)
        if got is None or not is_sql(got[0]):
            return False
        text, _ = got
        template = nm.is_template(text)
        flags = text_flags(text, self.path)
        site = Site(self._site_name(), self._at(node), kind, text, template, sorted(flags))
        self.sites.append(site)
        self._claimed.add(id(node))
        return True

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.expr) and id(node) not in self._claimed:
            if isinstance(node, ast.Call) and self._call_site(node):
                return
            if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)) and self._string_site(
                node, 'text'
            ):
                return
        super().generic_visit(node)

    def _call_site(self, node: ast.Call) -> bool:
        name = _callee(node)
        if name in _CONNECT_CALLS and self._is_connect(node):
            self.sites.append(
                Site(self._site_name(), self._at(node), 'connection', extra={'call': name})
            )
            return False
        if name in _EXECUTORS and node.args and self._string_site(node.args[0], 'driver'):
            for arg in node.args[1:]:
                self.visit(arg)
            return True
        root = self._builder_root(node)
        if root is not None:
            self.sites.append(
                Site(self._site_name(), self._at(node), 'core', extra={'builder': root})
            )
            self._in_builder += 1
            super().generic_visit(node)
            self._in_builder -= 1
            return True
        return False

    def _is_connect(self, node: ast.Call) -> bool:
        func = node.func
        name = _callee(node)
        if name == 'connect':
            return (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == 'psycopg'
            )
        return True

    def _builder_root(self, node: ast.Call) -> str | None:
        """The builder (``select``...) a method chain starts from, for the outermost call of the chain."""
        if self._in_builder:
            return None
        inner: ast.expr = node
        while isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
            if (
                inner.func.attr in _BUILDERS
                and isinstance(inner.func.value, ast.Name)
                and inner.func.value.id in self.sa_modules
            ):
                return inner.func.attr
            inner = inner.func.value
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
            return self.builders.get(inner.func.id)
        return None

    # -- function-level flags
    def _finish_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, sites: list[Site]
    ) -> None:
        mine = [s for s in sites if s.site == self._site_name() and s.kind != 'connection']
        in_loop = self._loop_call(node)
        if in_loop:
            self.loop_names.append({n.id for n in ast.walk(node) if isinstance(n, ast.Name)})
        if not mine:
            if in_loop and self._loop_calls_with_session(node):
                self.sites.append(
                    Site(
                        self._site_name(),
                        self._at(node),
                        'call_loop',
                        flags=sorted({'loop_site'} | self._outside(self.path)),
                    )
                )
            return
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
        attrs = {c.func.attr for c in calls if isinstance(c.func, ast.Attribute)}
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        all_rows = bool(attrs & {'all', 'fetchall'})
        has_limit = 'limit' in attrs
        chunked = bool(names & self.chunk_names)
        counts = any(
            isinstance(c.func, ast.Attribute)
            and c.func.attr == 'count'
            and isinstance(c.func.value, ast.Name)
            and c.func.value.id == 'func'
            for c in calls
        )
        for site in mine:
            flags = set(site.flags)
            flags |= self._outside(self.path)
            if in_loop:
                flags.add('loop_site')
            if chunked:
                flags.add('param_chunk')
            if site.kind == 'core':
                if 'offset' in attrs:
                    flags.add('offset')
                if 'on_conflict_do_update' in attrs and not self.path.endswith('upserts.py'):
                    flags.add('hand_upsert')
                if all_rows and not has_limit and site.extra.get('builder') == 'select':
                    flags.add('unbounded_list')
                if counts and not has_limit:
                    flags.add('count_uncapped')
                if self._entity_list(node, all_rows):
                    flags.add('orm_entity_list')
            elif (
                all_rows
                and re.match(r'\s*(?:WITH|SELECT)\b', site.text or '', re.IGNORECASE)
                and not re.search(r'\bLIMIT\b', site.text or '', re.IGNORECASE)
                and not _AGGREGATE.search(site.text or '')
            ):
                flags.add('unbounded_list')
            site.flags = sorted(flags)

    @staticmethod
    def _outside(path: str) -> set[str]:
        return set() if path.startswith(REPOSITORY_LAYER) else {'outside_repo'}

    @staticmethod
    def _loop_calls_with_session(node: ast.AST) -> bool:
        """An awaited call inside a loop that is handed the session or connection: one statement per pass."""
        for loop in ast.walk(node):
            if isinstance(loop, (ast.For, ast.AsyncFor, ast.While)) and not (
                isinstance(loop, (ast.For, ast.AsyncFor)) and _bounded_iterable(loop.iter)
            ):
                for inner in ast.walk(loop):
                    if isinstance(inner, ast.Await) and isinstance(inner.value, ast.Call):
                        args = [*inner.value.args, *(k.value for k in inner.value.keywords)]
                        if any(
                            isinstance(a, ast.Name) and a.id in {'session', 'conn', 'connection'}
                            for a in args
                        ):
                            return True
        return False

    def _entity_list(self, node: ast.AST, all_rows: bool) -> bool:
        if not all_rows:
            return False
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and (_callee(call) in self.builders or _callee(call) == 'select')
                and call.args
                and all(isinstance(a, ast.Name) and a.id[:1].isupper() for a in call.args)
            ):
                return True
        return False

    @staticmethod
    def _loop_call(node: ast.AST) -> bool:
        for loop in ast.walk(node):
            if not isinstance(loop, (ast.For, ast.AsyncFor, ast.While)):
                continue
            if isinstance(loop, (ast.For, ast.AsyncFor)) and _bounded_iterable(loop.iter):
                continue
            for inner in ast.walk(loop):
                if isinstance(inner, ast.Await) and isinstance(inner.value, ast.Call):
                    return True
                if (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr in _ROW_METHODS
                ):
                    return True
        return False

    def run(self, node: ast.Module) -> None:
        for child in node.body:
            self.visit(child)
        for site in self.sites:
            tail = site.site.removeprefix(f'{self.module}:')
            if '.' in tail or site.kind in {'connection', 'call_loop'}:
                continue
            flags = set(site.flags) | self._outside(self.path)
            # a statement held in a module constant belongs to the loops of the functions that read it
            if any(tail in names for names in self.loop_names):
                flags.add('loop_site')
            site.flags = sorted(flags)


def _bounded_iterable(node: ast.expr) -> bool:
    """A ``range(...)`` or a chunker (name holds chunk or batch): the loop is one pass per chunk, not per row."""
    if isinstance(node, ast.Call):
        name = _callee(node) or ''
        if name == 'range':
            return len(node.args) >= 3 or any(
                re.search(r'chunk|batch', ast.unparse(a), re.IGNORECASE) for a in node.args
            )
        return bool(re.search(r'chunk|batch|window|page', name, re.IGNORECASE))
    return False


def scan_python(path: Path, repo: Path) -> list[Site]:
    rel = path.relative_to(repo).as_posix()
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=rel)
    module = rel.removesuffix('.py').replace('/', '.').removesuffix('.__init__')
    scanner = _Scanner(rel, module, source, tree)
    scanner.run(tree)
    return scanner.sites


# --- sql files and definer bodies ----------------------------------------------------------------

_SQL_FUNCTION: Final = re.compile(
    r'CREATE\s+(?:OR\s+REPLACE\s+)?FUNCTION\s+([\w.]+)\s*\(', re.IGNORECASE
)


def scan_sql_files(repo: Path) -> list[Site]:
    sites: list[Site] = []
    for path in sorted((repo / 'src/db/sql').glob('*.sql')):
        rel = path.relative_to(repo).as_posix()
        text = path.read_text(encoding='utf-8')
        for match in _SQL_FUNCTION.finditer(text):
            line = text.count('\n', 0, match.start()) + 1
            sites.append(Site(f'{rel}:{match.group(1)}', f'{rel}:{line}', 'sql_file'))
    sites.extend(_definer_bodies(repo))
    return sites


def _definer_bodies(repo: Path) -> list[Site]:
    """The ``SECURITY DEFINER`` function bodies that migrations create (the rest of ``migrations/`` is excluded)."""
    sites: list[Site] = []
    for path in sorted((repo / 'src/db/migrations').rglob('*.py')):
        rel = path.relative_to(repo).as_posix()
        source = path.read_text(encoding='utf-8')
        if 'SECURITY DEFINER' not in source:
            continue
        module = rel.removesuffix('.py').replace('/', '.').removesuffix('.__init__')
        tree = ast.parse(source)
        names = _definer_names(tree)
        if names:
            sites.extend(
                Site(f'{module}:{name}', f'{rel}:{line}', 'sql_file') for name, line in names
            )
        elif _SQL_FUNCTION.search(source):
            match = _SQL_FUNCTION.search(source)
            assert match is not None
            line = source.count('\n', 0, match.start()) + 1
            sites.append(Site(f'{module}:{match.group(1)}', f'{rel}:{line}', 'sql_file'))
    return sites


def _definer_names(tree: ast.Module) -> list[tuple[str, int]]:
    """Names in a module-level ``_FUNCTIONS = ((name, args, returns, body), ...)`` table."""
    found: list[tuple[str, int]] = []
    for node in tree.body:
        value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, 'target', None)
        if (
            isinstance(target, ast.Name)
            and target.id == '_FUNCTIONS'
            and isinstance(value, ast.Tuple)
        ):
            for row in value.elts:
                if isinstance(row, ast.Tuple) and row.elts:
                    first = row.elts[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        found.append((first.value, row.lineno))
    return found


# --- rust ----------------------------------------------------------------------------------------

_RUST_NEW: Final = re.compile(r'Statement::new\(\s*(?:"([^"]*)")?')
_RUST_NAME: Final = re.compile(r'\b(?:const|static|fn)\s+(\w+)')


def cargo_metadata(repo: Path) -> dict[str, Any]:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell, cargo from PATH
        ['cargo', 'metadata', '--offline', '--no-deps', '--format-version', '1'],
        cwd=repo / 'engine',
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if done.returncode != 0:
        raise SystemExit(f'cargo metadata failed: {done.stderr.strip()[:300]}')
    metadata: dict[str, Any] = json.loads(done.stdout)
    return metadata


def shipped_links(metadata: dict[str, Any]) -> dict[str, list[str]]:
    """Crate name to the shipped binary packages that depend on it, directly or through other workspace crates."""
    deps = {p['name']: [d['name'] for d in p['dependencies']] for p in metadata['packages']}
    linked: dict[str, list[str]] = {}
    for binary in SHIPPED_BINARY_PACKAGES:
        if binary not in deps:
            continue
        seen = {binary}
        todo = [binary]
        while todo:
            for dep in deps.get(todo.pop(), []):
                if dep in deps and dep not in seen:
                    seen.add(dep)
                    todo.append(dep)
        for crate in seen:
            linked.setdefault(crate, []).append(binary)
    return linked


def scan_rust(repo: Path, metadata: dict[str, Any]) -> list[Site]:
    links = shipped_links(metadata)
    sites: list[Site] = []
    for path in sorted((repo / 'engine/crates').glob('*/src/**/*.rs')):
        rel = path.relative_to(repo).as_posix()
        crate = rel.split('/')[2]
        lines = path.read_text(encoding='utf-8').splitlines()
        for number, line in enumerate(lines, 1):
            if 'Statement::new(' not in line or 'const fn new' in line:
                continue
            name = _rust_name(lines, number - 1)
            sites.append(
                Site(
                    f'{crate}::{name}',
                    f'{rel}:{number}',
                    'rust',
                    extra={'crate': crate, 'shipped_binaries': links.get(crate, [])},
                )
            )
    return sites


def _rust_name(lines: list[str], index: int) -> str:
    for back in range(index, max(index - 6, -1), -1):
        match = _RUST_NAME.search(lines[back])
        if match:
            return match.group(1)
    return '<anonymous>'


# --- the whole scan ------------------------------------------------------------------------------


def python_files(repo: Path) -> list[Path]:
    found: list[Path] = []
    for root in PY_ROOTS:
        for path in sorted((repo / root).rglob('*.py')):
            rel = path.relative_to(repo).as_posix()
            if not any(rel.startswith(part) for part in EXCLUDED_PARTS):
                found.append(path)
    return found


def scan(repo: Path, metadata: dict[str, Any] | None = None) -> list[Site]:
    sites: list[Site] = []
    for path in python_files(repo):
        sites.extend(scan_python(path, repo))
    sites.extend(scan_sql_files(repo))
    sites.extend(scan_rust(repo, metadata if metadata is not None else cargo_metadata(repo)))
    return sites


def to_json(sites: list[Site]) -> dict[str, Any]:
    rows = []
    for site in sites:
        row = asdict(site)
        row['key'] = site.key
        row['pattern'] = (
            nm.template_pattern(site.text).pattern if site.template and site.text else None
        )
        rows.append(row)
    counts: dict[str, int] = {}
    for site in sites:
        counts[site.kind] = counts.get(site.kind, 0) + 1
    flags: dict[str, int] = {}
    for site in sites:
        for flag in site.flags:
            flags[flag] = flags.get(flag, 0) + 1
    unknown = set(flags) - set(FLAGS)
    if unknown:
        raise ValueError(f'flags outside the registered rules: {sorted(unknown)}')
    return {'schema': 1, 'counts': counts, 'flag_counts': flags, 'sites': rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--out', type=Path, required=True, help='where the JSON inventory is written'
    )
    parser.add_argument('--repo', type=Path, default=REPO)
    parser.add_argument(
        '--cargo-metadata',
        type=Path,
        help='a recorded `cargo metadata` JSON instead of running cargo',
    )
    args = parser.parse_args(argv)
    metadata = json.loads(args.cargo_metadata.read_text()) if args.cargo_metadata else None
    document = to_json(scan(args.repo, metadata))
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps({'counts': document['counts'], 'flags': document['flag_counts']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
