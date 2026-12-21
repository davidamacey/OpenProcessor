#!/usr/bin/env python3
"""Pre-commit guard: a Python test can fail (plan 20, G2 and the zero-match rule).

Reads every ``test_*.py`` and ``*_test.py`` of ``tests/`` and ``frontend/e2e/`` with ``ast``. A test function
(``test*`` at module level or in a ``Test*`` class) is reported when:

* ``no-assertion``: it has no ``assert``, no ``pytest.raises``/``warns``/``fail``, no Playwright ``expect(...)``, no
  call of a function or method whose name holds ``assert`` (``self.assertEqual``, ``mock.assert_called_once``,
  ``np.testing.assert_allclose``), no ``raise AssertionError``, no ``check=True`` call (``subprocess.run`` raises
  on a bad exit), no Playwright ``wait_for``/``wait_for_function``/``wait_for_url``/``wait_for_selector`` (they raise on a
  timeout), and calls no helper of this repository that has
  one (the helper is resolved through the imports, up to two levels). A test that only proves a call does not
  raise says so on its ``def`` line: ``# smoke: <the claim>``.
* ``early-return``: it returns before its first assertion (``if x is None: return`` turns a parametrized
  case into a pass that proved nothing).
* ``unchecked-scan``: it walks the repository tree (``glob``, ``rglob``, ``iterdir``, ``os.walk``, ``git grep``
  or ``git ls-files`` on a root derived from ``__file__``, ``REPO_ROOT`` and the like, not on ``tmp_path``) and
  asserts nothing on the number of files it found (a scan inside an ``assert`` is compared to the expected value). ``tests/_scan.py::scanned(root, pattern)`` raises on an empty
  scan and is the way out; a plain ``assert files`` on the result is accepted.

Violations that existed when the guard landed are in ``baselines/test_assertions.txt``
(``path::function#rule<TAB>1<TAB>reason``); each line carries its own reason and the file only shrinks
(see ``_baseline.py``).

pre-commit runs this as a ``language: system`` hook (https://pre-commit.com/#system): given the staged test files
it reads only those (helpers are resolved wherever they are), with no file names (CI) the whole tree. The planted cases of every rule are in tests/codegen/test_check_test_assertions.py.
"""

from __future__ import annotations

import ast
import functools
import itertools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan
import _baseline
import _test_paths


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'test_assertions.txt'

_SMOKE = re.compile(r'#\s*smoke:\s*\S')
_RAISERS = frozenset({'raises', 'warns', 'deprecated_call', 'fail'})
_WAITS = frozenset({'wait_for', 'wait_for_function', 'wait_for_url', 'wait_for_selector'})
_SCAN_ATTRS = frozenset({'glob', 'rglob', 'iterdir'})
_ROOT_NAMES = frozenset({'REPO_ROOT', 'ROOT', 'REPO', 'PROJECT_ROOT', 'REPO_DIR'})
_HELPER_DEPTH = 2
#: Numbers the scans of this process, so a second scan never reads files a first one cached.
_SCANS = itertools.count()

Func = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class Module:
    rel: str
    tree: ast.Module
    lines: list[str]
    functions: dict[str, Func] = field(default_factory=dict)
    methods: dict[tuple[str, str], Func] = field(default_factory=dict)
    _origins: dict[str, str] | None = None

    @property
    def origins(self) -> dict[str, str]:
        """Imported name -> dotted origin; read only when a helper has to be resolved."""
        if self._origins is None:
            self._origins = _ast_scan.import_origins(self.tree, _module_name(self.rel))
        return self._origins


@dataclass
class Facts:
    """What the rules read of one function, collected in one walk."""

    direct: int | None = None
    calls: list[ast.Call] = field(default_factory=list)
    asserts: list[ast.Assert] = field(default_factory=list)
    fors: list[ast.For] = field(default_factory=list)
    assigns: list[ast.Assign | ast.AnnAssign] = field(default_factory=list)
    returns: list[int] = field(default_factory=list)
    tallies: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Target:
    """A function with the module and class it lives in."""

    module: Module
    owner: str
    func: Func


@dataclass(frozen=True)
class Finding:
    rel: str
    qualname: str
    rule: str

    @property
    def key(self) -> str:
        return f'{self.rel}::{self.qualname}#{self.rule}'


def _module_name(rel: str) -> str:
    parts = rel.removesuffix('.py').split('/')
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


class Repo:
    """The python files of the repository, parsed once, with the helper lookup of the rules."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.modules: dict[str, Module] = {}
        self.broken: list[str] = []
        self._missing: set[str] = set()
        self.first_lines: dict[tuple[int, int], int | None] = {}
        self.module_roots: dict[str, set[str]] = {}
        self._files: dict[tuple[str, str], str | None] = {}
        self._facts: dict[int, Facts] = {}

    def load(self, rel: str) -> Module | None:
        if rel in self.modules:
            return self.modules[rel]
        if rel in self._missing:
            return None
        try:
            text = (self.root / rel).read_text(encoding='utf-8')
            tree = ast.parse(text, filename=rel)
        except (OSError, SyntaxError, UnicodeDecodeError):
            self._missing.add(rel)
            self.broken.append(rel)
            return None
        module = Module(rel, tree, text.splitlines())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                module.functions[node.name] = node
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                        module.methods[(node.name, item.name)] = item
        self.modules[rel] = module
        return module

    def facts(self, func: Func) -> Facts:
        if id(func) not in self._facts:
            self._facts[id(func)] = _facts(func)
        return self._facts[id(func)]

    def _find_file(self, dotted: str, near: str) -> str | None:
        """The repository file of a dotted module name, as pytest's rootdir handling and imports find it."""
        here = near.rsplit('/', 1)[0] + '/' if '/' in near else ''
        if (dotted, here) not in self._files:
            base = dotted.replace('.', '/')
            self._files[(dotted, here)] = next(
                (
                    rel
                    for prefix in ('', 'tests/', 'frontend/e2e/', here)
                    for suffix in ('.py', '/__init__.py')
                    if (self.root / (rel := f'{prefix}{base}{suffix}')).is_file()
                ),
                None,
            )
        return self._files[(dotted, here)]

    def resolve(self, call: ast.Call, where: Target) -> Target | None:
        """The repository function a call names: a function of the module, ``self.method``, or an import."""
        module, func = where.module, call.func
        if isinstance(func, ast.Name):
            if func.id in module.functions:
                return Target(module, '', module.functions[func.id])
            origin = module.origins.get(func.id)
        elif isinstance(func, ast.Attribute):
            if (
                isinstance(func.value, ast.Name)
                and func.value.id in {'self', 'cls'}
                and where.owner
            ):
                method = module.methods.get((where.owner, func.attr))
                return Target(module, where.owner, method) if method else None
            origin = _ast_scan.dotted(func, module.origins)
        else:
            return None
        return self._function_at(origin, module.rel) if origin else None

    def _function_at(self, origin: str, near: str) -> Target | None:
        head, _, name = origin.rpartition('.')
        rel = self._find_file(head, near) if head else None
        module = self.load(rel) if rel else None
        if module is None or name not in module.functions:
            return None
        return Target(module, '', module.functions[name])


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else ''


def _is_assertion(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Raise) and node.exc is not None:
        return 'AssertionError' in ast.unparse(node.exc)
    if isinstance(node, ast.Call):
        name = _call_name(node)
        return (
            'assert' in name.lower()
            or name in _RAISERS | _WAITS
            or (name == 'expect' and isinstance(node.func, ast.Name))
            or any(
                kw.arg == 'check' and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
        )
    return False


def _facts(func: Func) -> Facts:
    """One pass over the function: its assertions, calls, loops and the returns of the function itself."""
    facts = Facts()
    stack: list[tuple[ast.AST, bool]] = [(stmt, False) for stmt in func.body]
    while stack:
        node, nested = stack.pop()
        if isinstance(node, ast.Return) and not nested:
            facts.returns.append(node.lineno)
        elif isinstance(node, ast.Call):
            facts.calls.append(node)
            fills = _call_name(node) in {'append', 'add', 'extend', 'update'}
            if (
                fills
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
            ):
                facts.tallies.add(node.func.value.id)
        elif isinstance(node, ast.Assert):
            facts.asserts.append(node)
        elif isinstance(node, ast.For):
            facts.fors.append(node)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            facts.tallies.add(node.target.id)
        elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            facts.assigns.append(node)
        line = getattr(node, 'lineno', None)
        if (
            line is not None
            and _is_assertion(node)
            and (facts.direct is None or line < facts.direct)
        ):
            facts.direct = line
        inner = nested or isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef
        )
        stack.extend((child, inner) for child in ast.iter_child_nodes(node))
    return facts


def _first_assertion_line(repo: Repo, where: Target, depth: int) -> int | None:
    """The first line of the function that asserts: an assertion, or a call of a helper that does."""
    memo = (id(where.func), depth)
    if memo in repo.first_lines:
        return repo.first_lines[memo]
    facts = repo.facts(where.func)
    best = facts.direct
    if depth > 0:
        for call in facts.calls:
            if best is not None and call.lineno >= best:
                continue
            helper = repo.resolve(call, where)
            if helper is not None and _first_assertion_line(repo, helper, depth - 1) is not None:
                best = call.lineno
    repo.first_lines[memo] = best
    return best


def _smoke_marked(module: Module, func: Func) -> bool:
    """The ``# smoke: <claim>`` pragma on a line of the signature (the ``def`` line up to the body)."""
    last = func.body[0].lineno - 1 if func.body else func.lineno
    return any(
        _SMOKE.search(module.lines[i - 1]) for i in range(func.lineno, max(last, func.lineno) + 1)
    )


def _rooted(expr: ast.AST, tainted: set[str]) -> bool:
    return any(
        (isinstance(n, ast.Name) and (n.id == '__file__' or n.id in tainted))
        or (isinstance(n, ast.Call) and _call_name(n) == 'cwd')
        for n in ast.walk(expr)
    )


def _grow_tainted(assigns: list[ast.Assign | ast.AnnAssign], tainted: set[str]) -> None:
    for _ in range(3):
        for node in assigns:
            if node.value is not None and _rooted(node.value, tainted):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                tainted.update(t.id for t in targets if isinstance(t, ast.Name))


def _tainted_names(repo: Repo, module: Module, facts: Facts) -> set[str]:
    """Names that hold a path inside this repository: ``__file__``, ``REPO_ROOT`` and what is built from them."""
    if module.rel not in repo.module_roots:
        top = set(_ROOT_NAMES)
        _grow_tainted(
            [n for n in module.tree.body if isinstance(n, ast.Assign | ast.AnnAssign)],
            top,
        )
        repo.module_roots[module.rel] = top
    tainted = set(repo.module_roots[module.rel])
    _grow_tainted(facts.assigns, tainted)
    return tainted


def _scan_calls(facts: Facts, tainted: set[str]) -> list[ast.Call]:
    """Calls that walk a directory of the repository tree."""
    found: list[ast.Call] = []
    for node in facts.calls:
        name = _call_name(node)
        on_a_path = isinstance(node.func, ast.Attribute) and _rooted(node.func.value, tainted)
        if (name in _SCAN_ATTRS and on_a_path) or (
            name == 'walk' and node.args and _rooted(node.args[0], tainted)
        ):
            found.append(node)
        elif name in {'run', 'check_output'} and node.args and isinstance(node.args[0], ast.List):
            words = [e.value for e in node.args[0].elts if isinstance(e, ast.Constant)]
            if words[:1] == ['git'] and {'grep', 'ls-files'} & set(words):
                found.append(node)
    return found


def _scan_results(facts: Facts, scans: list[ast.Call]) -> set[str]:
    """Names bound to what a scan returned; for a loop over it, the counters and lists the loop fills."""
    inside = {id(n) for scan in scans for n in ast.walk(scan)}
    names: set[str] = set()
    for node in facts.assigns:
        if node.value is not None and any(id(n) in inside for n in ast.walk(node.value)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    for loop in facts.fors:
        if any(id(n) in inside for n in ast.walk(loop.iter)):
            names.update(facts.tallies)
    return names


def _asserts_size(facts: Facts, results: set[str]) -> bool:
    if any(_call_name(call) == 'scanned' for call in facts.calls):
        return True
    for node in facts.asserts:
        inner = list(ast.walk(node.test))
        if any(isinstance(n, ast.Name) and n.id in results for n in inner):
            return True
        if any(isinstance(n, ast.Call) and _call_name(n) == 'len' for n in inner):
            return True
    return False


def check_function(repo: Repo, where: Target) -> list[Finding]:
    module, func = where.module, where.func
    qualname = f'{where.owner}::{func.name}' if where.owner else func.name
    facts = repo.facts(func)
    found: list[Finding] = []
    # The helpers are resolved only when they can change the answer: no direct assertion, or a return before it.
    needs_helpers = facts.direct is None or any(line < facts.direct for line in facts.returns)
    first = _first_assertion_line(repo, where, _HELPER_DEPTH) if needs_helpers else facts.direct
    if first is None:
        if not _smoke_marked(module, func):
            found.append(Finding(module.rel, qualname, 'no-assertion'))
    elif any(line < first for line in facts.returns):
        found.append(Finding(module.rel, qualname, 'early-return'))
    if any(_call_name(c) in _SCAN_ATTRS | {'walk', 'run', 'check_output'} for c in facts.calls):
        compared = {id(n) for a in facts.asserts for n in ast.walk(a.test)}
        scans = [
            scan
            for scan in _scan_calls(facts, _tainted_names(repo, module, facts))
            if id(scan) not in compared
        ]
        if scans and not _asserts_size(facts, _scan_results(facts, scans)):
            found.append(Finding(module.rel, qualname, 'unchecked-scan'))
    return found


def check_module(repo: Repo, module: Module) -> list[Finding]:
    found: list[Finding] = []
    for node in module.tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
            'test'
        ):
            found.extend(check_function(repo, Target(module, '', node)))
        elif isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
            for item in node.body:
                if isinstance(
                    item, ast.FunctionDef | ast.AsyncFunctionDef
                ) and item.name.startswith('test'):
                    found.extend(check_function(repo, Target(module, node.name, item)))
    return found


@functools.cache
def _repo_of(scan_key: tuple[Path, int]) -> Repo:
    """One :class:`Repo` per scan in each worker, so a helper module is parsed once per process."""
    return Repo(scan_key[0])


def _check_file(scan_key: tuple[Path, int], rel: str) -> tuple[list[Finding], list[str]]:
    repo = _repo_of(scan_key)
    module = repo.load(rel)
    return ([] if module is None else check_module(repo, module)), list(repo.broken)


def find_violations(root: Path, only: set[str] | None = None) -> tuple[list[Finding], list[str]]:
    rels = [
        rel
        for rel in (sorted(only) if only is not None else _ast_scan.tracked_files(root))
        if _test_paths.is_python_test(rel)
    ]
    check = functools.partial(_check_file, (root, next(_SCANS)))
    found: list[Finding] = []
    broken: set[str] = set()
    for findings, unreadable in _ast_scan.map_files(check, rels):
        found.extend(findings)
        broken.update(unreadable)
    return found, sorted(broken)


def scan(root: Path, only: set[str] | None = None) -> tuple[dict[str, int], list[str]]:
    found, broken = find_violations(root, only)
    counts: dict[str, int] = {}
    for finding in found:
        counts[finding.key] = counts.get(finding.key, 0) + 1
    return counts, broken


def main(argv: list[str] | None = None) -> int:
    return int(
        _baseline.run_scan_ratchet(
            argv,
            doc=__doc__,
            baseline_path=BASELINE_PATH,
            repo_root=REPO_ROOT,
            scan=scan,
            unit='violation(s)',
            unreadable='cannot be parsed',
            failure=(
                'a test that cannot fail (no assertion, an early return, an unchecked scan); '
                'see scripts/codegen/check_test_assertions.py'
            ),
            unique_reasons=True,
            scoped=_baseline.Scoped(
                reads=_test_paths.is_python_test,
                scan=scan,
                file_of_key=lambda key: key.split('::', 1)[0],
            ),
        )
    )


if __name__ == '__main__':
    sys.exit(main())
