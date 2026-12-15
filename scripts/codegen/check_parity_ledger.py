#!/usr/bin/env python3
"""Pre-commit guard: a deleted Python test has a row in the parity ledger.

The Rust port deletes Python tests with the Python routes they covered (docs/design/v070_rebuild/
18a_backend_rust_port_slices.md, section 3.2). Each deleted test id needs one row in
``tests/parity/ledger/<slice>.tsv``: ``<test id><TAB><replacement>``. The id is
``<path>::<function>`` or ``<path>::<Class>::<function>`` (a parametrized test is one row).
The replacement says what now proves the behaviour, in one of six forms:

* ``rust: <path>::<name>``  a Rust test; the file must exist and contain ``fn <name>``
* ``diff: <family>/<glob>``  differential cases: a family of ``tests/differential/families.toml``
  and a glob that matches at least one operation id of ``contracts/openapi/*.json``
* ``contract: <file> <what is checked>``  a check against a committed contract file
* ``gone: <reason>``  a behaviour removed on purpose, with the reason
* ``hook: <hook id>``  a whole-repo checker that a hook of ``.pre-commit-config.yaml`` runs on every file in the
  ``precommit`` tier of ``scripts/test/tiers.toml``: the test that ran the same checker over the tree was a
  second run of it. The hook must run in the ``pre-commit`` or ``pre-push`` stage (not only ``manual``), and no
  tier may list it in ``covers_hooks`` (the round skips such a hook). The unit tests of the checker stay.
* ``python: <test id>``  a Python test that exists: the test was renamed, or another test took
  its assertions over (the id must name a test function that is in the tree)

A replacement that names a test must name one that RUNS (plan 20, G11): a ``rust:`` target that is
``#[ignore]``d outside a card device file, or sits in a test target whose cargo feature no tier of
``scripts/test/tiers.toml`` switches on, and a ``python:`` target whose markers put it in no tier, are
refused: a row that points at a test nothing runs is a proof that never executes.

Which tests were deleted comes from git: the staged change by default, or two commits
(``--between A B``, for a sweep over a merged range). A test counts as deleted when its
``(class, function)`` is gone from its file; moving a file with the names unchanged is not a deletion.
Rows are also checked on their own: well-formed, resolvable, unique, and never for a test that still
exists (``--ledger-only`` checks nothing else). A failure prints the rows still to fill in.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import functools
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = 'tests/parity/ledger'
TEST_FILE = re.compile(r'^tests/(?:.*/)?(?:test_[^/]*|[^/]*_test)\.py$')
FORMS = ('rust:', 'diff:', 'contract:', 'gone:', 'python:', 'hook:')
HOOK_STAGES = ('pre-commit', 'pre-push')
HOOK_ID = re.compile(r'^\s*-\s+id:\s*(\S+)', re.MULTILINE)
HOOK_STAGE_LINE = re.compile(r'^\s+stages:\s*\[([^\]]*)\]', re.MULTILINE)


@dataclass(frozen=True)
class Row:
    test_id: str
    replacement: str
    where: str


def git(root: Path, *args: str) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', *args], cwd=root, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f'git {" ".join(args)}: {done.stderr.strip()}')
    return done.stdout


@functools.cache
def parsed(source: str, path: str) -> ast.Module:
    """One parse per module text: a ledger of thousands of rows names a few hundred files."""
    return ast.parse(source, filename=path)


def test_ids_in(source: str, path: str) -> set[tuple[str, str]]:
    """``(class, function)`` of every test function in a module; class is '' at module level."""
    found: set[tuple[str, str]] = set()
    tree = parsed(source, path)

    def walk(body: list[ast.stmt], owner: str) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                'test'
            ):
                found.add((owner, node.name))
            elif isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
                walk(node.body, f'{owner}::{node.name}'.lstrip(':'))

    walk(tree.body, '')
    return found


def node_id(path: str, owner: str, function: str) -> str:
    return '::'.join(part for part in (path, owner, function) if part)


def changes(root: Path, between: tuple[str, str] | None) -> list[tuple[str, str, str]]:
    """``(status, old path, new path)`` of every removed, modified or renamed file under tests/."""
    if between is None:
        try:
            git(root, 'rev-parse', '--verify', '-q', 'HEAD')
        except RuntimeError:
            return []
        args = [
            'diff',
            '--cached',
            '--name-status',
            '-M',
            '--diff-filter=DMR',
            'HEAD',
            '--',
            'tests/',
        ]
    else:
        args = ['diff', '--name-status', '-M', '--diff-filter=DMR', *between, '--', 'tests/']
    rows = []
    for line in git(root, *args).splitlines():
        status, *paths = line.split('\t')
        rows.append((status[0], paths[0], paths[-1]))
    return rows


def read_at(root: Path, revision: str, path: str) -> str:
    return git(root, 'show', f'{revision}:{path}')


def deleted_ids(root: Path, between: tuple[str, str] | None) -> list[str]:
    old_rev, new_rev = (between[0], between[1]) if between else ('HEAD', '')
    deleted: list[str] = []
    for status, old_path, new_path in changes(root, between):
        if not TEST_FILE.match(old_path):
            continue
        old = test_ids_in(read_at(root, old_rev, old_path), old_path)
        new: set[tuple[str, str]] = set()
        if status != 'D' and TEST_FILE.match(new_path):
            new = test_ids_in(read_at(root, new_rev, new_path), new_path)
        deleted += [node_id(old_path, owner, name) for owner, name in sorted(old - new)]
    return deleted


def read_rows(root: Path) -> tuple[list[Row], list[str]]:
    rows: list[Row] = []
    problems: list[str] = []
    for ledger in sorted((root / LEDGER_DIR).glob('*.tsv')):
        for number, raw in enumerate(ledger.read_text(encoding='utf-8').splitlines(), start=1):
            if not raw.strip() or raw.startswith('#'):
                continue
            where = f'{ledger.relative_to(root).as_posix()}:{number}'
            test_id, tab, replacement = raw.partition('\t')
            if not tab or not test_id.strip() or not replacement.strip():
                problems.append(f'{where}: want "<test id><TAB><replacement>"')
                continue
            rows.append(Row(test_id.strip(), replacement.strip(), where))
    return rows, problems


def defined(root: Path, test_id: str) -> bool:
    path, _, rest = test_id.partition('::')
    file = root / path
    if not file.is_file() or not rest:
        return False
    *owners, function = rest.split('::')
    try:
        return ('::'.join(owners), function) in test_ids_in(file.read_text(encoding='utf-8'), path)
    except SyntaxError:
        return False


def check_replacement(root: Path, row: Row, view: TierView) -> str | None:
    text = row.replacement
    if not text.startswith(FORMS):
        return f'{row.where}: replacement must start with one of {", ".join(FORMS)}'
    form, _, body = text.partition(':')
    body = body.strip()
    if not body:
        return f'{row.where}: "{form}:" needs content'
    if form == 'rust':
        return check_rust(root, row, body, view)
    if form == 'contract' and not (root / body.split()[0]).is_file():
        return f'{row.where}: {body.split()[0]} is not a contract file in the tree'
    if form == 'diff':
        return check_diff(root, row, body)
    if form == 'python':
        return check_python(root, row, body, view)
    if form == 'hook':
        return check_hook(root, row, body, view)
    return None


def hook_stages(root: Path, hook_id: str) -> list[str] | None:
    """The stages the config gives ``hook_id`` (none given: every stage), or None when no hook has that id."""
    config = root / '.pre-commit-config.yaml'
    if not config.is_file():
        return None
    text = config.read_text(encoding='utf-8')
    starts = list(HOOK_ID.finditer(text))
    for index, found in enumerate(starts):
        if found.group(1) != hook_id:
            continue
        block = text[
            found.end() : starts[index + 1].start() if index + 1 < len(starts) else len(text)
        ]
        listed = HOOK_STAGE_LINE.search(block)
        if listed is None:
            return list(HOOK_STAGES)
        return [name.strip() for name in listed.group(1).split(',') if name.strip()]
    return None


def check_hook(root: Path, row: Row, body: str, view: TierView) -> str | None:
    stages = hook_stages(root, body)
    if stages is None:
        return f'{row.where}: {body} is not a hook id of .pre-commit-config.yaml'
    if not set(stages) & set(HOOK_STAGES):
        return f'{row.where}: hook {body} runs only in {", ".join(stages)}, so no round or push runs it'
    if not view.available:
        return None
    names = view.tier_covers()
    if 'precommit' not in names:
        return f'{row.where}: scripts/test/tiers.toml has no tier "precommit" that runs the hooks'
    skipped = sorted(tier for tier, hooks in names.items() if body in hooks)
    if skipped:
        return f'{row.where}: hook {body} is skipped by the round (covers_hooks of {", ".join(skipped)})'
    return None


def check_rust(root: Path, row: Row, body: str, view: TierView) -> str | None:
    path, _, name = body.partition('::')
    file = root / path
    if not name or not file.is_file() or f'fn {name}' not in file.read_text(encoding='utf-8'):
        return (
            f'{row.where}: no Rust test {body} (want <path>::<name> of a file holding `fn <name>`)'
        )
    return rust_target_problem(view, row, path, name)


def check_python(root: Path, row: Row, body: str, view: TierView) -> str | None:
    if not defined(root, body):
        return f'{row.where}: no Python test {body} in the tree (want <path>::<name>)'
    if view.available:
        path = body.partition('::')[0]
        view.python_marks[body] = (row.where, python_target_markers(view.text(path), path, body))
    return None


class TierView:
    """What the tiers run, read once per check (a ledger has thousands of rows).

    ``available`` is false in a tree with no tier list (a scratch tree of a test), where nothing is checked."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.tiers_path = root / 'scripts' / 'test' / 'tiers.toml'
        self.available = self.tiers_path.is_file() and (root / 'pyproject.toml').is_file()
        self._features: tuple[Any, set[tuple[str, str]]] | None = None
        self._texts: dict[str, str] = {}
        self.python_marks: dict[str, tuple[str, list[str]]] = {}

    def text(self, rel: str) -> str:
        if rel not in self._texts:
            self._texts[rel] = (self.root / rel).read_text(encoding='utf-8')
        return self._texts[rel]

    def features(self) -> tuple[Any, set[tuple[str, str]]]:
        """The cargo workspace and the ``(crate, feature)`` pairs some tier switches on."""
        if self._features is None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'test'))
            import _rust_features
            import tiers as tier_list

            workspace = _rust_features.Workspace(self.root)
            tiers = tier_list.load(self.tiers_path)
            self._features = (
                workspace,
                workspace.closure(_rust_features.features_of_tiers(self.root, tiers)),
            )
        return self._features

    def tier_covers(self) -> dict[str, list[str]]:
        """Each tier's name and the hooks it makes the round skip."""
        data = tomllib.loads(self.text('scripts/test/tiers.toml'))
        return {tier['name']: list(tier.get('covers_hooks', [])) for tier in data.get('tier', [])}

    def unselected_python(self) -> list[str]:
        """Problems for the ``python:`` targets whose markers no tier selects (one pass over all of them)."""
        if not self.python_marks:
            return []
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import check_tier_matrix

        tiers = check_tier_matrix.tier_list.load(self.tiers_path)
        orphans, _ = check_tier_matrix.assign_ids(
            self.root, tiers, {test_id: marks for test_id, (_, marks) in self.python_marks.items()}
        )
        return [
            f'{self.python_marks[test_id][0]}: {test_id} carries the markers '
            f'{self.python_marks[test_id][1] or "none"}, which no tier of scripts/test/tiers.toml '
            'selects, so nothing runs it'
            for test_id in orphans
        ]


def _attributes_above(text: str, name: str) -> str:
    """The attribute lines directly above ``fn <name>`` (``#[test]``, ``#[ignore = ...]``, doc comments)."""
    lines = text.splitlines()
    index = next(i for i, line in enumerate(lines) if re.search(rf'\bfn {re.escape(name)}\b', line))
    above: list[str] = []
    for line in reversed(lines[:index]):
        if not line.strip().startswith(('#[', '//')):
            break
        above.append(line)
    return '\n'.join(above)


def rust_target_problem(view: TierView, row: Row, path: str, name: str) -> str | None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _rust_features
    import check_device_tests

    text = view.text(path)
    if '#[ignore' in _attributes_above(text, name) and not check_device_tests.uses_card(text):
        return (
            f'{row.where}: {path}::{name} is #[ignore]d and {path} is no card device file, '
            'so no tier runs it'
        )
    parts = path.split('/')
    if (
        not view.available
        or len(parts) < 5
        or parts[3] not in {'tests', 'benches'}
        or not (view.root / _rust_features.CRATES_DIR / parts[2] / 'Cargo.toml').is_file()
    ):
        return None
    workspace, on = view.features()
    crate = parts[2]
    needed = _rust_features.features_gating_test(
        workspace, crate, '/'.join(parts[3:]), text
    ) | _rust_features.cfg_features(text)
    missing = sorted(f for f in needed if (crate, f) not in on)
    if missing:
        return (
            f'{row.where}: {path}::{name} needs the cargo feature(s) {", ".join(missing)} of {crate}, '
            'which no tier of scripts/test/tiers.toml switches on'
        )
    return None


def _marker_names(node: ast.AST) -> set[str]:
    return {
        n.attr
        for n in ast.walk(node)
        if isinstance(n, ast.Attribute) and ast.unparse(n.value) in {'pytest.mark', 'mark'}
    }


def python_target_markers(source: str, path: str, test_id: str) -> list[str]:
    """The pytest marker names a test carries in its own source: the module's ``pytestmark``, its classes, itself."""
    *owners, function = test_id.partition('::')[2].split('::')
    body: list[ast.stmt] = parsed(source, path).body
    names: set[str] = set()
    for node in body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'pytestmark' for t in node.targets
        ):
            names |= _marker_names(node.value)
    for owner in owners:
        cls = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == owner)
        names |= {m for d in cls.decorator_list for m in _marker_names(d)}
        body = cls.body
    func = next(
        n
        for n in body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == function
    )
    names |= {m for d in func.decorator_list for m in _marker_names(d)}
    return sorted(names)


def check_diff(root: Path, row: Row, body: str) -> str | None:
    family, _, pattern = body.partition('/')
    if not pattern:
        return f'{row.where}: "diff:" wants <family>/<operation id glob>'
    sys.path.insert(0, str(REPO_ROOT / 'tests' / 'differential'))
    import families as fam

    known = {f.name for f in fam.load_families(root / 'tests/differential/families.toml')}
    if family not in known:
        return f'{row.where}: {family} is not a family of tests/differential/families.toml'
    ids = [op.operation_id for op in fam.load_operations(root / 'contracts/openapi')]
    if not any(fnmatch.fnmatchcase(operation_id, pattern) for operation_id in ids):
        return f'{row.where}: no operation id matches {pattern}'
    return None


def ledger_problems(root: Path) -> tuple[list[Row], list[str]]:
    rows, problems = read_rows(root)
    view = TierView(root)
    seen: dict[str, str] = {}
    for row in rows:
        if row.test_id in seen:
            problems.append(f'{row.where}: {row.test_id} already has a row at {seen[row.test_id]}')
        seen[row.test_id] = row.where
        if defined(root, row.test_id):
            problems.append(f'{row.where}: {row.test_id} still exists, so it needs no row')
        replacement_problem = check_replacement(root, row, view)
        if replacement_problem:
            problems.append(replacement_problem)
    return rows, problems + view.unselected_python()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument(
        '--between', nargs=2, metavar=('OLD', 'NEW'), help='two commits instead of the index'
    )
    parser.add_argument(
        '--ledger-only', action='store_true', help='check the ledger files, not git'
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    rows, problems = ledger_problems(root)
    missing: list[str] = []
    if not args.ledger_only:
        try:
            have = {row.test_id for row in rows}
            missing = [
                t
                for t in deleted_ids(root, tuple(args.between) if args.between else None)
                if t not in have
            ]
        except (RuntimeError, SyntaxError) as error:
            print(f'check_parity_ledger: cannot read the change: {error}', file=sys.stderr)
            return 2
    for problem in problems:
        print(problem)
    if missing:
        print('Deleted tests with no row in tests/parity/ledger/<slice>.tsv; add one row each:')
        for test_id in missing:
            print(
                f'{test_id}\t<rust: path::name | diff: family/glob | contract: file what | hook: hook id | gone: reason>'
            )
    return 1 if problems or missing else 0


if __name__ == '__main__':
    sys.exit(main())
