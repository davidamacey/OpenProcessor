#!/usr/bin/env python3
"""Guard: every test belongs to exactly one tier of ``scripts/test/tiers.toml`` (plan 20, G6).

Static mode (the pre-commit hook; no test is collected, under a second):

* the tier list loads (``scripts/test/tiers.py``), ``junit`` names are unique, every ``needs`` entry is a known
  kind (``images``, ``archive:<name>``, ``engines:<card>``, ``harness:<project>``, ``install:<project>``, ``owner-key:<project>``,
  ``gpu:<n>``, ``input:<NAME>``, ``mac``), every ``covers_hooks`` entry is a hook id of ``.pre-commit-config.yaml``;
* every tier of a named set (``[sets]``) is a tier that a round track runs;
* every ``round`` track is a track of ``scripts/test/round.sh`` (``PHASE_TRACKS``) and every ``ci`` job
  (``workflow.yml#job``) exists in its workflow under ``.github/workflows``;
* every pytest marker (``markers`` of ``pyproject.toml`` and ``frontend/e2e/pytest.ini``, ``addinivalue_line``
  calls in the conftests) is named by some tier's selection or is a listed modifier (``MODIFIERS`` below);
* every nextest profile a tier names exists in ``engine/.config/nextest.toml`` with ``report-skipped = "all"``
  in its ``junit`` table (nexte.st, "JUnit support": the default leaves ignored tests out of the report);
* every cargo feature that a ``[[test]]``/``[[bench]]``/``[[example]]`` ``required-features`` or a test
  ``#[cfg(feature = ...)]`` needs is switched on by a tier (``_rust_features.py``);
* every test file of every language lies under the ``paths`` of a tier that runs that kind of test: Python tests
  (``tests/``, ``frontend/e2e/``, any other ``tests`` folder), Rust test files, vitest files, iOS and Android
  test sources, the C++ ctest sources of the video engine; every test target of ``phone/ios/project.yml`` is a
  folder under such a path.

``--ids`` (the first step of a test round and the CI collection step; one pytest collection, minutes): every
collected pytest id is in exactly one pytest tier. The collection runs ``pytest --collect-only`` with a marker
expression that names every tier marker (the tier markers of ``tests/_tiers.py`` deselect a test unless the
expression asks for it), a plugin of this file dumps each id with its markers, and each tier's ``-m`` expression is
evaluated in memory with pytest's own ``Expression`` (``_pytest.mark.expression``: private API of the pinned pytest;
``tests/codegen/test_check_tier_matrix.py`` pins the import, so a pytest that moves it fails loudly), including the
rule of ``tests/_tiers.py`` that a tier marker's tests run only in a tier whose expression names it.
``--nextest PROFILE=FILE`` (repeatable; FILE is the ``cargo nextest list --run-ignored all --message-format json
--profile PROFILE`` output of one archive): every test is selected by exactly one of the given profiles.

Vitest and Playwright tests and the phone tests are mapped by file path: collecting them needs their own
toolchain; the verdict (``gate_verdict.py``) compares what each runner listed with what it ran.

Proofs of each rule: ``tests/codegen/test_check_tier_matrix.py``.
"""

from __future__ import annotations

import argparse
import ast
import configparser
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Final


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'test'))
import _ast_scan
import _rust_features
import _test_paths
import tiers as tier_list


REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DUMP_ENV: Final = 'TIER_MATRIX_IDS_OUT'

# Markers that qualify a test without choosing a tier: another marker or the folder already does that.
MODIFIERS: Final = {
    'integration': 'groups tests in the offline tier; selects nothing',
    'unbound': 'opts a test out of the default project binding',
    'real_auth': 'the test builds its own authenticated app',
    'slow': 'a test that waits out real time; with -m native it runs once',
    'live_serial': 'orders the parallel and the serial part of the live tier; the tier expressions name it',
    'not_at_scale': 'excludes the db tests that build their own projects from the scale gate (scripts/validation/ch2_gate.sh), the db tier runs them',
    'live': 'the e2e live suite: its tiers override the addopts expression that excludes it',
}
_NEEDS = re.compile(
    r'^(?:images|mac|feature:[\w-]+|archive:[\w-]+|engines:\d+|harness:[\w-]+|install:[\w-]+|owner-key:[\w-]+|gpu:\d+|input:(?:[a-z0-9_]+\.)?[A-Z][A-Z0-9_]*)$'
)
_PYTEST_KINDS: Final = {'pytest'}
# Which tier kinds may run the tests of a file kind.
_RUNNERS: Final = {
    'python': {'pytest', 'playwright', 'script'},
    'rust': {'nextest'},
    'vitest': {'vitest'},
    'swift': {'xcode'},
    'kotlin': {'gradle'},
    'ctest': {'ctest'},
}
_HOOK_ID = re.compile(r'^\s*-\s+id:\s*(\S+)', re.MULTILINE)


class MatrixError(Exception):
    """The tier matrix could not be read."""


# --- static mode -----------------------------------------------------------------------------------------------


def tracked(root: Path) -> list[str]:
    return list(_ast_scan.tracked_files(root))


def hook_ids(root: Path) -> set[str]:
    return set(_HOOK_ID.findall((root / '.pre-commit-config.yaml').read_text(encoding='utf-8')))


def round_tracks(root: Path) -> set[str]:
    text = (root / 'scripts' / 'test' / 'round.sh').read_text(encoding='utf-8')
    block = re.search(r'PHASE_TRACKS=\((.*?)\n\)', text, re.DOTALL)
    if block is None:
        raise MatrixError('scripts/test/round.sh has no PHASE_TRACKS table')
    return {track for names in re.findall(r'="([^"]*)"', block.group(1)) for track in names.split()}


def workflow_jobs(root: Path, workflow: str) -> set[str] | None:
    path = root / '.github' / 'workflows' / workflow
    if not path.is_file():
        return None
    lines = path.read_text(encoding='utf-8').splitlines()
    start = next((i for i, line in enumerate(lines) if line.rstrip() == 'jobs:'), None)
    if start is None:
        return set()
    jobs: set[str] = set()
    for line in lines[start + 1 :]:
        if line and not line.startswith((' ', '#')):
            break
        found = re.match(r'^  ([A-Za-z0-9_-]+):\s*(?:#.*)?$', line)
        if found:
            jobs.add(found.group(1))
    return jobs


def check_tier_fields(root: Path, tiers: list[tier_list.Tier]) -> list[str]:
    errors: list[str] = []
    junit_names = [t.junit for t in tiers]
    errors += [
        f'junit file {j} is written by more than one tier'
        for j in sorted({j for j in junit_names if junit_names.count(j) > 1})
    ]
    hooks, tracks = hook_ids(root), round_tracks(root)
    for tier in tiers:
        errors += [
            f'tier {tier.name}: needs {n!r} is not a known kind'
            for n in tier.needs
            if not _NEEDS.match(n)
        ]
        errors += [
            f'tier {tier.name}: covers_hooks names {h!r}, no hook of .pre-commit-config.yaml'
            for h in tier.covers_hooks
            if h not in hooks
        ]
        if tier.in_round and tier.round not in tracks:
            errors.append(
                f'tier {tier.name}: round track {tier.round!r} is not a track of scripts/test/round.sh'
            )
        if not tier.ci.startswith('none'):
            workflow, _, job = tier.ci.partition('#')
            job = job.split()[0] if job.split() else ''
            jobs = workflow_jobs(root, workflow)
            if jobs is None:
                errors.append(
                    f'tier {tier.name}: ci workflow {workflow!r} is not under .github/workflows'
                )
            elif job not in jobs:
                errors.append(f'tier {tier.name}: ci job {job!r} is not a job of {workflow}')
    return errors


def check_sets(tiers: list[tier_list.Tier], tiers_path: Path) -> list[str]:
    errors: list[str] = []
    by_name = {t.name: t for t in tiers}
    for name, members in tier_list.load_sets(tiers_path).items():
        for member in members:
            if member not in by_name:
                errors.append(f'tier set {name}: names an unknown tier {member!r}')
            elif not by_name[member].in_round:
                errors.append(f'tier set {name}: {member!r} runs in no round track')
            elif by_name[member].on_request:
                errors.append(f'tier set {name}: {member!r} runs on request only')
    return errors


def declared_markers(root: Path) -> set[str]:
    names: set[str] = set()
    with (root / 'pyproject.toml').open('rb') as handle:
        for line in (
            tomllib.load(handle)
            .get('tool', {})
            .get('pytest', {})
            .get('ini_options', {})
            .get('markers', [])
        ):
            names.add(line.split(':', 1)[0].strip().split('(')[0])
    ini = root / 'frontend' / 'e2e' / 'pytest.ini'
    if ini.is_file():
        parser = configparser.ConfigParser()
        parser.read(ini, encoding='utf-8')
        for line in parser.get('pytest', 'markers', fallback='').splitlines():
            if line.strip():
                names.add(line.split(':', 1)[0].strip().split('(')[0])
    for rel in tracked(root):
        if rel.endswith('conftest.py') and rel.startswith(('tests/', 'frontend/e2e/')):
            names |= _conftest_markers((root / rel).read_text(encoding='utf-8'))
    return names


def _conftest_markers(text: str) -> set[str]:
    names: set[str] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'addinivalue_line'
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 'markers'
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            names.add(node.args[1].value.split(':', 1)[0].strip().split('(')[0])
    return names


def tier_selector_words(root: Path, tiers: list[tier_list.Tier]) -> set[str]:
    words: set[str] = set()
    for tier in tiers:
        select = (
            tier_list.marker_expression(tier, root / 'pyproject.toml')
            if tier.kind == 'pytest'
            else tier.select
        )
        words |= set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', select))
    return words


def check_markers(root: Path, tiers: list[tier_list.Tier]) -> list[str]:
    words = tier_selector_words(root, tiers)
    return [
        f'pytest marker {name!r} is no tier selector and no listed modifier (add it to a tier of scripts/test/tiers.toml, '
        'or to MODIFIERS of check_tier_matrix.py with its reason)'
        for name in sorted(declared_markers(root))
        if name not in words and name not in MODIFIERS
    ]


def check_nextest_profiles(root: Path, tiers: list[tier_list.Tier]) -> list[str]:
    path = root / 'engine' / '.config' / 'nextest.toml'
    with path.open('rb') as handle:
        profiles = tomllib.load(handle).get('profile', {})
    errors: list[str] = []
    for tier in tiers:
        if tier.kind != 'nextest':
            continue
        found = re.search(r'profile=(\S+)', tier.select)
        if found is None:
            errors.append(
                f'tier {tier.name}: a nextest tier names its profile as "profile=<name>" in select'
            )
            continue
        profile = profiles.get(found.group(1))
        if profile is None:
            errors.append(
                f'tier {tier.name}: profile {found.group(1)!r} is not in engine/.config/nextest.toml'
            )
        elif profile.get('junit', {}).get('report-skipped') != 'all':
            errors.append(f'profile {found.group(1)}: its junit table needs report-skipped = "all"')
    return errors


def check_cargo_features(root: Path, tiers: list[tier_list.Tier]) -> list[str]:
    ws = _rust_features.Workspace(root)
    on = ws.closure(_rust_features.features_of_tiers(root, tiers))
    errors: list[str] = []
    for crate in ws.graph:
        for target, features in sorted(_rust_features.required_features(ws, crate).items()):
            errors += [
                f'{crate}: target {target} needs feature {f!r}, which no tier switches on'
                for f in sorted(features)
                if (crate, f) not in on
            ]
    for rel in tracked(root):
        parts = rel.split('/')
        if (
            len(parts) > 4
            and rel.startswith(_rust_features.CRATES_DIR + '/')
            and parts[3] in {'tests', 'benches'}
            and rel.endswith('.rs')
        ):
            crate, inside = parts[2], '/'.join(parts[3:])
            text = (root / rel).read_text(encoding='utf-8')
            features = _rust_features.features_gating_test(
                ws, crate, inside, text
            ) | _rust_features.cfg_features(text)
            errors += [
                f'{rel}: tests need feature {f!r}, which no tier switches on'
                for f in sorted(features)
                if (crate, f) not in on
            ]
    return sorted(set(errors))


def _file_kind(rel: str) -> str | None:
    if _test_paths.is_python_test(rel):
        return 'python'
    if rel.startswith('engine/crates/') and '/tests/' in rel and rel.endswith('.rs'):
        return 'rust'
    if _test_paths.is_vitest(rel):
        return 'vitest'
    if _test_paths.is_swift_test(rel):
        return 'swift'
    if _test_paths.is_kotlin_test(rel):
        return 'kotlin'
    if rel.startswith('engine/video_engine/tests/') and rel.endswith('_test.cpp'):
        return 'ctest'
    return None


def check_paths(root: Path, tiers: list[tier_list.Tier]) -> list[str]:
    errors: list[str] = []
    missing: dict[tuple[str, str], int] = {}
    for rel in tracked(root):
        kind = _file_kind(rel)
        if kind is None:
            continue
        covered = any(
            t.kind in _RUNNERS[kind] and any(rel.startswith(p) for p in t.paths) for t in tiers
        )
        if not covered:
            folder = rel.rsplit('/', 1)[0]
            missing[(kind, folder)] = missing.get((kind, folder), 0) + 1
    errors += [
        f'{count} {kind} test file(s) under {folder}/ are in no tier: no {sorted(_RUNNERS[kind])} tier lists a path above them'
        for (kind, folder), count in sorted(missing.items())
    ]
    errors += check_ios_targets(root, tiers)
    return errors


def check_ios_targets(root: Path, tiers: list[tier_list.Tier]) -> list[str]:
    project = root / 'phone' / 'ios' / 'project.yml'
    if not project.is_file():
        return []
    errors: list[str] = []
    text = project.read_text(encoding='utf-8')
    for name, kind in re.findall(
        r'^  (\w+):\n    type: (bundle\.(?:unit-test|ui-testing))', text, re.MULTILINE
    ):
        folder = f'phone/ios/{name}/'
        if not any(t.kind == 'xcode' and any(folder.startswith(p) for p in t.paths) for t in tiers):
            errors.append(f'iOS test target {name} ({kind}) is in no xcode tier')
    return errors


def static_errors(root: Path, tiers_path: Path | None = None) -> list[str]:
    path = tiers_path or root / 'scripts' / 'test' / 'tiers.toml'
    try:
        tiers = tier_list.load(path)
        errors = check_sets(tiers, path)
    except (OSError, tier_list.TiersError, tomllib.TOMLDecodeError) as exc:
        return [f'scripts/test/tiers.toml: {exc}']
    for check in (
        check_tier_fields,
        check_markers,
        check_nextest_profiles,
        check_cargo_features,
        check_paths,
    ):
        try:
            errors += check(root, tiers)
        except (OSError, MatrixError, tomllib.TOMLDecodeError) as exc:
            errors.append(f'{check.__name__}: {exc}')
    return errors


# --- --ids: one collection, every id in exactly one tier --------------------------------------------------------


def pytest_collection_finish(session: Any) -> None:
    """The plugin hook of the collection run: write ``{node id: [marker names]}`` where ``TIER_MATRIX_IDS_OUT`` says."""
    out = os.environ.get(DUMP_ENV)
    if out:
        Path(out).write_text(
            json.dumps(
                {
                    item.nodeid: sorted({m.name for m in item.iter_markers()})
                    for item in session.items
                }
            ),
            encoding='utf-8',
        )


def universe_expression(root: Path, tiers: list[tier_list.Tier]) -> str:
    """An ``-m`` expression that selects every test: it names every tier marker, so none is deselected."""
    markers = sorted(
        w
        for t in tiers
        if t.kind == 'pytest'
        for w in re.findall(
            r'[A-Za-z_][A-Za-z_0-9]*', tier_list.marker_expression(t, root / 'pyproject.toml')
        )
        if w not in {'and', 'or', 'not'}
    )
    return ' or '.join(['not no_such_marker', *dict.fromkeys(markers)])


def collect_markers(root: Path, tiers: list[tier_list.Tier], python: str) -> dict[str, list[str]]:
    """Collect ``tests/`` once and return each id with its markers."""
    with tempfile.TemporaryDirectory(prefix='tier-ids-') as tmp:
        out = Path(tmp) / 'ids.json'
        env = {
            **os.environ,
            DUMP_ENV: str(out),
            'PYTHONPATH': os.pathsep.join(
                [str(Path(__file__).resolve().parent), os.environ.get('PYTHONPATH', '')]
            ),
        }
        argv = [
            python,
            '-m',
            'pytest',
            '--collect-only',
            '-q',
            '-p',
            'no:cacheprovider',
            '-o',
            'addopts=',
            '-p',
            'check_tier_matrix',
            '-m',
            universe_expression(root, tiers),
            'tests/',
        ]
        done = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, check=False)  # nosec B603  fixed argv
        if not out.is_file():
            raise MatrixError(
                f'the collection wrote no ids (pytest exit {done.returncode}):\n{done.stdout[-2000:]}{done.stderr[-2000:]}'
            )
        if done.returncode not in {0, 5}:
            raise MatrixError(
                f'the collection failed (pytest exit {done.returncode}):\n{done.stdout[-2000:]}'
            )
        marks: dict[str, list[str]] = json.loads(out.read_text(encoding='utf-8'))
        return marks


def expression_class() -> Any:
    from _pytest.mark.expression import Expression

    return Expression


def deselecting_markers(root: Path) -> set[str]:
    """The markers whose tests run only where the expression names them (``deselect_unless_asked`` calls)."""
    names: set[str] = set()
    for rel in tracked(root):
        if rel.startswith('tests/') and rel.endswith('conftest.py'):
            names |= set(
                re.findall(
                    r"deselect_unless_asked\(\s*\w+,\s*\w+,\s*'(\w+)'\s*\)",
                    (root / rel).read_text(encoding='utf-8'),
                )
            )
    return names


class _Marks:
    """The matcher of ``Expression.evaluate``: an identifier is true when the test carries that marker."""

    def __init__(self, names: set[str]) -> None:
        self.names = names

    def __call__(self, name: str, /, **_kwargs: object) -> bool:
        return name in self.names


def assign_ids(
    root: Path, tiers: list[tier_list.Tier], marks: dict[str, list[str]]
) -> tuple[list[str], dict[str, list[str]]]:
    """``(ids in no tier, {tier names: ids in those several tiers})``.

    A tier takes a test when the tier's ``paths`` hold it, its ``-m`` expression is true for the test's markers, and
    every deselecting marker the test carries (``tests/_tiers.py``) is named by the expression."""
    expression = expression_class()
    pytest_tiers = [
        (t, expression.compile(tier_list.marker_expression(t, root / 'pyproject.toml')))
        for t in tiers
        if t.kind in _PYTEST_KINDS
    ]
    asked = deselecting_markers(root)
    orphans: list[str] = []
    doubles: dict[str, list[str]] = {}
    for nodeid, names in marks.items():
        have = set(names)
        owners = [
            tier.name
            for tier, compiled in pytest_tiers
            if any(nodeid.startswith(p) for p in tier.paths)
            and compiled.evaluate(_Marks(have))
            and all(_asked_for(tier, root, m) for m in asked & have)
        ]
        if not owners:
            orphans.append(nodeid)
        elif len(owners) > 1:
            doubles.setdefault('+'.join(owners), []).append(nodeid)
    return orphans, doubles


def _asked_for(tier: tier_list.Tier, root: Path, marker: str) -> bool:
    """The rule of ``tests/_tiers.py::asked_for``: the expression names the marker other than as ``not marker``."""
    expression = tier_list.marker_expression(tier, root / 'pyproject.toml')
    return re.search(rf'(?<!not )\b{re.escape(marker)}\b', expression) is not None


def ids_errors(root: Path, python: str) -> list[str]:
    tiers = tier_list.load(root / 'scripts' / 'test' / 'tiers.toml')
    marks = collect_markers(root, tiers, python)
    orphans, doubles = assign_ids(root, tiers, marks)
    errors = [f'{len(orphans)} test(s) are in no tier, for example {orphans[0]}'] if orphans else []
    errors += [
        f'{len(ids)} test(s) are in the tiers {names}, for example {ids[0]}'
        for names, ids in sorted(doubles.items())
    ]
    return errors


def nextest_errors(lists: dict[str, Path]) -> list[str]:
    """Every test of the listings is selected by exactly one profile (``filter-match`` of ``nextest list``)."""
    chosen: dict[str, list[str]] = {}
    for profile, path in lists.items():
        text = path.read_text(encoding='utf-8')
        data = json.loads(text[text.index('{') :])
        for suite in data.get('rust-suites', {}).values():
            for name, case in suite.get('testcases', {}).items():
                status = case.get('filter-match', {}).get('status')
                if status == 'matches':
                    chosen.setdefault(f'{suite.get("binary-id", "")} {name}', []).append(profile)
    doubles = {t: p for t, p in chosen.items() if len(p) > 1}
    return [
        f'{test}: selected by the profiles {", ".join(profiles)}'
        for test, profiles in sorted(doubles.items())
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument(
        '--tiers', type=Path, default=None, help='a tier list other than scripts/test/tiers.toml'
    )
    parser.add_argument(
        '--ids',
        action='store_true',
        help='also collect every pytest id and prove it is in exactly one tier',
    )
    parser.add_argument(
        '--python',
        default=sys.executable,
        help='the interpreter of the --ids collection (the venv)',
    )
    parser.add_argument(
        '--nextest',
        action='append',
        default=[],
        metavar='PROFILE=FILE',
        help='a nextest list per profile',
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()
    errors = static_errors(root, args.tiers)
    try:
        if args.ids:
            errors += ids_errors(root, args.python)
        if args.nextest:
            errors += nextest_errors(
                {p: Path(f) for p, _, f in (item.partition('=') for item in args.nextest)}
            )
    except (MatrixError, OSError, ValueError, tier_list.TiersError) as exc:
        errors.append(str(exc))
    for error in errors:
        sys.stderr.write(f'{error}\n')
    if errors:
        sys.stderr.write(
            f'ERROR: {len(errors)} problem(s) in the tier matrix; see scripts/codegen/check_tier_matrix.py\n'
        )
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
