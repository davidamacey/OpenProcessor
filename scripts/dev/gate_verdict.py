#!/usr/bin/env python3
"""The verdict of a gate or round: green only when something was measured.

A green result that did not measure anything is worse than a red one, because a red run makes you look.
This reads the junit files a run wrote (`pytest --junitxml=<out>/<tier>.xml -rs`, nextest, ctest, vitest,
gradle, and `junit_from_xcresult.py` for iOS), the written skip list (`scripts/dev/gate_skips.txt`, parsed
by `gate_skips.py`) and the run's `head.txt`, prints one table and exits:

  0  every tier ran tests, no failure, every skip is covered, the tree was clean at the expected head
  1  a test failed or errored, a skip-list entry is stale (`--stale`), the tree was dirty, or the head
     is not the expected one
  4  NOT MEASURED: a tier has no junit (NOT RUN), a junit file is unreadable, a tier ran zero tests, a
     test skipped without a covering line, a covering tier did not pass the same test, or a collected
     test never ran
  2  misuse

    gate_verdict.py --junit DIR_OR_FILE [...] [--skips FILE] [--head-file FILE] [--expect-head SHA] [--require-clean]
                    [--stale] [--ids TIER=FILE ...]
    gate_verdict.py --round DIR [--tiers FILE] [--only TIER ...] [same options]

A skip is legitimate only when the same test passes in another tier of the same run
(`covered-by:<tier>` in the list, plan 20 decision 1). With `--junit` a tier is named by the file's stem;
with `--round DIR` the tiers are the rows of the tier list (`tiers.toml` in `scripts/test`, read through
`scripts/test/tiers.py`) that a round track runs (`--only` narrows them), each tier's junit is
`DIR/<tier.junit>` (a file, or a folder whose `*.xml` are one tier), and `DIR/ids_<tier>.txt` holds the
ids the tier selected (`gate_collect_ids.sh` for pytest; for the other kinds the ids as the junit names
them, `<classname>::<name>`); a pytest or nextest tier without that file is NOT MEASURED.
`--stale` fails on an entry that matched no skipped test (use it on the whole round, not one tier); it is
the same shrink-only rule as `scripts/codegen/_baseline.py`. `--head-file` is the run's `head.txt`: its
first line starts with the commit, a later line `dirty: N` counts uncommitted paths. `--ids TIER=FILE`
names the collected-ids file of a tier; a tier whose ids file is empty, or whose collected tests did not
all appear in its junit, is NOT MEASURED.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import xml.etree.ElementTree as ET  # nosec B405  the run's own junit files, never downloaded data
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import gate_skips


if TYPE_CHECKING:
    from types import ModuleType


ROOT: Final = Path(__file__).resolve().parents[2]
EXIT_OK, EXIT_FAILED, EXIT_MISUSE, EXIT_NOT_MEASURED = 0, 1, 2, 4
PYTEST_ID_KINDS: Final = frozenset({'pytest', 'playwright'})
IDS_REQUIRED_KINDS: Final = frozenset({'pytest', 'nextest'})


def _load_by_path(name: str, path: Path) -> ModuleType:
    """`scripts/test/tiers.py` is no package: load it by path, as `tests/_gate_plugin.py` does."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DEFAULT_SKIPS: Final = gate_skips.DEFAULT_SKIPS


@dataclass
class Tier:
    name: str
    tests: int = 0
    failed: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    ran_ids: set[str] = field(default_factory=set)
    passed_ids: set[str] = field(default_factory=set)
    problem: str = ''


def read_junit(path: Path) -> Tier:
    """One tier from one junit file, or from every `*.xml` of a folder."""
    tier = Tier(path.stem)
    files = sorted(path.glob('*.xml')) if path.is_dir() else [path]
    if not files:
        tier.problem = f'NOT RUN: no junit file in {path}'
        return tier
    for file in files:
        try:
            root = ET.parse(file).getroot()  # nosec B314  the run's own junit file
        except (OSError, ET.ParseError) as exc:
            tier.problem = f'unreadable junit file: {exc}'
            return tier
        for case in root.iter('testcase'):
            test_id = f'{case.get("classname", "")}::{case.get("name", "")}'
            tier.ran_ids.add(test_id)
            skip = case.find('skipped')
            if skip is not None:
                tier.skipped.append((test_id, skip.get('message') or (skip.text or '').strip()))
                continue
            tier.tests += 1
            if case.find('failure') is not None or case.find('error') is not None:
                tier.failed.append(test_id)
            else:
                tier.passed_ids.add(test_id)
    return tier


def junit_id(node_id: str) -> str:
    """A pytest node id (`tests/test_x.py::Class::test_y[1]`) as junit names it (xunit2:
    `tests.test_x.Class::test_y[1]`)."""
    base, bracket, param = node_id.partition('[')  # a parameter id may itself contain '::'
    parts = base.split('::')
    module = parts[0].removesuffix('.py').replace('/', '.')
    return f'{module}{"".join("." + p for p in parts[1:-1])}::{parts[-1]}{bracket}{param}'


def read_ids(path: Path) -> list[str]:
    """The ids a tier selected, as pytest node ids or as junit names (`--ids`, `ids_<tier>.txt`)."""
    return [line.strip() for line in path.read_text().splitlines() if '::' in line]


def missing_from_run(ids: list[str], tier: Tier) -> list[str]:
    """Selected ids (junit names) that left no line in the tier's junit: they never ran."""
    return [i for i in ids if i not in tier.ran_ids]


def head_problems(head_file: Path | None, expect: str | None, *, clean: bool) -> list[str]:
    """The run's head record: the commit it ran on and whether the tree was clean."""
    if head_file is None:
        return []
    lines = head_file.read_text().splitlines()
    found = []
    if expect and not (lines and lines[0].startswith(expect[:12])):
        found.append(f'ran on {lines[0].split()[0] if lines else "no head"}, expected {expect}')
    dirty = next((ln for ln in lines if ln.startswith('dirty:')), None)
    if clean and dirty is not None and dirty.split(':', 1)[1].strip() != '0':
        found.append(f'the tree was not clean ({dirty})')
    return found


def collect_files(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        found += sorted(path.glob('*.xml')) if path.is_dir() else [path]
    return found


def coverage_problem(entry: gate_skips.SkipEntry, test_id: str, tiers: dict[str, Tier]) -> str:
    """Why the tier named by a `covered-by` line did not cover the skipped test ('' when it did)."""
    cover = tiers.get(entry.tier)
    if cover is None or cover.problem:
        return f'covering tier {entry.tier} was not run'
    named = entry.covering_test
    if named is None:
        covered = test_id in cover.passed_ids
    else:
        covered = any(named.search(i) for i in cover.passed_ids)
    if covered:
        return ''
    what = 'the same test' if named is None else f'a test matching {named.pattern}'
    return f'{entry.tier} did not pass {what}'


def judge(
    tiers: list[Tier],
    entries: list[gate_skips.SkipEntry],
    ids: dict[str, list[str]],
    *,
    stale: bool,
    head: list[str],
) -> tuple[int, list[str]]:
    """The exit code and the lines that explain it. `ids` hold junit names (`<classname>::<name>`)."""
    red: list[str] = [f'head: {h}' for h in head]
    unmeasured: list[str] = []
    by_name = {t.name: t for t in tiers}
    for tier in tiers:
        if tier.problem:
            unmeasured.append(f'{tier.name}: {tier.problem}')
            continue
        red += [f'{tier.name}: FAILED {t}' for t in tier.failed]
        if tier.tests == 0:
            unmeasured.append(f'{tier.name}: zero tests ran')
        for test_id, reason in tier.skipped:
            entry = gate_skips.find_entry(entries, test_id, reason)
            if entry is None:
                unmeasured.append(f'{tier.name}: skipped, not on the list: {test_id} ({reason})')
                continue
            why = coverage_problem(entry, test_id, by_name)
            if why:
                unmeasured.append(f'{tier.name}: skipped, not covered: {test_id} ({why})')
        if tier.name in ids:
            if not ids[tier.name]:
                unmeasured.append(f'{tier.name}: the tier selected zero test ids')
            absent = missing_from_run(ids[tier.name], tier)
            if absent:
                unmeasured.append(
                    f'{tier.name}: {len(absent)} collected test(s) never ran: {absent[:3]}'
                )
    if stale:
        red += [
            f'stale skip-list entry (matched nothing): {e.pattern.pattern}'
            for e in entries
            if not e.used
        ]
    if red:
        return EXIT_FAILED, red + unmeasured
    return (EXIT_NOT_MEASURED, unmeasured) if unmeasured else (EXIT_OK, [])


def table(tiers: list[Tier]) -> list[str]:
    rows = [f'{"tier":<16}{"ran":>7}{"failed":>8}{"skipped":>9}']
    rows += [f'{t.name:<16}{t.tests:>7}{len(t.failed):>8}{len(t.skipped):>9}' for t in tiers]
    return rows


def round_tiers(
    round_dir: Path, tiers_file: Path | None, only: list[str]
) -> tuple[list[Tier], dict]:
    """The tiers a round track runs, read from `<round>/<tier.junit>`, and the ids each selected."""
    tiers_module = _load_by_path('tiers', ROOT / 'scripts' / 'test' / 'tiers.py')
    chosen = [
        t
        for t in tiers_module.load(tiers_file or tiers_module.DEFAULT_TIERS)
        if t.in_round and (not only or t.name in only)
    ]
    unknown = sorted(set(only) - {t.name for t in chosen})
    if unknown:
        raise ValueError(f'--only names no round tier: {unknown}')
    read: list[Tier] = []
    ids: dict[str, list[str]] = {}
    for spec in chosen:
        tier = read_junit(round_dir / spec.junit)
        tier.name = spec.name
        read.append(tier)
        ids_file = round_dir / f'ids_{spec.name}.txt'
        if ids_file.is_file():
            listed = read_ids(ids_file)
            ids[spec.name] = (
                [junit_id(i) for i in listed] if spec.kind in PYTEST_ID_KINDS else listed
            )
        elif spec.kind in IDS_REQUIRED_KINDS and not tier.problem:
            tier.problem = f'no ids file {ids_file.name}: what the tier selected was not recorded'
    return read, ids


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--junit', type=Path, nargs='+')
    source.add_argument('--round', type=Path, metavar='DIR')
    parser.add_argument(
        '--tiers', type=Path, help='the tier list (default: tiers.toml in scripts/test)'
    )
    parser.add_argument('--only', nargs='*', default=[], metavar='TIER')
    parser.add_argument('--skips', type=Path, default=DEFAULT_SKIPS)
    parser.add_argument('--head-file', type=Path)
    parser.add_argument('--expect-head')
    parser.add_argument(
        '--require-clean', action='store_true', help='fail when head.txt says dirty'
    )
    parser.add_argument('--stale', action='store_true')
    parser.add_argument('--ids', nargs='*', default=[], metavar='TIER=FILE')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        entries = gate_skips.load_skip_list(args.skips)
        head = head_problems(args.head_file, args.expect_head, clean=args.require_clean)
        ids: dict[str, list[str]] = {}
        if args.round is not None:
            tiers, ids = round_tiers(args.round, args.tiers, args.only)
        else:
            files = collect_files(args.junit)
            if not files:
                sys.stdout.write('NOT MEASURED: no junit file was written\n')
                return EXIT_NOT_MEASURED
            tiers = [read_junit(f) for f in files]
        for spec in args.ids:
            tier_name, _, file = spec.partition('=')
            ids[tier_name] = [junit_id(i) for i in read_ids(Path(file))]
    except (OSError, ValueError, ImportError) as exc:
        sys.stderr.write(f'gate_verdict: {exc}\n')
        return EXIT_MISUSE
    code, lines = judge(tiers, entries, ids, stale=args.stale, head=head)
    sys.stdout.write('\n'.join(table(tiers) + lines) + '\n')
    verdict = {EXIT_OK: 'PASS', EXIT_FAILED: 'FAIL', EXIT_NOT_MEASURED: 'NOT MEASURED'}[code]
    skipped = sum(len(t.skipped) for t in tiers)
    sys.stdout.write(f'{verdict} (skipped: {skipped})\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
