#!/usr/bin/env python3
"""The verdict of a gate or wave run: green only when something was measured.

A green result that did not measure anything is worse than a red one, because a red run makes you look.
This reads the junit files a run wrote (`pytest --junitxml=<out>/<tier>.xml -rs`), the written skip list
(`scripts/dev/gate_skips.txt`) and the run's `head.txt`, prints one table and exits:

  0  every tier ran tests, no failure, every skip is on the list, the tree was clean at the expected head
  1  a test failed or errored, a skip-list entry is stale (`--stale`), the tree was dirty, or the head
     is not the expected one
  4  NOT MEASURED: a junit file is missing or unreadable, a tier ran zero tests, or a test skipped for a
     reason that is not on the list
  2  misuse

    gate_verdict.py --junit DIR_OR_FILE [...] [--skips FILE] [--head-file FILE] [--expect-head SHA] [--require-clean]
                    [--stale] [--ids TIER=FILE ...]

`--junit` takes junit files or folders (every `*.xml` directly in them). `--skips` defaults to
`scripts/dev/gate_skips.txt`. A skip-list line is `<regex><TAB><reason>`; the regex is searched in
`<file>::<test> <skip reason>`, so one line can name a test, or a reason such as "no region profile".
`--stale` fails on an entry that matched no skipped test (use it on the whole wave, not one tier); it is
the same shrink-only rule as `scripts/codegen/_baseline.py`. `--head-file` is the run's `head.txt`: its
first line starts with the commit, a later line `dirty: N` counts uncommitted paths. `--ids TIER=FILE`
names the collected-ids file of a tier (`gate_collect_ids.sh`); a tier whose ids file is empty, or whose
collected tests did not all appear in its junit, is NOT MEASURED.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET  # nosec B405  the run's own junit files, never downloaded data
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final


ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_SKIPS: Final = ROOT / 'scripts' / 'dev' / 'gate_skips.txt'
EXIT_OK, EXIT_FAILED, EXIT_MISUSE, EXIT_NOT_MEASURED = 0, 1, 2, 4


@dataclass
class SkipEntry:
    pattern: re.Pattern[str]
    reason: str
    used: int = 0


def load_skip_list(path: Path) -> list[SkipEntry]:
    """The written skips: `<regex><TAB><reason>` per line; blank lines and `#` lines are comments.
    An entry with no reason is refused, since the reason is the point of writing it down."""
    entries = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        pattern, _, reason = line.partition('\t')
        if not pattern.strip() or not reason.strip():
            raise ValueError(f'{path}:{number}: a skip needs a regex, a TAB and a written reason')
        entries.append(SkipEntry(re.compile(pattern.strip()), reason.strip()))
    return entries


def skip_allowed(entries: list[SkipEntry], test_id: str, reason: str) -> bool:
    """Whether a skip of `test_id` for `reason` is on the list (and note the entry as used)."""
    text = f'{test_id} {reason}'
    hit = next((e for e in entries if e.pattern.search(text)), None)
    if hit is None:
        return False
    hit.used += 1
    return True


@dataclass
class Tier:
    name: str
    tests: int = 0
    failed: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    ran_ids: set[str] = field(default_factory=set)
    problem: str = ''


def read_junit(path: Path) -> Tier:
    tier = Tier(path.stem)
    try:
        root = ET.parse(path).getroot()  # nosec B314  the run's own junit file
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
    return tier


def junit_id(node_id: str) -> str:
    """A pytest node id (`tests/test_x.py::Class::test_y[1]`) as junit names it (xunit2:
    `tests.test_x.Class::test_y[1]`)."""
    base, bracket, param = node_id.partition('[')  # a parameter id may itself contain '::'
    parts = base.split('::')
    module = parts[0].removesuffix('.py').replace('/', '.')
    return f'{module}{"".join("." + p for p in parts[1:-1])}::{parts[-1]}{bracket}{param}'


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if '::' in line]


def missing_from_run(ids: list[str], tier: Tier) -> list[str]:
    """Collected tests that left no line in the tier's junit: they were selected and never ran."""
    return [i for i in ids if junit_id(i) not in tier.ran_ids]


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


def judge(
    tiers: list[Tier],
    entries: list[SkipEntry],
    ids: dict[str, list[str]],
    *,
    stale: bool,
    head: list[str],
) -> tuple[int, list[str]]:
    """The exit code and the lines that explain it."""
    red: list[str] = [f'head: {h}' for h in head]
    unmeasured: list[str] = []
    for tier in tiers:
        if tier.problem:
            unmeasured.append(f'{tier.name}: {tier.problem}')
            continue
        red += [f'{tier.name}: FAILED {t}' for t in tier.failed]
        if tier.tests == 0:
            unmeasured.append(f'{tier.name}: zero tests ran')
        for test_id, reason in tier.skipped:
            if not skip_allowed(entries, test_id, reason):
                unmeasured.append(f'{tier.name}: skipped, not on the list: {test_id} ({reason})')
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


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--junit', type=Path, nargs='+', required=True)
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
        entries = load_skip_list(args.skips)
        ids = {}
        for spec in args.ids:
            tier_name, _, file = spec.partition('=')
            ids[tier_name] = read_ids(Path(file))
        files = collect_files(args.junit)
        head = head_problems(args.head_file, args.expect_head, clean=args.require_clean)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f'gate_verdict: {exc}\n')
        return EXIT_MISUSE
    if not files:
        sys.stdout.write('NOT MEASURED: no junit file was written\n')
        return EXIT_NOT_MEASURED
    tiers = [read_junit(f) for f in files]
    code, lines = judge(tiers, entries, ids, stale=args.stale, head=head)
    sys.stdout.write('\n'.join(table(tiers) + lines) + '\n')
    verdict = {EXIT_OK: 'PASS', EXIT_FAILED: 'FAIL', EXIT_NOT_MEASURED: 'NOT MEASURED'}[code]
    skipped = sum(len(t.skipped) for t in tiers)
    sys.stdout.write(f'{verdict} (skipped: {skipped})\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
