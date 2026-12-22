#!/usr/bin/env python3
"""The verdict of a gate or round: green only when something was measured.

A green result that did not measure anything is worse than a red one, because a red run makes you look.
This reads the junit files a run wrote (`pytest --junitxml=<out>/<tier>.xml -rs`, nextest, ctest, vitest,
gradle, and `junit_from_xcresult.py` for iOS), the written skip list (`scripts/dev/gate_skips.txt`, parsed
by `gate_skips.py`) and the run's `head.txt`, prints one table and exits:

  0  every tier ran tests, no failure, every skip is covered, the tree was clean at the expected head
  1  a test failed or errored, a tier was not run as a known red, a skip-list entry is stale (`--stale`), the
     tree was dirty, or the head is not the expected one
  4  NOT MEASURED: a tier has no junit (NOT RUN), a junit file is unreadable, a tier ran zero tests, a
     test skipped without a covering line, a covering tier did not pass the same test, or a collected
     test never ran
  2  misuse

A tier whose `needs` has `feature:<name>` while that product flag is off (`scripts/test/tiers.py`, FEATURES) is an
accepted, named exclusion: not judged, printed as `EXCLUDED <tier>: <reason>`, and the exit code ignores it.

    gate_verdict.py --junit DIR_OR_FILE [...] [--skips FILE] [--head-file FILE] [--expect-head SHA] [--require-clean]
                    [--stale] [--ids TIER=FILE ...]
    gate_verdict.py --round DIR [--tiers FILE] [--only TIER ...] [--status FILE] [--partition] [same options]

A skip is legitimate only when the same test passes in another tier of the same run
(`covered-by:<tier>` in the list, plan 20 decision 1). A Rust test that a tier's selection left out (nextest's
`report-skipped = "all"` lists it as skipped: "does not match the run-ignored option", "filtered out by the profile's
default-filter") needs no line: it is accounted to the tier that runs it, which must pass it in the same round. That
tier is the one whose ids hold it; for a real-weights writer, `native-parity-real`, whose cases are the rows of
`scripts/native_parity/real_models.toml` that name the writer (all must pass); for a child test, the tier of the parent
its `#[ignore = "child of <parent>, ..."]` names. A left-out test no tier of the round runs stays NOT MEASURED. With `--junit` a tier is named by the file's stem;
with `--round DIR` the tiers are the rows of the tier list (`tiers.toml` in `scripts/test`, read through
`scripts/test/tiers.py`) that a round track runs (`--only` narrows them), each tier's junit is
`DIR/<tier.junit>` (a file, or a folder whose `*.xml` are one tier), and `DIR/ids_<tier>.txt` holds the
ids the tier selected (`gate_collect_ids.sh` for pytest; for the other kinds the ids as the junit names
them, `<classname>::<name>`); a pytest or nextest tier without that file is NOT MEASURED.
`--status FILE` is the round's `status.tsv` (`<tier> <TAB> <exit code> ...`, the last line of a tier wins): a runner that
exited non-zero while its report shows no failure is red (the report and the exit code disagree). A tier whose row
says `NOT RUN: known red: <reason>` (status 5, `scripts/test/known_red.tsv`) is printed as `KNOWN RED` and fails the
round, and so does a build item (`build-<item>`) whose last row is not 0: some builds have no tier that needs them
(the vulnerability scan). A round proves its
partition too: no test id is in two tiers (red), and with `--partition` (a full round) every id of `ids_universe-pytest.txt`
(all of `tests/`, collected with every tier marker asked for) is in a pytest tier and every id of
`ids_universe-nextest.txt` (all tests of the CPU archive, ignored ones included) is in a Rust tier (NOT MEASURED when not).
`--stale` fails on an entry that matched no skipped test (use it on the whole round, not one tier); it is
the same shrink-only rule as `scripts/codegen/_baseline.py`. `--head-file` is the run's `head.txt`: its
first line starts with the commit, a later line `dirty: N` counts uncommitted paths. `--ids TIER=FILE`
names the collected-ids file of a tier; a tier whose ids file is empty, or whose collected tests did not
all appear in its junit, is NOT MEASURED.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import re
import sys
import tomllib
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
IDS_REQUIRED_KINDS: Final = frozenset({'pytest', 'nextest', 'playwright'})
UNIVERSE_KINDS: Final = {'pytest': frozenset({'pytest'}), 'nextest': frozenset({'nextest'})}
MAX_NAMED: Final = 3
#: nextest's skip reasons for a test the run did not select (https://nexte.st/docs/machine-readable/junit/): the tier's
#: `--run-ignored` choice or its profile's default-filter left it to another tier.
BUILD_ROW_PREFIX: Final = 'build-'
KNOWN_RED_STATUS: Final = '5'
KNOWN_RED_MARK: Final = 'NOT RUN: known red: '
NOT_SELECTED: Final = (
    'test does not match the run-ignored option',
    "test is filtered out by the profile's default-filter",
)
PARITY_TIER: Final = 'native-parity-real'
PARITY_CLASS: Final = 'native_parity_real'
WRITERS_TABLE: Final = ROOT / 'scripts' / 'native_parity' / 'real_models.toml'
CRATES: Final = ROOT / 'engine' / 'crates'
_CHILD = re.compile(r'#\[ignore\s*=\s*"child of (\w+)[^"]*"\]\s*(?:#\[[^\]]*\]\s*)*fn (\w+)\b')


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
    excluded: str = ''
    known_red: str = ''


def read_junit(path: Path) -> Tier:
    """One tier from one junit file, or from every `*.xml` of a folder."""
    tier = Tier(path.stem)
    files = sorted(path.glob('*.xml')) if path.is_dir() else [path]
    if not files or not all(f.exists() for f in files):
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


@functools.cache
def _writer_rows() -> dict[tuple[str, str], frozenset[str]]:
    """``(package, writer) -> the native-parity-real case ids of its rows`` (a row's case is its name, or
    ``<name>::<judge>`` when it has several judges: scripts/native_parity/run_real.py)."""
    rows: dict[tuple[str, str], set[str]] = {}
    for row in tomllib.loads(WRITERS_TABLE.read_text(encoding='utf-8')).get('model', []):
        rows.setdefault((row['package'], row['writer']), set()).add(
            f'{PARITY_CLASS}::{row["name"]}'
        )
    return {key: frozenset(names) for key, names in rows.items()}


@functools.cache
def _test_source(package: str, binary: str) -> str:
    """The text of an integration-test binary of an engine crate (its ``[[test]] path``, else ``tests/<binary>.rs``)."""
    crate = CRATES / package
    manifest = crate / 'Cargo.toml'
    path = crate / 'tests' / f'{binary}.rs'
    if manifest.is_file():
        for target in tomllib.loads(manifest.read_text(encoding='utf-8')).get('test', []):
            if target.get('name') == binary and target.get('path'):
                path = crate / target['path']
    return path.read_text(encoding='utf-8') if path.is_file() else ''


def child_parent(test_id: str) -> str | None:
    """The id of the parent test that runs ``test_id`` itself (its ``#[ignore = "child of <parent>, ..."]``), or None."""
    package, _, rest = test_id.partition('::')
    binary, _, name = rest.partition('::')
    if not name:
        return None
    bare = name.rsplit('::', 1)[-1]
    for parent, child in _CHILD.findall(_test_source(package, binary)):
        if child == bare:
            return f'{test_id.rsplit("::", 1)[0]}::{parent}'
    return None


def owner_of(
    test_id: str, here: str, selected: dict[str, set[str]]
) -> tuple[str, frozenset[str]] | None:
    """The tier that runs a Rust test tier ``here`` did not select, and the case ids it must pass; None when no tier
    of the round runs it."""
    for name, ids in selected.items():
        if name != here and test_id in ids:
            return name, frozenset({test_id})
    package = test_id.partition('::')[0]
    rows = _writer_rows().get((package, test_id.rsplit('::', 1)[-1]))
    if rows:
        return PARITY_TIER, rows
    parent = child_parent(test_id)
    return owner_of(parent, '', selected) if parent else None


def owner_problem(owner: str, cases: frozenset[str], tiers: dict[str, Tier]) -> str:
    """Why the owning tier does not account for the test ('' when it ran every case and passed it)."""
    cover = tiers.get(owner)
    if cover is None or cover.problem or cover.excluded:
        return f'left to {owner}, which this round did not run'
    for want in cases:
        ran = [i for i in cover.ran_ids if i == want or i.startswith(f'{want}::')]
        if not ran or any(i not in cover.passed_ids for i in ran):
            return f'left to {owner}, which did not pass it'
    return ''


def left_out_problem(
    test_id: str, reason: str, here: str, selected: dict[str, set[str]], tiers: dict[str, Tier]
) -> str:
    """A Rust test tier ``here`` did not select: '' when the tier that runs it passed it, else the finding."""
    owner = owner_of(test_id, here, selected)
    if owner is None:
        return f'selected by no tier of this round: {test_id} ({reason})'
    why = owner_problem(*owner, tiers)
    return f'{why}: {test_id}' if why else ''


def head_problems(head_file: Path | None, expect: str | None, *, clean: bool) -> list[str]:
    """The run's head record: the commit it ran on and whether the tree was clean."""
    if head_file is None:
        return []
    lines = head_file.read_text().splitlines()
    found = []
    if expect and not (lines and lines[0].startswith(expect[:12])):
        found.append(f'ran on {lines[0].split()[0] if lines else "no head"}, expected {expect}')
    for line in lines:
        key, _, count = line.partition(':')
        if clean and key in ('dirty', 'dirty-after') and count.strip() != '0':
            found.append(f'the tree was not clean ({line})')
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


def skip_findings(
    tier: Tier,
    entries: list[gate_skips.SkipEntry],
    selected: dict[str, set[str]],
    tiers: dict[str, Tier],
) -> list[str]:
    """The skips of ``tier`` nothing accounts for: a Rust test its selection left out that the tier running it did not
    pass, or a skip no line of the list covers (or whose covering tier did not pass it)."""
    found: list[str] = []
    for test_id, reason in tier.skipped:
        if any(r in reason for r in NOT_SELECTED):
            why = left_out_problem(test_id, reason, tier.name, selected, tiers)
            if why:
                found.append(f'{tier.name}: skipped, {why}')
            continue
        entry = gate_skips.find_entry(entries, test_id, reason)
        if entry is None:
            found.append(f'{tier.name}: skipped, not on the list: {test_id} ({reason})')
            continue
        why = coverage_problem(entry, test_id, tiers)
        if why:
            found.append(f'{tier.name}: skipped, not covered: {test_id} ({why})')
    return found


def judge(
    tiers: list[Tier],
    entries: list[gate_skips.SkipEntry],
    ids: dict[str, list[str]],
    *,
    stale: bool,
    head: list[str],
    status: dict[str, int] | None = None,
    partition: tuple[list[str], list[str]] = ([], []),
) -> tuple[int, list[str]]:
    """The exit code and the lines that explain it. `ids` hold junit names (`<classname>::<name>`)."""
    red: list[str] = [f'head: {h}' for h in head] + partition[0]
    unmeasured: list[str] = list(partition[1])
    by_name = {t.name: t for t in tiers}
    selected = {name: set(listed) for name, listed in ids.items()}
    for tier in tiers:
        if tier.excluded:
            continue
        if tier.known_red:
            red.append(f'KNOWN RED {tier.name}: {tier.known_red}')
            continue
        if tier.problem:
            unmeasured.append(f'{tier.name}: {tier.problem}')
            continue
        red += [f'{tier.name}: FAILED {t}' for t in tier.failed]
        code = (status or {}).get(tier.name, 0)
        if code != 0 and not tier.failed:
            red.append(f'{tier.name}: the runner exited {code} but its report shows no failure')
        if tier.tests == 0:
            unmeasured.append(f'{tier.name}: zero tests ran')
        unmeasured += skip_findings(tier, entries, selected, by_name)
        if tier.name in ids:
            if not ids[tier.name]:
                unmeasured.append(f'{tier.name}: the tier selected zero test ids')
            absent = missing_from_run(ids[tier.name], tier)
            if absent:
                unmeasured.append(
                    f'{tier.name}: {len(absent)} collected test(s) never ran: {absent[:3]}'
                )
    red += [
        f'{name}: the build exited {code}'
        for name, code in (status or {}).items()
        if name.startswith(BUILD_ROW_PREFIX) and code != 0
    ]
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


def exclusion_lines(tiers: list[Tier]) -> list[str]:
    """The accepted, named exclusions: a tier a product flag turns off is neither a pass nor a silent skip."""
    return [f'EXCLUDED {t.name}: {t.excluded}' for t in tiers if t.excluded]


def round_tiers(
    round_dir: Path, tiers_file: Path | None, only: list[str], root: Path = ROOT
) -> tuple[list[Tier], dict[str, list[str]], dict[str, str]]:
    """The tiers a full round runs, read from `<round>/<tier.junit>`, and the ids each selected."""
    tiers_module = _load_by_path('tiers', ROOT / 'scripts' / 'test' / 'tiers.py')
    chosen = [
        t
        for t in tiers_module.load(tiers_file or tiers_module.DEFAULT_TIERS)
        if t.in_full_round and (not only or t.name in only)
    ]
    unknown = sorted(set(only) - {t.name for t in chosen})
    if unknown:
        raise ValueError(f'--only names no round tier: {unknown}')
    read: list[Tier] = []
    ids: dict[str, list[str]] = {}
    kinds = {spec.name: spec.kind for spec in chosen}
    for spec in chosen:
        reason = tiers_module.excluded_reason(spec, root)
        tier = Tier(spec.name, excluded=reason) if reason else read_junit(round_dir / spec.junit)
        tier.name = spec.name
        read.append(tier)
        ids_file = round_dir / f'ids_{spec.name}.txt'
        if ids_file.is_file():
            listed = read_ids(ids_file)
            ids[spec.name] = (
                [junit_id(i) for i in listed] if spec.kind in PYTEST_ID_KINDS else listed
            )
        elif spec.kind in IDS_REQUIRED_KINDS and not tier.problem and not tier.excluded:
            tier.problem = f'no ids file {ids_file.name}: what the tier selected was not recorded'
    return read, ids, kinds


def read_status(path: Path) -> dict[str, int]:
    """The exit code of each tier from `status.tsv`; a tier that ran again has its last line count."""
    found: dict[str, int] = {}
    for line in path.read_text().splitlines():
        fields = line.split('\t')
        if len(fields) >= 2 and fields[1].lstrip('-').isdigit():
            found[fields[0]] = int(fields[1])
    return found


def read_known_red(path: Path) -> dict[str, str]:
    """The tiers `status.tsv` records as not run for a known red, each with its reason; the last row of a tier wins."""
    found: dict[str, str] = {}
    for line in path.read_text().splitlines():
        fields = line.split('\t')
        if (
            len(fields) >= 3
            and fields[1] == KNOWN_RED_STATUS
            and fields[2].startswith(KNOWN_RED_MARK)
        ):
            found[fields[0]] = fields[2].removeprefix(KNOWN_RED_MARK)
        else:
            found.pop(fields[0], None)
    return found


def partition_findings(
    round_dir: Path, ids: dict[str, list[str]], kinds: dict[str, str], *, universe: bool
) -> tuple[list[str], list[str]]:
    """The partition proof: (red lines, not-measured lines). An id in two tiers is red; with `universe`, an id of the
    collected universe that no tier of its kind selected is not measured."""
    red: list[str] = []
    unmeasured: list[str] = []
    owners: dict[str, list[str]] = {}
    for name, listed in ids.items():
        for test_id in set(listed):
            owners.setdefault(test_id, []).append(name)
    twice = {i: sorted(t) for i, t in owners.items() if len(t) > 1}
    by_pair: dict[tuple[str, ...], list[str]] = {}
    for test_id, tiers in twice.items():
        by_pair.setdefault(tuple(tiers), []).append(test_id)
    for pair, found in sorted(by_pair.items()):
        red.append(
            f'partition: {len(found)} test(s) are in tiers {" and ".join(pair)}: {found[:MAX_NAMED]}'
        )
    if not universe:
        return red, unmeasured
    for kind, tier_kinds in UNIVERSE_KINDS.items():
        file = round_dir / f'ids_universe-{kind}.txt'
        if not file.is_file():
            unmeasured.append(f'partition not proven: {file.name} was not written')
            continue
        listed = read_ids(file)
        every = {junit_id(i) for i in listed} if kind == 'pytest' else set(listed)
        taken = {i for name, found in ids.items() if kinds.get(name) in tier_kinds for i in found}
        selected = {name: set(found) for name, found in ids.items()}
        orphans = [
            i
            for i in sorted(every - taken)
            if kind != 'nextest' or owner_of(i, '', selected) is None
        ]
        if not every:
            unmeasured.append(f'partition not proven: {file.name} holds no test')
        elif orphans:
            unmeasured.append(
                f'partition: {len(orphans)} {kind} test(s) are in no tier: {orphans[:MAX_NAMED]}'
            )
    return red, unmeasured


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
    parser.add_argument(
        '--root', type=Path, default=ROOT, help='the tree whose product flags decide the exclusions'
    )
    parser.add_argument('--ids', nargs='*', default=[], metavar='TIER=FILE')
    parser.add_argument(
        '--status', type=Path, help="the round's status.tsv: exit code of each tier"
    )
    parser.add_argument(
        '--partition', action='store_true', help='also prove every collected test is in a tier'
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        entries = gate_skips.load_skip_list(args.skips)
        head = head_problems(args.head_file, args.expect_head, clean=args.require_clean)
        ids: dict[str, list[str]] = {}
        status = read_status(args.status) if args.status else None
        partition: tuple[list[str], list[str]] = ([], [])
        if args.round is not None:
            tiers, ids, kinds = round_tiers(args.round, args.tiers, args.only, args.root)
            known_red = read_known_red(args.status) if args.status else {}
            for tier in tiers:
                tier.known_red = known_red.get(tier.name, '')
            partition = partition_findings(args.round, ids, kinds, universe=args.partition)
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
    code, lines = judge(
        tiers, entries, ids, stale=args.stale, head=head, status=status, partition=partition
    )
    sys.stdout.write('\n'.join(table(tiers) + exclusion_lines(tiers) + lines) + '\n')
    verdict = {EXIT_OK: 'PASS', EXIT_FAILED: 'FAIL', EXIT_NOT_MEASURED: 'NOT MEASURED'}[code]
    skipped = sum(len(t.skipped) for t in tiers)
    sys.stdout.write(f'{verdict} (skipped: {skipped})\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
