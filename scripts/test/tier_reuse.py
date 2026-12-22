#!/usr/bin/env python3
"""Run only what a change can affect: which tiers a change reaches, and which green results still stand.

    tier_reuse.py affected --base REF [--set NAME | --only TIER ...] [--times STATUS_TSV]
        The tiers a round runs for the change since the merge base of REF, each with the file that reaches it, and those
        it cannot affect. The working tree counts, uncommitted and untracked files too. Runs nothing. `--times` adds
        the measured minutes of an earlier round.
    tier_reuse.py plan TIER ...
        `<tier> <head> <recorded at> <key>` (tabs) for each tier whose recorded green result has today's key; why each
        other tier runs goes to stderr. `round.sh` runs it at its start.
    tier_reuse.py key TIER                          the tier's key; exit 3 when it has none (tier_keys.py)
    tier_reuse.py record TIER --key KEY --out DIR   keep a green result; exit 3 when it is not one that may be reused
    tier_reuse.py restore TIER --key KEY --out DIR  bring its JUnit file and ids back into a round folder
    tier_reuse.py forget TIER --key KEY             a red of the same content ends an older green

The idea is Turborepo's and Bazel's (hash the declared inputs, restore the outputs on a hit:
https://turborepo.dev/docs/crafting-your-repository/caching, https://bazel.build/reference/test-encyclopedia); neither
is used, since both want to own the build and the task graph that round.sh, cargo, npm and Docker have here.
pytest-testmon selects single tests by the Python lines they ran and sees no shell script, data file, Rust crate or
image, so it cannot decide about a tier.

A result is recorded only when the tree is clean at the key's commit, the key is the same after the run as before it,
and its JUnit file shows tests, no failure, no skip without a line in gate_skips.txt and every selected id. The store is
the main checkout's `.claude/cache/tiers/<tier>/<key>/`, shared by its worktrees and by every round folder.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'dev'))

import tier_inputs
import tier_keys
import tiers as tier_list


if TYPE_CHECKING:
    from collections.abc import Callable


KEEP: Final = 8
"""How many results of one tier the store holds, so two branches do not push each other out."""
EXIT_NO: Final = 3
RECORD: Final = 'record.json'
TIERS_FILE: Final = 'scripts/test/tiers.toml'
INPUTS_FILE: Final = 'scripts/test/tier_inputs.toml'


class NotReusableError(Exception):
    """The result may not be recorded or restored, with the reason."""


class Checkout:
    """One worktree: its tier list, its input map and its store of green results."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.root: Path = args.root.resolve()
        self.tiers = {t.name: t for t in tier_list.load(self.root / TIERS_FILE)}
        self.sets = tier_list.load_sets(self.root / TIERS_FILE)
        self.inputs = tier_inputs.load(self.root / INPUTS_FILE)
        main = Path(self.git('rev-parse', '--path-format=absolute', '--git-common-dir')).parent
        self.store: Path = args.store or main / '.claude' / 'cache' / 'tiers'
        self.inputs_file: Path = args.inputs or main / 'scripts' / 'test' / 'test_inputs.env'
        self.mac_host: str = args.mac_host
        self.facts: dict[str, dict[str, str]] = defaultdict(dict)
        for fact in args.fact:
            tier, _, pair = fact.partition(':')
            name, _, value = pair.partition('=')
            self.facts[tier][name] = value

    def git(self, *args: str) -> str:
        return subprocess.run(  # nosec B603 B607  fixed argv list, no shell
            ['git', *args], cwd=self.root, capture_output=True, text=True, check=True
        ).stdout.strip()

    def tier(self, name: str) -> tier_list.Tier:
        if name not in self.tiers:
            raise tier_list.TiersError(f'no tier named {name}')
        return self.tiers[name]

    def key(self, name: str) -> str:
        key: str = tier_keys.tier_key(
            self.tier(name), self.inputs, self.root, self.inputs_file,
            facts=self.facts[name], mac_host=self.mac_host,
        )  # fmt: skip
        return key

    def records(self, name: str) -> list[dict[str, Any]]:
        """The stored results of a tier, the latest first; one that cannot be read does not count."""
        found = []
        for file in (self.store / name).glob(f'*/{RECORD}'):
            try:
                record = json.loads(file.read_text(encoding='utf-8'))
                found.append({**record, 'at': dt.datetime.fromisoformat(record['recorded_at'])})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(found, key=lambda r: r['at'], reverse=True)

    def changed_since(self, commit: str) -> list[str]:
        listed = self.git('diff', '--name-only', '--no-renames', '-z', commit)
        new = self.git('ls-files', '--others', '--exclude-standard', '-z')
        return sorted({p for p in f'{listed}\0{new}'.split('\0') if p})


# -- plan -----------------------------------------------------------------------------------------------------------


def _why_not(here: Checkout, name: str, records: list[dict[str, Any]]) -> str:
    if not records:
        return 'no green result is recorded'
    head = records[0]['head']
    try:
        changed = here.changed_since(head)
    except subprocess.CalledProcessError:
        return f'its latest green head {head[:12]} is not in this repository'
    reached = [p for p in changed if here.inputs.reads(name, p)]
    if reached:
        return f'{len(reached)} of its files changed since {head[:12]}, {reached[0]} first'
    return f'its row, its environment or an input outside the repository changed since {head[:12]}'


def plan(here: Checkout, names: list[str]) -> None:
    now = dt.datetime.now(dt.UTC)
    for name in names:
        try:
            key = here.key(name)
        except tier_keys.NoKeyError as exc:
            print(f'runs {name}: never reused: {exc}', file=sys.stderr)
            continue
        records = here.records(name)
        hit = next((r for r in records if r['key'] == key), None)
        limit = here.inputs.max_age_days(name)
        if hit is None:
            print(f'runs {name}: {_why_not(here, name, records)}', file=sys.stderr)
        elif now - hit['at'] > dt.timedelta(days=limit):
            print(f'runs {name}: its result is older than {limit} days', file=sys.stderr)
        else:
            print(name, hit['head'], hit['recorded_at'], key, sep='\t')


# -- record, restore, forget ----------------------------------------------------------------------------------------


def _check_measured(here: Checkout, name: str, out: Path) -> None:
    import gate_skips
    import gate_verdict

    seen = gate_verdict.read_junit(out / here.tier(name).junit)
    if seen.problem:
        raise NotReusableError(seen.problem)
    if seen.failed:
        raise NotReusableError(f'{len(seen.failed)} test(s) failed')
    if seen.tests == 0:
        raise NotReusableError('no test ran')
    entries = gate_skips.load_skip_list()
    for test_id, reason in seen.skipped:
        left_out = any(text in reason for text in gate_verdict.NOT_SELECTED)
        if not left_out and gate_skips.find_entry(entries, test_id, reason) is None:
            raise NotReusableError(f'a test skipped that no line covers: {test_id}')
    ids_file = out / f'ids_{name}.txt'
    if ids_file.is_file():
        ids = gate_verdict.read_ids(ids_file)
        if here.tier(name).kind in gate_verdict.PYTEST_ID_KINDS:
            ids = [gate_verdict.junit_id(i) for i in ids]
        if gate_verdict.missing_from_run(ids, seen):
            raise NotReusableError('a selected test never ran')


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    else:
        shutil.copy2(source, target)


def record(here: Checkout, name: str, key: str, out: Path) -> None:
    if here.git('status', '--porcelain'):
        raise NotReusableError('the tree is not clean')
    if here.key(name) != key:
        raise NotReusableError('something the tier depends on changed while it ran')
    _check_measured(here, name, out)
    folder = here.store / name
    folder.mkdir(parents=True, exist_ok=True)
    made = folder / f'.{key}.new'
    shutil.rmtree(made, ignore_errors=True)
    made.mkdir()
    files = [here.tier(name).junit]
    files += [f for f in (f'ids_{name}.txt', f'ids_{name}.count') if (out / f).is_file()]
    for file in files:
        _copy(out / file, made / file)
    about = {
        'tier': name,
        'key': key,
        'head': here.git('rev-parse', 'HEAD'),
        'recorded_at': dt.datetime.now(dt.UTC).isoformat(timespec='seconds'),
        'round': str(out),
        'files': files,
    }
    (made / RECORD).write_text(json.dumps(about, indent=1), encoding='utf-8')
    forget(here, name, key)
    made.rename(folder / key)
    for old in here.records(name)[KEEP:]:
        forget(here, name, old['key'])


def restore(here: Checkout, name: str, key: str, out: Path) -> None:
    folder = here.store / name / key
    try:
        files = json.loads((folder / RECORD).read_text(encoding='utf-8'))['files']
        for file in files:
            _copy(folder / file, out / file)
    except (OSError, ValueError, KeyError) as exc:
        raise NotReusableError(f'the stored result cannot be read: {exc}') from exc


def forget(here: Checkout, name: str, key: str) -> None:
    shutil.rmtree(here.store / name / key, ignore_errors=True)


# -- affected -------------------------------------------------------------------------------------------------------


def _rows_changed(here: Checkout, base: str) -> set[str]:
    """The tiers whose own row of either list differs from the base's (a list the base has not: all of them)."""
    changed: set[str] = set()
    for file, rows_of in (
        (TIERS_FILE, lambda d: {t['name']: t for t in d.get('tier', [])}),
        (INPUTS_FILE, lambda d: d.get('tiers', {})),
    ):
        rows: Callable[[dict[str, Any]], dict[str, Any]] = rows_of
        try:
            before = rows(tomllib.loads(here.git('show', f'{base}:{file}')))
        except (subprocess.CalledProcessError, tomllib.TOMLDecodeError):
            before = {}
        now = rows(tomllib.loads((here.root / file).read_text(encoding='utf-8')))
        changed |= {name for name, row in now.items() if before.get(name) != row}
    return changed


def _minutes(status: Path) -> dict[str, float]:
    """The minutes of each tier from a round's status.tsv; a tier that did not run has no time."""
    found = {}
    for line in status.read_text(encoding='utf-8').splitlines():
        fields = line.split('\t')
        if len(fields) == 4:
            try:
                start, end = (dt.datetime.fromisoformat(f) for f in fields[2:])
            except ValueError:
                continue
            found[fields[0]] = (end - start).total_seconds() / 60
    return found


def _reason(here: Checkout, name: str, changed: list[str], rows: set[str]) -> str:
    unknown = [p for p in changed if here.inputs.area_of(p) is None]
    if unknown:
        return f'{unknown[0]} is in no area of tier_inputs.toml, so everything runs'
    reached = [p for p in changed if here.inputs.reads(name, p)]
    if reached:
        more = f' and {len(reached) - 1} more' if len(reached) > 1 else ''
        return f'{reached[0]} ({here.inputs.area_of(reached[0])}){more}'
    if name in rows:
        return 'its row in the tier lists changed'
    never = here.inputs.never(name)
    return f'always: {never}' if never else ''


def affected(here: Checkout, args: argparse.Namespace) -> None:
    base = here.git('merge-base', args.base, 'HEAD')
    changed = here.changed_since(base)
    names = args.only or list(here.sets[args.set] if args.set else ())
    names = names or [t.name for t in here.tiers.values() if t.in_full_round]
    names = [n for n in names if not tier_list.excluded_reason(here.tier(n), here.root)]
    rows = _rows_changed(here, base)
    minutes = _minutes(args.times) if args.times else {}
    reasons = {name: _reason(here, name, changed, rows) for name in names}
    width = max(map(len, names))
    print(f'{len(changed)} changed file(s) since {base[:12]}')
    for name in sorted(names, key=lambda n: not reasons[n]):
        verb = 'run' if reasons[name] else 'not affected'
        time = f'{minutes[name]:5.0f} min  ' if name in minutes else ' ' * 11 if minutes else ''
        print(f'{verb:<13}{name:<{width}}  {time}{reasons[name]}'.rstrip())
    if minutes:
        run = sum(minutes.get(n, 0) for n in names if reasons[n])
        total = sum(minutes.get(n, 0) for n in names)
        print(f'affected: {run:.0f} of {total:.0f} measured tier minutes')
        if untimed := [n for n in names if n not in minutes]:
            print(f'no time: {", ".join(untimed)}')


# -- the command line -----------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        '--store', type=Path, help='default: .claude/cache/tiers of the main checkout'
    )
    parser.add_argument('--inputs', type=Path, help="the round's inputs file")
    parser.add_argument('--mac-host', default='macstudio')
    sub = parser.add_subparsers(dest='command', required=True)
    fact = argparse.ArgumentParser(add_help=False)
    fact.add_argument('--fact', action='append', default=[], metavar='TIER:NAME=VALUE')
    showing = sub.add_parser('affected', parents=[fact])
    showing.add_argument('--base', required=True)
    showing.add_argument('--set')
    showing.add_argument('--only', nargs='+', default=[], metavar='TIER')
    showing.add_argument('--times', type=Path)
    sub.add_parser('plan', parents=[fact]).add_argument('tiers', nargs='+')
    sub.add_parser('key', parents=[fact]).add_argument('tier')
    for name in ('record', 'restore', 'forget'):
        acting = sub.add_parser(name, parents=[fact])
        acting.add_argument('tier')
        acting.add_argument('--key', required=True)
        if name != 'forget':
            acting.add_argument('--out', type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        here = Checkout(args)
        if args.command == 'affected':
            affected(here, args)
        elif args.command == 'plan':
            plan(here, args.tiers)
        elif args.command == 'key':
            print(here.key(args.tier))
        elif args.command == 'record':
            record(here, args.tier, args.key, args.out)
        elif args.command == 'restore':
            restore(here, args.tier, args.key, args.out)
        else:
            forget(here, args.tier, args.key)
    except (tier_keys.NoKeyError, NotReusableError) as exc:
        print(f'{args.tier}: not reusable: {exc}', file=sys.stderr)
        return EXIT_NO
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'tier_reuse: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
