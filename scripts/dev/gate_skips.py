#!/usr/bin/env python3
"""The written skip list of the test tiers: parser, matcher and a small CLI.

`scripts/dev/gate_skips.txt` is the one list. A line is

    <regex><TAB><condition><TAB><reason>

and the only condition is `covered-by:<tier>`: the skipped test passes in the tier `<tier>` of the same
round (plan 20, decision 1). A skip with no such line is never legitimate: the test is fixed, or a
marker deselects it from the tier and another tier runs it. `covered-by:<tier>=<regex>` names the
covering test when it is a different one (the read-only route sweep skips the video page that the
writes tier opens); without `=<regex>` the same test id must pass in `<tier>`.

The regex is searched in `<test id> <skip reason>`. Readers: `gate_verdict.py` (after a run), the pytest
plugin `gate_pytest.py` (during a run, under `OP_GATE_STRICT=1`) and `phone/ios/scripts/lib.sh`
(through `--names`).

    gate_skips.py --names covered-by:ios-device [--sep /] [--file FILE]

prints the literal test names of the lines with that condition, one per line (`::` written as `--sep`).
A line whose regex is not a literal name makes `--names` fail: a shell reader cannot evaluate a regex.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final


DEFAULT_SKIPS: Final = Path(__file__).resolve().parent / 'gate_skips.txt'
COVERED_BY: Final = re.compile(r'^covered-by:(?P<tier>[a-z0-9][a-z0-9-]*)(?:=(?P<test>.+))?$')


@dataclass
class SkipEntry:
    pattern: re.Pattern[str]
    condition: str
    reason: str
    tier: str
    covering_test: re.Pattern[str] | None
    used: int = 0


def parse_line(line: str, where: str) -> SkipEntry:
    fields = line.split('\t')
    if len(fields) != 3 or not all(f.strip() for f in fields):
        raise ValueError(
            f'{where}: a skip is <regex> TAB <condition> TAB <reason>, all three written'
        )
    pattern, condition, reason = (f.strip() for f in fields)
    found = COVERED_BY.match(condition)
    if found is None:
        raise ValueError(
            f"{where}: the condition is covered-by:<tier>[=<covering test regex>], not '{condition}'"
        )
    covering = found.group('test')
    try:
        return SkipEntry(
            re.compile(pattern),
            condition,
            reason,
            found.group('tier'),
            re.compile(covering) if covering else None,
        )
    except re.error as exc:
        raise ValueError(f'{where}: {exc}') from exc


def load_skip_list(path: Path = DEFAULT_SKIPS) -> list[SkipEntry]:
    """The written skips; blank lines and `#` lines are comments."""
    entries = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        entries.append(parse_line(line, f'{path}:{number}'))
    return entries


def find_entry(entries: list[SkipEntry], test_id: str, reason: str) -> SkipEntry | None:
    """The entry that names a skip of `test_id` for `reason`; it is noted as used."""
    text = f'{test_id} {reason}'
    hit = next((e for e in entries if e.pattern.search(text)), None)
    if hit is not None:
        hit.used += 1
    return hit


def skip_allowed(entries: list[SkipEntry], test_id: str, reason: str) -> bool:
    return find_entry(entries, test_id, reason) is not None


def literal_names(entries: list[SkipEntry], condition: str) -> list[str]:
    """The regexes of the lines with `condition`, each a literal test name."""
    names = []
    for entry in entries:
        if entry.condition != condition:
            continue
        if re.escape(entry.pattern.pattern) != entry.pattern.pattern:
            raise ValueError(f'not a literal test name: {entry.pattern.pattern}')
        names.append(entry.pattern.pattern)
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--names', metavar='CONDITION', required=True)
    parser.add_argument('--sep', default='::', help='written in place of `::` in each name')
    parser.add_argument('--file', type=Path, default=DEFAULT_SKIPS)
    args = parser.parse_args(argv)
    try:
        names = literal_names(load_skip_list(args.file), args.names)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f'gate_skips: {exc}\n')
        return 2
    for name in names:
        sys.stdout.write(name.replace('::', args.sep) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
