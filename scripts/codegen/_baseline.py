"""Shared reader/comparer for the ratchet baselines in ``scripts/codegen/baselines/``.

A baseline file holds the violations that existed when a guard landed. Every
line is ``key<TAB>value<TAB>reason`` (``value`` is an integer: a line count, a
complexity score, an occurrence count). The guard fails when:

* a violation is not in the baseline (new debt),
* a violation's value grew past its recorded value (the debt got worse),
* a recorded value is higher than reality (loosened baseline: lower it), or
* a baseline entry no longer has a violation (stale: delete the line).

So a baseline can only shrink. ``--tighten`` on a guard rewrites it for the last
two cases; it never adds a line and never raises a value.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class Entry:
    value: int
    reason: str


def load(path: Path) -> dict[str, Entry]:
    """Parse ``path``; a missing file is an empty baseline. Raises ``ValueError`` on a bad line."""
    if not path.exists():
        return {}
    entries: dict[str, Entry] = {}
    for lineno, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith('#'):
            continue
        parts = raw.split('\t')
        if len(parts) != 3 or not parts[0] or not parts[2].strip():
            msg = f'{path}:{lineno}: expected "key<TAB>value<TAB>reason" with a reason: {raw!r}'
            raise ValueError(msg)
        try:
            value = int(parts[1])
        except ValueError:
            msg = f'{path}:{lineno}: value must be an integer: {parts[1]!r}'
            raise ValueError(msg) from None
        if parts[0] in entries:
            msg = f'{path}:{lineno}: duplicate key {parts[0]!r}'
            raise ValueError(msg)
        entries[parts[0]] = Entry(value, parts[2].strip())
    return entries


def compare(current: dict[str, int], baseline: dict[str, Entry], *, unit: str) -> list[str]:
    """Error lines for ``current`` (key -> value of every violation) against ``baseline``."""
    errors: list[str] = []
    for key in sorted(current):
        value = current[key]
        if key not in baseline:
            errors.append(f'{key}: {value} {unit} (new violation, not in the baseline)')
        elif value > baseline[key].value:
            errors.append(f'{key}: {value} {unit} grew past the baseline {baseline[key].value}')
        elif value < baseline[key].value:
            errors.append(
                f'{key}: {value} {unit} is below the baseline {baseline[key].value}; '
                'lower it (run the guard with --tighten)'
            )
    errors.extend(
        f'{key}: stale baseline entry, no violation left (delete the line or run --tighten)'
        for key in sorted(baseline)
        if key not in current
    )
    return errors


def tighten(path: Path, current: dict[str, int], baseline: dict[str, Entry]) -> int:
    """Rewrite ``path`` with lowered values and without stale entries. Returns lines changed."""
    changed = 0
    lines: list[str] = []
    for raw in path.read_text(encoding='utf-8').splitlines():
        parts = raw.split('\t')
        line = raw
        if len(parts) == 3 and parts[0] in baseline:
            key = parts[0]
            if key not in current:
                changed += 1
                continue
            if current[key] < baseline[key].value:
                parts[1] = str(current[key])
                line = '\t'.join(parts)
                changed += 1
        lines.append(line)
    path.write_text('\n'.join(lines) + '\n' if lines else '', encoding='utf-8')
    return changed


def shared_reasons(baseline: dict[str, Entry]) -> list[str]:
    """Error lines for baseline entries that give the same reason as another entry.

    A reason shared by several lines is a generic excuse; the guards that ask for it make each line say
    why that one violation stays."""
    by_reason: dict[str, list[str]] = {}
    for key, entry in baseline.items():
        by_reason.setdefault(entry.reason, []).append(key)
    return [
        f'{key}: reason shared with {len(keys) - 1} other line(s); write the reason of this one'
        for keys in by_reason.values()
        if len(keys) > 1
        for key in sorted(keys)
    ]


@dataclass(frozen=True)
class Scoped:
    """How a ratchet narrows to the files pre-commit hands it: ``reads(path)`` says the guard reads that file,
    ``scan(root, files)`` scans only those, ``file_of_key(key)`` names the file a baseline key belongs to."""

    reads: Callable[[str], bool]
    scan: Callable[[Path, set[str]], tuple[dict[str, int], list[str]]]
    file_of_key: Callable[[str], str]


def run_scan_ratchet(
    argv: list[str] | None,
    *,
    doc: str | None,
    baseline_path: Path,
    repo_root: Path,
    scan: Callable[[Path], tuple[dict[str, int], list[str]]],
    unit: str,
    unreadable: str,
    failure: str,
    unique_reasons: bool = False,
    scoped: Scoped | None = None,
) -> int:
    """The shared ``main`` of the scan-and-compare ratchets: ``scan(root)`` returns
    ``(found, unreadable files)``; ``unreadable`` is the per-file message suffix; those errors
    stay under ``--tighten``. ``unique_reasons`` also fails a baseline in which two lines share a reason.
    ``scoped`` lets pre-commit hand over the staged files: when every file name is one the guard reads, only those files
    are scanned and compared to their baseline lines (a full run, the CI one, still catches a stale line)."""
    parser = argparse.ArgumentParser(description=doc)
    if scoped is not None:
        parser.add_argument(
            'files', nargs='*', help='Staged files; with only test files, scan just those.'
        )
    parser.add_argument('--baseline', type=Path, default=baseline_path)
    parser.add_argument('--tighten', action='store_true', help='Lower baseline values, drop stale.')
    parser.add_argument('--root', type=Path, default=repo_root)
    args = parser.parse_args(argv)

    files = set(getattr(args, 'files', []))
    only = (
        scoped is not None
        and not args.tighten
        and bool(files)
        and all(scoped.reads(f) for f in files)
    )
    if only and scoped is not None:
        found, broken = scoped.scan(args.root, files)
    else:
        found, broken = scan(args.root)
    baseline = load(args.baseline)
    if only and scoped is not None:
        baseline = {k: v for k, v in baseline.items() if scoped.file_of_key(k) in files}
    errors = [f'{rel}: {unreadable}' for rel in broken]
    errors += compare(found, baseline, unit=unit)
    if unique_reasons:
        errors += shared_reasons(baseline)
    if args.tighten:
        changed = tighten(args.baseline, found, baseline)
        sys.stderr.write(f'tightened {changed} baseline line(s)\n')
        errors = [e for e in errors if 'new violation' in e or 'grew past' in e or unreadable in e]
    if errors:
        sys.stderr.write(f'ERROR: {failure}\n')
        for e in errors:
            sys.stderr.write(f'  {e}\n')
        return 1
    return 0
