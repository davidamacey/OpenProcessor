#!/usr/bin/env python3
"""Write or extend a JUnit file from the exit codes of the steps of a round tier.

A tier whose runner writes no JUnit of its own (a script, pre-commit, a compose walk) gets one testcase per
step here, so the round verdict (`scripts/dev/gate_verdict.py --round`) sees every tier the same way: a step
that exited 0 is a passed case, any other code a failed case that names the code and the tier log. A tier
whose runner does write JUnit (cargo-nextest) keeps it; the steps around the runner (fmt, clippy, doc tests)
are appended to a copy of it.

    round_junit.py --out FILE --suite NAME [--base FILE] [--log FILE] STEP=RC [STEP=RC ...]
    round_junit.py --out FILE --suite NAME --merge FILE [FILE ...]

`--base` is the JUnit file to extend (copied to `--out`, its totals updated); without it a new file is made.
`--merge` joins the suites of several JUnit files (the Gradle result files of one tier) into one file.
Exit 0 when the file was written, 2 on a misuse. The exit code of the steps is not this script's exit code:
the verdict reads the failures from the file.

The JUnit shape is the one nextest writes (https://nexte.st/docs/machine-readable/junit/): `testsuites` with
`testsuite` children that hold `testcase` elements; a failure is a `failure` child.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET  # nosec B405  the round's own files; a base file is one this run wrote
from pathlib import Path
from typing import Final


EXIT_OK: Final = 0
EXIT_MISUSE: Final = 2


def parse_steps(pairs: list[str]) -> list[tuple[str, int]]:
    """`name=code` pairs, in order; a pair that is not of that shape is a misuse."""
    steps = []
    for pair in pairs:
        name, sep, code = pair.rpartition('=')
        if not sep or not name or not code.lstrip('-').isdigit():
            raise ValueError(f'a step is NAME=EXIT_CODE, got {pair!r}')
        steps.append((name, int(code)))
    return steps


def add_cases(suite: ET.Element, steps: list[tuple[str, int]], log: str) -> None:
    for name, code in steps:
        case = ET.SubElement(
            suite, 'testcase', {'name': name, 'classname': suite.get('name', ''), 'time': '0'}
        )
        if code != 0:
            message = f'step {name} exited {code}' + (f'; see {log}' if log else '')
            ET.SubElement(case, 'failure', {'message': message, 'type': 'step-exit'}).text = message
    suite.set('tests', str(len(suite.findall('testcase'))))
    suite.set('failures', str(len(suite.findall('testcase/failure'))))


def retotal(root: ET.Element) -> None:
    """The totals on `testsuites` are the sum of its suites, so a reader that trusts them stays right."""
    suites = root.findall('testsuite')
    for attribute in ('tests', 'failures', 'errors'):
        root.set(attribute, str(sum(int(s.get(attribute, '0')) for s in suites)))


def build(
    suite_name: str, steps: list[tuple[str, int]], base: Path | None, log: str
) -> ET.ElementTree:
    if base is None:
        root = ET.Element('testsuites', {'name': suite_name})
    else:
        root = ET.parse(base).getroot()  # nosec B314  see the import
    suite = ET.SubElement(root, 'testsuite', {'name': f'{suite_name}-steps', 'errors': '0'})
    add_cases(suite, steps, log)
    retotal(root)
    return ET.ElementTree(root)


def merge(suite_name: str, files: list[Path]) -> ET.ElementTree:
    root = ET.Element('testsuites', {'name': suite_name})
    for file in files:
        parsed = ET.parse(file).getroot()  # nosec B314  see the import
        root.extend(parsed.findall('testsuite') if parsed.tag == 'testsuites' else [parsed])
    retotal(root)
    return ET.ElementTree(root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite', required=True)
    parser.add_argument('--base', type=Path, default=None)
    parser.add_argument('--log', default='')
    parser.add_argument('--merge', nargs='+', type=Path, default=None, metavar='FILE')
    parser.add_argument('steps', nargs='*', metavar='STEP=RC')
    args = parser.parse_args(argv)
    if args.merge is not None:
        if args.steps or args.base is not None:
            print('round_junit: --merge takes files only', file=sys.stderr)
            return EXIT_MISUSE
        tree = merge(args.suite, args.merge)
        ET.indent(tree)
        tree.write(args.out, encoding='utf-8', xml_declaration=True)
        return EXIT_OK
    if not args.steps:
        print('round_junit: give STEP=RC pairs or --merge FILES', file=sys.stderr)
        return EXIT_MISUSE
    try:
        steps = parse_steps(args.steps)
    except ValueError as error:
        print(f'round_junit: {error}', file=sys.stderr)
        return EXIT_MISUSE
    tree = build(args.suite, steps, args.base, args.log)
    ET.indent(tree)
    tree.write(args.out, encoding='utf-8', xml_declaration=True)
    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
