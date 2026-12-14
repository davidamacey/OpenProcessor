#!/usr/bin/env python3
"""Turn the test list of an Xcode result bundle into the junit file `gate_verdict.py` reads.

    xcrun xcresulttool get test-results tests --path Run.xcresult > run.tests.json
    junit_from_xcresult.py run.tests.json -o ios-sim-ui.xml

The input is the document `xcresulttool get test-results tests` writes: a tree `testNodes` whose
`Test Case` nodes carry `nodeIdentifier` (`Class/testName()`), `name` and `result` (`Passed`, `Failed`,
`Skipped`, `Expected Failure`), and whose `Failure Message` children say why a test failed or skipped.
`phone/ios/scripts/lib.sh:skipped_tests` walks the same shape. The output has one `testcase` per test case,
`classname` the class and `name` the test (the parentheses of a Swift method are dropped), so the verdict's
`<classname>::<name>` id of an iOS test is `HdrUITests::testX`.

An `Expected Failure` counts as a pass here (Xcode reports it as one); a result that is none of the four
is an error, never a pass. The exit code is 0 when the file was written, 2 on an unreadable input, 4 when
the document holds no test case at all (nothing was measured).
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET  # nosec B405  builds the file; nothing is parsed here
from collections.abc import Iterator
from pathlib import Path
from typing import Any


PASSED = frozenset({'Passed', 'Expected Failure'})
MESSAGE_TYPES = frozenset({'Failure Message', 'Skip Message'})


def iter_cases(
    nodes: list[dict[str, Any]], suite: str = ''
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every `Test Case` node with the name of the nearest `Test Suite` above it."""
    for node in nodes:
        kind = node.get('nodeType')
        if kind == 'Test Case':
            yield suite, node
            continue
        here = str(node.get('name', '')) if kind == 'Test Suite' else suite
        yield from iter_cases(node.get('children', []), here)


def split_identifier(case: dict[str, Any], suite: str) -> tuple[str, str]:
    """`(class, test)` of a case: `Class/test()` as the identifier names it, else the suite above."""
    identifier = str(case.get('nodeIdentifier') or case.get('name', ''))
    cls, slash, test = identifier.rpartition('/')
    return (cls if slash else suite).split('/')[-1], test.removesuffix('()')


def messages(case: dict[str, Any]) -> str:
    found = (
        str(child.get('name', ''))
        for child in case.get('children', [])
        if child.get('nodeType') in MESSAGE_TYPES
    )
    return '; '.join(m for m in found if m)


def to_junit(document: dict[str, Any]) -> tuple[ET.Element, int]:
    """The junit tree and the number of test cases it holds."""
    root = ET.Element('testsuites')
    suites: dict[str, ET.Element] = {}
    count = 0
    for suite_name, case in iter_cases(document.get('testNodes', [])):
        cls, test = split_identifier(case, suite_name)
        suite = suites.get(cls)
        if suite is None:
            suite = suites[cls] = ET.SubElement(root, 'testsuite', name=cls)
        element = ET.SubElement(suite, 'testcase', classname=cls, name=test)
        if (seconds := case.get('durationInSeconds')) is not None:
            element.set('time', f'{float(seconds):.3f}')
        result = str(case.get('result', ''))
        why = messages(case)
        if result == 'Skipped':
            ET.SubElement(element, 'skipped', message=why or 'skipped')
        elif result == 'Failed':
            ET.SubElement(element, 'failure', message=why or 'failed').text = why
        elif result not in PASSED:
            ET.SubElement(element, 'error', message=f'result {result or "missing"}').text = why
        count += 1
    for suite in suites.values():
        cases = list(suite)
        suite.set('tests', str(len(cases)))
        suite.set('failures', str(sum(c.find('failure') is not None for c in cases)))
        suite.set('errors', str(sum(c.find('error') is not None for c in cases)))
        suite.set('skipped', str(sum(c.find('skipped') is not None for c in cases)))
    return root, count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('tests_json', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = json.loads(args.tests_json.read_text())
    except (OSError, ValueError) as exc:
        sys.stderr.write(f'junit_from_xcresult: {exc}\n')
        return 2
    root, count = to_junit(document)
    if count == 0:
        sys.stderr.write('junit_from_xcresult: the document holds no test case\n')
        return 4
    ET.indent(root)
    args.output.write_text(ET.tostring(root, encoding='unicode'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
