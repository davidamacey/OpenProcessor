#!/usr/bin/env python3
"""The verdict of a device-test run: reads the JUnit files cargo-nextest wrote, one per package.

  gpu_device_verdict.py [--merge-out FILE] [--carved a,b | --carved-except a,b] PACKAGE=JUNIT [PACKAGE=JUNIT ...]

Exit 0 only when every check holds; each finding is one line on stdout:

1. no test failed or errored (a missing input is a failure: ``missing input NAME: what it is``; it is
   listed as ``NOT RUN: missing input NAME: what it is``);
2. no test of the package was skipped (``<skipped>``: a test that was not run). nextest lists every test it did not run
   with ``report-skipped = "all"``, so a package's report names the tests of the other packages too: those are
   dropped, and a test the run deliberately left to another tier is named with ``--carved`` (these names) or
   ``--carved-except`` (every name but these) and is reported as carved, not as a finding;
3. no passed test printed ``skipping`` (a test that returns early is reported as passed by Cargo);
4. every ``[[test]]`` target of a package with ``required-features`` is in its report (a feature-gated target
   left out of the build runs nothing and fails nothing);
5. at least one test ran.

``--merge-out`` writes the reports as one JUnit file for the round verdict. The JUnit schema is nextest's
(https://nexte.st/docs/machine-readable/junit/): ``testsuite name="<package>::<binary>"``, ``testcase``,
``failure``/``error``/``skipped`` children, ``system-out`` and ``system-err``.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
import xml.etree.ElementTree as ET  # nosec B405  reads only the JUnit file cargo-nextest just wrote on this host
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CRATES = REPO_ROOT / 'engine' / 'crates'
_MISSING = re.compile(r'missing input [A-Za-z0-9_]+: [^\n"]*')


def gated_targets(packages: list[str]) -> set[str]:
    """``package::target`` of every ``[[test]]`` with ``required-features`` in ``packages``."""
    found: set[str] = set()
    for package in packages:
        manifest = CRATES / package / 'Cargo.toml'
        if not manifest.is_file():
            continue
        data = tomllib.loads(manifest.read_text(encoding='utf-8'))
        for target in data.get('test', []):
            if target.get('required-features'):
                found.add(f'{package}::{target["name"]}')
    return found


def _owned(suite: ET.Element, package: str) -> bool:
    """A suite of ``package``: ``<package>::<binary>``, or ``<package>`` alone, the binary of its library's unit tests
    (the binary id, the key of `rust-suites` in https://nexte.st/docs/machine-readable/list/). Any other suite is another package's, listed as
    skipped by report-skipped = "all"."""
    name = suite.get('name') or ''
    return name == package or name.startswith(f'{package}::')


def _text(element: ET.Element, tag: str) -> str:
    return ''.join((child.text or '') + (child.get('message') or '') for child in element.iter(tag))


def _is_carved(name: str, carved: set[str], carved_except: set[str]) -> bool:
    bare = name.rsplit('::', 1)[-1]
    if carved_except:
        return bare not in carved_except
    return bare in carved


def _left_out(case: ET.Element, carved: set[str], carved_except: set[str]) -> bool:
    """A skipped test this tier leaves to another: a named carve-out (the writers, the children), or a host test of one
    of its packages (the run lists only the ignored tests, ``--run-ignored only``, and nextest says why it skipped the
    others: "test does not match the run-ignored option")."""
    skipped = case.find('skipped')
    if skipped is None:
        return False
    return 'run-ignored' in (skipped.get('message') or '') or _is_carved(
        case.get('name') or '', carved, carved_except
    )


def check(
    reports: dict[str, ET.Element],
    carved: set[str] | None = None,
    carved_except: set[str] | None = None,
) -> tuple[list[str], int]:
    """The findings and the number of tests that ran; ``reports`` maps a package to its report."""
    carved, carved_except = carved or set(), carved_except or set()
    findings: list[str] = []
    suites: set[str] = set()
    ran = 0
    missing: set[str] = set()
    for package, root in reports.items():
        for suite in root.iter('testsuite'):
            if not _owned(suite, package):
                continue
            suites.add(suite.get('name', ''))
            for case in suite.iter('testcase'):
                name = f'{suite.get("name")} {case.get("name")}'
                if _left_out(case, carved, carved_except):
                    continue
                ran += 1
                body = _text(case, 'failure') + _text(case, 'error')
                if case.find('failure') is not None or case.find('error') is not None:
                    found = _MISSING.findall(body)
                    missing.update(found)
                    if not found:
                        findings.append(f'FAILED: {name}')
                elif case.find('skipped') is not None:
                    findings.append(f'SKIPPED (not run): {name}')
                elif 'skipping' in _text(case, 'system-out') + _text(case, 'system-err'):
                    findings.append(f'PASSED BY RETURNING EARLY (printed "skipping"): {name}')
    findings.extend(f'NOT RUN: {line.strip()}' for line in sorted(missing))
    findings.extend(
        f'TARGET LEFT OUT: {target} has required-features and is in no report'
        for target in sorted(gated_targets(list(reports)) - suites)
    )
    if ran == 0:
        findings.append('NO TEST RAN')
    return findings, ran


def merge(
    reports: dict[str, ET.Element],
    carved: set[str] | None = None,
    carved_except: set[str] | None = None,
) -> ET.Element:
    """One report of the tier: its own suites, without the tests it leaves to another tier (the carved writers and
    children, the host tests), so the round sees each id in one tier only."""
    carved, carved_except = carved or set(), carved_except or set()
    merged = ET.Element('testsuites', name='gpu-device')
    for package, root in reports.items():
        for suite in root.iter('testsuite'):
            if not _owned(suite, package):
                continue
            for case in [
                c for c in suite.findall('testcase') if _left_out(c, carved, carved_except)
            ]:
                suite.remove(case)
            cases = suite.findall('testcase')
            if not cases:
                continue
            suite.set('tests', str(len(cases)))
            for key, tag in (('failures', 'failure'), ('errors', 'error'), ('skipped', 'skipped')):
                suite.set(key, str(sum(c.find(tag) is not None for c in cases)))
            merged.append(suite)
    return merged


def _names(text: str) -> set[str]:
    return {x for x in text.split(',') if x}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument(
        'report', nargs='+', help='PACKAGE=JUNIT: the nextest JUnit file of one package'
    )
    parser.add_argument('--merge-out', type=Path, help='write one JUnit file of all the reports')
    parser.add_argument(
        '--carved', default='', help='comma list of test names left to another tier'
    )
    parser.add_argument(
        '--carved-except', default='', help='comma list: every test but these is left out'
    )
    args = parser.parse_args()
    reports: dict[str, ET.Element] = {}
    absent: list[str] = []
    for item in args.report:
        package, _, name = item.partition('=')
        path = Path(name)
        if path.is_file():
            reports[package] = ET.parse(path).getroot()  # nosec B314  the host's own nextest report
        else:
            absent.append(f'{package}: {path}')
    findings, ran = check(reports, _names(args.carved), _names(args.carved_except))
    findings.extend(f'NO REPORT: {item} (the package did not run under nextest)' for item in absent)
    if args.merge_out:
        merged = merge(reports, _names(args.carved), _names(args.carved_except))
        ET.ElementTree(merged).write(args.merge_out, encoding='utf-8', xml_declaration=True)
    for line in findings:
        print(line)
    print(f'{ran} test(s) in {len(reports)} report(s); {len(findings)} finding(s)')
    return 1 if findings else 0


if __name__ == '__main__':
    sys.exit(main())
