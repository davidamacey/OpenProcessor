#!/usr/bin/env python3
"""Every Python and npm package we ship or build with has a license that AGPL-3.0-or-later can live with.

Rust packages are held by ``engine/deny.toml`` (cargo-deny). This is the same gate for the two other ecosystems:

* npm: every package of the lock files in ``NPM_LOCKS``. The license is the one the lock file records, which npm copies
  from the package's own ``package.json``.
* Python: every ``name==version`` pin of the files in ``PYTHON_FILES``. A requirements file records no license, so
  ``licenses/python.tsv`` holds the one PyPI publishes for that exact version (``--update`` reads them again,
  https://docs.pypi.org/api/json/). A pin without a line there, or with another version, fails.

The policy (``classify``) reads the SPDX expression, https://spdx.github.io/spdx-spec/v3.0.1/annexes/spdx-license-expressions/:
of an ``OR`` one side must pass, of an ``AND`` every side. A license that only binds the package's own files (MPL, LGPL,
EPL) passes, and so do the GPL licenses that combine with version 3. ``GPL-2.0-only``, non-commercial and
source-available licenses, a vendor's own terms and a missing license are refused, unless ``licenses/exceptions.tsv`` names the
package with exactly that license and the reason: a new license of the package makes the exception invalid. A line of either file
that no package needs fails too.

It does not judge the packages a pin brings along (the image SBOM of the release lists those), nor license texts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Final


REPO_ROOT = Path(__file__).resolve().parents[2]
NPM_LOCKS: Final = ('frontend/package-lock.json', 'docs-site/package-lock.json')
PYTHON_FILES: Final = (
    'requirements/requirements.txt',
    'requirements/requirements-ml.txt',
    'requirements/requirements-export.txt',
    'requirements/requirements-test.txt',
    'docker/trainer/requirements.txt',
    'docker/library-render/requirements.txt',
    'scripts/curation/bakeoff/requirements.txt',
)
PYTHON_LICENSES: Final = 'licenses/python.tsv'
EXCEPTIONS: Final = 'licenses/exceptions.tsv'

#: SPDX ids (lower case) that AGPL-3.0-or-later software can include, ship beside or build with
ALLOWED: Final = frozenset(
    [
        '0bsd',
        'afl-2.1',
        'agpl-3.0',
        'agpl-3.0-only',
        'agpl-3.0-or-later',
        'apache-2.0',
        'artistic-2.0',
        'blueoak-1.0.0',
        'bsd-2-clause',
        'bsd-3-clause',
        'bsl-1.0',
        'cc-by-3.0',
        'cc-by-4.0',
        'cc0-1.0',
        'cnri-python',
        'epl-2.0',
        'gpl-2.0-or-later',
        'gpl-3.0',
        'gpl-3.0-only',
        'gpl-3.0-or-later',
        'hpnd',
        'isc',
        'lgpl-2.1',
        'lgpl-2.1-only',
        'lgpl-2.1-or-later',
        'lgpl-3.0',
        'lgpl-3.0-only',
        'lgpl-3.0-or-later',
        'mit',
        'mit-0',
        'mit-cmu',
        'mpl-2.0',
        'ncsa',
        'ofl-1.1',
        'postgresql',
        'psf-2.0',
        'python-2.0',
        'python-2.0.1',
        'unicode-3.0',
        'unlicense',
        'wtfpl',
        'zlib',
        'zpl-2.1',
    ]
)
#: What packages without an SPDX expression write instead -> the SPDX id
SPELLINGS: Final = {
    'mit license': 'MIT',
    'the mit license': 'MIT',
    'apache software license': 'Apache-2.0',
    'apache license 2.0': 'Apache-2.0',
    'apache license, version 2.0': 'Apache-2.0',
    'apache 2.0': 'Apache-2.0',
    'apache 2.0 license': 'Apache-2.0',
    'apache-2.0 license': 'Apache-2.0',
    'apache2': 'Apache-2.0',
    'apache': 'Apache-2.0',
    'bsd license': 'BSD-3-Clause',
    'bsd': 'BSD-3-Clause',
    'bsd 3-clause': 'BSD-3-Clause',
    'bsd 3-clause license': 'BSD-3-Clause',
    '3-clause bsd license': 'BSD-3-Clause',
    'new bsd': 'BSD-3-Clause',
    'isc license (iscl)': 'ISC',
    'isc license': 'ISC',
    'python software foundation license': 'PSF-2.0',
    'mozilla public license 2.0 (mpl 2.0)': 'MPL-2.0',
    'gnu affero general public license v3': 'AGPL-3.0-only',
    'gnu affero general public license v3 or later (agplv3+)': 'AGPL-3.0-or-later',
    'gnu lesser general public license v3 (lgplv3)': 'LGPL-3.0-only',
    'gnu lesser general public license v3 or later (lgplv3+)': 'LGPL-3.0-or-later',
    'the unlicense (unlicense)': 'Unlicense',
}
PIN = re.compile(r'^([A-Za-z0-9][\w.\-]*)(?:\[[^\]]*\])?==([^\s;#\\]+)', re.MULTILINE)
TOKEN = re.compile(r'\(|\)|[^\s()]+')


@dataclass(frozen=True)
class Package:
    ecosystem: str
    name: str
    version: str
    license: str

    @property
    def key(self) -> str:
        return f'{self.ecosystem}:{self.name}'


def norm(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def allowed(expression: str) -> bool:
    """Whether the SPDX expression passes: ``AND`` binds before ``OR``, parentheses first."""
    tokens = TOKEN.findall(SPELLINGS.get(expression.strip().lower(), expression))
    position = 0

    def peek() -> str:
        return tokens[position].upper() if position < len(tokens) else ''

    def operand() -> bool:
        nonlocal position
        if not peek():
            return False
        token = tokens[position]
        position += 1
        if token == '(':  # nosec B105  a parenthesis of the expression
            inner = either()
            closed = peek() == ')'
            position += 1
            return inner and closed
        if peek() == 'WITH':  # an exception only adds permissions
            position += 2
        return token.lower() in ALLOWED

    def both() -> bool:
        nonlocal position
        result = operand()
        while peek() == 'AND':
            position += 1
            result = operand() and result
        return result

    def either() -> bool:
        nonlocal position
        result = both()
        while peek() == 'OR':
            position += 1
            result = both() or result
        return result

    return either() and position == len(tokens)


def npm_packages(root: Path) -> list[Package]:
    found: dict[Package, None] = {}
    for lock in NPM_LOCKS:
        for path, entry in json.loads((root / lock).read_text(encoding='utf-8'))[
            'packages'
        ].items():
            # '' is the project itself; a link and a folder of this repository are our own files
            if entry.get('link') or 'node_modules/' not in path:
                continue
            name = entry.get('name') or path.rsplit('node_modules/', 1)[1]
            package = Package('npm', name, entry.get('version', ''), entry.get('license', ''))
            found[package] = None
    return list(found)


def python_pins(root: Path) -> dict[tuple[str, str], None]:
    return {
        (norm(m[1]), m[2]): None
        for file in PYTHON_FILES
        for m in PIN.finditer((root / file).read_text(encoding='utf-8'))
    }


def rows_of(path: Path, columns: int) -> list[list[str]]:
    """The tab-separated lines of a file; ``#`` starts a comment line. Raises ``ValueError`` on a bad line."""
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip() or line.startswith('#'):
            continue
        parts = [part.strip() for part in line.split('\t')]
        if len(parts) != columns or not all(parts):
            msg = f'{path}:{number}: expected {columns} tab-separated values: {line!r}'
            raise ValueError(msg)
        rows.append(parts)
    return rows


def published_license(name: str, version: str) -> str:
    """The license PyPI publishes for a version: the SPDX expression, else the classifier, else the free text."""
    url = f'https://pypi.org/pypi/{name}/{version.split("+", maxsplit=1)[0]}/json'
    with urllib.request.urlopen(url, timeout=20) as answer:  # nosec B310 - a fixed https address
        info = json.load(answer)['info']
    if info.get('license_expression'):
        return str(info['license_expression'])
    named = [c.rsplit(' :: ', 1)[1] for c in info['classifiers'] if c.startswith('License :: ')]
    named = [c for c in named if c != 'OSI Approved']
    spelled = [SPELLINGS.get(c.lower(), c) for c in named]
    if spelled:
        return (
            ' AND '.join(spelled) if all(s in SPELLINGS.values() for s in spelled) else spelled[0]
        )
    text = str(info.get('license') or '').strip().splitlines()
    first = text[0].strip() if text else ''
    return SPELLINGS.get(first.lower(), first) or 'NONE'


def update(root: Path) -> None:
    """Write ``PYTHON_LICENSES`` for the pins of today; a line that still fits its pin is kept."""
    path = root / PYTHON_LICENSES
    known = (
        {(name, version): license_ for name, version, license_ in rows_of(path, 3)}
        if path.is_file()
        else {}
    )
    lines = [
        f'{name}\t{version}\t{known.get((name, version)) or published_license(name, version)}\n'
        for name, version in sorted(python_pins(root))
    ]
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        '# name<TAB>version<TAB>license as PyPI publishes it. Written by\n'
        '# scripts/codegen/check_dependency_licenses.py --update; do not edit by hand.\n'
        + ''.join(lines),
        encoding='utf-8',
    )


def problems(root: Path) -> list[str]:
    listed = {(name, version): text for name, version, text in rows_of(root / PYTHON_LICENSES, 3)}
    pins = python_pins(root)
    errors = [
        f'{name}=={version}: no license recorded in {PYTHON_LICENSES} (run with --update)'
        for name, version in sorted(pins)
        if (name, version) not in listed
    ]
    errors += [
        f'{PYTHON_LICENSES}: {name} {version} is no longer pinned (run with --update)'
        for name, version in sorted(listed)
        if (name, version) not in pins
    ]
    packages = npm_packages(root)
    packages += [Package('pypi', n, v, text) for (n, v), text in listed.items() if (n, v) in pins]
    excepted = {(key, text): reason for key, text, reason in rows_of(root / EXCEPTIONS, 3)}
    used = set()
    for package in packages:
        license_ = package.license or 'NONE'
        if allowed(license_):
            continue
        if (package.key, license_) in excepted:
            used.add((package.key, license_))
            continue
        errors.append(f'{package.key} {package.version}: license {license_!r} is not allowed')
    errors += [
        f'{EXCEPTIONS}: no package needs the line {key} ({text}); delete it'
        for key, text in sorted(set(excepted) - used)
    ]
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument(
        '--update', action='store_true', help='read the licenses of new pins from PyPI'
    )
    args = parser.parse_args(argv)
    if args.update:
        update(args.root)
    errors = problems(args.root)
    if errors:
        sys.stderr.write('ERROR: a dependency license needs a decision of the owner:\n')
        sys.stderr.writelines(f'  {e}\n' for e in errors)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
