"""Every direct dependency we pin is named in ATTRIBUTION.md, or sits on the shrinking baseline.

A new `name==version` line in requirements.txt or a new `[workspace.dependencies]` entry of engine/Cargo.toml
fails here until ATTRIBUTION.md names it (licence and use) and the baseline does not. The baseline holds the
dependencies that were pinned before this guard and are not yet attributed; it only shrinks, and an entry that
ATTRIBUTION.md now names must be removed from it.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / 'scripts' / 'codegen' / 'baselines' / 'attribution_unlisted.txt'
PIN = re.compile(r'^([A-Za-z0-9][A-Za-z0-9_.\-]*)(?:\[[^\]]*\])?==([^\s;#]+)', re.MULTILINE)
# A table row whose first cell is "<name> <version>" or "`<name>` (Python|Rust) | <version>": the version must be the pin.
ROW_INLINE = re.compile(r'^\|\s*`?(?P<name>[A-Za-z0-9][\w.\-]*)`?\s+v?(?P<version>\d[\w.]*)')
ROW_CELL = re.compile(
    r'^\|\s*`(?P<name>[A-Za-z0-9][\w.\-]*)` \((?:Python|Rust)\)\s*\|\s*(?P<version>[\w.]+)\s*\|'
)


def _norm(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def pinned_names() -> set[str]:
    python = {
        _norm(m.group(1))
        for m in PIN.finditer((ROOT / 'requirements' / 'requirements.txt').read_text())
    }
    cargo = tomllib.loads((ROOT / 'engine' / 'Cargo.toml').read_text())
    rust = {_norm(name) for name in cargo['workspace'].get('dependencies', {})}
    return python | rust


def attributed(name: str, text: str) -> bool:
    spelled = r'[-_.]'.join(re.escape(part) for part in name.split('-'))
    return re.search(rf'(?<![\w-]){spelled}(?![\w-])', text, re.IGNORECASE) is not None


def unlisted() -> set[str]:
    text = (ROOT / 'ATTRIBUTION.md').read_text()
    return {name for name in pinned_names() if not attributed(name, text)}


def pinned_versions() -> dict[str, str]:
    python = {
        _norm(m.group(1)): m.group(2)
        for m in PIN.finditer((ROOT / 'requirements' / 'requirements.txt').read_text())
    }
    cargo = tomllib.loads((ROOT / 'engine' / 'Cargo.toml').read_text())['workspace'].get(
        'dependencies', {}
    )
    rust = {
        _norm(name): (spec if isinstance(spec, str) else spec.get('version', '')).lstrip('=')
        for name, spec in cargo.items()
    }
    return {**rust, **python}


def stale_versions() -> list[str]:
    pins = pinned_versions()
    stale = []
    for line in (ROOT / 'ATTRIBUTION.md').read_text().splitlines():
        match = ROW_CELL.match(line) or ROW_INLINE.match(line)
        if not match:
            continue
        name = _norm(match.group('name'))
        if name in pins and pins[name] and match.group('version') != pins[name]:
            stale.append(
                f'{name}: ATTRIBUTION.md says {match.group("version")}, the pin is {pins[name]}'
            )
    return stale


def baseline() -> set[str]:
    return {
        line.strip()
        for line in BASELINE.read_text().splitlines()
        if line.strip() and not line.startswith('#')
    }


def test_every_new_pin_is_attributed():
    new = sorted(unlisted() - baseline())
    assert not new, f'add these to ATTRIBUTION.md (license, use), not to the baseline: {new}'


def test_the_baseline_only_shrinks():
    stale = sorted(baseline() - unlisted())
    assert not stale, (
        f'ATTRIBUTION.md names these now (or the pin is gone): remove them from {BASELINE.name}: {stale}'
    )


def test_a_version_named_in_a_table_row_is_the_pin():
    assert stale_versions() == []
