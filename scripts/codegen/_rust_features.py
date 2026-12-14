"""Cargo features of the engine workspace: which a tier enables, which a test target needs (plan 20, G6 and G11).

``cargo test --workspace`` builds a test target with ``required-features`` only when the feature is on, and a
``#[cfg(feature = "...")]`` test is compiled out when it is off: both vanish without a message (Cargo book,
"Cargo Targets", ``required-features``). So every such feature has to be switched on by some tier of
``scripts/test/tiers.toml``: the ``features=`` of a nextest tier's ``select`` (``pkg/feature``, the CPU archive) or
the device list ``GPU_FEATURES`` of ``scripts/test/lib/round_build.sh`` (the GPU archive). A feature turns on what it
lists (``other-feature``, ``dep/feature``), followed to a fixed point, and the ``default`` features are on.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CRATES_DIR = 'engine/crates'
_GPU_FEATURES = re.compile(r'^GPU_FEATURES=(\S+)', re.MULTILINE)
_CFG_FEATURE = re.compile(r'cfg\s*\(\s*(?:all\s*\()?[^)]*?feature\s*=\s*"([^"]+)"')
_INNER_CFG = re.compile(r'^\s*#!\[cfg\([^\n]*\bfeature\s*=\s*"([^"]+)"', re.MULTILINE)
_MOD_CFG = re.compile(r'#\[cfg\([^\]]*?feature\s*=\s*"([^"]+)"[^\]]*\]\s*(?:pub\s+)?mod\s+(\w+)')


def _manifest(root: Path, crate: str) -> dict[str, Any]:
    with (root / CRATES_DIR / crate / 'Cargo.toml').open('rb') as handle:
        return tomllib.load(handle)


def crates(root: Path) -> list[str]:
    return sorted(p.parent.name for p in (root / CRATES_DIR).glob('*/Cargo.toml'))


@dataclass
class Workspace:
    """The feature graph of every crate under ``engine/crates``."""

    root: Path
    graph: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    manifests: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for crate in crates(self.root):
            self.manifests[crate] = _manifest(self.root, crate)
            self.graph[crate] = {
                name: list(items)
                for name, items in self.manifests[crate].get('features', {}).items()
            }

    def closure(self, start: set[tuple[str, str]]) -> set[tuple[str, str]]:
        """Every ``(crate, feature)`` switched on by ``start``, the default features of each crate included."""
        on: set[tuple[str, str]] = set()
        queue = [*start, *((c, 'default') for c in self.graph if 'default' in self.graph[c])]
        while queue:
            crate, feature = queue.pop()
            if (crate, feature) in on or crate not in self.graph:
                continue
            on.add((crate, feature))
            for item in self.graph[crate].get(feature, []):
                if item.startswith('dep:'):
                    continue
                if '/' in item:
                    dep, _, dep_feature = item.partition('/')
                    queue.append((dep.removesuffix('?'), dep_feature))
                else:
                    queue.append((crate, item))
        return on

    def declared(self, crate: str) -> set[str]:
        return set(self.graph.get(crate, {}))


def features_of_tiers(root: Path, tiers: list[Any]) -> set[tuple[str, str]]:
    """The ``(crate, feature)`` pairs the nextest tiers' ``features=`` and ``GPU_FEATURES`` switch on."""
    pairs: set[tuple[str, str]] = set()
    listed: list[str] = []
    for tier in tiers:
        if tier.kind == 'nextest':
            found = re.search(r'features=(\S+)', tier.select)
            if found:
                listed.extend(found.group(1).split(','))
    build = root / 'scripts' / 'test' / 'lib' / 'round_build.sh'
    if build.is_file():
        gpu = _GPU_FEATURES.search(build.read_text(encoding='utf-8'))
        if gpu:
            listed.extend(gpu.group(1).split(','))
    for item in listed:
        crate, _, feature = item.partition('/')
        if feature:
            pairs.add((crate, feature))
    return pairs


def required_features(ws: Workspace, crate: str) -> dict[str, set[str]]:
    """``required-features`` of the ``[[test]]``, ``[[bench]]`` and ``[[example]]`` targets of a crate, by target name."""
    found: dict[str, set[str]] = {}
    manifest = ws.manifests[crate]
    for section in ('test', 'bench', 'example'):
        for target in manifest.get(section, []):
            if target.get('required-features'):
                found[f'{section}:{target.get("name", target.get("path", ""))}'] = set(
                    target['required-features']
                )
    return found


def cfg_features(text: str) -> set[str]:
    """Features named by a ``cfg(feature = "...")`` of the source (a ``cfg(not(feature = ...))`` counts too: the
    feature is a switch the tests depend on either way)."""
    return set(_CFG_FEATURE.findall(text))


def target_of_test_file(rel_in_crate: str) -> str | None:
    """The test target a file under ``tests/`` belongs to: ``tests/x.rs`` and ``tests/x/main.rs`` are target ``x``."""
    parts = rel_in_crate.split('/')
    if parts[0] != 'tests' or len(parts) < 2:
        return None
    return parts[1].removesuffix('.rs')


def features_gating_test(ws: Workspace, crate: str, rel_in_crate: str, text: str) -> set[str]:
    """The features that must be on for the tests of a file to exist: its target's ``required-features``, a
    file-level ``#![cfg(feature = ...)]``, and the ``#[cfg(feature = ...)] mod name;`` of the target's root that
    declares the file's module."""
    needed: set[str] = set(_INNER_CFG.findall(text))
    target = target_of_test_file(rel_in_crate)
    if target is None:
        return needed
    for key, features in required_features(ws, crate).items():
        if key.split(':', 1)[1] in {target, f'tests/{target}.rs', f'tests/{target}/main.rs'}:
            needed |= features
    parts = rel_in_crate.split('/')
    if len(parts) > 3 or (len(parts) == 3 and parts[2] not in {'main.rs'}):
        module = Path(parts[-1]).stem if parts[-1] != 'mod.rs' else parts[-2]
        for root_file in (f'tests/{target}/main.rs', f'tests/{target}.rs'):
            path = ws.root / CRATES_DIR / crate / root_file
            if path.is_file():
                needed |= {
                    f for f, m in _MOD_CFG.findall(path.read_text(encoding='utf-8')) if m == module
                }
    return needed
