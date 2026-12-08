"""The engine image build copies every `contracts/json` file the engine's crates embed.

The root `.dockerignore` keeps `contracts/` out of the main build context, so the engine
Dockerfile copies each embedded file from the named context `contracts_json`; a crate that starts
to embed another one breaks the image build unless the Dockerfile copies it too.
"""

from __future__ import annotations

import re
import tomllib
from typing import TYPE_CHECKING

from compose._helpers import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


NATIVE = REPO_ROOT / 'engine'
DOCKERFILE = REPO_ROOT / 'docker' / 'frame-engine' / 'Dockerfile'
ENGINE_CRATE = 'frame_engine'
CONTRACT_FILE = re.compile(r'contracts/json/([A-Za-z0-9_.-]+\.json)')
COPIED = re.compile(r'^COPY --from=contracts_json (\S+) /repo/contracts/json/(\S+)\s*$', re.M)
BUILT_DEPENDENCY_TABLES = ('dependencies', 'build-dependencies')


def _path_dependencies(crate: Path) -> list[Path]:
    """The workspace crates ``crate`` links into a release build (dev-dependencies are not built)."""
    manifest = tomllib.loads((crate / 'Cargo.toml').read_text())
    tables = [manifest.get(name, {}) for name in BUILT_DEPENDENCY_TABLES]
    for target in manifest.get('target', {}).values():
        tables.extend(target.get(name, {}) for name in BUILT_DEPENDENCY_TABLES)
    return [
        (crate / spec['path']).resolve()
        for table in tables
        for spec in table.values()
        if isinstance(spec, dict) and 'path' in spec
    ]


def _engine_crates() -> set[Path]:
    seen: set[Path] = set()
    todo = [(NATIVE / 'crates' / ENGINE_CRATE).resolve()]
    while todo:
        crate = todo.pop()
        if crate not in seen:
            seen.add(crate)
            todo.extend(_path_dependencies(crate))
    return seen


def _built_sources(crate: Path) -> list[Path]:
    """The crate's code that ends up in the binary: ``src`` without test modules, and ``build.rs``."""
    sources = [crate / 'build.rs'] if (crate / 'build.rs').exists() else []
    sources += [
        path
        for path in (crate / 'src').rglob('*.rs')
        if path.name != 'tests.rs' and 'tests' not in path.relative_to(crate).parts
    ]
    return sources


def _embedded_contract_files() -> dict[str, Path]:
    """Each ``contracts/json`` file named by a line of code (not a comment) of the engine's crates."""
    found: dict[str, Path] = {}
    for crate in _engine_crates():
        for source in _built_sources(crate):
            for line in source.read_text().splitlines():
                if line.lstrip().startswith('//'):
                    continue
                for name in CONTRACT_FILE.findall(line):
                    found.setdefault(name, source)
    return found


def test_the_scan_finds_the_retired_variable_list_the_engine_embeds() -> None:
    assert 'retired_env.json' in _embedded_contract_files()


def test_the_engine_dockerfile_copies_every_contract_file_its_crates_embed() -> None:
    copied = {dest for _src, dest in COPIED.findall(DOCKERFILE.read_text())}
    missing = {
        name: str(source.relative_to(REPO_ROOT))
        for name, source in _embedded_contract_files().items()
        if name not in copied
    }
    assert not missing, f'docker/frame-engine/Dockerfile does not copy: {missing}'


def test_each_copy_keeps_the_file_name_the_crate_reads() -> None:
    for source, dest in COPIED.findall(DOCKERFILE.read_text()):
        assert source == dest
