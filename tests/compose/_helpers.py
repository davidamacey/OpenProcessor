"""Shared loaders for the compose contract tests."""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml
from yaml import CSafeLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / 'docker-compose.yml'
# The tracked overlays live here; only the base file stays at the root (docs/design/v080_rust/26_code_and_layout_audit.md, 3.1).
OVERLAY_DIR = REPO_ROOT / 'deploy' / 'compose'
# Written next to .env by the installer or by a person, never tracked (scripts/lib/source_roots.sh).
_ROOT_OWNED = {'docker-compose.source-roots.yml', 'docker-compose.local.yml'}


def catalog_rows() -> dict[str, dict[str, Any]]:
    """The env catalog (``src/config/env_catalog.toml``) by variable name: what documents a setting."""
    text = (REPO_ROOT / 'src' / 'config' / 'env_catalog.toml').read_text(encoding='utf-8')
    return {row['name']: row for row in tomllib.loads(text)['setting']}


def overlay(name: str) -> Path:
    """The tracked overlay ``docker-compose.<name>.yml`` (``name`` without the prefix and suffix)."""
    return OVERLAY_DIR / f'docker-compose.{name}.yml'


def compose_files(root: Path = REPO_ROOT) -> list[Path]:
    """The base file, then every tracked overlay: the list a guard walks so none is left out."""
    return [
        root / 'docker-compose.yml',
        *sorted((root / 'deploy' / 'compose').glob('docker-compose.*.yml')),
    ]


def stray_root_overlays(root: Path = REPO_ROOT) -> list[Path]:
    """Compose files at ``root`` other than the base file: a tracked overlay belongs in deploy/compose/."""
    return sorted(p for p in root.glob('docker-compose.*.yml') if p.name not in _ROOT_OWNED)


class ComposeLoader(CSafeLoader):
    """Reads Compose's merge tags (`!reset`, `!override`) as the plain value they wrap.

    The C loader (libyaml, which the PyYAML wheels ship; PyYAML docs, "LibYAML bindings") reads the same
    documents as the pure-Python ``SafeLoader`` many times faster, and dozens of scans parse the compose
    files while pytest collects.

    Docs: https://docs.docker.com/reference/compose-file/merge/#reset-value and
    #replace-value. The tags only steer how Compose merges files; a static check of one file
    reads the value itself.
    """


def _construct_wrapped(loader: yaml.SafeLoader, _suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    assert isinstance(node, yaml.ScalarNode)
    return loader.construct_scalar(node)


ComposeLoader.add_multi_constructor('!', _construct_wrapped)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        return yaml.load(fh, Loader=ComposeLoader)


def _load_compose() -> dict[str, Any]:
    return _load_yaml(COMPOSE_PATH)


def _services() -> dict[str, dict[str, Any]]:
    return _load_compose()['services']


def default_model_preload() -> list[str]:
    """The models docker-compose.yml's frame engine loads at start when ``OP_MODEL_PRELOAD`` is
    unset: the default of the ``${OP_MODEL_PRELOAD:-...}`` entry of its ``OP_FRAME_ENGINE_PRELOAD``."""
    entries = [str(e) for e in _services()['frame-engine']['environment']]
    (entry,) = [e for e in entries if e.startswith('OP_FRAME_ENGINE_PRELOAD=')]
    found = re.fullmatch(r'OP_FRAME_ENGINE_PRELOAD=\$\{OP_MODEL_PRELOAD:-([^}]*)\}', entry)
    assert found, entry
    return found.group(1).split(',')


def render(
    env: dict[str, str], *files: str, profiles: tuple[str, ...] | None = None
) -> dict[str, Any]:
    """The services ``docker compose config`` prints for ``files``. ``profiles`` None enables every
    profile; a tuple enables exactly those (empty: only the services with no profile)."""
    args = ['docker', 'compose', '-p', 'op-6b-check']
    for profile in ('*',) if profiles is None else profiles:
        args += ['--profile', profile]
    for name in files or ('docker-compose.yml',):
        args += ['-f', str(REPO_ROOT / name)]
    done = subprocess.run(
        [*args, 'config', '--format', 'json'],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': '/tmp', **env},
        cwd=REPO_ROOT,
    )
    return json.loads(done.stdout)['services']
