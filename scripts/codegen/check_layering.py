#!/usr/bin/env python3
"""Pre-commit guard: import direction between the layers of ``src/`` and ``scripts/``.

Every ``import`` and ``from ... import`` is checked, at module level and inside
functions (``PLC0415`` is ignored for lazy imports, and the cycles hide in
function bodies). Contracts:

1. ``src/{services,clients,core,config,domain,utils,schemas}`` and ``scripts/`` (except
   ``scripts/codegen/``) must not import ``src.routers``.
2. ``src/clients`` must not import ``src.services``.
3. ``src/{services,clients,config,domain,utils,schemas}`` must not import ``fastapi`` or
   ``starlette`` (HTTP stays in the routers).
4. ``src/{config,domain,utils,schemas}`` must not import ``src.services`` or ``src.clients``.
5. ``src/db`` must not import ``src.services``, ``src.clients``, ``src.routers``, ``fastapi`` or
   ``starlette``; ``src/{config,domain,utils,schemas}`` must not import ``src.db``; and
   ``src/routers`` must not import ``src.db.repos`` (handlers go through services).
6. ``src/tasks`` must not import ``src.routers``, ``fastapi`` or ``starlette``.
7. ``src.tasks.runtime`` is a leaf layer. Anything outside ``src/tasks/`` (services, scripts,
   the trainer, export, the bake-off) may import it and no other task module, and
   ``src/tasks/runtime/`` itself imports only ``src.db``, ``src.config``, ``src.domain``,
   ``src.utils`` and itself, so the trainer, export and evaluator images can carry it without
   FastAPI, OpenSearch or torch.
8. ``frame_engine/`` (its own image) imports from ``src`` only ``src.domain`` and ``src.utils``,
   the two packages its image carries; nothing in ``src``, ``scripts``, ``docker`` or ``export``
   imports ``frame_engine`` (the API reaches it over gRPC, through the shared wire module
   ``src/domain/frame_engine_wire.py``); the exceptions are the live harness's engine
   stand-in (:data:`_ENGINE_STAND_INS`), which runs the engine's own gRPC front, and the
   generator of the native engine's goldens, which runs the Python functions it ports.

9. ``--crates``: the Rust workspace ``native/`` (read from ``cargo metadata --no-deps``) may only
   have the dependencies between its own crates that :data:`CRATE_DEPENDENCIES` lists (plan 18a
   section 2.2); a workspace crate without a row fails, so the slice that adds a crate adds its row.

There is no baseline: a violation fails. The one permanent exception is
:data:`PERMANENT_EXCEPTIONS`, with its reason; an exception whose import is gone
fails as stale.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]

# ``path -> module`` : reason. Keep this list to what cannot move.
PERMANENT_EXCEPTIONS: dict[str, str] = {
    'src/clients/opensearch/client.py -> src.services.projects.guard': (
        'the guarded OpenSearch client factory wraps every client in project isolation at '
        'construction'
    ),
    'src/clients/opensearch/client.py -> src.services.projects.registry': (
        'the guarded OpenSearch client factory wraps every client in project isolation at '
        'construction'
    ),
}

# (applies to a source path prefix, forbidden module prefixes)
_NO_ROUTERS = ('src.routers',)
_NO_HTTP = ('fastapi', 'starlette')
_SRC_LAYERS_NO_ROUTERS = (
    'src/services/',
    'src/clients/',
    'src/core/',
    'src/config/',
    'src/domain/',
    'src/utils/',
    'src/schemas/',
)
CONTRACTS: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    ((*_SRC_LAYERS_NO_ROUTERS, 'scripts/'), _NO_ROUTERS, ('scripts/codegen/',)),
    (('src/clients/',), ('src.services',), ()),
    (
        (
            'src/services/',
            'src/clients/',
            'src/config/',
            'src/domain/',
            'src/utils/',
            'src/schemas/',
        ),
        _NO_HTTP,
        (),
    ),
    (
        ('src/config/', 'src/domain/', 'src/utils/', 'src/schemas/'),
        ('src.services', 'src.clients'),
        (),
    ),
    (('src/db/',), ('src.services', 'src.clients', 'src.routers', *_NO_HTTP), ()),
    (('src/config/', 'src/domain/', 'src/utils/', 'src/schemas/'), ('src.db',), ()),
    (('src/routers/',), ('src.db.repos',), ()),
    (('src/tasks/',), ('src.routers', *_NO_HTTP), ()),
)

# The only ``src`` packages ``src/tasks/runtime/`` may import.
_RUNTIME_MAY_IMPORT = ('src.db', 'src.config', 'src.domain', 'src.utils', 'src.tasks.runtime')
# The only ``src`` packages ``frame_engine/`` may import (what its image copies).
_ENGINE_MAY_IMPORT = ('src.domain', 'src.utils')
# The files outside ``frame_engine/`` that import it. The live harness's engine stand-in runs the
# engine's own gRPC front, so the wire handling it answers with is the engine's, not a copy that
# drifts. The goldens generator runs the Python geometry and routing functions the native engine
# ports, so the goldens are what they answer; the host corpus generator records what the Python
# engine answers for each corpus file; the answer goldens run the Python front's own response
# builder to give the Rust client the bytes the Python engine sends; the parity goldens run its
# settings reader and read its metrics registry; all go with the Python engine
# (plan 17 N3). All are development fixtures, never part of the API.
_ENGINE_STAND_INS = (
    'docker/test/fake_frame_engine.py',
    'scripts/codegen/frame_engine_answer_goldens.py',
    'scripts/codegen/frame_engine_goldens.py',
    'scripts/codegen/frame_engine_face_goldens.py',
    'scripts/codegen/frame_engine_host_corpus.py',
    'scripts/codegen/frame_engine_text_goldens.py',
    'scripts/codegen/frame_engine_parity_goldens.py',
)


# Rust workspace crate -> the workspace crates it may depend on (any dependency kind). Plan 18a
# section 2.2, "May depend on"; the engine crates are plan 17's. A new crate adds its row here.
CRATE_DEPENDENCIES: dict[str, frozenset[str]] = {
    'gpu_frame': frozenset(),
    'frame_engine': frozenset({'gpu_frame', 'op_local_file'}),
    'frame_engine_loadgen': frozenset({'gpu_frame', 'op_engine_client', 'op_local_file'}),
    'op_config': frozenset(),
    # The key rule, the canonical-prefix resolve and the content claim the server and the engine
    # share (plan 17 N2): no dependency on a server crate, so the engine can use it.
    'op_local_file': frozenset(),
    'op_storage': frozenset({'op_config', 'op_local_file'}),
    'op_media': frozenset({'op_config', 'op_local_file'}),
    'op_engine_client': frozenset({'op_config', 'frame_engine', 'op_local_file'}),
    'op_db': frozenset({'op_config'}),
    'op_jobs': frozenset({'op_db', 'op_config'}),
    # `op_config` for the settings (R1u reads its limits through `op_config::Env`); the load
    # generator's multipart writer builds the browser-shaped request bodies of R1u's tests.
    'op_ingest': frozenset(
        {
            'op_config',
            'op_storage',
            'op_media',
            'op_engine_client',
            'op_jobs',
            'op_store',
            'op_upload_loadgen',
        }
    ),
    # `op_media` (ExifTool pool, hashes) and `op_local_file` (the key rule) serve the front's
    # internal photo-path calls (fingerprint, capture, keep) without a round trip to Python.
    'op_api': frozenset(
        {
            'op_config',
            'op_db',
            'op_storage',
            'op_media',
            'op_local_file',
            'op_ingest',
            'op_jobs',
            'op_store',
        }
    ),
    'op_server': frozenset(
        {
            'op_config',
            'op_storage',
            'op_media',
            'op_engine_client',
            'op_db',
            'op_jobs',
            'op_ingest',
            'op_api',
            'op_domain',
            'op_store',
        }
    ),
    'op_upload_loadgen': frozenset({'frame_engine_loadgen'}),
    'op_domain': frozenset(),
    'op_store': frozenset({'op_db', 'op_domain'}),
}
# Crates the table already has a row for that a later slice creates (plan 18a section 2.2); a
# row for any other crate that is not in the workspace is stale.
PLANNED_CRATES = frozenset({'op_domain', 'op_store'})
NATIVE_MANIFEST = 'native/Cargo.toml'


def crate_violations(metadata: dict[str, Any]) -> list[str]:
    """Problems in ``cargo metadata --no-deps`` output against :data:`CRATE_DEPENDENCIES`."""
    members = {package['name'] for package in metadata['packages']}
    known = members | PLANNED_CRATES
    problems: list[str] = []
    for name, allowed in CRATE_DEPENDENCIES.items():
        if name not in known:
            problems.append(
                f'{name}: a row in CRATE_DEPENDENCIES for a crate that is not in the workspace'
            )
        problems.extend(
            f'{name} -> {dep}: a crate in the allowed set that is not in the workspace'
            for dep in sorted(allowed - known)
        )
    for package in metadata['packages']:
        name = package['name']
        if name not in CRATE_DEPENDENCIES:
            problems.append(f'{name}: a workspace crate with no row in CRATE_DEPENDENCIES')
            continue
        # A path marks a workspace dependency; a registry crate of the same name is not one.
        used = {
            dep['name']
            for dep in package['dependencies']
            if dep.get('path') and dep['name'] in members
        }
        problems.extend(
            f'{name} -> {dep}: not an allowed dependency between workspace crates'
            for dep in sorted(used - CRATE_DEPENDENCIES[name])
        )
    return problems


def cargo_metadata(repo_root: Path) -> dict[str, Any]:
    env = {
        **os.environ,
        'PATH': f'{Path.home() / ".cargo" / "bin"}{os.pathsep}{os.environ["PATH"]}',
    }
    out = subprocess.run(  # nosec B603 B607  fixed argv, cargo from PATH
        [
            'cargo',
            'metadata',
            '--no-deps',
            '--format-version',
            '1',
            '--manifest-path',
            NATIVE_MANIFEST,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    metadata: dict[str, Any] = json.loads(out)
    return metadata


def run_crate_rule(repo_root: Path, metadata_file: Path | None) -> int:
    metadata = (
        json.loads(metadata_file.read_text(encoding='utf-8'))
        if metadata_file
        else cargo_metadata(repo_root)
    )
    problems = crate_violations(metadata)
    if problems:
        sys.stderr.write(
            'ERROR: crate layering failed (plan 18a section 2.2; edit CRATE_DEPENDENCIES only '
            'for a crate the plan lists).\n'
        )
        for problem in problems:
            sys.stderr.write(f'  {problem}\n')
        return 1
    return 0


def tracked_python(repo_root: Path) -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z', '*.py'], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    return [
        p
        for p in out.split('\0')
        if p.startswith(('src/', 'scripts/', 'docker/', 'export/', 'frame_engine/'))
    ]


def _matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + '.')


def imported_modules(rel: str, tree: ast.AST) -> list[str]:
    """Absolute module name of every import statement in ``tree`` (one entry per statement)."""
    package = rel.removesuffix('.py').split('/')[:-1]
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                modules.append('.'.join([*base, *([node.module] if node.module else [])]))
            elif node.module:
                modules.append(node.module)
    return modules


def _breaks_task_layers(rel: str, module: str) -> bool:
    if rel.startswith('src/tasks/runtime/') and (module == 'src' or module.startswith('src.')):
        return not any(_matches(module, ok) for ok in _RUNTIME_MAY_IMPORT)
    if not rel.startswith('src/tasks/') and _matches(module, 'src.tasks'):
        return not _matches(module, 'src.tasks.runtime')
    return False


def _breaks_engine_boundary(rel: str, module: str) -> bool:
    if rel.startswith('frame_engine/'):
        return _matches(module, 'src') and not any(
            _matches(module, ok) for ok in _ENGINE_MAY_IMPORT
        )
    return rel not in _ENGINE_STAND_INS and _matches(module, 'frame_engine')


def violated(rel: str, module: str) -> bool:
    if _breaks_task_layers(rel, module) or _breaks_engine_boundary(rel, module):
        return True
    for applies, forbidden, exempt in CONTRACTS:
        if rel.startswith(applies) and not rel.startswith(exempt):
            for f in forbidden:
                if _matches(module, f):
                    return True
    return False


def scan(repo_root: Path, files: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Return ``({"path -> module": statements}, unparseable files)``."""
    found: dict[str, int] = {}
    broken: list[str] = []
    for rel in files if files is not None else tracked_python(repo_root):
        try:
            tree = ast.parse((repo_root / rel).read_text(encoding='utf-8'), filename=rel)
        except (SyntaxError, UnicodeDecodeError, OSError):
            broken.append(rel)
            continue
        for module in imported_modules(rel, tree):
            if violated(rel, module):
                key = f'{rel} -> {module}'
                found[key] = found.get(key, 0) + 1
    return found, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument('--crates', action='store_true', help='check the Rust crate rule instead')
    parser.add_argument(
        '--metadata', type=Path, help='cargo metadata JSON file (default: run cargo)'
    )
    args = parser.parse_args(argv)
    if args.crates:
        return run_crate_rule(args.root, args.metadata)

    found, broken = scan(args.root)
    errors = [f'{rel}: cannot be parsed, so its imports are unchecked' for rel in broken]
    errors += [
        f'{key}: {count} import(s) cross a layer'
        for key, count in found.items()
        if key not in PERMANENT_EXCEPTIONS
    ]
    errors += [
        f'{key}: stale exception, the import is gone (delete it from PERMANENT_EXCEPTIONS)'
        for key in PERMANENT_EXCEPTIONS
        if key not in found
    ]
    if errors:
        sys.stderr.write(
            'ERROR: layering contract failed. Routers may import services and clients; '
            'services and clients never import routers; clients never import services; '
            'only routers import fastapi; src/db imports no service, client or router; '
            'src/tasks/runtime is a leaf that only db, config, domain and utils may feed; '
            'frame_engine imports only src.domain and src.utils, and nothing imports it.\n'
        )
        for e in errors:
            sys.stderr.write(f'  {e}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
