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
   FastAPI or torch.
8. Nothing in ``src``, ``scripts``, ``docker`` or ``export`` imports ``frame_engine``: the engine is
   the Rust build in ``engine/crates/frame_engine/`` and the API reaches it over gRPC, through the shared
   wire modules ``src/domain/frame_engine_wire.py`` (the plan) and ``src/domain/frame_engine_outputs.py``
   (the answer's tensors). There is no exception.

9. ``--crates``: the Rust workspace ``engine/`` (read from ``cargo metadata --no-deps``) may only
   have the dependencies between its own crates that :data:`CRATE_DEPENDENCIES` lists (plan 18a
   section 2.2); a workspace crate without a row fails, so the slice that adds a crate adds its row.
   ``--crate-externals`` (v0.8.0 plan section 4.2, read from full ``cargo metadata``): only the
   CUDA crates name ``cudakit``, nobody names upstream ``cudarc``, the CUDA-free crates reach no
   ``tonic``/``axum``/``prost``/CUDA crate even transitively, the model-family crates hold no
   ``extern "C"`` and no ``libloading``, and among the ``gpu_*`` crates only those that open a
   library at run time (:data:`_LIBLOADING_CRATES`) name ``libloading``; no crate names
   ``tokio-postgres``, ``tokio-postgres-rustls`` or ``deadpool-postgres``.

10. ``src/services/sharing/`` must not import a graph repository (``src.db.repos.graph_*``, also as
   ``from src.db.repos import graph_x``): a share never reads the knowledge graph, whose relations name people
   (``knowledge_graph_plan.md`` section 11, rule 7).

There is no baseline: a violation fails. The one permanent exception is
:data:`PERMANENT_EXCEPTIONS`, with its reason; an exception whose import is gone
fails as stale.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan


REPO_ROOT = Path(__file__).resolve().parents[2]

# ``path -> module`` : reason. Keep this list to what cannot move.
PERMANENT_EXCEPTIONS: dict[str, str] = {}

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
    # knowledge_graph_plan.md section 11, rule 7: a share never reads the graph (its relations name people)
    (('src/services/sharing/',), ('src.db.repos.graph_*',), ()),
)

# Packages whose ``from <package> import <module>`` names a module a contract may forbid (``src.db.repos.graph_*``).
_SUBMODULE_PACKAGES = frozenset({'src.db.repos'})

# The only ``src`` packages ``src/tasks/runtime/`` may import.
_RUNTIME_MAY_IMPORT = ('src.db', 'src.config', 'src.domain', 'src.utils', 'src.tasks.runtime')


# Rust workspace crate -> the workspace crates it may depend on (any dependency kind). Plan 18a
# section 2.2, "May depend on"; the engine crates are plan 17's. A new crate adds its row here.
CRATE_DEPENDENCIES: dict[str, frozenset[str]] = {
    # `gpu_ctx_gate` keeps its whole-context synchronize (nvJPEG's free callbacks) out of a capture.
    'gpu_frame': frozenset({'gpu_ctx_gate'}),
    # `op_storage` for the store directory of the engine's reads (`local_store_dir`,
    # `original_path`, `prepare_landing`): a kept original is read in place under its key.
    # `op_config` for the environment snapshot the durable store is built from (`OP_STORAGE_URL`).
    # The v0.8.0 GPU crates are the engine's to use (plan section 4.2); the SAM 3 crates are not,
    # until phase 8.
    'frame_engine': frozenset(
        {
            'gpu_frame',
            # The generated cubins of the frame kernels (compiled offline, no dependencies).
            'frame_engine_cubins',
            'op_config',
            'op_local_file',
            'op_storage',
            # The contract of the shared service, and the rules of its door and adapter (plan 38).
            'op_vision_proto',
            'op_vision_server',
            # The segmenter's contract, not the segmenter (`op_segment`), and the mask writer of the stub.
            'op_segment_proto',
            'mask_outline',
            'gpu_parity',
            'gpu_sched',
            'gpu_kernels_ptx_sm75',
            'gpu_kernels_ptx_sm80',
            'gpu_kernels_ptx_sm120',
            'gpu_nn',
            'gpu_runtime',
            'yolors',
            'faces_rs',
            'vit_rs',
            'ppocr_rs',
            'gpu_trt',
            'gpu_video',
            'gpu_track',
            # LibRaw for camera RAW photos (`host/raw.rs`, plan 08 section 4.1).
            'libraw_sys',
        }
    ),
    'frame_engine_cubins': frozenset(),
    'frame_engine_loadgen': frozenset({'op_engine_client', 'op_local_file'}),
    'op_config': frozenset(),
    # The key rule, the canonical-prefix resolve and the content claim the server and the engine
    # share (plan 17 N2): no dependency on a server crate, so the engine can use it.
    'op_local_file': frozenset(),
    # `gpu_parity` (CUDA-free) is a dev-dependency of the crates whose tests read real inputs through
    # `gpu_parity::inputs` (a missing input fails the test): the S3 server of `op_storage`, the sample files of
    # `op_media` and `op_api`, the engine stack of `op_engine_client`.
    'op_storage': frozenset({'op_config', 'op_local_file', 'gpu_parity'}),
    'op_media': frozenset({'op_config', 'op_local_file', 'libraw_sys', 'gpu_parity'}),
    # LibRaw 0.22.3 built from its unmodified source and its bindings (plan 08 section 4.1): a
    # leaf, no workspace crate.
    'libraw_sys': frozenset(),
    # The shared engine service (plan 37): the contract is a leaf; the fake engine implements it; the
    # conformance kit speaks it, and tests itself against the fake (a dev-dependency).
    'op_vision_proto': frozenset(),
    # `mask_outline`, a leaf, so that the fake's masks are written by the one writer.
    'op_vision_fake': frozenset({'op_vision_proto', 'mask_outline'}),
    'op_vision_conformance': frozenset({'op_vision_proto', 'op_vision_fake'}),
    # The engine's side of the contract (plan 38); the engine alone uses it.
    'op_vision_server': frozenset({'op_vision_proto'}),
    # The print PDF writer reads a document and files it is given: no workspace crate.
    'op_print': frozenset(),
    'op_engine_client': frozenset({'op_config', 'frame_engine', 'op_local_file', 'gpu_parity'}),
    # The phone app's core (chapter 16): the content key through the one imohash port, no server crate.
    'op_phone_core': frozenset({'op_local_file'}),
    'op_phone_ffi': frozenset({'op_phone_core'}),
    # `op_config` for the settings (R1u reads its limits through `op_config::Env`); the load
    # generator's multipart writer builds the browser-shaped request bodies of R1u's tests.
    'op_ingest': frozenset(
        {
            'op_config',
            'op_storage',
            'op_media',
            'op_engine_client',
            'op_store',
            'op_upload_loadgen',
        }
    ),
    # `op_media` (ExifTool pool, hashes) and `op_local_file` (the key rule) serve the front's
    # internal photo-path calls (fingerprint, capture, keep) without a round trip to Python.
    'op_api': frozenset(
        {
            'op_config',
            'op_storage',
            'op_media',
            'op_local_file',
            'op_ingest',
            'op_store',
            'gpu_parity',
        }
    ),
    'op_server': frozenset(
        {
            'op_config',
            'op_storage',
            'op_media',
            'op_engine_client',
            'op_ingest',
            'op_api',
            'op_domain',
            'op_store',
        }
    ),
    'op_upload_loadgen': frozenset({'frame_engine_loadgen'}),
    'op_domain': frozenset(),
    'op_store': frozenset({'op_domain'}),
    # v0.8.0 plan section 4.2: the native GPU crates replacing the frame engine. Each lane that creates one
    # of them adds it to the workspace; until then the row is a planned one.
    'gpu_parity': frozenset(),
    'gpu_sched': frozenset(),
    'gpu_ctx_gate': frozenset(),
    'gpu_kernels_ptx_sm75': frozenset(),
    'gpu_kernels_ptx_sm80': frozenset(),
    'gpu_kernels_ptx_sm120': frozenset(),
    # `gpu_parity` is the dev-dependency of the kernel numerics tests (its README: a GPU test crate uses it).
    # `gpu_runtime` for the memory planner the program arenas are packed by (`net::session`).
    'gpu_nn': frozenset(
        {
            'gpu_kernels_ptx_sm75',
            'gpu_kernels_ptx_sm80',
            'gpu_kernels_ptx_sm120',
            'gpu_parity',
            'gpu_runtime',
        }
    ),
    # `gpu_ctx_gate`: the capture/synchronize gate every capture and runtime open goes through.
    'gpu_runtime': frozenset({'gpu_sched', 'gpu_ctx_gate'}),
    # The model families never name each other and never the driver.
    'yolors': frozenset({'gpu_runtime', 'gpu_nn', 'gpu_parity'}),
    'faces_rs': frozenset({'gpu_runtime', 'gpu_nn', 'gpu_parity'}),
    'vit_rs': frozenset({'gpu_runtime', 'gpu_nn', 'gpu_parity'}),
    'ppocr_rs': frozenset({'gpu_runtime', 'gpu_nn', 'gpu_parity'}),
    # `gpu_ctx_gate`: making or destroying a TensorRT object takes turns with a capture.
    'gpu_trt': frozenset({'gpu_runtime', 'gpu_ctx_gate'}),
    # `gpu_parity` is the dev-dependency every device test reads its inputs through (`gpu_parity::inputs`).
    'gpu_video': frozenset({'gpu_ctx_gate', 'gpu_parity'}),
    # The core (kalman, assoc, lifecycle, config, sort) names no workspace crate; the NvDCF-equivalent's
    # kernels (plan section 6.7, `dcf/`) are the reason for the row.
    'gpu_track': frozenset({'gpu_runtime', 'gpu_nn', 'gpu_parity'}),
    # A leaf: the outline and the run lengths of a mask.
    'mask_outline': frozenset(),
    # `gpu_parity` is the dev-dependency the device test reads its inputs through.
    'op_segment': frozenset({'mask_outline', 'gpu_parity'}),
    # A leaf: the internal contract between the engine and the segmenter.
    'op_segment_proto': frozenset(),
    'op_segmenter': frozenset({'op_segment', 'op_segment_proto', 'op_config'}),
    # The repository tool (`cargo xtask`): the kernel toolchain; no crate depends on it.
    'xtask': frozenset(),
}
# Crates the table already has a row for that a later slice creates (plan 18a section 2.2); a
# row for any other crate that is not in the workspace is stale.
PLANNED_CRATES = frozenset(
    {
        'op_domain',
        'op_store',
        'gpu_parity',
        'gpu_sched',
        'gpu_kernels_ptx_sm75',
        'gpu_kernels_ptx_sm80',
        'gpu_kernels_ptx_sm120',
        'gpu_nn',
        'gpu_runtime',
        'yolors',
        'faces_rs',
        'vit_rs',
        'ppocr_rs',
        'gpu_video',
        'gpu_track',
        'mask_outline',
        'op_segment',
        'op_segment_proto',
        'op_segmenter',
    }
)
NATIVE_MANIFEST = 'engine/Cargo.toml'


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
        # A path marks a workspace dependency; a registry crate of the same name is not one. A dev-dependency
        # on the crate itself is its `test-support` feature for its own integration tests, not a layer edge.
        used = {
            dep['name']
            for dep in package['dependencies']
            if dep.get('path')
            and dep['name'] in members
            and not (dep['name'] == name and dep.get('kind') == 'dev')
        }
        problems.extend(
            f'{name} -> {dep}: not an allowed dependency between workspace crates'
            for dep in sorted(used - CRATE_DEPENDENCIES[name])
        )
    return problems


def _cargo_metadata(repo_root: Path, *flags: str) -> dict[str, Any]:
    env = {
        **os.environ,
        'PATH': f'{Path.home() / ".cargo" / "bin"}{os.pathsep}{os.environ["PATH"]}',
    }
    argv = [
        'cargo',
        'metadata',
        *flags,
        '--format-version',
        '1',
        '--manifest-path',
        NATIVE_MANIFEST,
    ]
    done = subprocess.run(  # nosec B603  fixed argv, cargo from PATH
        argv, cwd=repo_root, capture_output=True, text=True, check=False, env=env
    )
    if done.returncode != 0:
        sys.exit(f'ERROR: {" ".join(argv)} exited {done.returncode}:\n{done.stderr.strip()}')
    metadata: dict[str, Any] = json.loads(done.stdout)
    return metadata


def cargo_metadata(repo_root: Path) -> dict[str, Any]:
    return _cargo_metadata(repo_root, '--no-deps')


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


# --- --crate-externals: the rules about registry crates (v0.8.0 plan section 4.2) ---------------

# Crates that may name ``cudakit`` (one CUDA copy per process, cudakit README). The xtask is the one
# tool that does: its offline NVRTC step (``cargo xtask kernels frame-cubins``) loads ``libnvrtc``
# through ``cudakit::cudarc`` in its own process, never a driver or a context, so it shares no process
# with the engine's CUDA copy.
_CUDAKIT_CRATES = frozenset(
    {'gpu_runtime', 'gpu_nn', 'gpu_frame', 'gpu_video', 'gpu_track', 'xtask'}
)
# ``cudakit-build`` is the offline kernel toolchain (hashes, manifests, ptxas calls): it loads no CUDA
# library, and only the xtask that runs it names it.
_KERNEL_TOOLCHAIN = 'cudakit-build'
_KERNEL_TOOLCHAIN_CRATES = frozenset({'xtask'})
# The only crate that may still name upstream ``cudarc``: sam3rs brings it until sam3rs moves to
# cudakit (one binary never links both).
_CUDARC_CRATES = frozenset({'op_segment'})
_CUDA_NAMES = ('cudakit', 'cudarc')
_SERVER_NAMES = ('tonic', 'axum', 'prost')
# CUDA-free crates: neither they nor anything they pull in names a server or CUDA crate.
_CUDA_FREE_CRATES = frozenset({'gpu_parity', 'gpu_sched', 'gpu_ctx_gate'})
# The product crates that serve or call over the wire; every other workspace crate that is a
# ``gpu_*`` crate, a family crate or ``op_segment`` stays free of tonic, axum and prost.
_SERVER_CRATES = frozenset({'frame_engine', 'op_segmenter'})
_FAMILY_CRATES = frozenset({'yolors', 'faces_rs', 'vit_rs', 'ppocr_rs'})
# The ``gpu_*`` crates that open a library at run time: nvJPEG (``gpu_frame``), NVDEC's libnvcuvid
# (``gpu_video``) and TensorRT's libnvinfer (``gpu_trt``, plan 09 section 3.6). No other ``gpu_*``
# crate names ``libloading``.
_LIBLOADING_CRATES = frozenset({'gpu_frame', 'gpu_video', 'gpu_trt'})
# No Rust crate names a PostgreSQL driver or its pool: the Python API owns every database connection
# (the Rust database client and job runner are parked on the branch ``parked/rust-jobs-db``).
_POSTGRES_CLIENT_DEPS = frozenset({'tokio-postgres', 'tokio-postgres-rustls', 'deadpool-postgres'})
_EXTERN_C = re.compile(r'\bextern\s+"C"')

# ``(crate, dependency)`` -> reason, for a dependency the plan removes in a named lane. An entry
# whose dependency is gone fails as stale, so the lane that removes it deletes the entry.
EXTERNAL_EXCEPTIONS: dict[tuple[str, str], str] = {}


def _named(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith((f'{p}-', f'{p}_')) for p in prefixes)


def _shipped_dependencies(package: dict[str, Any]) -> set[str]:
    """Normal and build dependencies: a dev-dependency does not reach a shipped binary."""
    return {dep['name'] for dep in package['dependencies'] if dep.get('kind') != 'dev'}


def _transitive_names(metadata: dict[str, Any], package_id: str) -> set[str]:
    """Package names reachable from ``package_id`` over normal and build edges of the resolve graph."""
    names = {p['id']: p['name'] for p in metadata['packages']}
    nodes = {n['id']: n for n in metadata['resolve']['nodes']}
    seen: set[str] = set()
    stack = [package_id]
    while stack:
        for dep in nodes[stack.pop()]['deps']:
            kinds = {k.get('kind') for k in dep['dep_kinds']}
            if kinds == {'dev'} or dep['pkg'] in seen:
                continue
            seen.add(dep['pkg'])
            stack.append(dep['pkg'])
    return {names[i] for i in seen}


def _banned_for(name: str, shipped: set[str]) -> list[str]:
    """The registry dependencies of workspace crate ``name`` that the section 4.2 rules forbid."""
    banned: set[str] = set()
    for dep in shipped:
        if dep == _KERNEL_TOOLCHAIN:
            if name not in _KERNEL_TOOLCHAIN_CRATES:
                banned.add(dep)
        elif _named(dep, ('cudakit',)) and name not in _CUDAKIT_CRATES:
            banned.add(dep)
        if _named(dep, ('cudarc',)) and name not in _CUDARC_CRATES:
            banned.add(dep)
        if (
            _named(dep, _SERVER_NAMES)
            and name not in _SERVER_CRATES
            and (name.startswith('gpu_') or name in _FAMILY_CRATES or name == 'op_segment')
        ):
            banned.add(dep)
        if dep in _POSTGRES_CLIENT_DEPS:
            banned.add(dep)
        if dep == 'libloading' and (
            name in _FAMILY_CRATES or (name.startswith('gpu_') and name not in _LIBLOADING_CRATES)
        ):
            banned.add(dep)
    return sorted(banned)


def external_violations(metadata: dict[str, Any]) -> list[str]:
    """Problems in full ``cargo metadata`` output against the registry-crate rules of plan section 4.2."""
    problems: list[str] = []
    used: set[tuple[str, str]] = set()
    for package in metadata['packages']:
        if package.get('source') is not None:
            continue
        name = package['name']
        shipped = _shipped_dependencies(package)
        for dep in _banned_for(name, shipped):
            if (name, dep) in EXTERNAL_EXCEPTIONS:
                used.add((name, dep))
            else:
                problems.append(f'{name} -> {dep}: not allowed for this crate (plan section 4.2)')
        if name in _CUDA_FREE_CRATES:
            problems.extend(
                f'{name} -> {dep}: a CUDA-free crate pulls in a server or CUDA crate'
                for dep in sorted(_transitive_names(metadata, package['id']))
                if _named(dep, (*_SERVER_NAMES, *_CUDA_NAMES)) and dep not in shipped
            )
        if name in _FAMILY_CRATES:
            src = Path(package['manifest_path']).parent
            problems.extend(
                f'{name}: {path.relative_to(src)} declares extern "C" (a model family never touches the driver)'
                for path in sorted(src.rglob('*.rs'))
                if _EXTERN_C.search(path.read_text(encoding='utf-8'))
            )
    problems.extend(
        f'{crate} -> {dep}: stale exception, the dependency is gone (delete it from EXTERNAL_EXCEPTIONS)'
        for crate, dep in sorted(set(EXTERNAL_EXCEPTIONS) - used)
    )
    return problems


def cargo_metadata_full(repo_root: Path) -> dict[str, Any]:
    """The resolved graph with every registry crate, read from the local registry alone: a host that has built nothing
    yet fetches it first (``cargo fetch --locked``, https://doc.rust-lang.org/cargo/commands/cargo-fetch.html)."""
    return _cargo_metadata(repo_root, '--locked', '--offline')


def run_externals_rule(repo_root: Path, metadata_file: Path | None) -> int:
    metadata = (
        json.loads(metadata_file.read_text(encoding='utf-8'))
        if metadata_file
        else cargo_metadata_full(repo_root)
    )
    problems = external_violations(metadata)
    if problems:
        sys.stderr.write('ERROR: crate externals failed (v0.8.0 plan section 4.2).\n')
        for problem in problems:
            sys.stderr.write(f'  {problem}\n')
        return 1
    return 0


def tracked_python(repo_root: Path) -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z', '*.py'], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.split('\0') if p.startswith(('src/', 'scripts/', 'docker/', 'export/'))]


def _matches(module: str, prefix: str) -> bool:
    """``module`` is ``prefix`` or inside it; a ``prefix`` ending in ``*`` is a name prefix (``pkg.graph_*``)."""
    if prefix.endswith('*'):
        return module.startswith(prefix[:-1])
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
                if node.module in _SUBMODULE_PACKAGES:
                    modules.extend(f'{node.module}.{alias.name}' for alias in node.names)
    return modules


def _breaks_task_layers(rel: str, module: str) -> bool:
    if rel.startswith('src/tasks/runtime/') and (module == 'src' or module.startswith('src.')):
        return not any(_matches(module, ok) for ok in _RUNTIME_MAY_IMPORT)
    if not rel.startswith('src/tasks/') and _matches(module, 'src.tasks'):
        return not _matches(module, 'src.tasks.runtime')
    return False


def _breaks_engine_boundary(module: str) -> bool:
    return _matches(module, 'frame_engine')


def violated(rel: str, module: str) -> bool:
    if _breaks_task_layers(rel, module) or _breaks_engine_boundary(module):
        return True
    for applies, forbidden, exempt in CONTRACTS:
        if rel.startswith(applies) and not rel.startswith(exempt):
            for f in forbidden:
                if _matches(module, f):
                    return True
    return False


def _violations_in(source: str, rel: str) -> list[str]:
    tree = ast.parse(source, filename=rel)
    return [module for module in imported_modules(rel, tree) if violated(rel, module)]


def scan(repo_root: Path, files: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Return ``({"path -> module": statements}, unparseable files)``."""
    found: dict[str, int] = {}
    broken: list[str] = []
    rels = files if files is not None else tracked_python(repo_root)
    for rel, modules in _ast_scan.scan_sources(repo_root, rels, _violations_in):
        if modules is None:
            broken.append(rel)
            continue
        for module in modules:
            key = f'{rel} -> {module}'
            found[key] = found.get(key, 0) + 1
    return found, broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument('--crates', action='store_true', help='check the Rust crate rule instead')
    parser.add_argument(
        '--crate-externals',
        action='store_true',
        help='check the Rust registry-crate rule (full cargo metadata) instead',
    )
    parser.add_argument(
        '--metadata', type=Path, help='cargo metadata JSON file (default: run cargo)'
    )
    args = parser.parse_args(argv)
    if args.crates:
        return run_crate_rule(args.root, args.metadata)
    if args.crate_externals:
        return run_externals_rule(args.root, args.metadata)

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
            'nothing imports the Python frame_engine package.\n'
        )
        for e in errors:
            sys.stderr.write(f'  {e}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
