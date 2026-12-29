#!/usr/bin/env python3
"""Which crates of the engine workspace does a change need proved? (plan 11 section 2.2)

The pre-commit hooks ``cargo-test``, ``cargo-clippy`` and ``cargo-doc`` used to take the whole
workspace on every commit that touched ``engine/``, a merge commit included. They now run on the
crates the commit changes plus every workspace crate that depends on them, so one crate's commit
does not pay for the rest. The full workspace run stays: once per wave on the merged tree, and in
CI (job ``native``).

Usage::

    scripts/codegen/cargo_affected.py [--format args|doctest-args|names|json] FILE...

FILE names are paths from the repository root, as pre-commit passes them (``pass_filenames: true``,
https://pre-commit.com/#hooks-pass_filenames). The result on stdout, by ``--format``:

- ``args`` (default): ``--workspace`` or ``-p a -p b ...``, ready for ``cargo test``; nothing at all
  when no file needs a Rust run (exit 0);
- ``doctest-args``: the same for ``cargo test --doc``, which refuses a selection without a library
  target: only the crates with one, and nothing when none of them has one;
- ``names``: ``WORKSPACE`` or one crate name per line;
- ``json``: ``{"scope": "workspace"|"packages"|"none", "packages": [...], "reason": "..."}``.

The reason always goes to stderr.

The rules:

1. Crate dependencies come from ``cargo metadata --format-version 1 --no-deps``
   (https://doc.rust-lang.org/cargo/commands/cargo-metadata.html): each package lists its
   ``dependencies`` by package ``name``, with ``kind`` null (normal), ``dev`` or ``build``. Reverse
   normal and build dependencies are followed transitively. A dev-dependency is not passed on to the
   crate's dependents
   (https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#development-dependencies),
   so a crate that dev-depends on a selected crate is selected and the walk stops there.
2. A file inside a crate directory selects that crate (the longest crate directory that holds it).
   A crate can also read another crate's files with no dependency edge between them; those reads are
   listed in ``BUILD_INPUTS`` and ``TEST_INPUTS`` and select the reader too
   (``tests/codegen/test_cargo_affected.py`` scans the sources and fails on an unlisted one).
3. The whole workspace is selected by: ``engine/Cargo.lock``, ``engine/Cargo.toml``, any
   ``rust-toolchain``/``rust-toolchain.toml``, anything under ``engine/.cargo/``,
   ``engine/clippy.toml``, and any other file under ``engine/`` that no crate owns (the kernel
   sources and manifests under ``engine/kernels/`` are such files).
4. No effect on a Rust run: ``engine/deny.toml``, ``engine/rustfmt.toml`` (their own hooks run), a
   ``.md`` file outside a crate, and ``engine/video_engine/`` (not a Cargo member). Files outside
   ``engine/`` are ignored, except the inputs a crate's tests read (``REPO_INPUTS``).
5. A merge in progress (``MERGE_HEAD`` exists): pre-commit hands the hooks the files that differ from
   either parent (``get_conflicted_files`` in pre-commit's ``git.py``, ``git diff -m <tree> HEAD
   MERGE_HEAD``). The diff against the second parent is the mainline's own earlier work (already
   proved when it was committed) and made every merge a whole-workspace run. The passed files are
   therefore replaced by what the merge brings in: the staged tree against the first parent
   (``git diff --cached --name-only HEAD``), under the same rules as any commit. If that diff cannot
   be read, or ``cargo metadata`` fails, the whole workspace is selected: when the scope is unknown,
   it is everything.
6. ``OP_CARGO_SCOPE=workspace`` forces the whole workspace (the wave runner sets it).

Only the standard library is used, so the hook runs without the project venv.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE = 'engine'
NATIVE_CARGO = 'scripts/dev/native_cargo.sh'
METADATA_TIMEOUT_S = 120
GIT_TIMEOUT_S = 60

WHOLE_WORKSPACE_FILES = frozenset(
    {
        f'{ENGINE}/Cargo.lock',
        f'{ENGINE}/Cargo.toml',
        f'{ENGINE}/clippy.toml',
    }
)
LIBRARY_KINDS = frozenset({'lib', 'rlib', 'dylib', 'cdylib', 'staticlib', 'proc-macro'})
TOOLCHAIN_NAMES = frozenset({'rust-toolchain', 'rust-toolchain.toml'})
NO_RUST_EFFECT_FILES = frozenset({f'{ENGINE}/deny.toml', f'{ENGINE}/rustfmt.toml'})
NO_RUST_EFFECT_DIRS = (f'{ENGINE}/video_engine/',)

# Files a crate reads from another crate that it has no dependency edge to (fnmatch patterns, ``*``
# crosses ``/``). A build input is compiled into the reader, so the reader counts as changed and its
# dependents run too; a test input is read by the reader's tests or benches, so the reader alone runs.
BUILD_INPUTS: dict[str, tuple[str, ...]] = {
    f'{ENGINE}/crates/gpu_frame/proto/*': (
        'frame_engine_loadgen',
        'op_engine_client',
        'op_vision_conformance',
    ),
}
TEST_INPUTS: dict[str, tuple[str, ...]] = {
    # gpu_ctx_gate/tests/call_sites.rs walks every crate's sources for raw driver calls
    f'{ENGINE}/crates/*/src/*': ('gpu_ctx_gate',),
    f'{ENGINE}/crates/frame_engine/configs/tracker/*': ('gpu_track',),
    # yolors/tests/hidden_width.rs reads the shipped pose model's manifest
    f'{ENGINE}/crates/frame_engine/tests/fixtures/yolo*_small_pose/*': ('yolors',),
    f'{ENGINE}/crates/frame_engine/tests/golden/*': ('op_api', 'op_media'),
    f'{ENGINE}/crates/op_media/tests/goldens/*': ('op_phone_core',),
    f'{ENGINE}/crates/ppocr_rs/benches/support/*': ('vit_rs',),
    # gpu_nn/tests/mask_grid.rs holds the host mask grid to the tiny segmentation models' mask_grid.bin
    f'{ENGINE}/crates/yolors/tests/fixtures/*': ('gpu_nn',),
}
# Files outside ``engine/`` that a crate's tests read.
REPO_INPUTS: dict[str, tuple[str, ...]] = {
    # frame_engine/tests/repository_configs.rs parses every tracked model config against its golden table
    'models/*/config.pbtxt': ('frame_engine',),
}


@dataclass(frozen=True)
class Package:
    """A workspace member: its directory relative to the repository root and what it depends on.

    ``dependencies`` holds the normal and build dependencies, ``dev_dependencies`` the rest.
    ``has_library`` says whether it has a target ``cargo test --doc`` takes.
    """

    name: str
    directory: str
    dependencies: frozenset[str]
    dev_dependencies: frozenset[str]
    has_library: bool


@dataclass
class Scope:
    """What to run: the whole workspace, or the named crates, or nothing."""

    workspace: bool = False
    packages: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)
    reason: str = ''

    @property
    def kind(self) -> str:
        if self.workspace:
            return 'workspace'
        return 'packages' if self.packages else 'none'


def parse_metadata(metadata: dict, repo_root: Path) -> list[Package]:
    """The workspace members of a ``cargo metadata --no-deps`` document, with member-to-member edges."""
    root = repo_root.resolve()
    members = {p['name'] for p in metadata['packages']}
    packages = []
    for pkg in metadata['packages']:
        manifest_dir = Path(pkg['manifest_path']).resolve().parent
        edges = [
            (d['name'], d.get('kind'))
            for d in pkg['dependencies']
            if d['name'] in members and d['name'] != pkg['name']
        ]
        passed_on = frozenset(name for name, kind in edges if kind != 'dev')
        packages.append(
            Package(
                name=pkg['name'],
                directory=manifest_dir.relative_to(root).as_posix(),
                dependencies=passed_on,
                dev_dependencies=frozenset(name for name, _ in edges) - passed_on,
                has_library=any(
                    LIBRARY_KINDS.intersection(t['kind']) for t in pkg.get('targets', ())
                ),
            )
        )
    return packages


def dependents_closure(selected: set[str], packages: list[Package]) -> set[str]:
    """Every package whose build holds one of ``selected``.

    ``selected``, the packages that depend on one of them (normal or build, transitively), and then
    the packages that dev-depend on a crate of that result, without walking further.
    """
    reverse: dict[str, set[str]] = {}
    for pkg in packages:
        for dep in pkg.dependencies:
            reverse.setdefault(dep, set()).add(pkg.name)
    result = set(selected)
    queue = list(selected)
    while queue:
        for dependent in reverse.get(queue.pop(), ()):
            if dependent not in result:
                result.add(dependent)
                queue.append(dependent)
    return result | {pkg.name for pkg in packages if pkg.dev_dependencies & result}


def _normal(path: str) -> str:
    return PurePosixPath(os.path.normpath(path)).as_posix()


def _whole_workspace_reason(path: str) -> str | None:
    if path in WHOLE_WORKSPACE_FILES:
        return f'{path} changed'
    if PurePosixPath(path).name in TOOLCHAIN_NAMES:
        return f'toolchain file {path} changed'
    if path.startswith(f'{ENGINE}/.cargo/'):
        return f'cargo config {path} changed'
    return None


def _owner(path: str, packages: list[Package]) -> Package | None:
    best: Package | None = None
    for pkg in packages:
        if path.startswith(pkg.directory + '/') and (
            best is None or len(pkg.directory) > len(best.directory)
        ):
            best = pkg
    return best


def _readers(path: str, inputs: dict[str, tuple[str, ...]]) -> set[str]:
    return {
        reader
        for pattern, names in inputs.items()
        if fnmatch.fnmatchcase(path, pattern)
        for reader in names
    }


def scope_of(files: list[str], packages: list[Package]) -> Scope:
    """The scope of a change set; see the module docstring for the rules."""
    members = {pkg.name for pkg in packages}
    changed: set[str] = set()
    readers: set[str] = set()
    for raw in files:
        path = _normal(raw)
        readers |= _readers(path, REPO_INPUTS) & members
        if not path.startswith(f'{ENGINE}/') or path in NO_RUST_EFFECT_FILES:
            continue
        if path.startswith(NO_RUST_EFFECT_DIRS):
            continue
        reason = _whole_workspace_reason(path)
        if reason:
            return Scope(workspace=True, reason=reason)
        owner = _owner(path, packages)
        if owner:
            changed.add(owner.name)
            changed |= _readers(path, BUILD_INPUTS) & members
            readers |= _readers(path, TEST_INPUTS) & members
        elif not path.endswith('.md'):
            return Scope(workspace=True, reason=f'{path} belongs to no crate')
    if not changed and not readers:
        return Scope(reason='no file needs a Rust run')
    closure = sorted(dependents_closure(changed, packages) | readers)
    libraries = {pkg.name for pkg in packages if pkg.has_library}
    return Scope(
        packages=closure,
        libraries=[name for name in closure if name in libraries],
        reason=f'{len(changed)} changed crate(s), {len(closure) - len(changed)} dependent(s) and reader(s): {" ".join(closure)}',
    )


def merge_in_progress(repo_root: Path) -> bool:
    result = subprocess.run(  # nosec B603 B607  fixed argv, no shell; git from PATH
        ['git', 'rev-parse', '-q', '--verify', 'MERGE_HEAD'],
        cwd=repo_root,
        capture_output=True,
        check=False,
        timeout=GIT_TIMEOUT_S,
    )
    return result.returncode == 0


def merge_diff_files(repo_root: Path) -> list[str] | None:
    """The staged tree against the first parent, or None when git cannot say."""
    try:
        result = subprocess.run(  # nosec B603 B607  fixed argv, no shell; git from PATH
            ['git', 'diff', '--cached', '--name-only', '--no-ext-diff', '-z', 'HEAD', '--'],
            cwd=repo_root,
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    return [p for p in result.stdout.decode('utf-8', 'surrogateescape').split('\0') if p]


def read_metadata(repo_root: Path) -> dict | None:
    """``cargo metadata --no-deps`` through the toolchain wrapper; None when it fails."""
    cmd = [
        str(repo_root / NATIVE_CARGO), 'cargo', 'metadata',
        '--format-version', '1', '--no-deps', '--locked', '--offline',
    ]  # fmt: skip
    try:
        result = subprocess.run(  # nosec B603  fixed argv, no shell; the wrapper is this repository's
            cmd, capture_output=True, check=False, timeout=METADATA_TIMEOUT_S
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        loaded: dict = json.loads(result.stdout)
        return loaded
    except json.JSONDecodeError:
        return None


def decide(
    files: list[str],
    repo_root: Path,
    metadata: dict | None,
    *,
    forced_workspace: bool = False,
    merge_files: list[str] | bool | None = False,
) -> Scope:
    """The scope for ``files``. ``merge_files``: False, no merge; a list, the merge diff (it replaces ``files``); None, unreadable."""
    if forced_workspace:
        return Scope(workspace=True, reason='OP_CARGO_SCOPE=workspace')
    all_files = list(files)
    if merge_files is None:
        return Scope(
            workspace=True, reason='a merge is in progress and its diff cannot be determined'
        )
    if isinstance(merge_files, list):
        all_files = merge_files
    if metadata is None:
        return Scope(workspace=True, reason='cargo metadata failed, so the crate graph is unknown')
    return scope_of(all_files, parse_metadata(metadata, repo_root))


def render(scope: Scope, fmt: str) -> str:
    if fmt == 'json':
        return json.dumps({'scope': scope.kind, 'packages': scope.packages, 'reason': scope.reason})
    if fmt == 'names':
        return 'WORKSPACE' if scope.workspace else '\n'.join(scope.packages)
    if scope.workspace:
        return '--workspace'
    names = scope.libraries if fmt == 'doctest-args' else scope.packages
    return ' '.join(f'-p {name}' for name in names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Print the engine crates a change set needs cargo to prove: the changed crates plus their '
        'reverse dependencies, or the whole workspace (plan 11 section 2.2). Rules are in the module docstring.',
    )
    parser.add_argument(
        'files',
        nargs='*',
        help='changed paths from the repository root (as pre-commit passes them)',
    )
    parser.add_argument(
        '--format', choices=('args', 'doctest-args', 'names', 'json'), default='args'
    )
    parser.add_argument(
        '--repo-root', type=Path, default=REPO_ROOT, help='repository root (default: this checkout)'
    )
    parser.add_argument(
        '--metadata', type=Path, help='read this cargo metadata JSON instead of running cargo'
    )
    parser.add_argument(
        '--no-merge-check', action='store_true', help='do not look for a merge in progress'
    )
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root
    forced = os.environ.get('OP_CARGO_SCOPE') == 'workspace'
    merge_files: list[str] | bool | None = False
    if not args.no_merge_check and not forced and merge_in_progress(repo_root):
        merge_files = merge_diff_files(repo_root)
    if forced:
        metadata = None
    elif args.metadata:
        metadata = json.loads(args.metadata.read_text(encoding='utf-8'))
    else:
        metadata = read_metadata(repo_root)
    scope = decide(
        args.files, repo_root, metadata, forced_workspace=forced, merge_files=merge_files
    )
    print(f'cargo_affected: {scope.kind}: {scope.reason}', file=sys.stderr)
    out = render(scope, args.format)
    if out:
        print(out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
