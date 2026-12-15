"""Installed directories built once per run and copied into each test that starts from one.

One run of ``setup-openprocessor.sh`` under the shims takes 10 to 14 s (about 4,000 processes), and
a test that only needs "an install exists" used to pay it again. A snapshot is the finished state of
one build recipe (``BUILDS``): the install, the shim's state, its log and the home folder, taken
once per run behind a file lock (pytest-xdist docs, "Making session-scoped fixtures execute only
once"; the pattern ``fake_release`` in ``conftest.py`` already uses) and copied into the test's own
``Shimmed``.

The install names the directory it was made in (``state.json``, ``install.log``, the shim logs). A
snapshot stores that root as a token, so no file of it names a directory that no longer exists, and
the copy writes the test's own root in its place. Times, the seconds a step took, random secrets and
``mktemp`` names differ between two fresh installs by nature; ``test_installer_snapshots.py`` states
exactly which, and proves the rest equal.

A test converts only when its first acts are the recipe's build with nothing before them. Tests whose
subject is the first install itself (its output, exit code, modes, log, dry run, a failed or
interrupted first install) keep running the installer.
"""

from __future__ import annotations

import fcntl
import shutil
from collections.abc import Callable
from pathlib import Path

from _setup_dry_run_helpers import configure
from installer_harness import Shimmed, add_release, install


NEXT = 'v9.9.10'
LATER = 'v9.9.11'

ROOT_TOKEN = b'@OP_SNAPSHOT_ROOT@'
RESOLVED_TOKEN = b'@OP_SNAPSHOT_ROOT_RESOLVED@'
# What a build leaves in the test's root, besides `bin/` (the shims, which `Shimmed` makes itself).
PARTS = ('inst', 'state', 'home', 'rel')
LOG = 'shim.log'

Restore = Callable[[str, Shimmed], Path]
Build = Callable[[Shimmed], None]
BUILDS: dict[str, Build] = {}


def _recipe(key: str) -> Callable[[Build], Build]:
    def register(build: Build) -> Build:
        BUILDS[key] = build
        return build

    return register


def _ok(result) -> None:
    assert result.returncode == 0, (result.stderr + result.stdout)[-3000:]


@_recipe('installed')
def _installed(shimmed: Shimmed) -> None:
    """The default install of ``test_lifecycle.py``: core tier, started and healthy."""
    _ok(install(shimmed))


def _clean(shimmed: Shimmed) -> None:
    """The install as an operator finds it: the shim no longer accepts changes and has recorded none."""
    (shimmed.state / 'allow_mutations').unlink()
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)
    shimmed.log.write_text('')


@_recipe('configured_core')
def _configured_core(shimmed: Shimmed) -> None:
    """Written, nothing started, core tier; the shim still accepts changes (``configure``)."""
    _ok(configure(shimmed))


@_recipe('clean_core')
def _clean_core(shimmed: Shimmed) -> None:
    """The same, then handed over clean: what the CLI tests of ``test_cli_project.py`` start from."""
    _ok(configure(shimmed))
    _clean(shimmed)


@_recipe('clean_lan')
def _clean_lan(shimmed: Shimmed) -> None:
    """The web-app tier on the LAN (the default), written and handed over clean."""
    _ok(configure(shimmed, tiers='cropwright'))
    _clean(shimmed)


@_recipe('clean_local_only')
def _clean_local_only(shimmed: Shimmed) -> None:
    """The web-app tier, this computer only, written and handed over clean."""
    _ok(configure(shimmed, '--local-only', tiers='cropwright'))
    _clean(shimmed)


@_recipe('interrupted_upgrade')
def _interrupted_upgrade(shimmed: Shimmed) -> None:
    """v9.9.9 healthy and running, upgraded to v9.9.10: backed up, files switched, the start fails.

    The release it ran against (v9.9.10 and v9.9.11 added) is part of the snapshot, as ``rel`` in the
    test's root, which is where ``add_release`` puts a private release.
    """
    shimmed.flag('postgres_container')
    add_release(shimmed, shimmed.root, NEXT)
    add_release(shimmed, shimmed.root, LATER)
    _ok(install(shimmed))
    shimmed.flag('up_fail')
    stopped = install(shimmed, '--version', NEXT, '--yes')
    assert stopped.returncode != 0
    assert 'compose up failed' in stopped.stderr + stopped.stdout
    (shimmed.state / 'up_fail').unlink()
    shimmed.log.write_text('')


def _spellings(root: Path) -> list[bytes]:
    names = [str(root)]
    if str(root.resolve()) != names[0]:
        names.append(str(root.resolve()))
    return [n.encode() for n in names]


Replacements = list[tuple[bytes, bytes]]


def _rewritten(data: bytes, replacements: Replacements) -> bytes:
    for was, now in replacements:
        data = data.replace(was, now)
    return data


def _copier(replacements: Replacements):
    """A ``copy_function`` for ``shutil.copytree`` that rewrites the names in a file that holds one."""

    def copy(src: str, dst: str) -> str:
        data = Path(src).read_bytes()
        moved = _rewritten(data, replacements)
        if moved == data:
            return shutil.copy2(src, dst)
        Path(dst).write_bytes(moved)
        shutil.copystat(src, dst)
        return dst

    return copy


def _transfer(src_root: Path, dst_root: Path, replacements: Replacements) -> None:
    for part in PARTS:
        if (src_root / part).is_dir():
            shutil.copytree(
                src_root / part,
                dst_root / part,
                symlinks=True,
                dirs_exist_ok=True,
                copy_function=_copier(replacements),
            )
    _copier(replacements)(str(src_root / LOG), str(dst_root / LOG))


def _refuse_links_into_the_root(root: Path) -> None:
    """A link to an absolute path inside the build cannot be tokenised by a byte rewrite; fail by name."""
    names = _spellings(root)
    for part in PARTS:
        for path in sorted((root / part).rglob('*')) if (root / part).is_dir() else []:
            if path.is_symlink() and any(n in path.readlink().as_posix().encode() for n in names):
                raise AssertionError(f'the snapshot build made a link into its own root: {path}')


def freeze(built: Shimmed, dest: Path) -> None:
    """Copy a finished build to ``dest`` with its root replaced by a token."""
    _refuse_links_into_the_root(built.root)
    dest.mkdir(parents=True)
    pairs = zip(_spellings(built.root), (ROOT_TOKEN, RESOLVED_TOKEN), strict=False)
    # Longest spelling first: a resolved path that contains the plain one (/private/var holds /var)
    # would otherwise be half tokenised by the plain replacement.
    _transfer(built.root, dest, sorted(pairs, key=lambda pair: len(pair[0]), reverse=True))


def thaw(frozen: Path, into: Shimmed) -> None:
    """Copy a frozen build into a fresh ``Shimmed`` and write that one's root where the token stands."""
    names = _spellings(into.root)
    _transfer(frozen, into.root, [(ROOT_TOKEN, names[0]), (RESOLVED_TOKEN, names[-1])])
    if (into.root / 'rel').is_dir():
        into.release = into.root / 'rel'


def frozen_snapshot(key: str, store: Path, release: Path) -> Path:
    """The frozen build of ``key``, made once per ``store`` behind a file lock."""
    if key not in BUILDS:
        raise KeyError(f'no snapshot recipe named {key!r}; known: {sorted(BUILDS)}')
    store.mkdir(parents=True, exist_ok=True)
    folder = store / key
    with (store / f'{key}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (store / f'{key}.built').exists():
            shutil.rmtree(folder, ignore_errors=True)
            built = Shimmed(root=folder / 'build', release=release)
            BUILDS[key](built)
            freeze(built, folder / 'frozen')
            shutil.rmtree(folder / 'build')
            (store / f'{key}.built').touch()
    return folder / 'frozen'


def restore(key: str, shimmed: Shimmed, store: Path) -> Path:
    """Make ``shimmed`` the host that ``key``'s build left; returns its install folder."""
    thaw(frozen_snapshot(key, store, shimmed.release), shimmed)
    return shimmed.root / 'inst'
